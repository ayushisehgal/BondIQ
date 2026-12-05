# BondIQ — Principal Engineering Technical Review & Architectural Defense

**Scope:** Adversarial technical audit across all five Yubi Principal Engineering review dimensions (Financial Correctness, Statistical Validity, Engineering Architecture, Adversarial Reliability, and Performance), immediate remediation of critical/high defects verified by automated regression tests, and 20 technical defense Q&As grounded strictly in the BondIQ codebase and verified artifacts.

---

## Executive Verdict

BondIQ implements a well-structured modular monolith combining QuantLib cash flow scheduling, multi-mode deterministic DCF pricing, hard-filtered comparable bond selection, leakage-guarded XGBoost spread inference (`bondiq-spread-v1.0.0`), bootstrap epistemic ensembles (`n_boot = 12` stored in `artifacts/uncertainty`), finite-sample split conformal calibration (`calibration_version = 1.0.0`), out-of-distribution (OOD) abstention gating, SHAP attribution, and append-only SQLAlchemy persistence.

Under adversarial engineering review, however, the system exhibited **two critical correctness/persistence bugs**, **two high-severity domain-error/look-ahead gaps**, and several **non-trivial statistical, performance, and security weaknesses** that must be understood—and either fixed or explicitly defended—during technical evaluation:

- **Fixed during this audit (verified in `pytest`):**
  1. Unsanitized `X-Request-ID` propagation overflowing `String(36)` columns (`middleware.py`) and primary-key collisions during persisted `/api/v1/valuations/batch` and replay calls (`orchestrator.py`, `audit.py`).
  2. Missing look-ahead bias rejection when `market_snapshot.as_of_timestamp.date() > valuation_date` (`orchestrator.py`).
  3. Raw Python `ValueError` and potential zero-division escaping `DeterministicPricingEngine._discount_schedule` and `RiskValidationEngine.validate_price_and_intervals` as unstructured HTTP 500 tracebacks (`deterministic.py`, `risk_validation.py`).
  4. Unbounded synchronous batch cap (`max_length=500` -> ~450s thread starvation risk), tightened to `max_length=100` (`schemas/valuation.py`).
- **Remaining documented weaknesses (medium/low or architectural trade-offs):**
  1. Conditional conformal undercoverage in high-risk slices (`HY(BB_and_below)`: `55.75%` IID / `49.30%` unseen / `49.44%` stressed at nominal `80%`) due to homoscedastic global residuals.
  2. Independent credit/liquidity sub-models do not sum identically to `point_spread_bps`.
  3. Cross-split same-day comparable peer lookup in `compute_point_in_time_comparable_features` before split boundaries.
  4. `TreeExplainer` + sequential `bootstrap` + repeated `ql.Schedule` construction (~7x per valuation) creates a ~0.9s/bond latency profile, and `joblib.load` trusts local disk artifacts without cryptographic signature verification.

---

## 1. Critical Correctness Issues

### 1.1 Unsanitized `X-Request-ID` Truncation & Batch PK Collision (CRITICAL — FIXED)
- **Root Cause Found:**
  - `backend/app/database/base.py` defines `ValuationRequestRecord.request_id`, `ValuationRunRecord.request_id`, and `AuditEventRecord.request_id` as `String(36)`.
  - Previously, `backend/app/core/middleware.py` copied any non-empty `X-Request-ID` header directly into `request_id_ctx` without length or character validation. Any header > 36 chars triggered `StringDataRightTruncation` in PostgreSQL on persistence, and unsafe characters created log/HTTP header injection risk.
  - Furthermore, `AuditPersistenceService.persist_orchestrated_valuation` blindly executed `db.add(ValuationRequestRecord(request_id=report.request_id, ...))`. During `execute_batch` (`POST /api/v1/valuations/batch`) or identical client retries with a fixed `X-Request-ID`, the second item inserted the same `request_id` primary key into `valuation_requests`, crashing with `IntegrityError`.
- **Fix Applied & Verified:**
  - `backend/app/core/middleware.py` now validates `X-Request-ID` against `^[A-Za-z0-9._:-]{1,36}$`, falling back cleanly to a generated `str(uuid4())` on invalid or oversized values.
  - `ValuationOrchestrator.execute_batch` assigns each batch item an isolated `request_id_override=str(uuid4())` so batch runs persist cleanly without PK collision.
  - `AuditPersistenceService.persist_orchestrated_valuation` checks `db.get(ValuationRequestRecord, report.request_id)`: identical `input_snapshot_sha256` replays append a new immutable `ValuationRunRecord`, while mismatched payloads with a reused `X-Request-ID` raise structured `DuplicateRequestIdError` (HTTP `409 Conflict`).

### 1.2 Look-Ahead Bias via Future `market_snapshot.as_of_timestamp` (CRITICAL — FIXED)
- **Root Cause Found:** `backend/app/services/orchestrator.py` computed `mkt_age_days = (request.valuation_date - request.market_snapshot.as_of_timestamp.date()).days` and warned only when `mkt_age_days > 3`. Submitting a historical `valuation_date` with a *future* yield curve snapshot (`mkt_age_days < 0`) silently produced a valid valuation using future market information.
- **Fix Applied & Verified:** `mkt_age_days < 0` now appends an explicit `"Look-ahead bias violation"` reason to `early_abstentions`, forcing `abstained=True` and `reliability_status="ABSTAIN"`.

### 1.3 Permissive `CORSMiddleware` Configuration with Credentials (HIGH — ARCHITECTURAL)
- **Finding:** `backend/app/main.py` configures `CORSMiddleware(allow_origins=settings.cors_origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])`. While origins default to local UI ports rather than `"*"`, combining `allow_credentials=True` with wildcard methods/headers violates least-privilege API hardening for production deployments with session cookies or bearer headers.

---

## 2. Mathematical Errors & Financial Modeling Approximations

### 2.1 Day-Count Convention & QuantLib Parity Verification (`ACT/ACT_ICMA` Verified Accurate)
- **Audit Check:** QuantLib `ActualActual(ActualActual.ISMA)` was directly cross-checked against `DeterministicPricingEngine` on a mid-coupon bond (`issue=2024-01-15`, `settlement=2025-03-10`, `maturity=2029-01-15`, `coupon=5%` semiannual, `flat_yield=6%`).
- **Observed Result:** BondIQ produced `clean=96.5989`, `dirty=97.3448`, `accrued=0.7459` vs QuantLib `ql.FixedRateBond` `clean=96.599`, `dirty=97.3448`, `accrued=0.7459` (`0.0001` clean difference solely from Decimal post-quantize subtraction `dirty - accrued`). Multi-year ICMA `yearFraction` discounting is sound on regular coupon schedules.
- **Residual Limitation:** Stub period reference periods in `_reference_period` follow backward schedule stepping (`ql.DateGeneration.Backward`). Complex bespoke irregular long stubs with non-standard ex-dividend calendars should be validated case-by-case against bond prospectuses.

### 2.2 Non-Additive Spread Decomposition Coherence (HIGH — STRUCTURAL)
- **Finding:** `SpreadPredictionEngine` and `ValuationOrchestrator` run three **separate** regressors: `total_spread` (`xgboost`), `credit_spread` (`gradient_boosting`), and `liquidity_spread` (`xgboost`). Consequently, `credit_spread_bps + liquidity_spread_bps` does not sum identically to `point_spread_bps` (for example, in historical diagnostics, independent estimates can diverge by ~3–5 bps).
- **Assessment:** `spread_decomposition_note` states this honestly rather than fabricating exact additivity, and deterministic discounting uses `point_spread_bps` (the market-observable total spread anchor). Still, institutional risk desks prefer either constrained reconciliation (`liquidity_residual = total - credit`) or multi-task joint estimation so attribution tables reconcile to the penny.

### 2.3 Synthetic Market Generator Pricing Simplifications (`_fast_dcf_price_and_duration`)
- **Finding:** In `backend/app/services/synthetic_market.py`, `_fast_dcf_price_and_duration` uses `payment_times` spaced on exact `dt = 1/m` continuous grid steps, `exp(-r * t)` continuous discounting, and a scalar weighted-zero equivalent yield approximation for `modified_duration`, plus simple elapsed-day `accrued_approx` instead of calling QuantLib `ql.Schedule` across all 10,500 rows.
- **Impact:** Because ML spread models train on `true_total_spread_bps` (which is exact from the spread DGP) and comparable pricing relies on `observed_spread_bps`, the impact on ML spread accuracy is minor, but `true_fair_clean_price` in the synthetic CSV can deviate slightly from exact QuantLib calendar conventions near odd stubs or `30/360` month-end boundaries.

### 2.4 Calendar-Day TTM Approximation (`days / 365.0`) & Scalar Parallel Duration
- **Finding:** `orchestrator.py` computes `ttm_years = (inst.maturity_date - request.valuation_date).days / 365.0` for curve point lookup (`curve_model.rate_at(ttm_years)`) and ML features (`time_to_maturity_years`), even for `ACT/360` or `30/360` bonds. Additionally, spread sensitivity scenarios apply parallel scalar spread shifts across the entire yield curve rather than key-rate / credit-curve slope durations.

### 2.5 Unhandled Discount Domain `ValueError` (HIGH — FIXED)
- **Root Cause Found:** `compute_discount_factor` raises `ValueError` when `1.0 + rate / periods <= 0.0`, which is reachable when `BondSensitivityRequest` applies a large negative shock via `.model_copy(update=...)` (bypassing Pydantic bounds). Similarly, `RiskValidationEngine` raised raw `ValueError`. Both bypassed `BondIQError` exception handlers and triggered unstructured HTTP `500` errors.
- **Fix Applied & Verified:** Wrapped discount computation domain errors and `dirty_price_float <= 0` guards in `deterministic.py` and `risk_validation.py` into `ValuationComputationError`.

---

## 3. Statistical Weaknesses

### 3.1 Conditional Undercoverage Under Homoscedastic Split Conformal Prediction (HIGH)
- **Empirical Evidence (`artifacts/uncertainty/calibration_diagnostics.json`):**
  - Calibration residuals come from unweighted `|y_cal - y_hat|` over `n_cal = 1461` validation rows (`80%` quantile `q80 = 30.0102 bps`, `90%` quantile `q90 = 41.961 bps`, `95%` quantile `q95 = 54.4199 bps` used in live inference; regime backtests also record fixed half-width per split).
  - Under `iid_test` (`n = 1080`), marginal coverage at 80% is `81.20%` (`+0.012`), which looks well calibrated in aggregate—**but masks severe heteroscedastic undercoverage in illiquid and high-yield slices**:
    - `HY(BB_and_below)`: `55.75%` coverage (`-24.25%` error) at 80% nominal under `iid_test`, dropping to `49.30%` (`-30.70%`) on `unseen_issuers` and `49.44%` (`-30.56%`) under `simulated_stress_periods`.
    - `HIGHLY_ILLIQUID`: `66.45%` (`-13.55%`) under `iid_test` and `68.07%` (`-11.93%`) under `simulated_stress_periods`.
    - Conversely, `AAA/AA` and `LIQUID` bonds are systematically over-covered (`86.61%`–`91.10%` at 80% nominal), wasting interval sharpness.
- **Why This Matters:** Constant global conformal quantiles guarantee marginal finite-sample validity under exchangeability ($P(Y \in C(X)) \ge 1 - \alpha$), **not** conditional validity ($P(Y \in C(X) \mid \text{rating}=HY)$). In distressed fixed income, residual magnitude scales with rating notch and spread level; normalized nonconformity scores $\frac{|y - \hat{y}|}{\hat{\sigma}(x)}$ (using bootstrap epistemic std or Mondrian rating/liquidity buckets) are required for risk-tier conditional calibration.

### 3.2 Exchangeability Breakdown on Unseen Issuers & Temporal Shift (HIGH)
- **Evidence:** On `future_time_seen_issuers` (`n = 2129`), 80% marginal coverage holds (`81.73%`, MAE `18.3528 bps`), whereas on `unseen_issuers` (`n = 361`), MAE rises to `26.4443 bps` (XGBoost RMSE `42.4598 bps` vs `25.4033 bps` seen; `HY(BB_and_below)` unseen MAE reaches `48.4583 bps` and RMSE `77.9566 bps`) and 80% empirical coverage drops to `72.30%` (`-7.70%` below nominal). On `simulated_stress_periods` (`n = 839`), 80% coverage drops to `77.23%` (`-2.77%`).
- **Assessment:** BondIQ honestly surfaces `EXCHANGEABILITY_CAVEAT` in metadata and reports and dynamically downgrades `unseen_issuer` / `stressed` / `unseen_sector` predictions to `LOW` or `ABSTAIN`, rather than masking undercoverage.

### 3.3 Cross-Split Same-Day Comparable Peer Leakage in Training/Eval Features (MEDIUM)
- **Finding:** `ml/trainer.py` and `uncertainty/calibrator.py` call `compute_point_in_time_comparable_features(market_df)` on the combined panel *before* `create_chronological_issuer_splits`. Because grouping is keyed by `["observation_date", "currency", "coupon_type", "seniority"]`, no future-date or ground-truth target leakage occurs (`true_*` columns are excluded), **but** on any test date `t`, a `test_seen_issuers` bond can select an unseen-issuer bond observed on the same date `t` as a peer, and two `test_unseen_issuers` bonds can cross-reference each other. Strictly isolating peer pools to historical/seen-issuer liquid universes per split is cleaner methodology.

### 3.4 Linear Assumption on `comparable_baseline` & Missing `outstanding_amount` Sensitivity
- **Finding:** `credit_rating_notch` is ordinal linear (`1..17`), whereas empirical corporate credit spreads grow convexly (`notch ** 1.48` in synthetic ground truth). Linear regression exhibits `35.42–37.67 bps` MAE (`R² = 0.929–0.938`), while XGBoost captures the nonlinearity (`19.66 bps` validation MAE, `18.35 bps` seen test MAE, `R² = 0.985`). However, for `UNRATED` instruments, median imputation maps `credit_rating_notch` near investment-grade center, making `LOW` reliability mandatory (which BondIQ enforces).

---

## 4. Architectural Weaknesses

1. **Multi-Worker State Divergence (`analytics.py` Session Cache & `@lru_cache`):**
   - `record_session_valuation` stores recent valuations in a process-local `collections.deque(maxlen=200)` protected by `_SESSION_LOCK`. Under multi-worker `uvicorn --workers N` without shared `DATABASE_URL`, `/api/v1/analytics/dashboard` session KPIs reflect only whichever worker handled each request.
2. **Legacy Stub Endpoint Surface (`/api/v1/valuation/estimate` returns `501`):**
   - While `/api/v1/valuations/orchestrate` and `/api/v1/valuation/predict` are complete, the legacy `/api/v1/valuation/estimate` placeholder remains in the API schema returning `501 ModuleNotImplementedError`. Removing or routing it cleanly avoids evaluator confusion.
3. **Artifact Deserialization Trust Boundary (`joblib.load`):**
   - `SpreadPredictionEngine` and `UncertaintyCalibrationEngine` load `.joblib` pickles from `artifacts/`. Unlike JSON/ONNX/XGBoost UBJ formats, Python pickle deserialization executes arbitrary callables if an attacker compromises local artifact storage, and `metadata.json` tracks dataset SHA-256 fingerprints rather than signing `.joblib` binaries themselves.
4. **Sequential Synchronous Orchestration (`execute_batch`):**
   - Calling `self.execute(item, db=db)` in a loop commits per bond (`db.commit()` inside `AuditPersistenceService`) rather than using vectorized batch prediction (`pipe.predict(batch_df)`) and a transactional batch unit-of-work.
5. **Startup Initialization Coupled to Runtime Container (`Dockerfile`):**
   - `Dockerfile` `CMD` executes `python scripts/bootstrap_demo.py && uvicorn ...`. While idempotent, baking bootstrap execution into container entrypoint means container restarts fail if filesystem artifacts were removed or DB migrations drift, rather than separating migration/training jobs cleanly in Kubernetes/ECS.

---

## 5. Missing Test Scenarios

Although the test suite passes 70 deterministic, invariant, concurrency, and adversarial tests, the following gaps remain:
1. **Live Multi-Worker PostgreSQL Concurrency & Isolation Test:** Current concurrency tests (`test_concurrency.py`) exercise in-memory threads and SQLite, not concurrent multi-process PostgreSQL `SERIALIZABLE`/`READ COMMITTED` transactions verifying savepoints (`begin_nested()`) and connection pool saturation under real `psycopg`.
2. **Irregular Long/Short Stubs Under `ACT/ACT_ICMA`:** `test_pricing_fixtures.py` validates short/stub schedules and conventions, but an explicit numerical parity assertion comparing QuantLib `ql.FixedRateBond` directly against `DeterministicPricingEngine` across long front stubs, short back stubs, and holiday-adjusted `MODIFIED_FOLLOWING` ICMA dates would strengthen mathematical assurance.
3. **Vectorized Stress / Regime-Drift Recalibration Pipeline Test:** Automated end-to-end verification that drift alerts trigger calibrated conformal re-fitting and model registry version promotion without downtime.
4. **Frontend E2E Integration Tests (Playwright/Vitest):** Frontend verification currently relies on `tsc --noEmit && vite build` and live browser checks rather than automated CI Vitest component/state tests for form validation, abstained report rendering, and API timeout recovery.
5. **API Fuzzing & Rate-Limit Load Test:** Automated Locust/k6 load verification measuring p95/p99 latency under concurrent `/orchestrate` and `/batch` traffic.

---

## 6. Performance Bottlenecks

| Bottleneck | Location | Root Cause | Impact & Remediation |
|---|---|---|---|
| **Repeated QuantLib Schedule Construction** | `orchestrator.py:_build_conformal_intervals` | Prices risk-free baseline (`1x`), point fair value (`1x`), plus `low/high` bounds across `[0.80, 0.90, 0.95]` (`6x`), rebuilding `ql.Schedule` & accrued interest `8x` per request. | Build `CashFlowSchedule` **once** per valuation and evaluate discount factors directly over `(cf.time_to_payment_years, cf.total_amount)` for intervals (~6x pricing speedup). |
| **Per-Request SHAP & Sequential Bootstrap** | `orchestrator.py:270-289` | Single-row `TreeExplainer` SHAP evaluation + sequential loop over 12 bootstrap pipelines inside `execute()` and `execute_batch()`. | Vectorize `X_batch` across all items in `execute_batch()`, optionally batch `TreeExplainer.shap_values(X_batch)`, and make SHAP opt-out (`include_shap_explanations=False`) default for high-throughput batch runs. |
| **Synchronous Batch Event Loop Pressure** | `api/routes/valuations.py` + `orchestrator.py` | Sync `def` FastAPI endpoints execute sequentially in AnyIO worker threadpool (~0.9s/bond); previous `max_length=500` allowed ~450s blocking requests. | Tightened to `max_length=100`; for `>100` portfolios, introduce background task queue (Celery/ARQ/FastAPI job polling). |
| **Repeated Comparable Candidate Materialization** | `valuation/comparables.py` | Cold cache misses parse CSV and instantiate ~10k Pydantic `ComparableCandidate` frozen models instead of vectorized NumPy array filtering. | Store pre-parsed NumPy arrays keyed by `(date, currency, seniority)` with lazy Pydantic construction only for the top-$k$ selected matches. |

---

## 7. Security Issues

1. **Sanitized Request Correlation & DB Overflow (CRITICAL — FIXED):** Unbounded `X-Request-ID` could previously overflow `String(36)` columns and inject control characters into logs/headers. Fixed via strict regex `^[A-Za-z0-9._:-]{1,36}$`.
2. **Deserialization of Untrusted `.joblib` Pickles (HIGH):** `joblib.load` on `total_spread_pipeline.joblib` and `bootstrap_ensemble.joblib` allows arbitrary code execution if model registry storage is writable by untrusted actors. *Mitigation:* Verify SHA-256 digests recorded in `metadata.json` before `joblib.load`, or export trees via native XGBoost JSON/UBJ + ONNX.
3. **Missing Authentication, RBAC & Rate Limiting (HIGH for Production):** All valuation, analytics, and audit endpoints are currently unauthenticated. Production Yubi deployment must add OAuth2/JWT or API-key auth middleware and per-tenant rate limits (`slowapi` / API gateway).
4. **Permissive CORS Headers & Default Compose Secrets (MEDIUM):** `allow_methods=["*"]`, `allow_headers=["*"]` with `allow_credentials=True` (`main.py`), and fallback `bondiq_dev_password` in `docker-compose.yml` must be restricted to explicit methods (`GET, POST, OPTIONS`) and injected via secret manager in production.
5. **Batch DoS Surface (HIGH — MITIGATED):** `BatchValuationRequest.items` reduced from `max_length=500` to `max_length=100` (`schemas/valuation.py`).

---

## 8. Recommended Fixes Ranked by Severity

| Severity | Finding | Status | Concrete Action |
|---|---|---|---|
| **CRITICAL** | Unsanitized `X-Request-ID` `String(36)` overflow & `batch` PK collision | **Fixed & Tested** | Enforced regex `^[A-Za-z0-9._:-]{1,36}$` (`middleware.py`), per-item batch `uuid4()` (`orchestrator.py`), idempotent/409 hash check (`audit.py`). |
| **CRITICAL** | Look-ahead bias when `market_snapshot` post-dates `valuation_date` | **Fixed & Tested** | Enforced `mkt_age_days < 0` check triggering `ABSTAIN` (`orchestrator.py`). |
| **HIGH** | Unhandled `ValueError` / zero-division in negative-rate discounting | **Fixed & Tested** | Wrapped `compute_discount_factor` errors & positivity checks into `ValuationComputationError` (`deterministic.py`, `risk_validation.py`). |
| **HIGH** | `BatchValuationRequest` synchronous 500-item threadpool DoS | **Fixed** | Tightened `max_length` from `500` to `100` (`schemas/valuation.py`). |
| **HIGH** | Conditional undercoverage on `HY` (`55.75%`) & `HIGHLY_ILLIQUID` (`66.45%`) | Open (Calibration v2) | Replace homoscedastic residuals with locally weighted / Mondrian conformal scores scaled by bootstrap $\hat{\sigma}(x)$ or rating/liquidity strata. |
| **HIGH** | Unverified `.joblib` artifact loading & missing API auth | Open (Security) | Add SHA-256 digest verification prior to `joblib.load` and JWT/API-key auth + rate limiting before external exposure. |
| **MEDIUM** | Repeated 8x `ql.Schedule` rebuilds & unvectorized `execute_batch` | Open (Perf) | Cache `CashFlowSchedule` across conformal price bounds and vectorize `X_batch` inference. |
| **MEDIUM** | Cross-split same-day peer lookup in `compute_point_in_time_comparable_features` | Open (ML Hygiene) | Pass `eligible_peer_mask` restricting peers to seen-issuer liquid training bonds. |
| **LOW** | `CORSMiddleware` wildcard methods/headers & legacy `501` `/valuation/estimate` route | Open (Cleanup) | Restrict CORS methods/headers explicitly and deprecate `/valuation/estimate`. |

---

## 9. 20 Difficult Technical Defense Questions & Detailed Answers

### Q1. Why do you price fixed-income instruments by predicting *spread* and feeding it back into a QuantLib-backed deterministic DCF engine rather than training XGBoost directly on clean prices?
- **Technical Decision:** `SpreadPredictionEngine` (`ml/spread_model.py`) and `ValuationOrchestrator` (`services/orchestrator.py`) implement `Bond features -> Comparable peers -> Spread estimation -> Curve adjustment -> DeterministicPricingEngine`.
- **Mathematical Reasoning:** Bond clean price $P(t)$ is a nonlinear function of contractual coupon $c$, remaining maturity $T$, compounding frequency $m$, day-count convention, and the sovereign benchmark term structure $r_0(t)$:
  $$P_{\text{dirty}} = \sum_{k=1}^{N} CF_k \cdot DF\big(r_0(t_k) + \frac{s}{10000}, t_k\big), \quad P_{\text{clean}} = P_{\text{dirty}} - AI.$$
  Direct price ML would confuse curve moves ($\Delta r_0$), pull-to-par convergence as $T \to 0$, and accrued interest sawtooth jumps with credit risk. Predicting spread $s$ isolates stationary risk premia while deterministic repricing guarantees exact no-arbitrage identities ($P_{\text{clean}} + AI = P_{\text{dirty}}$, $\partial P / \partial s < 0$).
- **Alternatives Considered:** (a) End-to-end price regression (fails basic duration/convexity arbitrage bounds); (b) Predicting YTM directly (still conflates benchmark curve level with issuer spread).
- **Why Appropriate:** Separates deterministic fixed-income mechanics (auditable to `0.0001` Decimal) from statistical inference on illiquid spreads.
- **Honest Limitations:** Assumes parallel spread additivity across tenors rather than a term-structure of issuer credit spreads, and cannot value path-dependent embedded options (hence optionality triggers `ABSTAIN`).

### Q2. How do you guarantee `ACT/ACT_ICMA` day-count calculations and accrued interest match institutional QuantLib conventions across multi-year schedules and stubs?
- **Technical Decision:** `BondCashFlowEngine` (`valuation/cashflows.py`) uses `ql.Schedule(..., ql.DateGeneration.Backward, False)` with `ql.ActualActual(ql.ActualActual.ISMA)` and explicit `_reference_period(idx, ql_start, ql_end, unadj_dates, ql_period, is_stub)`.
- **Mathematical Reasoning:** Under ICMA/ISMA `ACT/ACT`, period year fraction depends on the notional full reference period $[R_{\text{start}}, R_{\text{end}}]$ rather than only $[d_1, d_2]$, especially for short/long stub coupons and accrued interest: $AI = F \cdot c \cdot \text{yearFraction}(d_{\text{prev}}, d_{\text{settle}}, R_{\text{start}}, R_{\text{end}})$. Cross-verification against `ql.FixedRateBond` on a mid-coupon settlement (`2025-03-10`) matches to `0.0001` (`dirty=97.3448`, `accrued=0.7459`).
- **Alternatives Considered:** Pure Python `timedelta` year fractions (deviates on leap years, `30/360 BondBasis`, and ICMA irregular stubs).
- **Why Appropriate:** QuantLib handles calendar holidays, Modified Following adjustments, and ISMA reference periods cleanly while keeping settlement rounding in `Decimal` (`ROUND_HALF_UP`).
- **Honest Limitations:** Maturity date is held `ql.Unadjusted` (`no-payment-beyond-maturity` invariant with explicit holiday warning) rather than shifting maturity past contractual end, and exotic end-of-month rules or bespoke sinking-fund schedules are not yet supported.

### Q3. Why did you keep `clean_price`, `dirty_price`, and `accrued_interest` in `Decimal`, while computing discount factors and YTM in IEEE-754 `float`?
- **Technical Decision:** Cash flow coupons, principal redemption, present values (`quantize_money`), and final prices use `Decimal("0.0001")` (`valuation/conventions.py`), enforcing `clean_price = dirty_price - accrued_interest` in exact Decimal arithmetic (`RiskValidationEngine`). Discount factors and `scipy.optimize.brentq` YTM solving use `float64`.
- **Mathematical Reasoning:** Double-precision `float64` provides ~15–17 significant digits, giving negligible error (`< 1e-12`) in transcendental functions ($\exp(-rt)$, $(1+r/m)^{-mt}$) and Brent root-finding (`xtol=1e-12`), whereas summing rounded `Decimal` amounts prevents binary representation drift (`0.1 + 0.2 != 0.3`) in audit comparisons (`clean + accrued == dirty`).
- **Alternatives Considered:** Full arbitrary-precision `Decimal.exp()` everywhere (much slower, no QuantLib/SciPy interop) or pure `float` outputs (breaks exact equality assertions in ledger/audit tables).
- **Why Appropriate:** Matches banking practice—transcendental pricing math in `float64`, settlement outputs and ledger invariants in quantized fixed-point `Decimal`.
- **Honest Limitations:** `dirty_price` is summed unrounded in `float64` and quantized once (`ROUND_HALF_UP`), so the sum of individual displayed quantized DCF `present_value` items can differ by `±0.0002` from total `dirty_price`.

### Q4. How does your deterministic discounting handle mixed compounding conventions between flat yield, benchmark curves, and YTM reporting?
- **Technical Decision:** `DeterministicPricingEngine` (`valuation/deterministic.py`) supports `FLAT_YIELD`, `CONTINUOUS_ZERO`, and `YIELD_CURVE`. In `YIELD_CURVE` mode, discount factors honor `yield_curve.compounding` (e.g., `CONTINUOUS`), then `solve_ytm` solves an equivalent periodic YTM aligned to the bond's contractual coupon frequency (`_resolve_ytm_compounding_for_curve`).
- **Mathematical Reasoning:** Because $DF_{\text{curve}}(t) = \exp(-(r_0(t) + s)t)$ varies across tenors, there is no single curve compounding rate equal to reported street YTM. Solving $\sum CF_k (1 + y/m)^{-m t_k} = P_{\text{dirty}}$ produces a standard quoted YTM, while `modified_duration` uses analytical partial derivatives consistent with the discounting convention used.
- **Alternatives Considered:** Forcing all curves to discrete annual compounding (incompatible with zero-curve bootstrapping convention).
- **Why Appropriate:** Prevents subtle compounding-mismatch errors where a continuous zero rate is mistakenly plugged into discrete $(1+y/m)^{-mt}$ formulas.
- **Honest Limitations:** Duration/convexity in `YIELD_CURVE` mode reflect parallel curve-rate shift derivatives ($dr_{\text{eff}}/dr$), which differ slightly (~0.01–0.05) from analytical street-YTM modified duration ($dP/dy$).

### Q5. Why does your comparable engine separate hard eligibility filters from soft similarity weights instead of relying purely on KNN distance?
- **Technical Decision:** `ComparableBondEngine` (`valuation/comparables.py`) enforces non-compensatory hard filters (`currency`, `coupon_type`, `seniority`, `liquidity_tier` liquid/semi-liquid, staleness `days_since_last_trade <= 14`, non-missing `observed_spread_bps`, maturity window, and exclusion of target `instrument_id` / optional same-issuer limit) *before* computing weighted Euclidean distance across normalized features (`rating`, `duration`, `time_to_maturity`, `coupon`, `sector`, `issuer`).
- **Mathematical Reasoning:** In fixed income, no degree of duration similarity compensates for mismatched currency (INR vs USD risk-free base), subordination waterfall (`SENIOR_SECURED` vs `JUNIOR_SUBORDINATED`), or stale quotes. Pure KNN would return structurally non-comparable peers with deceptively low feature distance.
- **Alternatives Considered:** One-hot encoded soft cosine/Euclidean distance over all bonds (allows cross-currency/cross-seniority contamination when local pools are sparse).
- **Why Appropriate:** Mirrors credit analyst screening rules and causes `comparable_count == 0` transparently when no structurally valid peers exist, cleanly feeding the `LOW`/`ABSTAIN` policy.
- **Honest Limitations:** Hard thresholds (such as 14-day staleness or fixed normalization scales `RATING_SCALE=16`, `DURATION_SCALE=5`) are heuristic and can starve peer counts in thin markets unless relaxed by configuration.

### Q6. When only one comparable bond exists, or all comparables share the same liquidity tier, why do you mark credit vs liquidity spread decomposition as non-identifiable?
- **Technical Decision:** `ComparableBondEngine` explicitly flags `decomposition_identifiable = False` (and avoids overclaiming credit vs liquidity breakdown) when peers lack variation across liquidity tiers or `eligible_count < 2`.
- **Mathematical Reasoning:** Separating $\text{Spread}_{\text{total}} = s_{\text{credit}} + s_{\text{liquidity}}$ from market prices requires rank-2 variation: two instruments with matched credit risk/tenor (`credit` constant) and differing liquidity tiers (`LIQUID` vs `ILLIQUID`). With $n=1$ peer or zero liquidity-tier variance, the linear system has 1 equation and 2 unknowns—structurally unidentifiable.
- **Alternatives Considered:** Always outputting heuristic fractions (e.g., 75%/25% split) from comparable spread (statistically indefensible).
- **Why Appropriate:** Directly satisfies the quantitative rigor requirement not to claim spread identification when observable data lacks degrees of freedom.
- **Honest Limitations:** Even in the ML pipeline, `credit_spread_bps` and `liquidity_spread_bps` rely on separate models trained against *synthetic* ground truth components; in real live markets where only total traded spread is observed, those two auxiliary sub-models would not be directly observable without structural estimation.

### Q7. How did you prevent target leakage and temporal leakage in your ML spread training pipeline, and what residual leakage edge case did your audit find?
- **Technical Decision:** `SyntheticMarketGenerator` strictly splits `synthetic_bonds_market.csv` from `synthetic_bonds_ground_truth.csv` (`LEAKAGE_EXCLUDED_COLUMNS`); `ml/features.py` enforces `assert_no_target_leakage(ordered.columns)` and fixed 19-feature ordering; `create_chronological_issuer_splits` partitions chronologically by observation date (`train`: 7 dates `2025-07-15..2026-01-11`, `val`: 2 dates `2026-02-10..2026-03-12`, `test`: 3 dates `2026-04-11..2026-06-10`) AND holds out `14` issuers exclusively into `test_unseen_issuers` (`361` rows vs `76` seen issuers, `2129` `test_seen_issuers` rows).
- **Mathematical Reasoning:** Random row splitting across a multi-date bond panel allows the same bond on date $t+1$ to train the model predicting date $t$, artificially inflating $R^2$. Grouping by both time and `issuer_id` forces genuine out-of-time and unseen-issuer generalization (`18.35 bps` MAE seen vs `26.44 bps` MAE unseen).
- **Alternatives Considered:** K-fold cross-validation across rows (severe temporal/bond leakage) or time-split without unseen issuers (fails to measure new-issuer cold-start degradation).
- **Why Appropriate:** Mirrors real-world valuation where today's model prices tomorrow's illiquid bond from both existing and newly onboarded issuers.
- **Residual Limitation Found in Audit:** `compute_point_in_time_comparable_features(market_df)` runs once across all rows *prior* to splitting, allowing same-date (`observation_date = t`) cross-references between `seen` and `unseen` issuers on test dates. Future `v2` training should scope peer lookup per split using `eligible_peer_mask`.

### Q8. Why did XGBoost beat Linear Regression, Random Forest, and Comparable Baseline in your experiments, and why might `credit_spread` select Gradient Boosting while `total_spread` selects XGBoost?
- **Technical Decision:** Model selection (`ml/trainer.py`) evaluates all models on identical `val_df` (`n = 1461`) minimizing `validation_rmse_bps`, logging all candidates cleanly in `metadata.json`.
- **Empirical Data:** For `total_spread` on validation: `comparable_baseline` (`RMSE 143.67`, `R² 0.486`), `linear_regression` (`RMSE 53.26`, `R² 0.929`), `random_forest` (`RMSE 37.38`, `R² 0.965`), `gradient_boosting` (`RMSE 28.72`, `R² 0.979`), `xgboost` (`RMSE 27.53`, `R² 0.981`; test seen `MAE 18.35`, `RMSE 25.40`). For `credit_spread`, `gradient_boosting` narrowly edged out `xgboost` on validation RMSE (`credit_spread` has lower jump-shock variance than liquidity shocks).
- **Mathematical Reasoning:** Credit spreads are nonlinear/convex in rating notch ($\text{notch}^{1.48}$), log-maturity ($\ln(1+T)$), sector/seniority interactions, and VIX regime multipliers—patterns Linear Regression underfits and bagging Random Forest averages out in the tails (`HY`), while regularized boosting fits accurately.
- **Alternatives Considered:** Single-model lock-in or neural MLP (unnecessary data/tuning complexity for tabular fixed-income panels with 5,396 training rows).
- **Why Appropriate:** Evidence-based selection on held-out validation rather than assuming XGBoost wins universally, while preserving comparable baseline benchmarks.
- **Honest Limitations:** XGBoost generalizes slightly worse than sklearn `GradientBoostingRegressor` on `test_unseen_issuers` (`MAE 26.44, RMSE 42.46` vs `GBR MAE 24.81, RMSE 36.97`), indicating slightly higher variance from XGBoost depth/leaf fit on unseen issuers.

### Q9. Why don't `credit_spread_bps` and `liquidity_spread_bps` sum exactly to `point_spread_bps` in `OrchestratedValuationReport`?
- **Technical Decision:** `orchestrator.py` predicts `point_spread_bps` using `_total_pipe`, while `_credit_pipe` and `_liquidity_pipe` predict auxiliary sub-components independently, accompanied by an explicit `spread_decomposition_note`.
- **Mathematical Reasoning:** Independent loss minimization $\min_\theta \sum (f_{\text{tot}} - y_{\text{tot}})^2$, $\min_\phi \sum (f_{\text{cred}} - y_{\text{cred}})^2$, $\min_\psi \sum (f_{\text{liq}} - y_{\text{liq}})^2$ does not obey linear additivity $f_{\text{cred}}(x) + f_{\text{liq}}(x) = f_{\text{tot}}(x)$ for nonlinear tree ensembles. Enforcing equality would require dropping `_total_pipe` and summing `credit + liquidity` (sacrificing direct calibration on observable total market spread) or fitting a constrained reconciliation step.
- **Alternatives Considered:** Defining `total = credit + liquidity` (unacceptable if real market ground truth only observes total spread cleanly) or proportional rescaling (distorts individual component MSEs).
- **Why Appropriate:** Prioritizes accuracy on the market-observable valuation anchor (`total_spread`) while explicitly disclosing sub-model non-additivity.
- **Honest Limitations:** Downstream accounting/risk consumers cannot treat `credit_spread_bps + liquidity_spread_bps` as an exact algebraic identity matching `point_spread_bps`.

### Q10. Why do you compute SHAP on spread predictions rather than bond prices, and what does `shap_causality_disclaimer` prevent users from misinterpreting?
- **Technical Decision:** `explainability.py` runs `shap.TreeExplainer` on the transformed feature vector for `_total_pipe` (`shap_value_bps`) alongside `CAUSALITY_DISCLAIMER`.
- **Mathematical Reasoning:** TreeExplainer computes exact interventional/tree-path Shapley attributions $\phi_j(x)$ satisfying local efficiency $\sum \phi_j(x) = \hat{f}(x) - E[\hat{f}(X)]$ in basis points. However, Shapley values measure **statistical association learned by the model given correlated features** (e.g., `credit_rating_notch` correlates strongly with `comparable_spread_bps` and `bid_ask_spread_bps`), **not** structural causal counterfactuals (changing `bid_ask_spread_bps` in isolation doesn't capture underlying credit deterioration).
- **Alternatives Considered:** KernelSHAP end-to-end on clean price (computationally expensive and blurs deterministic coupon/duration effects with statistical spread attribution).
- **Why Appropriate:** Gives credit traders additive bps drivers ("why +400 bps instead of +180 bps baseline?") while legally/statistically warning against causal confusion.
- **Honest Limitations:** TreeExplainer uses background samples from training (`_shap_background`) when interventional perturbations are used, adding per-request latency and reflecting dataset feature correlations.

### Q11. Why do you distinguish Bootstrap Ensemble Standard Deviation from Split Conformal Prediction Intervals?
- **Technical Decision:** `UncertaintyCalibrationEngine` (`uncertainty/calibrator.py`) fits `n_boot = 12` bootstrap resampled XGBoost models to quantify **epistemic variance** (`ensemble_std_spread_bps`, `quantiles_bps`), separately from **finite-sample split conformal quantiles** (`[80%, 90%, 95%]`) computed on held-out `val_df` residuals (`n_cal = 1461`).
- **Mathematical Reasoning:** Bootstrap spread $\hat{\sigma}_{\text{boot}}(x)$ captures sensitivity to finite training-sample variance (epistemic uncertainty), ignoring **aleatoric noise** (idiosyncratic credit/liquidity shocks $\varepsilon$). Therefore, bootstrap quantiles systematically under-cover real outcomes (`ensemble_std` is not a coverage guarantee). Conversely, split conformal order statistic $q_\alpha = R_{(\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil)}$ satisfies:
  $$P(Y_{n+1} \in [\hat{y}(X_{n+1}) - q_\alpha, \hat{y}(X_{n+1}) + q_\alpha]) \ge 1 - \alpha$$
  under exchangeability of $(X_i, Y_i)$, capturing **total predictive uncertainty** (epistemic + aleatoric).
- **Alternatives Considered:** Assuming Gaussian normality $\hat{y} \pm z_{1-\alpha/2}\hat{\sigma}_{\text{boot}}$ (fails badly due to heavy-tailed credit/liquidity shocks and missing aleatoric variance).
- **Why Appropriate:** Satisfies strict statistical distinction between model instability and calibrated predictive intervals.
- **Honest Limitations:** Calibration currently uses unweighted global $|y - \hat{y}|$, so conformal interval width does not widen automatically with $\hat{\sigma}_{\text{boot}}(x)$—instead, excessive $\hat{\sigma}_{\text{boot}}(x)$ feeds the `LOW`/`ABSTAIN` policy thresholds.

### Q12. Why does your conformal 80% empirical coverage reach `81.20%` overall on `iid_test` yet fall to `55.75%` on `HY(BB_and_below)` and `66.45%` on `HIGHLY_ILLIQUID`?
- **Technical Decision:** `calibration_diagnostics.json` explicitly computes and surfaces **stratified subgroup coverage** across `rating_bucket`, `maturity_bucket`, and `liquidity_tier` rather than hiding behind marginal aggregates.
- **Mathematical Reasoning:** Split conformal prediction guarantees *marginal* coverage across the distribution $P_{X,Y}$, not *conditional* coverage $P(Y \in C(X) \mid X \in G)$. In corporate credit, spread residual dispersion scales strongly with credit risk (`HY` MAE `31.20 bps` vs `AAA/AA` MAE `13.63 bps` on `test_seen`) and illiquidity (`HIGHLY_ILLIQUID` MAE `23.58 bps` vs `LIQUID` `14.12 bps`). A constant half-width $q_{80} = 30.01\text{–}33.40\text{ bps}$ over-covers investment grade (`AAA/AA`: `86.61%`–`91.10%`) and under-covers high-yield/highly illiquid bonds.
- **Alternatives Considered:** Locally adaptive / studentized conformal scores $R_i = \frac{|y_i - \hat{y}_i|}{\hat{\sigma}(x_i)}$ or Mondrian conformal quantiles per rating-bucket (flagged as our top Calibration v2 priority).
- **Why Appropriate (as audited):** Auditing and publishing subgroup miscalibration rather than reporting only marginal coverage builds honest model governance.
- **Honest Limitations:** Without Mondrian or heteroscedastic normalization, production risk limits for `HY` bonds must either inspect `LOW`/`ABSTAIN` flags or widen intervals explicitly per rating stratum.

### Q13. Why do conformal spread intervals invert cleanly to `[lower_clean_price, upper_clean_price]`, and where could clamping `max(0.0, point_spread_bps - q_val)` affect symmetry?
- **Technical Decision:** `_build_conformal_intervals` maps `upper_spread = point_spread + q_val` to `lower_clean_price` and `lower_spread = max(0.0, point_spread - q_val)` to `upper_clean_price` through `DeterministicPricingEngine.price`.
- **Mathematical Reasoning:** Because cash flows $CF_k > 0$ and discount factors decrease monotonically with yield, bond price $P(s)$ is strictly decreasing and convex in spread $s$. Therefore, $[s_{\text{low}}, s_{\text{high}}]$ maps bijectively onto $[P(s_{\text{high}}), P(s_{\text{low}})]$ with exact arbitrage-free pricing convexity (wider upside price gain than downside loss in bps-symmetric intervals when $s_{\text{low}} > 0$). Clamping `max(0.0, ...)` prevents non-economic negative corporate spreads above sovereign benchmark curves.
- **Alternatives Considered:** Symmetrical linear duration approximation $P \pm D_{\text{mod}} \cdot P \cdot \Delta s$ (violates convexity for large $q_\alpha$ in HY/long-duration bonds, potentially violating price positivity!).
- **Why Appropriate:** Guarantees every bound (`lower`, `point`, `upper`) is a legitimate arbitrage-free discounted price and preserves monotonic ordering checked by `RiskValidationEngine`.
- **Honest Limitations:** If `point_spread_bps < q_val` (very tight IG bond near 15 bps spread with `q90 = 41.96 bps`), clamping `lower_spread_bps` at `0.0` truncates the upper price tail relative to nominal unconstrained spread symmetry.

### Q14. What triggers OOD `LOW` reliability vs mandatory `ABSTAIN`, and why did you enforce non-overridable abstention gates?
- **Technical Decision:** `ModelMonitoringEngine.assess_ood_and_reliability` (`monitoring/drift.py`) combines structural checks (unsupported coupon type, callable/putable flags, unseen currency, look-ahead market timestamps verified in `orchestrator.py`) with statistical OOD distance $d_z(x) = \sqrt{\frac{1}{p}\sum_j ((x_j - \mu_j)/\sigma_j)^2}$ (`warning_threshold = 2.2`, `abstain_threshold = 4.5`), out-of-range feature count ($\ge 3$), zero comparables + OOD warning, excessive `ensemble_std_bps`, or wide conformal half-width.
- **Mathematical Reasoning:** Extrapolating tree ensembles outside training convex hulls produces flat constant leaf predictions (`predict(extreme_x) == boundary_leaf`), where error can grow unboundedly while conformal exchangeability is completely violated. Refusing to emit fake dollar fair values protects downstream NAV/mark-to-market accounting from catastrophic mispricing.
- **Alternatives Considered:** Returning a soft confidence score (e.g., `"Confidence: 32%"`) alongside a wild extrapolated number (dangerous in regulated institutional pricing; arbitrary percentages violate calibration integrity).
- **Why Appropriate:** Hard binary abstention (`clean_price = None`, `abstained = True`) clearly separates model scope from unpriceable regimes while still persisting full OOD/comparable diagnostics to the audit log.
- **Honest Limitations:** Diagonal standardized $z$-distance (`OODReferenceProfile`) ignores off-diagonal feature correlations (unlike full Mahalanobis distance or Isolation Forest density), meaning an impossible *combination* of individually in-range features (e.g., `AAA` + `180 bps` peer spread + `250 bps` bid-ask) may only trigger `LOW` via comparable distance/epistemic std rather than `ood_score`.

### Q15. How did your audit uncover and fix the `X-Request-ID` database truncation crash and `/valuations/batch` PK collision?
- **Technical Decision:** Database columns `valuation_requests.request_id`, `valuation_runs.request_id`, and `audit_events.request_id` are `String(36)` PK/FKs (`database/base.py`). During audit, `RequestContextMiddleware` copied raw client `X-Request-ID` strings unvalidated, and `execute_batch` shared a single `request_id_ctx` across every item in a batch.
- **Fix Applied:**
  1. Regex enforcement `^[A-Za-z0-9._:-]{1,36}$` in `middleware.py`, regenerating `uuid4()` whenever invalid or oversized.
  2. Per-item `request_id_override=str(uuid4())` inside `ValuationOrchestrator.execute_batch`.
  3. Idempotency-aware persistence in `AuditPersistenceService`: existing `ValuationRequestRecord` with matching `input_snapshot_sha256` cleanly reuses the request parent and appends a new `ValuationRunRecord`; mismatched payload raises structured `409 Conflict` (`DuplicateRequestIdError`).
- **Alternatives Considered:** Widening DB schema with a separate surrogate `request_uid` PK on `valuation_requests` (`batch_id` column). Changing schema breaks already-migrated PostgreSQL tables, whereas bounded validation + sub-request IDs + idempotency checks fix both safety and backwards compatibility immediately.
- **Why Appropriate:** Verified by our new automated regression test (`test_request_id_sanitization_batch_persistence_and_duplicate_conflict`) running against SQLAlchemy/SQLite.
- **Honest Limitations:** Replaying the same `X-Request-ID` intentionally appends a second `ValuationRunRecord` (preserving full valuation audit history) rather than caching and returning the previous response verbatim without re-running inference.

### Q16. How do you ensure database transaction safety and concurrency without race conditions when multiple requests price the exact same bond and yield curve simultaneously?
- **Technical Decision:** `AuditPersistenceService` (`services/audit.py`) wraps master upsert checks (`BondRecord`, `YieldCurveRecord`, `ModelArtifactRecord`) in SQLAlchemy `with db.begin_nested():` savepoints catching `IntegrityError`, while appending strictly unique `uuid4()` rows for `MarketObservationRecord`, `ValuationRunRecord`, and `AuditEventRecord` before a single atomic `db.commit()`. Additionally, `SpreadPredictionEngine` and `UncertaintyCalibrationEngine` protect lazy model loading with `threading.RLock()`.
- **Mathematical/Engineering Reasoning:** Under read-committed concurrent transactions, two threads checking `db.get(BondRecord, id) is None` simultaneously both proceed to `INSERT`. Without `SAVEPOINT` (`begin_nested()`), a unique-constraint `IntegrityError` aborts the *entire* PostgreSQL transaction block! Savepoints roll back only the duplicate master `INSERT` while keeping `ValuationRunRecord` and `AuditEventRecord` commits intact.
- **Alternatives Considered:** PostgreSQL-only `ON CONFLICT DO NOTHING` dialect SQL (breaks dialect portability with SQLite in-memory/test runs).
- **Why Appropriate:** Preserves multi-dialect compatibility (PostgreSQL production + SQLite CI tests) and passed 100-thread concurrency testing (`test_concurrency.py`).
- **Honest Limitations:** SQLite concurrency behavior under Python test runs uses file/memory locking that differs from high-TPS PostgreSQL MVCC; live PostgreSQL load testing remains a missing test scenario (Section 5).

### Q17. Why does BondIQ persist model artifact paths and SHA-256 dataset fingerprints in `model_artifacts` instead of storing binary pickles in PostgreSQL?
- **Technical Decision:** `ModelArtifactRecord` stores `model_version`, `feature_schema_version`, `calibrator_version`, `artifact_path`, `dataset_fingerprints_json`, and `metrics_json` (`database/base.py`), while serialized `.joblib` models live in versioned directories (`artifacts/models/<version>`).
- **Engineering Reasoning:** Storing large binary BLOBs (XGBoost + 12 bootstrap ensembles + SHAP backgrounds) inside relational OLTP audit tables bloats WAL logs, slows `pg_dump` backups, and breaks fast container startup/rollback workflows. Immutable SHA-256 dataset fingerprints + input payload SHA-256 hashes (`_hash_request_snapshot`) provide full bit-level audit provenance in SQL without binary bloat.
- **Alternatives Considered:** Object store registry (S3/MLflow URI) or `BYTEA` Postgres columns.
- **Why Appropriate:** Self-contained reproducible local/Docker submission without external S3 dependencies while cleanly decoupling model binaries from relational audit logs.
- **Honest Limitations:** As noted in Section 7, `metadata.json` fingerprints the training CSVs rather than verifying cryptographic signatures on the `.joblib` binaries before `joblib.load`.

### Q18. What happens when PostgreSQL is unavailable or unconfigured—does BondIQ fail silently or degrade explicitly?
- **Technical Decision:** `get_optional_db()` returns `None` only when `DATABASE_URL` is unset (`persistence_status="unconfigured_stateless"` in `OrchestratedValuationReport`), while `/api/v1/health` explicitly reports `"status": "degraded"` if `DATABASE_URL` *is* configured but `SELECT 1` fails (`check_database_health()`), and `/api/v1/ready` + history retrieval (`/valuations/{id}`, `/valuations/history/{id}`) fail explicitly with HTTP `503 DatabaseUnavailableError`.
- **Engineering Reasoning:** Silent catch-all fallbacks (`try: db.commit() except: pass`) in financial audit systems create dangerous compliance gaps where users believe a valuation was persisted when it was actually lost. Explicit `persisted: bool` and `persistence_status` telemetry in every report prevents silent audit loss.
- **Alternatives Considered:** Hard startup crash when `DATABASE_URL` is missing (breaks stateless unit testing and standalone CLI/dev previews).
- **Why Appropriate:** Supports fast stateless local evaluation (`unconfigured_stateless`) while strictly preventing silent persistence failures whenever a database is configured.
- **Honest Limitations:** In stateless mode, `/api/v1/analytics/dashboard` reads only the single-worker in-memory `_SESSION_VALUATIONS` ring buffer (`maxlen=200`), which resets on restart.

### Q19. Why is synchronous `/valuations/batch` capped at `100` items instead of `500`, and where does latency actually go during a valuation?
- **Technical Decision:** Audit reduced `BatchValuationRequest.items` from `max_length=500` to `max_length=100` (`schemas/valuation.py`), while preserving `step_timings_ms` profiling (`artifact_load_ms`, `validation_ms`, `cashflow_and_curve_ms`, `comparables_ms`, `ml_and_shap_ms`, `uncertainty_and_ood_ms`, `pricing_and_intervals_ms`, `persistence_ms`) in every report.
- **Performance Reasoning:** Each orchestrated valuation performs QuantLib schedule construction (`~8x` across risk-free, point, and `80/90/95` low/high interval bounds), candidate screening, single-row SHAP `TreeExplainer`, and `12` sequential bootstrap predictions—requiring ~0.5–0.9s per bond sequentially. At `500` items, a single synchronous HTTP call blocks a worker thread for up to ~450s, exhausting reverse-proxy timeouts and FastAPI's AnyIO threadpool.
- **Alternatives Considered:** Leaving `500` synchronous or immediately rewriting the entire stack on Celery/Redis (adds unnecessary deployment complexity for single-command Docker demo).
- **Why Appropriate:** Immediately bounds single-request resource exhaustion while cleanly exposing `step_timings_ms` telemetry showing exact optimization levers (vectorizing `execute_batch` inference and reusing one `CashFlowSchedule` across all 6 conformal price bounds).
- **Honest Limitations:** Even at `100` items, worst-case uncached batch requests can take ~60–90 seconds synchronously; institutional portfolios (`1,000+` bonds) require async job queues plus vectorized NumPy/XGB inference.

### Q20. How is BondIQ deterministic and bit-reproducible across repeated runs, and what factors can still break bitwise equality across environments?
- **Technical Decision:** All synthetic generation (`SyntheticGeneratorConfig.seed=42`), data splitting, XGBoost/bootstrap training (`seed=42`, fixed `n_jobs`), comparable sorting (`kind="mergesort"` tie-breaking), JSON canonicalization (`sort_keys=True, separators=(",", ":")` -> `input_snapshot_sha256`), and `Decimal` quantization (`ROUND_HALF_UP`) are deterministic; 100 concurrent identical API calls verify bitwise identical prices/spreads (`test_concurrency.py`).
- **Mathematical/Systems Reasoning:** `valuation_id` and `valuation_timestamp` vary intentionally per audit run, while **all valuation numbers** (`clean_price`, `dirty_price`, `point_spread_bps`, `prediction_intervals`, `ood_assessment`, `shap_value_bps`) are pure functions of `(request_snapshot, loaded_model_version, loaded_calibrator_version)` when explicit `candidates` are provided (or identical frozen synthetic CSV).
- **Alternatives Considered:** Unseeded stochastic bootstrap sampling or non-deterministic hash-ordered Python set iteration during tie-breaking.
- **Why Appropriate:** Enables exact valuation replay and regulatory audit diffing by pairing `input_snapshot_sha256` with `model_version`, `feature_schema_version`, and `calibrator_version`.
- **Honest Limitations:** Cross-architecture floating-point SIMD reductions (e.g., x86 AVX2 vs ARM64 NEON inside XGBoost/OpenBLAS) can introduce ULP-level `1e-14` drift in tree/float accumulations if binaries differ across host and Docker, and calling `/orchestrate` without inline `candidates` relies on `data/synthetic/synthetic_bonds_market.csv` remaining immutable across replays.
