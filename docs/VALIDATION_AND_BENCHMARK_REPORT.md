# BondIQ Adversarial Validation, Invariants & Scale Benchmark Report

## 1. Environment & Software Stack

- **Platform:** Windows 11 (`Windows-11-10.0.26200-SP0`), `12` logical CPU cores
- **Python:** `3.14.6` (local benchmark host; Docker/CI pinned to `3.12`)
- **Key Libraries:** `QuantLib 1.44`, `NumPy 2.4.6`, `Pandas 3.0.6`, `SciPy 1.18.1`, `scikit-learn 1.9.1`, `XGBoost 3.4.1`, `SHAP 0.54.1`

---

## 2. Critical Correctness & Reliability Issues Found and Fixed

During engineering audit, adversarial stress testing, and live browser validation, the following real issues were identified and resolved:

1. **Concurrent DB Master-Record Race (`IntegrityError`):** Simultaneous valuation requests for the same new `instrument_id`, `YieldCurve`, or `ModelArtifactRecord` previously raced between `db.get(...)` and `db.commit()`. Fixed in `AuditPersistenceService` (`app/services/audit.py`) using savepoint-guarded idempotent inserts (`with db.begin_nested(): ... except IntegrityError: pass`).
2. **Thread-Safety & Corrupted Artifact Handling:** `SpreadPredictionEngine` and `UncertaintyCalibrationEngine` lacked locks around lazy artifact loading and allowed raw `JSONDecodeError`/`EOFError` to surface as HTTP `500`. Added `threading.RLock()` and explicit `ModelNotTrainedError` (`503`) diagnostics.
3. **SHAP `TreeExplainer` Reconstruction Bottleneck:** `explain_single_prediction` previously reconstructed `shap.TreeExplainer` on every HTTP request (~180–200 ms overhead). Cached `build_shap_explainer(...)` once on `SpreadPredictionEngine` load.
4. **Distressed YTM Root Bracketing:** `solve_ytm` upper bound was capped at `2.0` (200% yield), which failed on distressed/wide-spread bonds (`>200%` YTM). Expanded upper bracket to `10.0` (1000% yield).
5. **Single-Issuer Peer Concentration:** `ComparableBondEngine` now emits an explicit `"Issuer concentration warning"` when $\ge 2$ selected comparable peers belong to a single issuer.
6. **Frontend StrictMode Initial Load & Stale Text Accuracy:** Fixed React `StrictMode` premature `telemetryLoading=false` on aborted pre-remount fetch (`App.tsx`), deduplicated abstention notice from warnings, and updated stale-history warnings to report exact `days_since_last_trade`.

---

## 3. Invariants & Adversarial Coverage (`67 Passed` in `backend/tests`)

- **Financial Invariants (`test_pricing_invariants.py`, `test_pricing_fixtures.py`):** Positive cash flows & discount factors $\to$ positive PVs; monotone inverse price/yield & price/spread relationship; longer duration for longer maturity; exact `Decimal` identity `clean_price + accrued_interest == dirty_price`; unique payment dates $\le$ maturity; zero intermediate coupons on ZCBs; principal at maturity; exact hand-calculated fixtures across `ACT/ACT`, `30/360`, `ACT/360`, and `ACT/365`.
- **ML & Uncertainty Invariants (`test_ml_spread_engine.py`, `test_uncertainty_engine.py`):** Strict leakage guard (`assert_no_target_leakage`); chronological & unseen-issuer split isolation; feature order invariance; finite-sample conformal quantile $k = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$; calibration disjoint from test sets; monotone spread-to-price interval inversion; OOD flags & `ABSTAIN` suppression.
- **All 18 Adversarial Scenarios (`test_adversarial_validation.py`):** Missing yield curve (`422`), stale observations, `9,500 bps` distressed spread, `AAA -> CCC` downgrade shock, 0 comparables, 1 comparable, single-issuer concentration, `+300 bps` curve shock, severe liquidity shock (`bid-ask 350 bps`), `UNRATED` bond, unsupported currency (`CHF` $\to$ `ABSTAIN`), `50Y` long maturity, zero-coupon bond, duplicate market observations, corrupted `.joblib`/`.json` artifacts (`503`), empty CSV datasets, malformed payloads (`422`), and `100` concurrent requests.
- **Concurrency Stress (`test_concurrency.py`):** `100` parallel `ThreadPoolExecutor` valuation calls produced `100` unique `valuation_id`s with bitwise-identical prices/intervals, and `32` parallel SQLite WAL DB writes for shared instruments/curves succeeded with zero integrity errors.

---

## 4. Measured Performance Benchmarks (`artifacts/scale_benchmark_report.json`)

| Workload / Component | Scale | Wall Time (s) | Throughput (/s) | p50 (ms) | p95 (ms) | p99 (ms) | Peak Traced Mem (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cash Flow Generation (`QuantLib`) | 100 | 0.5280 | 189.41 | 5.172 | 7.683 | 7.958 | 0.049 |
| Cash Flow Generation (`QuantLib`) | 1,000 | 5.1699 | 193.43 | 5.162 | 7.586 | 8.518 | 0.064 |
| Cash Flow Generation (`QuantLib`) | 10,000 | 55.7217 | 179.46 | 5.355 | 8.820 | 12.041 | 0.343 |
| Deterministic Pricing (`QuantLib` + `brentq`) | 100 | 0.4697 | 212.88 | 4.813 | 7.145 | 8.304 | 0.164 |
| Deterministic Pricing (`QuantLib` + `brentq`) | 1,000 | 5.1978 | 192.39 | 4.703 | 9.402 | 14.334 | 0.420 |
| Deterministic Pricing (`QuantLib` + `brentq`) | 10,000 | 73.9313 | 135.26 | 6.883 | 12.910 | 18.196 | 0.633 |
| Comparable Retrieval (`846` peers) | 100 | 3.0397 | 32.90 | 29.664 | 39.345 | 45.817 | 0.292 |
| Comparable Retrieval (`846` peers) | 1,000 | 28.4968 | 35.09 | 27.864 | 37.887 | 47.716 | 0.402 |
| Single ML + Cached SHAP | 100 | 9.6933 | 10.32 | 93.676 | 106.576 | 117.128 | 2.048 |
| Vectorized Batch ML + 12-Bootstrap | 100 | 0.6402 | 156.20 | — | — | — | 0.409 |
| Vectorized Batch ML + 12-Bootstrap | 1,000 | 1.3072 | 764.97 | — | — | — | 1.090 |
| Vectorized Batch ML + 12-Bootstrap | 10,000 | 9.1688 | 1,090.65 | — | — | — | 7.921 |
| Uncertainty Assessment (single-row) | 100 | 68.7515 | 1.45 | 686.263 | 765.763 | 834.072 | 0.968 |
| Full 14-Step Workflow (sequential) | 100 | 92.8941 | 1.08 | 941.799 | 1,024.510 | 1,051.379 | 1.583 |
| Full 14-Step Workflow (`100` @ 12 threads) | 100 | 123.9252 | 0.81 | 8,138.828 | 56,126.162 | 67,131.565 | 4.587 |

---

## 5. Bottleneck Analysis & 10× Scale Evolution

1. **Model Inference & Thread Oversubscription (Primary Bottleneck):**
   - *Observed:* Single-row `uncertainty_assessment` (`686 ms` p50) runs `12` separate scikit-learn `ColumnTransformer.transform(1-row)` + `XGBRegressor(n_jobs=4)` calls. Under `12` concurrent threads, `12 × 4 = 48` OpenMP threads oversubscribe 12 cores (`p95` jumps to `56.1 s`), whereas vectorized batch ML+bootstrap hits **`1,090.65 bonds/sec`** (`0.92 ms/bond`) at `10,000` rows!
   - *10× Fix:* Set `n_jobs=1` on inference estimators (let ASGI worker processes handle request concurrency), share one fitted `ColumnTransformer` across bootstrap members (calling `prep.transform` once instead of 12×), and coalesce concurrent single-bond requests via micro-batching or async worker queues.
2. **Comparable Retrieval Linear Scan (`28–30 ms` p50):**
   - *Observed:* Iterating over `846` Pydantic `ComparableCandidate` objects per request accounts for ~`30 ms`. At 10× universe size (`10,000` active bonds per date), linear scanning would grow to ~`300 ms`.
   - *10× Fix:* Pre-partition candidates in memory by `(currency, coupon_type, seniority)` and store normalized numeric feature arrays in contiguous `float64` NumPy matrices (or FAISS/Annoy ANN index within hard-filter buckets).
3. **Database & Serialization Bottlenecks:**
   - *Observed:* Storing full JSON response payloads per `valuation_runs` row is ideal for immutable auditing, but at 10× request volume (`100k+` valuations/day), synchronous commits on the request thread add tail latency.
   - *10× Fix:* Use PostgreSQL partitioned tables (`valuation_runs` partitioned monthly by `valuation_date`), `asyncpg` connection pooling, and background/outbox persistence or read replicas for `/analytics/dashboard`.
4. **Memory Footprint:**
   - *Observed:* Peak traced Python allocation stayed compact (`< 8 MB` even for `10,000`-row batch ML+bootstrap inference). At 10× concurrent Uvicorn workers, total resident memory is dominated by duplicated `XGBRegressor` + `QuantLib` shared libraries (~250–400 MB/worker).

---

## 6. Passing Tests vs Known Limitations & Untested Assumptions

- **Verified Passing:** All `67` Pytest unit, invariant, adversarial, concurrency, and API integration tests pass; `tsc --noEmit && vite build` passes; `alembic upgrade head` passes; live Chromium browser walkthrough passes across all 5 terminal pages with `0` console errors.
- **Known Limitations:**
  - `docker`, `make`, and a live `postgresql` daemon were not installed on this Windows host, so `docker-compose.yml` and PostgreSQL-specific concurrency (`SERIALIZABLE` / `ON CONFLICT DO NOTHING`) were verified via SQLite WAL + Alembic SQLAlchemy rather than a live Postgres container.
  - Conformal intervals are marginal split-conformal quantiles; as shown in `calibration_diagnostics.json`, high-yield (`HY`) and `HIGHLY_ILLIQUID` strata under-cover relative to `LIQUID` strata under heteroscedasticity.
- **Untested Assumptions:**
  - All spread models and calibration residuals are fitted on synthetically generated bond curves and spreads; real-world corporate TRACE/FIMMDA trade data may exhibit structural breaks, jump-to-default, and non-stationary liquidity shocks requiring rolling recalibration.
  - Callable, putable, floating-rate, and inflation-linked structures are intentionally rejected (`ABSTAIN`) rather than modeled with OAS lattice/tree pricers.
