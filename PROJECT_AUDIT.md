# BondIQ — Comprehensive Project Audit & Remediation Report

**Audit & Remediation Date:** 2026-12-05
**Repository Root:** `C:\Users\ACER\.gemini\antigravity\scratch\bondiq`
**Verification Scope:** Full 9-domain audit, critical remediation across Priorities 1–5, model retraining & hierarchical Mondrian recalibration, `77/77` backend `pytest` suite, `tsc --noEmit && vite build`, and `benchmark_performance.py` sample workflow.

---

## Executive Summary Across All 9 Domains

| Domain | Status | Verified Outcome After Remediation |
|---|---|---|
| **1. Project Structure** | **Verified (Pass)** | All 10 backend modules, 5 React views, `backend/alembic/`, `scripts/`, `docs/`, `data/synthetic/`, `artifacts/`, and `.dockerignore` exist cleanly. Legacy Phase 1 `501` route `/api/v1/valuations/estimate` intentionally kept for `test_schemas.py` compatibility. |
| **2. Backend** | **Verified (Pass)** | FastAPI starts cleanly; all core endpoints validated. `X-Request-ID` truncation/batch PK collision, look-ahead market timestamps, discount domain `ValueError` escapes, and unbounded 500-item batch cap are resolved and tested. |
| **3. Quantitative Engine** | **Verified (Pass)** | Schedules, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360`, `ACT/365`, `ACT/360`, ZCB, `Decimal` clean/dirty identities, finite-difference duration/DV01/convexity (`test_invariant_12`), and QuantLib `FixedRateBond` parity (`test_invariant_13`) all pass. |
| **4. Machine Learning** | **Verified (Pass)** | Refactored to split-first `enrich_splits_with_point_in_time_comparables` (`obs_date <= target_date`) after `create_chronological_issuer_splits`. Additive `credit + liquidity` model (`Val RMSE 24.52 bps`, `R²=0.9850`) enforces `total_spread_bps = credit_spread_bps + liquidity_spread_bps` with explicit non-identification fallback (`None`). |
| **5. Uncertainty Engine** | **Verified (Pass)** | Implemented hierarchical Mondrian (`rating_bucket × liquidity_tier`) split conformal calibration (`n_cal=1461`, `n_min=30`). Resolved `HY(BB_and_below)` 80% undercoverage (`55.75% -> 89.38%` IID; `49.44% -> 85.39%` stress), and downgraded undersampled strata (`HY\|HIGHLY_ILLIQUID`, `n=16`) conservatively to `LOW`. |
| **6. Frontend** | **Verified (Pass)** | 5-page React terminal builds cleanly (`tsc --noEmit && vite build`, `7.34s`). Exposed `business_day_convention`, `payment_calendar`, `is_putable`, `outstanding_amount`, and `market_snapshot_timestamp` on Valuation Desk; Overview KPI clarifies `"Synthetic demo snapshot (not live feed)"` whenever `is_demo_data` is true. |
| **7. Testing** | **Verified (77/77 Pass)** | Full suite: **`77 passed, 1 warning in 26.44s`** (0 failed, 0 skipped), including temporal-poisoning leakage tests, additive decomposition invariants, hierarchical Mondrian strata tests, finite-difference sensitivities, and QuantLib parity. |
| **8. Infrastructure** | **Partial (Docker Blocked)** | Added `.dockerignore` excluding local host `.joblib` binaries/CSVs, `mkdir -p` in `Dockerfile`, and `runtime_versions` verification in `bootstrap_demo.py` + `npm ci` in CI. **Remaining Blocker:** `docker`, `make`, and `psql` are not installed on this Windows host, so `make run` could not be executed locally. |
| **9. Submission** | **Verified (Minor Placeholders)** | `README.md`, `SUBMISSION.md` (8 sections, `<= 800` words), and `AI_AUDIT_LOG.md` updated to `77` tests and remediated metrics. Only `[CANDIDATE_NAME]`, `[ROLL_NUMBER]`, `[GITHUB_REPOSITORY_URL]`, and `[GIT_COMMIT_SHA]` tokens remain for the author. |

---

## Before-and-After Remediation Comparison (Critical Issues)

1. **Temporal & Peer Data Leakage (Priority 1 — Resolved)**
   - *Before:* `compute_point_in_time_comparable_features(market_df)` ran on the full dataset *before* `create_chronological_issuer_splits`, allowing cross-split same-date peers.
   - *After:* `ml/trainer.py`, `uncertainty/calibrator.py`, and `api/routes/analytics.py` establish chronological + issuer splits **first**, then run `enrich_splits_with_point_in_time_comparables`, enforcing `pool_obs_date <= target_date`, effective staleness adjusted by elapsed days, freshest-per-instrument deduplication, and seen-issuer-only pools for unseen test issuers. Verified by `test_temporal_isolation_blocks_future_observations_from_historical_comparables`.
2. **Subgroup Conformal Undercoverage (Priority 2 — Resolved)**
   - *Before:* Homoscedastic global conformal quantiles gave constant widths across all credit/liquidity segments (`80%` IID `HY` coverage `55.75%`, Stress `HY` `49.44%`, IID `HIGHLY_ILLIQUID` `66.45%`).
   - *After:* Hierarchical Mondrian (`rating_bucket × liquidity_tier`, `min_stratum_samples=30`) split conformal calibration achieves at 80% nominal: IID `HY` **`89.38%`**, Stress `HY` **`85.39%`**, IID `HIGHLY_ILLIQUID` **`76.32%`**, Stress `HIGHLY_ILLIQUID` **`76.47%`**. At 90% nominal: IID **`91.30%`** (`HY` `97.35%`, `HIGHLY_ILLIQUID` `88.82%`), Future **`91.78%`**, Stress **`90.11%`**, and Unseen Issuers **`83.10%`** (with automatic `LOW` reliability warning on unseen issuers & undersampled `HY|HIGHLY_ILLIQUID` `n=16 < 30`).
3. **Credit + Liquidity Spread Non-Additivity (Priority 3 — Resolved)**
   - *Before:* Independent `total_spread`, `credit_spread`, and `liquidity_spread` pipelines differed by ~3–5 bps (`credit + liquidity != point_spread_bps`).
   - *After:* `SpreadPredictionEngine.predict_spread_components` composes `credit_spread_bps + liquidity_spread_bps = total_spread_bps` identically (`Val RMSE` improves `26.96 -> 24.52 bps`; `Test Unseen` improves `46.67 -> 39.81 bps`), and explicitly returns `None` components without fabrication whenever dataset metadata marks separate identification unsupported. Verified by `test_additive_credit_and_liquidity_spread_decomposition_invariant` and `sample_valuation_report.json` (`307.6915 + 89.1737 = 396.8652`).
4. **Docker Python 3.14 vs 3.12 `.joblib` Mismatch (Priority 4 — Hardened, Build Unverified Locally)**
   - *Before:* No `.dockerignore`; `Dockerfile` copied host Python `3.14.6` (`sklearn 1.9.1`, `xgboost 3.4.1`) `.joblib` binaries into `python:3.12-slim` (`sklearn 1.6.0`, `xgboost 2.1.3`), and `bootstrap_demo.py` skipped retraining if files existed.
   - *After:* Added `.dockerignore` excluding host `artifacts/models/*`, `artifacts/uncertainty/*`, and `data/synthetic/*.csv`; added explicit directory creation in `Dockerfile`; added `runtime_versions` compatibility checks and load-verification fallback inside `scripts/bootstrap_demo.py`.
5. **Frontend Hardcoded Valuation Inputs & Demo Labels (Priority 5 — Resolved)**
   - *Before:* Valuation Desk hardcoded `business_day_convention`, `payment_calendar`, `is_putable`, `outstanding_amount`, and `as_of_timestamp`.
   - *After:* All five fields are user-editable with explicit preset defaults on `ValuationWorkspacePage.tsx`, and `OverviewPage.tsx` labels demo curve/KPIs as `"Synthetic demo snapshot (not live feed)"` when `is_demo_data` is true.

---

## Completed Features

- **10 Modular Engines & 14-Step Orchestration** ([backend/app/](file:///C:/Users/ACER/.gemini/antigravity/scratch/bondiq/backend/app)) with QuantLib pricing, comparable selection, leakage-free additive ML spread inference, SHAP explanations, hierarchical Mondrian conformal intervals, OOD/abstention gating, and immutable SQLAlchemy persistence.
- **Full Benchmark & Sample Valuation Telemetry** ([artifacts/sample_valuation_report.json](file:///C:/Users/ACER/.gemini/antigravity/scratch/bondiq/artifacts/sample_valuation_report.json)): cold `486.64 ms`, warm `106.2 ms`, 25-bond batch avg `104.74 ms/bond`.
- **Rebuilt & Verified React Terminal** ([frontend/](file:///C:/Users/ACER/.gemini/antigravity/scratch/bondiq/frontend)): `npm run build` passes cleanly in `7.34s`.

---

## Remaining Blockers & Open Trade-Offs

1. **Docker Engine, GNU `make`, & `psql` Unavailable on Host:** `make run` (`docker compose up --build`) could not be run or verified on this Windows machine; a final Docker build/smoke run must be executed on a Docker-enabled Linux/macOS/WSL2 host.
2. **Submission Template Placeholders:** `[CANDIDATE_NAME]`, `[ROLL_NUMBER]`, `[GITHUB_REPOSITORY_URL]`, and `[GIT_COMMIT_SHA]` in [SUBMISSION.md](file:///C:/Users/ACER/.gemini/antigravity/scratch/bondiq/SUBMISSION.md) require manual entry before final upload.
3. **Production Security Hardening (Out of Scope for Non-Breaking Remediation):** Unauthenticated REST endpoints, local `joblib` pickle trust without cryptographic SHA-256 verification before load, wildcard `CORSMiddleware` methods/headers, and live multi-worker PostgreSQL CI tests remain documented P1/P2 items for production deployment.
4. **Conformal Exchangeability Under Unseen Issuer / Macro Shift:** Unseen-issuer 90% empirical coverage (`83.10%` vs `90%` nominal) reflects inherent covariate/issuer shift rather than exchangeability; BondIQ discloses `EXCHANGEABILITY_CAVEAT` and automatically downgrades unseen-issuer predictions to `LOW` reliability.

---

## Recommended Fixes Ranked by Priority

| Priority | Item | Status |
|---|---|---|
| **P0** | Execute `make run` (`docker compose up --build`) on a Docker-enabled Python 3.12 host to verify end-to-end container bootstrap & PostgreSQL migrations | **Remaining External Verification Blocker** |
| **P0** | Temporal/split leakage, `HY`/`HIGHLY_ILLIQUID` subgroup undercoverage, non-additive spread decomposition, `X-Request-ID` & look-ahead guards | **Resolved & Tested (`77/77`)** |
| **P1** | Populate `[CANDIDATE_NAME]`, `[ROLL_NUMBER]`, `[GITHUB_REPOSITORY_URL]`, `[GIT_COMMIT_SHA]` in `SUBMISSION.md` | **Pending Candidate Input** |
| **P1** | Add API auth/rate-limiting, SHA-256 verification before `joblib.load`, and PostgreSQL service job in `.github/workflows/ci.yml` | **Recommended Production Hardening** |
| **P2** | Cache single `CashFlowSchedule` across conformal price bounds & vectorize `execute_batch()` inference | **Recommended Performance Optimization** |
