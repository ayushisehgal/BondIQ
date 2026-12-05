# BondIQ — Yubi Engineering Campus Challenge Submission

- **Candidate Name:** Ayushi Sehgal | **Roll Number:** 23BCE10790
- **Repository URL:** https://github.com/ayushisehgal/BondIQ
- **Commit SHA:** Final frozen commit SHA will be provided separately to the challenge coordinator.
- **Problem Statement:** Problem Statement 2 — Illiquid Asset Valuation & Uncertainty Calibration

---

## 1. Problem Definition

Illiquid corporate and structured bonds trade infrequently, leaving desks with stale quotes, missing transaction histories, and wide bid-ask spreads. Black-box price regressors ignore contractual cash flow math and provide no calibrated reliability bounds under distribution shift. BondIQ estimates fair value by predicting spreads, pricing deterministically via QuantLib, calibrating finite-sample intervals, and abstaining when evidence is insufficient.

---

## 2. Solution Approach with Use Case

**Use Case:** Valuing an illiquid INR bond (`INFRA_ILLIQ_2029`, `A-`, 24d stale, 52 bps bid-ask):
1. **Cash Flows & Curve:** Generates contractual schedules and risk-free sensitivities in QuantLib.
2. **Comparables:** Applies hard filters (currency, coupon, seniority, maturity, staleness) and weighted KNN.
3. **ML Spread & SHAP:** Predicts additive spread (`396.87 bps` = `307.69` credit + `89.17` liquidity), prices deterministically (`944.5666` clean, `11.0180%` YTM), and computes SHAP drivers.
4. **Uncertainty & Abstention:** Pairs 12-model bootstrap std with `A|ILLIQUID` Mondrian bounds (`[355.6, 438.1] bps` @ 90%) and assigns `HIGH`/`MEDIUM`/`LOW`/`ABSTAIN` (`ABSTAIN` suppresses callable/floating/OOD).

---

## 3. User Interface Design

Dark-navy React + TypeScript + Tailwind + Recharts terminal with five views:
- **Overview:** Six KPIs (`Bonds Evaluated`, `Successful`, `Low Reliability`, `Abstained`, `Avg 90% Width`, `Latest Market Data`), spread trends, `INR`/`USD`/`EUR` curves, spread histogram, and reliability chart.
- **Valuation Desk:** Validated bond form, presets, Fair Value/YTM/Spreads, 80%/90%/95% intervals, and abstention banners.
- **Uncertainty & Calibration:** Bootstrap quantiles, 4-regime calibration curves, actual-vs-predicted scatter, and Winkler scores.
- **Comparables:** Ranked peers with similarity, weight, freshness, and distance decomposition.
- **Explainability:** Global/local SHAP charts (with causality caveat) and `±25`/`±50` bps sensitivity.

---

## 4. System Architecture and Technical Approach

10-module modular monolith (`FastAPI` + `SQLAlchemy 2.0` + `Alembic` + `PostgreSQL`):
1. **Market Data:** Linear zero-rate interpolation and explicit extrapolation policies.
2. **Cash Flows:** `QuantLib.Schedule`, stubs, `ACT/ACT`, `30/360`, `ACT/360`, `ACT/365`.
3. **Deterministic Pricing:** `Decimal` (`0.0001`), Brent YTM, duration, convexity, DV01.
4. **Comparables:** Hard filters, zero-distance clamp, identifiability reporting.
5. **ML Inference:** `ColumnTransformer` + `XGBoost`, chronological & unseen-issuer splits.
6. **Uncertainty:** Split conformal ($k = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$) + bootstrap.
7. **Monitoring:** Range envelopes, OOD z-distance, staleness, abstention.
8. **Risk Validation:** `clean + accrued == dirty` and monotone bound checks.
9. **REST API:** `X-Request-ID`, `/health`, `/ready`, `/valuations/orchestrate`.
10. **Audit Persistence:** Append-only `valuation_runs` storing model/calibrator/snapshot SHA-256 provenance.

---

## 5. Invariants, Concurrency and Edge Conditions

Pytest (`77 passed`) verifies:
- **Financial:** Positive PVs, yield/spread monotonicity, `clean + accrued == dirty`, finite-difference duration/convexity & QuantLib `FixedRateBond` parity, ZCBs.
- **ML & Uncertainty:** Zero target/temporal leakage (split-first causal comparable enrichment + poison test), exact `total = credit + liquidity`, hierarchical Mondrian rank, inverse price bounds.
- **18 Adversarial & Concurrency Cases:** Missing curves (`422`), `9,500 bps` spread, `0`/single/single-issuer peers, `UNRATED`, `CHF` (`ABSTAIN`), `50Y` maturity, corrupted artifacts (`503`), empty CSVs, `100` parallel calls (bitwise-identical), and `32` concurrent SQLite savepoint DB writes.

---

## 6. Empirical Benchmarks and Performance Metrics

**ML Spread (`10,500` synthetic rows, `seed=42`, `n_train=5,396`, `n_val=1,461`, `n_test_seen=2,129`, `n_unseen=361`):**
- `simple_baseline`: Val RMSE `204.48 bps` | `comparable_baseline`: `137.38` | `linear_regression`: `52.88` | `random_forest`: `38.41` | `gradient_boosting`: `29.07` | `xgboost`: `26.96` | **`additive (credit + liquidity)`**: Val RMSE **`24.52 bps`** ($R^2=0.9850$, Test Seen `23.03 bps`, Unseen `39.81 bps`).

**Hierarchical Mondrian 90% Coverage ($n_{\text{cal}}=1,461$, `n >= 30` sufficiency gate):**
- IID (`1,080`): `91.30%` (`HY`: `97.35%`) | Future (`2,129`): `91.78%` | Stress (`839`): `90.11%` | Unseen (`361`): `83.10%`.

**Runtime (`Windows 11`, Python `3.14.6`, 12 cores):**
- Cold clean-checkout bootstrap: `58.37 s`.
- Cash flows (`10k`): `55.72 s` (`179.5/s`) | Pricing (`10k`): `73.93 s` (`135.3/s`) | Vectorized Batch ML+Bootstrap (`10k`): `9.17 s` (`1,090.7/s`) | Orchestrated `p50`: `941.8 ms`.

---

## 7. Trade-Off Analysis and Scalability Limits

- **Monolith vs Microservices:** Avoids RPC overhead, enabling single-transaction auditability and stateless horizontal scaling.
- **Hierarchical Mondrian Conformal:** Grouping `(rating_bucket, liquidity_tier)` with `n >= 30` fallback improves `HY` (`55.75% -> 89.38%` IID @ 80%) and `HIGHLY_ILLIQUID` (`66.45% -> 76.32%`) coverage and downgrades undersampled strata (`n=16`) to `LOW`, though residual undercoverage remains (`76.47%` stress @ 80%; `83.10%` unseen @ 90%).
- **Concurrency Bottleneck:** `XGBRegressor(n_jobs=4)` oversubscribes threads (`100` @ 12 threads: `123.9 s`, `p95=56.1 s`). Scaling 10× requires `n_jobs=1`, shared transforms across bootstraps, ANN peer indexing, and partitioned PostgreSQL tables.

---

## 8. AI Assistance Audit Log

Assisted by **Antigravity (Gemini 4 Hydrogen)** across architecture, QuantLib, ML/conformal calibration, React UI, and adversarial tests. Verified via `77` Pytest cases, benchmarks, and browser QA (`make run`/Docker/live PostgreSQL unverified locally). Fixed: DB races, `X-Request-ID`/batch PKs, look-ahead timestamps, comparable leakage, non-additive spreads, `HY` undercoverage, `.dockerignore`, and `StrictMode` aborts. See [AI_AUDIT_LOG.md](AI_AUDIT_LOG.md).
