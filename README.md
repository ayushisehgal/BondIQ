# BondIQ — Intelligent Illiquid Asset Valuation & Uncertainty Engine

BondIQ is an institutional-grade fixed-income valuation and uncertainty calibration system built for the **Yubi Engineering Campus Challenge (Problem Statement 2: Illiquid Asset Valuation & Uncertainty Calibration)**.

## Problem Statement

Corporate and structured fixed-income instruments frequently trade infrequently, leaving desks with stale quotes, missing transaction histories, and wide bid-ask spreads. Point-price black-box models fail institutional risk standards because they ignore contractual cash flow mathematics and omit rigorous reliability guarantees. BondIQ estimates fair value by combining **QuantLib deterministic pricing**, **hard-filtered comparable peer analysis**, **ML spread prediction with SHAP explainability**, **finite-sample split-conformal calibration**, and **out-of-distribution abstention**.

---

## Architecture (Modular Monolith)

BondIQ implements 10 decoupled modules inside `backend/app/`:

1. **Market Data Engine** (`app/services/market_data.py`) — Versioned benchmark curves, linear zero-rate interpolation, explicit extrapolation policies (`RAISE`, `FLAT_WITH_WARNING`, `LINEAR_WITH_WARNING`), and reproducible synthetic market generation (`app/services/synthetic_market.py`).
2. **Bond Cash Flow Engine** (`app/valuation/cashflows.py`) — QuantLib schedule generation (`Annual`, `Semi-Annual`, `Quarterly`, `Zero-Coupon`), front stub handling, business-day & holiday calendars, and exact `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `ACT/365`, `ACT/360`, and `30/360` day-count fractions.
3. **Deterministic Pricing Engine** (`app/valuation/deterministic.py`) — Discounted cash flow pricing ($PV_i = CF_i \times DF(t_i)$), Brent-solved YTM, Macaulay/Modified duration, convexity, DV01, `Decimal` settlement rounding, and `±25`/`±50` bps shock comparison.
4. **Comparable Bond Selection Engine** (`app/valuation/comparables.py`) — Non-bypassable hard filters (currency, instrument type, seniority, maturity window, staleness), weighted KNN distance, inverse-distance spread anchoring, and credit/liquidity identifiability checks.
5. **ML Spread Prediction Engine** (`app/ml/`) — Leakage-free `19`-feature `ColumnTransformer` + `XGBoost` spread pipeline (`bondiq-spread-v1.0.0`), chronological + unseen-issuer evaluation, and domain-aggregated SHAP attributions.
6. **Uncertainty Calibration Engine** (`app/uncertainty/calibrator.py`) — `12`-estimator bootstrap epistemic variance plus hierarchical Mondrian (`rating_bucket × liquidity_tier`) split-conformal intervals (`80%`, `90%`, `95%`) with `n >= 30` sample-sufficiency checks.
7. **Model Monitoring Engine** (`app/monitoring/drift.py`) — Feature range envelopes, standardized training distance (`ood_score`), unseen issuer/sector/currency flags, staleness, and `HIGH`/`MEDIUM`/`LOW`/`ABSTAIN` policy.
8. **Risk and Validation Engine** (`app/monitoring/risk_validation.py`) — Non-negativity, `clean + accrued == dirty`, and monotone spread-to-price interval checks.
9. **REST API Layer** (`app/api/`) — Versioned FastAPI routes, `X-Request-ID` correlation middleware, and `/health`, `/ready`, and `/models/status` probes.
10. **Audit and Persistence Layer** (`app/database/`, `app/services/audit.py`) — SQLAlchemy 2.0 + Alembic schema (`bonds`, `yield_curves`, `market_observations`, `model_artifacts`, `valuation_requests`, `valuation_runs`, `audit_events`) with append-only immutable valuation records.

---

## Mathematical Approach

1. **Deterministic Pricing:** $\text{Dirty Price} = \sum_i CF_i \cdot DF(t_i)$, with `clean_price = dirty_price - accrued_interest` in `Decimal` (`0.0001`). Spreads shift discount curves rather than predicting arbitrary prices directly.
2. **Comparable Weighting:** Weighted normalized feature distance $d(x, c) = \sqrt{\sum_f w_f \Delta_f^2}$ with inverse-distance weights $w_i \propto \max(d_i, \varepsilon)^{-1}$.
3. **Split-Conformal Calibration:** Using non-test calibration residuals $R_i = |y_i - \hat{\mu}(X_i)|$ ($n_{\text{cal}} = 1,461$), exact finite-sample rank $k = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$ yields spread half-width $q_{1-\alpha} = R_{(k)}$, inverted monotonically through QuantLib DCF into clean/dirty price and yield intervals.

---

## Technology Stack

- **Backend:** Python 3.12 (pinned in `requirements.txt`), FastAPI, Pydantic v2, QuantLib, NumPy, Pandas, SciPy, Scikit-learn, XGBoost, SHAP, Joblib
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React (`frontend/package-lock.json`)
- **Infrastructure:** PostgreSQL 16, SQLAlchemy 2.0, Alembic, Docker, Docker Compose, Pytest, GitHub Actions

---

## Repository Structure

```text
bondiq/
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
├── .env.example
├── README.md
├── SUBMISSION.md
├── AI_AUDIT_LOG.md
├── backend/
│   ├── alembic/                 # Database migrations
│   ├── app/
│   │   ├── api/routes/          # health, bonds, comparables, valuation, valuations, analytics
│   │   ├── core/                # config, logging, middleware, exceptions
│   │   ├── database/            # SQLAlchemy models & session management
│   │   ├── ml/                  # features, trainer, explainability, spread_model
│   │   ├── monitoring/          # OOD drift & risk validation
│   │   ├── schemas/             # Pydantic v2 domain contracts
│   │   ├── services/            # market_data, synthetic_market, audit, orchestrator
│   │   ├── uncertainty/         # bootstrap + split conformal calibrator
│   │   └── valuation/           # conventions, cashflows, deterministic, comparables
│   └── tests/                   # 77 unit, invariant, leakage, adversarial, concurrency & API tests
├── frontend/                    # React + TypeScript + Vite + Nginx proxy
├── docs/                        # Pricing conventions, architecture, validation report
├── data/synthetic/              # Generated market/ground-truth CSVs & quality reports
├── artifacts/                   # Versioned ML models, calibration plots & benchmarks
└── scripts/                     # bootstrap, training, calibration & benchmark CLIs
```

---

## Setup & One-Command Execution

### Docker Compose (Recommended)

```bash
cp .env.example .env
make run
```

`make run` executes `docker compose up --build` to:
1. Build backend (`python:3.12-slim`, non-root `bondiq` user) and frontend (`node:22` + `nginx-unprivileged`, `npm ci`) images.
2. Start PostgreSQL 16 with persistent volume `bondiq_pgdata` and wait for `pg_isready`.
3. Run `scripts/bootstrap_demo.py`: apply `alembic upgrade head`, generate `10,500` synthetic bond observations (`seed=42`) if absent, train `bondiq-spread-v1.0.0`, and calibrate uncertainty artifacts.
4. Start FastAPI (`http://localhost:8000`) and Nginx-served React Terminal (`http://localhost:5173`, proxying `/api/` to `backend:8000`).

### Local Development (Without Docker)

```bash
pip install -r requirements.txt
python scripts/bootstrap_demo.py
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```
In a second terminal:
```bash
cd frontend
npm ci
npm run dev
```

---

## Key API Endpoints

- `GET /api/v1/health` · `GET /api/v1/ready` · `GET /api/v1/models/status`
- `POST /api/v1/bonds/cashflows` · `POST /api/v1/bonds/price` · `POST /api/v1/bonds/sensitivity`
- `POST /api/v1/comparables/search`
- `POST /api/v1/valuation/predict` · `POST /api/v1/valuation/uncertainty` · `POST /api/v1/valuation/full-report`
- `POST /api/v1/valuations/orchestrate` · `POST /api/v1/valuations/batch`
- `GET /api/v1/valuations/{valuation_id}` · `GET /api/v1/valuations/history/{instrument_id}`
- `GET /api/v1/analytics/dashboard`

---

## Testing & Benchmarking

```bash
make test       # Runs backend pytest suite (77 tests) and frontend tsc + vite build
make train      # Regenerates synthetic dataset and retrains spread models
make benchmark  # Runs conformal calibration diagnostics + 100/1k/10k/concurrent benchmarks
```

See [PRICING_CONVENTIONS.md](docs/PRICING_CONVENTIONS.md), [ARCHITECTURE_AND_REPRODUCIBILITY.md](docs/ARCHITECTURE_AND_REPRODUCIBILITY.md), and [VALIDATION_AND_BENCHMARK_REPORT.md](docs/VALIDATION_AND_BENCHMARK_REPORT.md) for full details.

---

## Known Limitations

- **Synthetic Market Calibration:** Spread models and conformal residuals are fitted on synthetically generated bond data (`seed=42`); production deployment requires recalibration on real TRACE/FIMMDA trade feeds.
- **Group-Conditional Conformal & Unseen Issuer Shift:** Hierarchical Mondrian split-conformal intervals (`n_min = 30`) achieve `91.30%` (`IID`, `HY`: `97.35%`, `HIGHLY_ILLIQUID`: `88.82%`), `91.78%` (`Future Seen`), and `90.11%` (`Stress Periods`) at `90%` nominal, while `Unseen Issuers` (`83.10%`) experience exchangeability shift and are downgraded to `LOW` reliability.
- **Exotic Optionality:** Callable, putable, and floating-rate instruments are intentionally refused (`ABSTAIN`) rather than approximated without an OAS tree pricer.
- **Single-Host Concurrency Oversubscription:** `XGBRegressor(n_jobs=4)` causes OpenMP thread contention under multi-threaded load (`123.9s` for `100` concurrent requests vs `92.9s` sequential); production workers should pin `n_jobs=1` and scale via ASGI worker processes.
