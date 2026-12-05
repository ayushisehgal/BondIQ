# BondIQ — Intelligent Illiquid Asset Valuation & Uncertainty Engine

BondIQ is an institutional-style fixed-income valuation and uncertainty-calibration system built for the **Yubi Engineering Campus Challenge — Problem Statement 2: Illiquid Asset Valuation & Uncertainty Calibration**.

It combines deterministic bond pricing, comparable-bond analysis, machine-learning spread prediction, explainability, conformal uncertainty calibration, and out-of-distribution detection to produce transparent valuations with calibrated reliability estimates.

---

## Problem Statement

Corporate and structured fixed-income instruments frequently trade infrequently, leaving desks with stale quotes, missing transaction histories, and wide bid-ask spreads.

Point-price black-box models fail institutional risk standards because they ignore contractual cash-flow mathematics and omit rigorous reliability guarantees.

BondIQ addresses this challenge by combining:

- **QuantLib deterministic pricing** for contractual cash-flow valuation.
- **Hard-filtered comparable peer analysis** for market-based spread anchoring.
- **ML spread prediction with SHAP explainability** for data-driven estimation.
- **Finite-sample split-conformal calibration** for uncertainty intervals.
- **Out-of-distribution (OOD) abstention** to identify unreliable predictions.

The system is designed to prioritize valuation transparency, reproducibility, and explicit uncertainty rather than returning unsupported point estimates.

---

## Architecture — Modular Monolith

BondIQ implements 10 decoupled modules inside `backend/app/`:

1. **Market Data Engine** (`app/services/market_data.py`)  
   Versioned benchmark curves, linear zero-rate interpolation, explicit extrapolation policies (`RAISE`, `FLAT_WITH_WARNING`, `LINEAR_WITH_WARNING`), and reproducible synthetic market generation (`app/services/synthetic_market.py`).

2. **Bond Cash Flow Engine** (`app/valuation/cashflows.py`)  
   QuantLib schedule generation (`Annual`, `Semi-Annual`, `Quarterly`, `Zero-Coupon`), front-stub handling, business-day and holiday calendars, and exact `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `ACT/365`, `ACT/360`, and `30/360` day-count fractions.

3. **Deterministic Pricing Engine** (`app/valuation/deterministic.py`)  
   Discounted cash-flow pricing, Brent-solved yield to maturity (YTM), Macaulay and Modified Duration, convexity, DV01, `Decimal` settlement rounding, and ±25/±50 bps shock comparison.

4. **Comparable Bond Selection Engine** (`app/valuation/comparables.py`)  
   Non-bypassable hard filters for currency, instrument type, seniority, maturity window, and staleness; weighted KNN distance, inverse-distance spread anchoring, and credit/liquidity identifiability checks.

5. **ML Spread Prediction Engine** (`app/ml/`)  
   Leakage-free 19-feature `ColumnTransformer` and XGBoost spread pipeline (`bondiq-spread-v1.0.0`), chronological and unseen-issuer evaluation, and domain-aggregated SHAP attributions.

6. **Uncertainty Calibration Engine** (`app/uncertainty/calibrator.py`)  
   12-estimator bootstrap epistemic variance plus hierarchical Mondrian (`rating_bucket × liquidity_tier`) split-conformal intervals at 80%, 90%, and 95% nominal coverage, with `n >= 30` sample-sufficiency checks.

7. **Model Monitoring Engine** (`app/monitoring/drift.py`)  
   Feature-range envelopes, standardized training distance (`ood_score`), unseen issuer/sector/currency flags, staleness detection, and `HIGH`/`MEDIUM`/`LOW`/`ABSTAIN` reliability policy.

8. **Risk and Validation Engine** (`app/monitoring/risk_validation.py`)  
   Valuation invariants, including non-negativity, `clean + accrued == dirty`, and monotonic spread-to-price interval checks.

9. **REST API Layer** (`app/api/`)  
   Versioned FastAPI routes, `X-Request-ID` correlation middleware, and `/health`, `/ready`, and `/models/status` probes.

10. **Audit and Persistence Layer** (`app/database/`, `app/services/audit.py`)  
    SQLAlchemy 2.0 and Alembic schema covering `bonds`, `yield_curves`, `market_observations`, `model_artifacts`, `valuation_requests`, `valuation_runs`, and `audit_events`, with append-only immutable valuation records.

---

## Mathematical Approach

### 1. Deterministic Bond Pricing

Bond prices are calculated using discounted contractual cash flows:

\[
PV = \sum_i CF_i \cdot DF(t_i)
\]

Where:

- \(CF_i\) is the contractual cash flow at time \(t_i\).
- \(DF(t_i)\) is the discount factor at that time.

Clean and dirty prices are related by:

\[
P_{\text{clean}} = P_{\text{dirty}} - AI
\]

where \(AI\) is accrued interest.

Price calculations use `Decimal` arithmetic with settlement rounding to four decimal places (`0.0001`). Credit spreads shift discount curves rather than predicting arbitrary prices directly.

### 2. Comparable Bond Weighting

Comparable selection uses normalized feature distance:

\[
d(x,c) = \sqrt{\sum_f \alpha_f \Delta_f^2}
\]

Where:

- \(x\) represents the target instrument.
- \(c\) represents a comparable instrument.
- \(\alpha_f\) represents normalized feature weights.
- \(\Delta_f\) represents the normalized feature difference.

Comparable-bond weights use inverse distance:

\[
\lambda_i \propto \frac{1}{\max(d_i,\epsilon)}
\]

The weights are normalized across selected peers to produce a comparable-based spread anchor.

### 3. Split-Conformal Uncertainty Calibration

Calibration uses non-test calibration residuals:

\[
R_i = |y_i - \hat{\mu}(X_i)|
\]

For the calibration dataset:

\[
n_{\text{cal}} = 1,461
\]

The finite-sample conformal rank is:

\[
k = \left\lceil (n_{\text{cal}}+1)(1-\alpha) \right\rceil
\]

The corresponding quantile is:

\[
q_{1-\alpha} = R_{(k)}
\]

The resulting spread half-width is inverted monotonically through QuantLib DCF pricing into clean-price, dirty-price, and yield intervals.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Backend | Python 3.12, FastAPI, Pydantic v2 |
| Financial Mathematics | QuantLib |
| Data Processing | NumPy, Pandas, SciPy |
| Machine Learning | Scikit-learn, XGBoost, SHAP, Joblib |
| Frontend | React 18, TypeScript, Vite |
| UI and Visualization | Tailwind CSS, Recharts, Lucide React |
| Database | PostgreSQL 16, SQLAlchemy 2.0 |
| Migrations | Alembic |
| Infrastructure | Docker, Docker Compose |
| Testing and CI | Pytest, GitHub Actions |

Backend dependency versions are pinned in `requirements.txt`. Frontend dependency versions are locked in `frontend/package-lock.json`.

---

## Repository Structure

```text
bondiq/
├── .github/
│   └── workflows/
│       └── ci.yml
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
│   │   ├── api/routes/          # Health, bonds, comparables, valuation, analytics
│   │   ├── core/                # Config, logging, middleware, exceptions
│   │   ├── database/            # SQLAlchemy models and session management
│   │   ├── ml/                  # Features, trainer, explainability, spread model
│   │   ├── monitoring/          # OOD drift and risk validation
│   │   ├── schemas/             # Pydantic v2 domain contracts
│   │   ├── services/            # Market data, synthetic market, audit, orchestrator
│   │   ├── uncertainty/         # Bootstrap and split-conformal calibrator
│   │   └── valuation/           # Conventions, cash flows, pricing, comparables
│   └── tests/                   # 77 unit, invariant, leakage, adversarial,
│                                # concurrency and API tests
├── frontend/                    # React, TypeScript, Vite and Nginx proxy
├── docs/                        # Pricing conventions, architecture, validation
├── data/
│   └── synthetic/               # Generated market and ground-truth CSVs
├── artifacts/                   # Versioned models, calibration and benchmarks
└── scripts/                     # Bootstrap, training, calibration, benchmark CLIs
```

Generated datasets and model artifacts are produced by the bootstrap workflow and are not required to be committed as source files.

---

## Setup & One-Command Execution

### Docker Compose (Recommended)

Prerequisites:

- Docker
- Docker Compose
- Make

From the repository root:

```bash
cp .env.example .env
make run
```

`make run` executes:

```bash
docker compose up --build
```

The configured workflow is designed to:

1. Build the backend using `python:3.12-slim` and a non-root `bondiq` user.
2. Build the frontend using Node 22, `npm ci`, and `nginx-unprivileged`.
3. Start PostgreSQL 16 with persistent volume `bondiq_pgdata` and wait for `pg_isready`.
4. Run `scripts/bootstrap_demo.py` to:
   - Apply database migrations using `alembic upgrade head`.
   - Generate 10,500 synthetic bond observations (`seed=42`) if absent.
   - Train the `bondiq-spread-v1.0.0` model.
   - Generate uncertainty calibration artifacts.
5. Start the FastAPI backend and Nginx-served React frontend.

Default application endpoints:

| Service | Address |
|---|---|
| Backend API | http://localhost:8000 |
| API documentation | http://localhost:8000/docs |
| Frontend | http://localhost:5173 |

The frontend Nginx configuration proxies `/api/` requests to `backend:8000`.

### Local Development (Without Docker)

Install backend dependencies:

```bash
pip install -r requirements.txt
```

Bootstrap synthetic data and model artifacts:

```bash
python scripts/bootstrap_demo.py
```

Start the backend:

```bash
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

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/ready` | Readiness check |
| GET | `/api/v1/models/status` | Model availability |
| POST | `/api/v1/bonds/cashflows` | Generate contractual cash flows |
| POST | `/api/v1/bonds/price` | Deterministic bond pricing |
| POST | `/api/v1/bonds/sensitivity` | Price sensitivity analysis |
| POST | `/api/v1/comparables/search` | Comparable bond selection |
| POST | `/api/v1/valuation/predict` | ML spread prediction |
| POST | `/api/v1/valuation/uncertainty` | Uncertainty estimation |
| POST | `/api/v1/valuation/full-report` | Complete valuation report |
| POST | `/api/v1/valuations/orchestrate` | End-to-end valuation orchestration |
| POST | `/api/v1/valuations/batch` | Batch valuation |
| GET | `/api/v1/valuations/{valuation_id}` | Retrieve a valuation |
| GET | `/api/v1/valuations/history/{instrument_id}` | Instrument valuation history |
| GET | `/api/v1/analytics/dashboard` | Dashboard analytics |

---

## Testing & Benchmarking

Run the test suite:

```bash
make test
```

The configured test command runs the backend Pytest suite and frontend TypeScript checking and Vite production build.

Additional commands:

```bash
make train
```

Regenerates the synthetic dataset and retrains the spread models.

```bash
make benchmark
```

Runs conformal calibration diagnostics and 100/1k/10k/concurrent benchmarks.

### Automated CI

GitHub Actions runs two checks:

- `backend-tests`: Backend dependency installation, synthetic data/model bootstrap, and backend tests.
- `frontend-build`: Frontend dependency installation and production build.

Both checks have passed successfully for the submitted commit:

`d0a66cb0cbef6e2df4b8a154727b6bf984a389f9`

---

## Validation & Empirical Results

BondIQ evaluates uncertainty calibration across multiple evaluation settings.

At a nominal 90% coverage level, the observed empirical coverage results are:

| Evaluation setting | Empirical coverage |
|---|---:|
| IID | 91.30% |
| High Yield (HY) | 97.35% |
| Highly Illiquid | 88.82% |
| Future Seen | 91.78% |
| Stress Periods | 90.11% |
| Unseen Issuers | 83.10% |

These figures are observed evaluation results, not universal coverage guarantees for every subgroup or future market distribution.

In particular, unseen issuers exhibit reduced empirical coverage, reflecting distribution shift and weaker exchangeability assumptions. BondIQ uses reliability monitoring to downgrade such predictions rather than presenting them as equally reliable.

For detailed methodology, evaluation conditions, and benchmark results, see the validation report in `docs/`.

---

## Known Limitations

1. **Synthetic Market Calibration**  
   Spread models and conformal residuals are fitted on synthetically generated bond data (`seed=42`). Production deployment requires recalibration and validation on real TRACE/FIMMDA trade feeds.

2. **Group-Conditional Conformal Coverage and Unseen Issuer Shift**  
   Hierarchical Mondrian split-conformal calibration uses a minimum group size of `n_min = 30`. Although observed coverage is close to or above nominal levels in several evaluation settings, highly illiquid instruments achieve 88.82%, while unseen issuers achieve 83.10%. This reflects distribution shift and reduced reliability.

3. **Exotic Optionality**  
   Callable, putable, and floating-rate instruments are intentionally refused with `ABSTAIN` rather than approximated without an appropriate OAS tree pricer.

4. **Single-Host Concurrency Oversubscription**  
   `XGBRegressor(n_jobs=4)` can cause OpenMP thread contention under multi-threaded load. The observed benchmark recorded 123.9 seconds for 100 concurrent requests versus 92.9 seconds sequentially. Production workers should consider pinning `n_jobs=1` and scaling through ASGI worker processes.

---

## Documentation

Additional technical documentation:

- [Pricing Conventions](docs/PRICING_CONVENTIONS.md)
- [Architecture and Reproducibility](docs/ARCHITECTURE_AND_REPRODUCIBILITY.md)
- [Validation and Benchmark Report](docs/VALIDATION_AND_BENCHMARK_REPORT.md)
- [Submission Document](SUBMISSION.md)
- [AI Assistance Audit Log](AI_AUDIT_LOG.md)

---

## Project Information

| Field | Details |
|---|---|
| Project | BondIQ |
| Challenge | Yubi Engineering Campus Challenge |
| Problem Statement | Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration |
| Candidate | Ayushi Sehgal |
| Institution | VIT Bhopal |
| Repository | https://github.com/ayushisehgal/BondIQ |
| Branch | `main` |
| Submitted Commit | `d0a66cb0cbef6e2df4b8a154727b6bf984a389f9` |

---

**BondIQ — Transparent Valuation. Calibrated Uncertainty. Explainable Decisions.**
