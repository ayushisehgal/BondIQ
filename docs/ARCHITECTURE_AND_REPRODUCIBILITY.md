# BondIQ Architecture, Persistence & Reproducibility Guide

## 1. End-to-End 14-Step Valuation Pipeline

`POST /api/v1/valuations/orchestrate` executes the full modular monolith workflow inside `ValuationOrchestrator`:

1. **Bond validation:** Pydantic v2 structural & date/coupon invariants (`BondInstrument`).
2. **Market freshness check:** Evaluates `market_snapshot.as_of_timestamp` against `valuation_date` and flags missing volatility/liquidity indicators.
3. **Contractual cash flows:** QuantLib schedule generation, stub detection, day-count fractions, and accrued interest (`BondCashFlowEngine`).
4. **Benchmark curve validation:** Linear zero-rate interpolation and strict `ExtrapolationPolicy` enforcement (`YieldCurveModel`).
5. **Comparable peer selection:** Hard eligibility filtering, deduplication, and weighted KNN retrieval (`ComparableBondEngine`).
6. **Credit & liquidity spread signals:** Comparable baseline spread + auxiliary synthetic-trained credit/liquidity estimates with identifiability caveats.
7. **ML spread inference & SHAP:** Ordered feature pipeline (`FEATURE_SCHEMA_VERSION = 1.0.0`), point spread prediction, and local SHAP contributions (`SpreadPredictionEngine`).
8. **Deterministic fair value:** Curve adjustment + QuantLib DCF discounting, clean/dirty `Decimal` rounding, YTM, durations, convexity, and DV01 (`DeterministicPricingEngine`).
9. **Bootstrap epistemic uncertainty:** 12-estimator resampled ensemble mean, std, and quantiles (`UncertaintyCalibrationEngine`).
10. **Split conformal intervals:** Finite-sample calibrated spread, clean/dirty price, and yield bounds at `80%`, `90%`, and `95%` nominal coverage.
11. **Distribution-shift checks:** Training range bounds, standardized feature distance (`ood_score`), unseen issuer/sector/currency, and staleness (`ModelMonitoringEngine`).
12. **Reliability & abstention policy:** Deterministic `HIGH` / `MEDIUM` / `LOW` / `ABSTAIN` assignment; abstention suppresses price/spread outputs.
13. **Explainable report assembly:** Produces `OrchestratedValuationReport` with full provenance and per-step latency timings.
14. **Immutable audit persistence:** Persists request, bond, curve, market observation, model metadata, immutable valuation run, and audit event via SQLAlchemy.

---

## 2. Persistence & Immutability Contract

Schema managed via **Alembic** (`backend/alembic/versions/0001_initial_bondiq_schema.py`):
- `bonds` — Master security terms.
- `yield_curves` — Versioned benchmark curves (`curve_id`, `version`, `as_of_date`).
- `market_observations` — Point-in-time market & liquidity snapshots.
- `model_artifacts` — Model metadata, dataset SHA-256 fingerprints, and filesystem `artifact_path` (binary `.joblib` models stay on artifact storage, never stored as DB BLOBs).
- `valuation_requests` — Input snapshots with canonical `input_snapshot_sha256`.
- `valuation_runs` — **Append-only immutable valuation records** keyed by `valuation_id`; deploying a new model creates new `valuation_id` rows without modifying historical runs.
- `audit_events` — Event log linked to `request_id` and `valuation_id`.

Run migrations:
```bash
cd backend
alembic upgrade head
```

---

## 3. Reproducibility Provenance Fields

Every persisted and returned report carries:
- `valuation_id` & `request_id` (`X-Request-ID` header correlation)
- `input_snapshot_sha256` (canonical SHA-256 of the valuation request)
- `market_data_version` (`snapshot_id:curve_id@vX.Y.Z`)
- `model_version` (e.g. `bondiq-spread-v1.0.0`)
- `feature_schema_version` (`1.0.0`)
- `calibrator_version` (`1.0.0`)
- `engine_version` (`0.1.0`)

---

## 4. API Endpoint Summary

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | Liveness, DB probe, and 10-module readiness matrix |
| `GET /api/v1/ready` | Readiness check verifying model + uncertainty artifacts & DB health |
| `GET /api/v1/models/status` | Active model, calibrator, schema version, and dataset fingerprints |
| `POST /api/v1/bonds/cashflows` | Contractual schedule & accrued interest |
| `POST /api/v1/bonds/price` | Deterministic DCF pricing & analytics |
| `POST /api/v1/bonds/sensitivity` | Parallel rate shocks (`±25`, `±50` bps) vs duration approximations |
| `POST /api/v1/comparables/search` | Hard-filtered comparable peers & baseline spread |
| `POST /api/v1/valuation/predict` | ML spread prediction + deterministic fair price + SHAP |
| `POST /api/v1/valuation/uncertainty` | Bootstrap + conformal intervals (80/90/95%) + OOD + abstention |
| `POST /api/v1/valuation/full-report` | Combined valuation & uncertainty report |
| `POST /api/v1/valuations/orchestrate` | Full 14-step orchestrated valuation + immutable DB persistence |
| `POST /api/v1/valuations/batch` | Batch orchestrated valuation |
| `GET /api/v1/valuations/{valuation_id}` | Retrieve historical immutable valuation report |
| `GET /api/v1/valuations/history/{instrument_id}` | List historical runs for an instrument |
