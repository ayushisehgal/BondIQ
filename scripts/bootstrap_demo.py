"""Idempotent clean-checkout bootstrap for BondIQ migrations, sample data, models, and calibration."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import sklearn
import xgboost

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.ml.spread_model import SpreadPredictionEngine  # noqa: E402
from app.ml.trainer import SpreadModelTrainer  # noqa: E402
from app.services.synthetic_market import (  # noqa: E402
    SyntheticGeneratorConfig,
    SyntheticMarketGenerator,
)
from app.uncertainty.calibrator import (  # noqa: E402
    UncertaintyCalibrationEngine,
    UncertaintyCalibratorTrainer,
)


def _runtime_compatible_model(model_dir: Path) -> bool:
    """Return True iff saved model artifacts match runtime sklearn/xgboost and deserialize cleanly."""
    meta_path = model_dir / "metadata.json"
    total_pipe = model_dir / "total_spread_pipeline.joblib"
    if not (meta_path.exists() and total_pipe.exists()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rv = meta.get("runtime_versions", {})
        if (
            rv.get("sklearn_version") != sklearn.__version__
            or rv.get("xgboost_version") != xgboost.__version__
        ):
            print(
                f"[bootstrap] Incompatible model runtime versions ({rv}); retraining cleanly for "
                f"Python {platform.python_version()} / sklearn {sklearn.__version__} / xgboost {xgboost.__version__}."
            )
            return False
        SpreadPredictionEngine(model_dir=model_dir).ensure_loaded()
        return True
    except Exception as exc:
        print(f"[bootstrap] Existing model failed verification ({type(exc).__name__}); retraining cleanly.")
        return False


def _runtime_compatible_uncertainty(model_dir: Path, cal_diag: Path) -> bool:
    """Return True iff uncertainty artifacts match runtime versions and deserialize cleanly."""
    unc_meta = model_dir / "uncertainty" / "uncertainty_metadata.json"
    if not (unc_meta.exists() and cal_diag.exists()):
        return False
    try:
        meta = json.loads(unc_meta.read_text(encoding="utf-8"))
        rv = meta.get("runtime_versions", {})
        if (
            rv.get("sklearn_version") != sklearn.__version__
            or rv.get("xgboost_version") != xgboost.__version__
        ):
            print(
                f"[bootstrap] Incompatible uncertainty runtime versions ({rv}); recalibrating cleanly."
            )
            return False
        UncertaintyCalibrationEngine(model_dir=model_dir)._ensure_loaded()
        return True
    except Exception as exc:
        print(f"[bootstrap] Uncertainty calibration verification failed ({type(exc).__name__}); recalibrating cleanly.")
        return False


def _run_migrations_if_configured() -> None:
    settings = get_settings()
    if not settings.database_url:
        print("[bootstrap] DATABASE_URL not set; skipping Alembic migrations (stateless mode).")
        return

    print("[bootstrap] Applying Alembic database migrations...")
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(BACKEND_DIR),
        check=True,
    )


def bootstrap(
    *,
    data_dir: Path | None = None,
    models_dir: Path | None = None,
    uncertainty_dir: Path | None = None,
    run_migrations: bool = True,
) -> float:
    """Ensure DB migrations, synthetic market data, ML models, and calibration artifacts exist."""
    t_start = time.perf_counter()

    if run_migrations:
        _run_migrations_if_configured()

    target_data = data_dir or (REPO_ROOT / "data" / "synthetic")
    target_models = models_dir or (REPO_ROOT / "artifacts" / "models")
    target_unc = uncertainty_dir or (REPO_ROOT / "artifacts" / "uncertainty")

    market_csv = target_data / "synthetic_bonds_market.csv"
    truth_csv = target_data / "synthetic_bonds_ground_truth.csv"
    if not (market_csv.exists() and truth_csv.exists()):
        print("[bootstrap] Generating reproducible 10,500-observation synthetic dataset (seed=42)...")
        gen = SyntheticMarketGenerator(SyntheticGeneratorConfig(n_observations=10_500, seed=42))
        artifacts = gen.generate()
        gen.save_artifacts(artifacts, target_data)
    else:
        print("[bootstrap] Synthetic dataset already present.")

    model_version = "bondiq-spread-v1.0.0"
    model_dir = target_models / model_version
    retrained_model = False
    if not _runtime_compatible_model(model_dir):
        print(f"[bootstrap] Training ML spread models ({model_version})...")
        SpreadModelTrainer(seed=42).train_and_evaluate(
            market_csv_path=market_csv,
            ground_truth_csv_path=truth_csv,
            artifacts_root=target_models,
            model_version=model_version,
        )
        retrained_model = True
    else:
        print(f"[bootstrap] Verified compatible model '{model_version}'.")

    cal_diag = target_unc / "calibration_diagnostics.json"
    if retrained_model or not _runtime_compatible_uncertainty(model_dir, cal_diag):
        print("[bootstrap] Training bootstrap ensemble & group-conditional conformal calibration...")
        res = UncertaintyCalibratorTrainer(n_bootstraps=12, seed=42).train_and_calibrate(
            market_csv_path=market_csv,
            ground_truth_csv_path=truth_csv,
            model_dir=model_dir,
        )
        target_unc.mkdir(parents=True, exist_ok=True)
        cal_diag.write_text(json.dumps(res.diagnostics, indent=2), encoding="utf-8")
    else:
        print("[bootstrap] Verified compatible uncertainty calibration artifacts.")

    elapsed_s = round(time.perf_counter() - t_start, 2)
    print(f"[bootstrap] BondIQ ready in {elapsed_s}s.")
    return elapsed_s


if __name__ == "__main__":
    bootstrap()
