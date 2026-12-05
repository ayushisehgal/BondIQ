"""Health, readiness, and model availability probe endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.core.config import get_settings
from app.core.exceptions import ModelNotTrainedError
from app.database.session import check_database_health
from app.models.domain import REGISTERED_MODULES
from app.schemas.health import HealthResponse, ModuleReadiness
from app.uncertainty.calibrator import UncertaintyCalibrationEngine

router = APIRouter(tags=["health"])

_probe_engine = UncertaintyCalibrationEngine()


@router.get("/health", response_model=HealthResponse, summary="Service and dependency health")
def get_health() -> HealthResponse:
    """Return service status, database connectivity, and architectural module readiness."""
    settings = get_settings()
    db_health = check_database_health()
    overall_status = "degraded" if db_health.status == "unreachable" else "ok"

    modules = [
        ModuleReadiness(
            module_id=mod.module_id,
            name=mod.name,
            package_path=mod.package_path,
            status=mod.status,
            description=mod.description,
        )
        for mod in REGISTERED_MODULES
    ]

    return HealthResponse(
        status=overall_status,
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        dependencies=[db_health],
        modules=modules,
    )


@router.get("/ready", summary="Readiness probe verifying model, calibrator, and DB availability")
def get_readiness() -> dict[str, object]:
    """Verify trained model & uncertainty artifacts are loadable and configured DB is reachable."""
    db_health = check_database_health()
    model_ready = False
    model_version: str | None = None
    calibrator_version: str | None = None
    model_detail = "Model artifacts verified."

    try:
        ml_meta, unc_meta = _probe_engine._ensure_loaded()
        model_ready = True
        model_version = str(ml_meta.get("model_version"))
        calibrator_version = str(unc_meta.get("calibration_version"))
    except ModelNotTrainedError as exc:
        model_detail = exc.message

    if not model_ready or db_health.status == "unreachable":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "ready": False,
                "model_ready": model_ready,
                "model_detail": model_detail,
                "database": db_health.model_dump(mode="json"),
            },
        )

    return {
        "ready": True,
        "model_ready": True,
        "model_version": model_version,
        "calibrator_version": calibrator_version,
        "database": db_health.model_dump(mode="json"),
    }


@router.get("/models/status", summary="Inspect loaded model and calibration artifact versions")
def get_model_status() -> dict[str, object]:
    """Return active model version, feature schema version, algorithms, and dataset fingerprints."""
    ml_meta, unc_meta = _probe_engine._ensure_loaded()
    return {
        "status": "loaded",
        "model_version": ml_meta.get("model_version"),
        "feature_schema_version": ml_meta.get("feature_schema_version"),
        "calibrator_version": unc_meta.get("calibration_version"),
        "selected_algorithms": ml_meta.get("selected_algorithms"),
        "dataset_fingerprints": ml_meta.get("dataset_fingerprints"),
        "conformal_quantiles_bps": unc_meta.get("conformal_quantiles_bps"),
    }
