"""Internal domain dataclasses separating transport schemas from engine contracts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from app.schemas.bond import BondInstrument
from app.schemas.common import EngineModuleStatus
from app.schemas.market import MarketSnapshot


@dataclass(frozen=True, slots=True)
class ValuationContext:
    """Immutable execution context passed across BondIQ engine stages."""

    instrument: BondInstrument
    valuation_date: date
    market_snapshot: MarketSnapshot
    confidence_level: float


@dataclass(frozen=True, slots=True)
class ModuleDescriptor:
    """Metadata describing one of the 10 modular monolith engines."""

    module_id: int
    name: str
    package_path: str
    status: EngineModuleStatus
    description: str


REGISTERED_MODULES: tuple[ModuleDescriptor, ...] = (
    ModuleDescriptor(
        module_id=1,
        name="Market Data Engine",
        package_path="app.services.market_data",
        status=EngineModuleStatus.READY,
        description="Yield curves, linear interpolation, extrapolation policy, and versioned snapshots.",
    ),
    ModuleDescriptor(
        module_id=2,
        name="Bond Cash Flow Engine",
        package_path="app.valuation.cashflows",
        status=EngineModuleStatus.READY,
        description="QuantLib day-count conventions, stub periods, schedules, and accrued interest.",
    ),
    ModuleDescriptor(
        module_id=3,
        name="Deterministic Pricing Engine",
        package_path="app.valuation.deterministic",
        status=EngineModuleStatus.READY,
        description="DCF pricing, YTM solver, duration, convexity, DV01, and rate-shock sensitivity.",
    ),
    ModuleDescriptor(
        module_id=4,
        name="Comparable Bond Selection Engine",
        package_path="app.valuation.comparables",
        status=EngineModuleStatus.READY,
        description="Hard-filtered weighted KNN peer retrieval, inverse-distance spread estimation, and baseline pricing.",
    ),
    ModuleDescriptor(
        module_id=5,
        name="ML Spread Prediction Engine",
        package_path="app.ml.spread_model",
        status=EngineModuleStatus.READY,
        description="Versioned ML spread inference (XGBoost/Sklearn), curve adjustment, deterministic fair value, and SHAP explanations.",
    ),
    ModuleDescriptor(
        module_id=6,
        name="Uncertainty Calibration Engine",
        package_path="app.uncertainty.calibrator",
        status=EngineModuleStatus.READY,
        description="Bootstrap epistemic ensemble, finite-sample split conformal calibration, and price-level intervals.",
    ),
    ModuleDescriptor(
        module_id=7,
        name="Model Monitoring Engine",
        package_path="app.monitoring.drift",
        status=EngineModuleStatus.READY,
        description="Training distribution envelopes, OOD distance scoring, staleness, and reliability grading.",
    ),
    ModuleDescriptor(
        module_id=8,
        name="Risk and Validation Engine",
        package_path="app.monitoring.risk_validation",
        status=EngineModuleStatus.READY,
        description="No-arbitrage bounds, clean/dirty Decimal invariants, and interval monotonicity validation.",
    ),
    ModuleDescriptor(
        module_id=9,
        name="REST API Layer",
        package_path="app.api",
        status=EngineModuleStatus.READY,
        description="Versioned FastAPI endpoints with Pydantic v2 schema validation.",
    ),
    ModuleDescriptor(
        module_id=10,
        name="Audit and Persistence Layer",
        package_path="app.database",
        status=EngineModuleStatus.READY,
        description="SQLAlchemy PostgreSQL persistence for valuation runs and model provenance.",
    ),
)
