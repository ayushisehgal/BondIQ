"""Health check and module readiness schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import EngineModuleStatus


class DependencyHealth(BaseModel):
    """Status of an external infrastructure dependency."""

    model_config = ConfigDict(frozen=True)

    name: str
    status: Literal["healthy", "unconfigured", "unreachable"]
    detail: str | None = None


class ModuleReadiness(BaseModel):
    """Readiness descriptor for one of the 10 BondIQ architectural modules."""

    model_config = ConfigDict(frozen=True)

    module_id: int = Field(..., ge=1, le=10)
    name: str
    package_path: str
    status: EngineModuleStatus
    description: str


class HealthResponse(BaseModel):
    """Service health response returned by GET /api/v1/health."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dependencies: list[DependencyHealth]
    modules: list[ModuleReadiness]
