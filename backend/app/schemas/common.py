"""Common enumerations, audit metadata, and error schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class DayCountConvention(StrEnum):
    """Supported fixed-income day-count conventions."""

    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"


class CompoundingFrequency(StrEnum):
    """Coupon and yield compounding frequency."""

    ANNUAL = "ANNUAL"
    SEMI_ANNUAL = "SEMI_ANNUAL"
    QUARTERLY = "QUARTERLY"
    MONTHLY = "MONTHLY"
    ZERO = "ZERO"


class CouponType(StrEnum):
    """Coupon payment structure."""

    FIXED = "FIXED"
    FLOATING = "FLOATING"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"


class BusinessDayConvention(StrEnum):
    """Business-day adjustment convention for coupon and redemption schedules."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class PaymentCalendar(StrEnum):
    """Holiday calendars supported for schedule generation."""

    NULL = "NULL"
    INDIA_NSE = "INDIA_NSE"
    US_GOVT = "US_GOVT"
    UK_LONDON = "UK_LONDON"
    TARGET = "TARGET"


class CurveCompounding(StrEnum):
    """Rate compounding convention for yield curve observations."""

    CONTINUOUS = "CONTINUOUS"
    ANNUAL = "ANNUAL"
    SEMI_ANNUAL = "SEMI_ANNUAL"
    QUARTERLY = "QUARTERLY"


class ExtrapolationPolicy(StrEnum):
    """Policy governing lookups outside observed yield-curve tenor bounds."""

    RAISE = "RAISE"
    FLAT_WITH_WARNING = "FLAT_WITH_WARNING"
    LINEAR_WITH_WARNING = "LINEAR_WITH_WARNING"


class DiscountingMode(StrEnum):
    """Supported deterministic discounting inputs."""

    FLAT_YIELD = "FLAT_YIELD"
    CONTINUOUS_ZERO = "CONTINUOUS_ZERO"
    YIELD_CURVE = "YIELD_CURVE"


class CreditRating(StrEnum):
    """Standardized long-term credit rating buckets."""

    AAA = "AAA"
    AA_PLUS = "AA+"
    AA = "AA"
    AA_MINUS = "AA-"
    A_PLUS = "A+"
    A = "A"
    A_MINUS = "A-"
    BBB_PLUS = "BBB+"
    BBB = "BBB"
    BBB_MINUS = "BBB-"
    BB_PLUS = "BB+"
    BB = "BB"
    BB_MINUS = "BB-"
    B_PLUS = "B+"
    B = "B"
    B_MINUS = "B-"
    CCC = "CCC"
    UNRATED = "UNRATED"


class Seniority(StrEnum):
    """Debt capital-structure seniority."""

    SENIOR_SECURED = "SENIOR_SECURED"
    SENIOR_UNSECURED = "SENIOR_UNSECURED"
    SUBORDINATED = "SUBORDINATED"
    JUNIOR_SUBORDINATED = "JUNIOR_SUBORDINATED"


class LiquidityTier(StrEnum):
    """Observed secondary market trading liquidity classification."""

    LIQUID = "LIQUID"
    SEMI_LIQUID = "SEMI_LIQUID"
    ILLIQUID = "ILLIQUID"
    HIGHLY_ILLIQUID = "HIGHLY_ILLIQUID"


class EngineModuleStatus(StrEnum):
    """Readiness state for each architectural engine module."""

    READY = "ready"
    SCAFFOLDED = "scaffolded"
    DEGRADED = "degraded"


class AuditMetadata(BaseModel):
    """Immutable provenance metadata attached to every valuation response."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    engine_version: str = Field(..., min_length=1)
    model_version: str | None = None
    calibrator_version: str | None = None
    data_snapshot_id: str | None = None


class ErrorResponse(BaseModel):
    """Structured error payload returned by API exception handlers."""

    model_config = ConfigDict(frozen=True)

    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
