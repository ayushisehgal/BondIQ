"""SQLAlchemy 2.0 DeclarativeBase and immutable BondIQ audit/persistence tables."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for all BondIQ relational models."""


class BondRecord(Base):
    """Master reference terms for fixed-income instruments."""

    __tablename__ = "bonds"

    instrument_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    isin: Mapped[str | None] = mapped_column(String(12), nullable=True)
    issuer_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    issuer_name: Mapped[str] = mapped_column(String(128), nullable=False)
    sector: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    currency: Mapped[str] = mapped_column(String(3), nullable=False, index=True)
    issue_date: Mapped[str] = mapped_column(String(16), nullable=False)
    maturity_date: Mapped[str] = mapped_column(String(16), nullable=False)
    face_value: Mapped[float] = mapped_column(Float, nullable=False)
    redemption_value: Mapped[float] = mapped_column(Float, nullable=False)
    coupon_rate: Mapped[float] = mapped_column(Float, nullable=False)
    coupon_type: Mapped[str] = mapped_column(String(32), nullable=False)
    frequency: Mapped[str] = mapped_column(String(32), nullable=False)
    day_count: Mapped[str] = mapped_column(String(32), nullable=False)
    credit_rating: Mapped[str] = mapped_column(String(16), nullable=False)
    seniority: Mapped[str] = mapped_column(String(32), nullable=False)
    liquidity_tier: Mapped[str] = mapped_column(String(32), nullable=False)
    terms_json: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class YieldCurveRecord(Base):
    """Versioned benchmark yield curve snapshots."""

    __tablename__ = "yield_curves"
    __table_args__ = (
        UniqueConstraint("curve_id", "version", "as_of_date", name="uq_yield_curve_version_date"),
    )

    curve_uid: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    curve_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False)
    as_of_date: Mapped[str] = mapped_column(String(16), nullable=False)
    compounding: Mapped[str] = mapped_column(String(32), nullable=False)
    extrapolation_policy: Mapped[str] = mapped_column(String(32), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    points_json: Mapped[list[dict[str, object]]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class MarketObservationRecord(Base):
    """Point-in-time market observation snapshots linked to instruments."""

    __tablename__ = "market_observations"

    observation_uid: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    instrument_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("bonds.instrument_id"), nullable=False, index=True
    )
    market_snapshot_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    market_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    trade_count_30d: Mapped[int | None] = mapped_column(Integer, nullable=True)
    days_since_last_trade: Mapped[int | None] = mapped_column(Integer, nullable=True)
    bid_ask_spread_bps: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_stale_observation: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    payload_json: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class ModelArtifactRecord(Base):
    """Registered ML spread model and conformal calibrator metadata (path-only, no BLOBs)."""

    __tablename__ = "model_artifacts"

    model_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    feature_schema_version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0.0")
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    calibrator_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    dataset_fingerprints_json: Mapped[dict[str, object]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    metrics_json: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class ValuationRequestRecord(Base):
    """Immutable valuation request snapshot keyed by request_id."""

    __tablename__ = "valuation_requests"

    request_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    instrument_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("bonds.instrument_id"), nullable=False, index=True
    )
    valuation_date: Mapped[str] = mapped_column(String(16), nullable=False)
    market_snapshot_id: Mapped[str] = mapped_column(String(64), nullable=False)
    input_snapshot_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    request_payload: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class ValuationRunRecord(Base):
    """Immutable append-only persisted valuation output and provenance versions."""

    __tablename__ = "valuation_runs"

    valuation_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    request_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("valuation_requests.request_id"), nullable=False, index=True
    )
    instrument_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    valuation_date: Mapped[str] = mapped_column(String(16), nullable=False)
    valuation_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    market_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    engine_version: Mapped[str] = mapped_column(String(32), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    feature_schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    calibrator_version: Mapped[str] = mapped_column(String(32), nullable=False)
    market_data_version: Mapped[str] = mapped_column(String(64), nullable=False)
    input_snapshot_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reliability_status: Mapped[str] = mapped_column(String(16), nullable=False)
    fair_clean_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    fair_dirty_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    accrued_interest: Mapped[float | None] = mapped_column(Float, nullable=True)
    ytm_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    credit_spread_bps: Mapped[float | None] = mapped_column(Float, nullable=True)
    liquidity_spread_bps: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_spread_bps: Mapped[float | None] = mapped_column(Float, nullable=True)

    intervals_json: Mapped[list[dict[str, object]]] = mapped_column(JSON, nullable=False, default=list)
    response_payload: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class AuditEventRecord(Base):
    """Immutable audit log events for valuations, model training, and system checks."""

    __tablename__ = "audit_events"

    event_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    valuation_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    payload: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
