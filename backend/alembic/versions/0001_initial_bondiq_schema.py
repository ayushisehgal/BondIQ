"""Initial BondIQ schema for bonds, curves, observations, valuations, models, and audit events."""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_bondiq"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "bonds",
        sa.Column("instrument_id", sa.String(length=64), nullable=False),
        sa.Column("isin", sa.String(length=12), nullable=True),
        sa.Column("issuer_id", sa.String(length=64), nullable=True),
        sa.Column("issuer_name", sa.String(length=128), nullable=False),
        sa.Column("sector", sa.String(length=64), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column("issue_date", sa.String(length=16), nullable=False),
        sa.Column("maturity_date", sa.String(length=16), nullable=False),
        sa.Column("face_value", sa.Float(), nullable=False),
        sa.Column("redemption_value", sa.Float(), nullable=False),
        sa.Column("coupon_rate", sa.Float(), nullable=False),
        sa.Column("coupon_type", sa.String(length=32), nullable=False),
        sa.Column("frequency", sa.String(length=32), nullable=False),
        sa.Column("day_count", sa.String(length=32), nullable=False),
        sa.Column("credit_rating", sa.String(length=16), nullable=False),
        sa.Column("seniority", sa.String(length=32), nullable=False),
        sa.Column("liquidity_tier", sa.String(length=32), nullable=False),
        sa.Column("terms_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("instrument_id"),
    )
    op.create_index("ix_bonds_currency", "bonds", ["currency"], unique=False)
    op.create_index("ix_bonds_issuer_id", "bonds", ["issuer_id"], unique=False)
    op.create_index("ix_bonds_sector", "bonds", ["sector"], unique=False)

    op.create_table(
        "yield_curves",
        sa.Column("curve_uid", sa.String(length=36), nullable=False),
        sa.Column("curve_id", sa.String(length=64), nullable=False),
        sa.Column("version", sa.String(length=32), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column("as_of_date", sa.String(length=16), nullable=False),
        sa.Column("compounding", sa.String(length=32), nullable=False),
        sa.Column("extrapolation_policy", sa.String(length=32), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("points_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("curve_uid"),
        sa.UniqueConstraint("curve_id", "version", "as_of_date", name="uq_yield_curve_version_date"),
    )
    op.create_index("ix_yield_curves_curve_id", "yield_curves", ["curve_id"], unique=False)

    op.create_table(
        "model_artifacts",
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("feature_schema_version", sa.String(length=32), nullable=False),
        sa.Column("algorithm", sa.String(length=64), nullable=False),
        sa.Column("calibrator_version", sa.String(length=64), nullable=True),
        sa.Column("artifact_path", sa.Text(), nullable=False),
        sa.Column("dataset_fingerprints_json", sa.JSON(), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("model_version"),
    )

    op.create_table(
        "market_observations",
        sa.Column("observation_uid", sa.String(length=36), nullable=False),
        sa.Column("instrument_id", sa.String(length=64), nullable=False),
        sa.Column("market_snapshot_id", sa.String(length=64), nullable=False),
        sa.Column("market_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("trade_count_30d", sa.Integer(), nullable=True),
        sa.Column("days_since_last_trade", sa.Integer(), nullable=True),
        sa.Column("bid_ask_spread_bps", sa.Float(), nullable=True),
        sa.Column("is_stale_observation", sa.Boolean(), nullable=True),
        sa.Column("payload_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["instrument_id"], ["bonds.instrument_id"]),
        sa.PrimaryKeyConstraint("observation_uid"),
    )
    op.create_index("ix_market_observations_instrument_id", "market_observations", ["instrument_id"], unique=False)
    op.create_index("ix_market_observations_market_snapshot_id", "market_observations", ["market_snapshot_id"], unique=False)

    op.create_table(
        "valuation_requests",
        sa.Column("request_id", sa.String(length=36), nullable=False),
        sa.Column("instrument_id", sa.String(length=64), nullable=False),
        sa.Column("valuation_date", sa.String(length=16), nullable=False),
        sa.Column("market_snapshot_id", sa.String(length=64), nullable=False),
        sa.Column("input_snapshot_sha256", sa.String(length=64), nullable=False),
        sa.Column("request_payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["instrument_id"], ["bonds.instrument_id"]),
        sa.PrimaryKeyConstraint("request_id"),
    )
    op.create_index("ix_valuation_requests_input_snapshot_sha256", "valuation_requests", ["input_snapshot_sha256"], unique=False)
    op.create_index("ix_valuation_requests_instrument_id", "valuation_requests", ["instrument_id"], unique=False)

    op.create_table(
        "valuation_runs",
        sa.Column("valuation_id", sa.String(length=36), nullable=False),
        sa.Column("request_id", sa.String(length=36), nullable=False),
        sa.Column("instrument_id", sa.String(length=64), nullable=False),
        sa.Column("valuation_date", sa.String(length=16), nullable=False),
        sa.Column("valuation_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("market_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("engine_version", sa.String(length=32), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("feature_schema_version", sa.String(length=32), nullable=False),
        sa.Column("calibrator_version", sa.String(length=32), nullable=False),
        sa.Column("market_data_version", sa.String(length=64), nullable=False),
        sa.Column("input_snapshot_sha256", sa.String(length=64), nullable=False),
        sa.Column("abstained", sa.Boolean(), nullable=False),
        sa.Column("reliability_status", sa.String(length=16), nullable=False),
        sa.Column("fair_clean_price", sa.Float(), nullable=True),
        sa.Column("fair_dirty_price", sa.Float(), nullable=True),
        sa.Column("accrued_interest", sa.Float(), nullable=True),
        sa.Column("ytm_pct", sa.Float(), nullable=True),
        sa.Column("credit_spread_bps", sa.Float(), nullable=True),
        sa.Column("liquidity_spread_bps", sa.Float(), nullable=True),
        sa.Column("total_spread_bps", sa.Float(), nullable=True),
        sa.Column("intervals_json", sa.JSON(), nullable=False),
        sa.Column("response_payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["request_id"], ["valuation_requests.request_id"]),
        sa.PrimaryKeyConstraint("valuation_id"),
    )
    op.create_index("ix_valuation_runs_instrument_id", "valuation_runs", ["instrument_id"], unique=False)
    op.create_index("ix_valuation_runs_request_id", "valuation_runs", ["request_id"], unique=False)

    op.create_table(
        "audit_events",
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=True),
        sa.Column("valuation_id", sa.String(length=36), nullable=True),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("actor", sa.String(length=64), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("event_id"),
    )
    op.create_index("ix_audit_events_event_type", "audit_events", ["event_type"], unique=False)
    op.create_index("ix_audit_events_request_id", "audit_events", ["request_id"], unique=False)
    op.create_index("ix_audit_events_valuation_id", "audit_events", ["valuation_id"], unique=False)


def downgrade() -> None:
    op.drop_table("audit_events")
    op.drop_table("valuation_runs")
    op.drop_table("valuation_requests")
    op.drop_table("market_observations")
    op.drop_table("model_artifacts")
    op.drop_table("yield_curves")
    op.drop_table("bonds")
