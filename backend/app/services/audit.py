"""Module 10: Immutable Audit and Persistence Service."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import DuplicateRequestIdError

from app.database.base import (
    AuditEventRecord,
    BondRecord,
    MarketObservationRecord,
    ModelArtifactRecord,
    ValuationRequestRecord,
    ValuationRunRecord,
    YieldCurveRecord,
)
from app.schemas.valuation import OrchestratedValuationReport, ValuationPredictRequest


class AuditPersistenceService:
    """Persists bonds, curves, observations, requests, immutable valuation runs, and audit events."""

    def persist_orchestrated_valuation(
        self,
        *,
        db: Session,
        request: ValuationPredictRequest,
        report: OrchestratedValuationReport,
        model_metadata: dict[str, Any],
        model_artifact_path: str,
    ) -> None:
        """
        Persist complete provenance for an orchestrated valuation run.

        - Upserts master BondRecord and versioned YieldCurveRecord / ModelArtifactRecord.
        - Appends immutable MarketObservationRecord, ValuationRequestRecord, ValuationRunRecord,
          and AuditEventRecord rows. Never overwrites historical valuations.
        """
        inst = request.instrument
        curve = request.market_snapshot.benchmark_curve

        # 1. Master Bond Record (savepoint-guarded for concurrent requests)
        if db.get(BondRecord, inst.instrument_id) is None:
            try:
                with db.begin_nested():
                    db.add(
                        BondRecord(
                            instrument_id=inst.instrument_id,
                            isin=inst.isin,
                            issuer_id=inst.issuer_id,
                            issuer_name=inst.issuer_name,
                            sector=inst.sector,
                            currency=inst.currency,
                            issue_date=inst.issue_date.isoformat(),
                            maturity_date=inst.maturity_date.isoformat(),
                            face_value=float(inst.face_value),
                            redemption_value=float(inst.effective_redemption_value),
                            coupon_rate=inst.coupon_rate,
                            coupon_type=inst.coupon_type.value,
                            frequency=inst.frequency.value,
                            day_count=inst.day_count.value,
                            credit_rating=inst.credit_rating.value,
                            seniority=inst.seniority.value,
                            liquidity_tier=inst.liquidity_tier.value,
                            terms_json=inst.model_dump(mode="json"),
                        )
                    )
            except IntegrityError:
                pass

        # 2. Versioned Yield Curve Record (unique per curve_id + version + as_of_date)
        existing_curve = db.execute(
            select(YieldCurveRecord).where(
                YieldCurveRecord.curve_id == curve.curve_id,
                YieldCurveRecord.version == curve.version,
                YieldCurveRecord.as_of_date == curve.as_of_date.isoformat(),
            )
        ).scalar_one_or_none()
        if existing_curve is None:
            try:
                with db.begin_nested():
                    db.add(
                        YieldCurveRecord(
                            curve_id=curve.curve_id,
                            version=curve.version,
                            currency=curve.currency,
                            as_of_date=curve.as_of_date.isoformat(),
                            compounding=curve.compounding.value,
                            extrapolation_policy=curve.extrapolation_policy.value,
                            source=curve.source,
                            points_json=[pt.model_dump(mode="json") for pt in curve.points],
                        )
                    )
            except IntegrityError:
                pass

        # 3. Model Metadata Record (path-only, never binary BLOBs)
        if db.get(ModelArtifactRecord, report.model_version) is None:
            try:
                with db.begin_nested():
                    db.add(
                        ModelArtifactRecord(
                            model_version=report.model_version,
                            feature_schema_version=report.feature_schema_version,
                            algorithm=str(
                                model_metadata.get("selected_algorithms", {}).get(
                                    "total_spread", "unknown"
                                )
                            ),
                            calibrator_version=report.calibrator_version,
                            artifact_path=model_artifact_path,
                            dataset_fingerprints_json=model_metadata.get(
                                "dataset_fingerprints", {}
                            ),
                            metrics_json=report.calibration_statistics,
                        )
                    )
            except IntegrityError:
                pass

        # 4. Point-in-time Market Observation Record (append-only)
        db.add(
            MarketObservationRecord(
                instrument_id=inst.instrument_id,
                market_snapshot_id=request.market_snapshot.snapshot_id,
                market_timestamp=request.market_snapshot.as_of_timestamp,
                trade_count_30d=request.trade_count_30d,
                days_since_last_trade=request.days_since_last_trade,
                bid_ask_spread_bps=request.bid_ask_spread_bps,
                is_stale_observation=request.is_stale_observation,
                payload_json=request.market_snapshot.model_dump(mode="json"),
            )
        )

        # 5. Immutable Valuation Request Record (idempotent on exact hash replay; explicit 409 on payload mismatch)
        existing_req = db.get(ValuationRequestRecord, report.request_id)
        if existing_req is None:
            db.add(
                ValuationRequestRecord(
                    request_id=report.request_id,
                    instrument_id=inst.instrument_id,
                    valuation_date=report.valuation_date.isoformat(),
                    market_snapshot_id=request.market_snapshot.snapshot_id,
                    input_snapshot_sha256=report.input_snapshot_sha256,
                    request_payload=request.model_dump(mode="json"),
                )
            )
        elif existing_req.input_snapshot_sha256 != report.input_snapshot_sha256:
            raise DuplicateRequestIdError(
                f"X-Request-ID '{report.request_id}' was already used for a different valuation payload.",
                details={
                    "request_id": report.request_id,
                    "existing_sha256": existing_req.input_snapshot_sha256,
                    "incoming_sha256": report.input_snapshot_sha256,
                },
            )

        # 6. Immutable Valuation Result Record (never updates existing valuation_ids)
        db.add(
            ValuationRunRecord(
                valuation_id=report.valuation_id,
                request_id=report.request_id,
                instrument_id=inst.instrument_id,
                valuation_date=report.valuation_date.isoformat(),
                valuation_timestamp=report.valuation_timestamp,
                market_timestamp=report.market_data_timestamp,
                engine_version=report.engine_version,
                model_version=report.model_version,
                feature_schema_version=report.feature_schema_version,
                calibrator_version=report.calibrator_version,
                market_data_version=report.market_data_version,
                input_snapshot_sha256=report.input_snapshot_sha256,
                abstained=report.abstained,
                reliability_status=report.reliability_status,
                fair_clean_price=(
                    float(report.clean_price) if report.clean_price is not None else None
                ),
                fair_dirty_price=(
                    float(report.dirty_price) if report.dirty_price is not None else None
                ),
                accrued_interest=(
                    float(report.accrued_interest) if report.accrued_interest is not None else None
                ),
                ytm_pct=report.ytm_pct,
                credit_spread_bps=report.credit_spread_bps,
                liquidity_spread_bps=report.liquidity_spread_bps,
                total_spread_bps=report.point_spread_bps,
                intervals_json=[lvl.model_dump(mode="json") for lvl in report.prediction_intervals],
                response_payload=report.model_dump(mode="json"),
            )
        )

        # 7. Audit Event Record
        db.add(
            AuditEventRecord(
                request_id=report.request_id,
                valuation_id=report.valuation_id,
                event_type="VALUATION_ORCHESTRATED",
                actor="bondiq_api",
                payload={
                    "instrument_id": inst.instrument_id,
                    "model_version": report.model_version,
                    "calibrator_version": report.calibrator_version,
                    "reliability_status": report.reliability_status,
                    "abstained": report.abstained,
                },
            )
        )

        db.commit()

    @staticmethod
    def get_valuation_by_id(db: Session, valuation_id: str) -> dict[str, Any] | None:
        """Retrieve an immutable persisted valuation report by valuation_id."""
        rec = db.get(ValuationRunRecord, valuation_id)
        if rec is None:
            return None
        return dict(rec.response_payload)

    @staticmethod
    def list_valuations_for_instrument(
        db: Session, instrument_id: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """List historical immutable valuation runs for an instrument (newest first)."""
        rows = (
            db.execute(
                select(ValuationRunRecord)
                .where(ValuationRunRecord.instrument_id == instrument_id)
                .order_by(ValuationRunRecord.created_at.desc())
                .limit(limit)
            )
            .scalars()
            .all()
        )
        return [
            {
                "valuation_id": r.valuation_id,
                "request_id": r.request_id,
                "instrument_id": r.instrument_id,
                "valuation_date": r.valuation_date,
                "model_version": r.model_version,
                "calibrator_version": r.calibrator_version,
                "reliability_status": r.reliability_status,
                "abstained": r.abstained,
                "fair_clean_price": r.fair_clean_price,
                "total_spread_bps": r.total_spread_bps,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
