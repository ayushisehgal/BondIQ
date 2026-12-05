"""Module 7: Out-of-Distribution Detection, Distribution Shift & Reliability Grading."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.ml.features import NUMERIC_FEATURES
from app.models.domain import ValuationContext
from app.schemas.common import CouponType, CreditRating
from app.schemas.valuation import OODAssessment, OODDiagnostics, ReliabilityStatus

OOD_TRACKED_NUMERIC_FEATURES: tuple[str, ...] = (
    "coupon_rate",
    "time_to_maturity_years",
    "modified_duration",
    "credit_rating_notch",
    "benchmark_yield_pct",
    "market_volatility_index",
    "bid_ask_spread_bps",
    "days_since_last_trade",
)


@dataclass(frozen=True, slots=True)
class OODReferenceProfile:
    """Training distribution summary used for deterministic range and shift diagnostics."""

    feature_stats: dict[str, dict[str, float]]
    seen_issuers: frozenset[str]
    seen_sectors: frozenset[str]
    seen_currencies: frozenset[str]
    z_dist_p95: float
    z_dist_p99: float
    warning_threshold: float
    abstain_threshold: float


def fit_ood_profile(
    train_features_df: pd.DataFrame,
    train_meta_df: pd.DataFrame,
    *,
    warning_threshold: float | None = None,
    abstain_threshold: float | None = None,
) -> OODReferenceProfile:
    """Compute reference envelopes and standardized distance quantiles on training rows only."""
    stats: dict[str, dict[str, float]] = {}
    z_sq_acc = np.zeros(len(train_features_df), dtype=np.float64)
    z_counts = np.zeros(len(train_features_df), dtype=np.float64)

    for col in OOD_TRACKED_NUMERIC_FEATURES:
        vals = train_features_df[col].to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if len(finite) == 0:
            stats[col] = {"mean": 0.0, "std": 1.0, "min": 0.0, "max": 1.0, "p01": 0.0, "p99": 1.0}
            continue
        mean_v = float(np.mean(finite))
        std_v = max(float(np.std(finite, ddof=1)), 1e-6)
        stats[col] = {
            "mean": mean_v,
            "std": std_v,
            "min": float(np.min(finite)),
            "max": float(np.max(finite)),
            "p01": float(np.quantile(finite, 0.01)),
            "p99": float(np.quantile(finite, 0.99)),
        }
        valid_mask = np.isfinite(vals)
        z_vals = np.where(valid_mask, ((vals - mean_v) / std_v) ** 2, 0.0)
        z_sq_acc += z_vals
        z_counts += valid_mask.astype(np.float64)

    train_dists = np.sqrt(z_sq_acc / np.maximum(z_counts, 1.0))
    p95 = float(np.quantile(train_dists, 0.95))
    p99 = float(np.quantile(train_dists, 0.99))

    warn_thr = warning_threshold if warning_threshold is not None else max(2.2, round(p99 * 1.15, 4))
    abst_thr = abstain_threshold if abstain_threshold is not None else max(4.5, round(p99 * 2.1, 4))

    return OODReferenceProfile(
        feature_stats=stats,
        seen_issuers=frozenset(train_meta_df["issuer_id"].astype(str).unique().tolist()),
        seen_sectors=frozenset(train_meta_df["sector"].astype(str).unique().tolist()),
        seen_currencies=frozenset(train_meta_df["currency"].astype(str).unique().tolist()),
        z_dist_p95=round(p95, 4),
        z_dist_p99=round(p99, 4),
        warning_threshold=warn_thr,
        abstain_threshold=abst_thr,
    )


class ModelMonitoringEngine:
    """Evaluates out-of-distribution risk, data freshness, and valuation reliability."""

    def assess_ood_and_reliability(
        self,
        *,
        feature_row: pd.DataFrame,
        issuer_id: str | None,
        sector: str,
        currency: str,
        coupon_type: CouponType,
        is_callable: bool,
        is_putable: bool,
        credit_rating: CreditRating,
        days_since_last_trade: int | None,
        is_stale_observation: bool | None,
        comparable_count: int,
        min_comparable_distance: float | None,
        ensemble_std_bps: float,
        conformal_90_half_width_bps: float,
        profile: OODReferenceProfile,
        max_reliable_ensemble_std_bps: float = 85.0,
        max_reliable_half_width_bps: float = 250.0,
        calibration_sample_sufficient: bool = True,
        calibration_stratum_warning: str | None = None,
    ) -> tuple[OODAssessment, bool, list[str]]:
        """
        Assess OOD signals, assign reliability status (HIGH/MEDIUM/LOW/ABSTAIN),
        and return (assessment, abstained, abstention_reasons).
        """
        row = feature_row.iloc[0]
        out_of_range: list[str] = []
        z_sq_sum = 0.0
        z_count = 0

        for col in OOD_TRACKED_NUMERIC_FEATURES:
            val = float(row[col]) if col in row and not pd.isna(row[col]) else float("nan")
            if not math.isfinite(val):
                continue
            st = profile.feature_stats.get(col)
            if st is None:
                continue
            if val < st["min"] or val > st["max"]:
                out_of_range.append(
                    f"{col}={val:.4f} (train range [{st['min']:.4f}, {st['max']:.4f}])"
                )
            z = (val - st["mean"]) / max(st["std"], 1e-6)
            z_sq_sum += z * z
            z_count += 1

        ood_score = round(math.sqrt(z_sq_sum / max(z_count, 1)), 4)
        unseen_issuer = bool(issuer_id is None or issuer_id not in profile.seen_issuers)
        unseen_sector = sector not in profile.seen_sectors
        unseen_currency = currency.upper() not in profile.seen_currencies
        stale_data = bool(
            is_stale_observation is True
            or (days_since_last_trade is not None and days_since_last_trade > 30)
        )

        missing_numeric = [
            col
            for col in NUMERIC_FEATURES
            if col not in ("comparable_spread_bps", "comparable_avg_distance")
            and (col not in row or pd.isna(row[col]))
        ]

        warnings: list[str] = []
        rationale: list[str] = []
        abstention_reasons: list[str] = []

        # --- Abstention Criteria (Strict, Testable, Non-Overridable) ---
        if coupon_type not in (CouponType.FIXED, CouponType.ZERO_COUPON):
            abstention_reasons.append(
                f"Unsupported coupon_type '{coupon_type}' for deterministic DCF valuation."
            )
        if is_callable or is_putable:
            abstention_reasons.append(
                "Embedded call/put optionality is not supported by the non-callable DCF engine."
            )
        if unseen_currency:
            abstention_reasons.append(
                f"Currency '{currency}' is outside trained market universe {sorted(profile.seen_currencies)}."
            )
        if ood_score >= profile.abstain_threshold:
            abstention_reasons.append(
                f"Severe training distribution shift: ood_score={ood_score:.4f} >= abstain_threshold={profile.abstain_threshold:.4f}."
            )
        if len(out_of_range) >= 3:
            abstention_reasons.append(
                f"Multiple features outside training support ({len(out_of_range)} features out of range)."
            )
        if comparable_count == 0 and ood_score >= profile.warning_threshold:
            abstention_reasons.append(
                "Zero eligible comparable bonds found combined with out-of-distribution feature profile."
            )
        if ensemble_std_bps > max_reliable_ensemble_std_bps:
            abstention_reasons.append(
                f"Epistemic ensemble variability ({ensemble_std_bps:.2f} bps) exceeds reliability limit ({max_reliable_ensemble_std_bps:.2f} bps)."
            )
        if conformal_90_half_width_bps > max_reliable_half_width_bps:
            abstention_reasons.append(
                f"Conformal 90% half-width ({conformal_90_half_width_bps:.2f} bps) exceeds reliability threshold ({max_reliable_half_width_bps:.2f} bps)."
            )

        is_ood = bool(
            ood_score >= profile.warning_threshold
            or len(out_of_range) > 0
            or unseen_currency
            or (min_comparable_distance is not None and min_comparable_distance > 1.25)
        )

        if out_of_range:
            warnings.append(f"Features outside training min/max bounds: {', '.join(out_of_range)}.")
        if unseen_issuer:
            warnings.append(f"Issuer '{issuer_id or 'UNSPECIFIED'}' was not observed in training.")
        if unseen_sector:
            warnings.append(f"Sector '{sector}' was not observed in training.")
        if stale_data:
            age_desc = (
                f"{days_since_last_trade} days since last trade"
                if days_since_last_trade is not None
                else "flagged stale"
            )
            warnings.append(f"Target bond market indicators reflect stale trading history ({age_desc}).")
        if comparable_count == 0:
            warnings.append("Zero eligible comparable peers available.")
        if not calibration_sample_sufficient and calibration_stratum_warning:
            warnings.append(calibration_stratum_warning)

        # --- Reliability Status Assignment ---
        abstained = len(abstention_reasons) > 0
        if abstained:
            status: ReliabilityStatus = "ABSTAIN"
            rationale.extend(abstention_reasons)
        elif (
            is_ood
            or unseen_sector
            or comparable_count == 0
            or stale_data
            or credit_rating == CreditRating.UNRATED
            or not calibration_sample_sufficient
            or ensemble_std_bps > 35.0
        ):
            status = "LOW"
            if is_ood:
                rationale.append(f"OOD flag active (ood_score={ood_score:.4f}).")
            if unseen_sector:
                rationale.append("Unseen industry sector.")
            if comparable_count == 0:
                rationale.append("No eligible comparable peers.")
            if stale_data:
                rationale.append("Stale market observation.")
            if credit_rating == CreditRating.UNRATED:
                rationale.append("Unrated instrument.")
            if not calibration_sample_sufficient:
                rationale.append(
                    calibration_stratum_warning
                    or "Calibration sample size in target stratum is below sufficiency threshold."
                )
            if ensemble_std_bps > 35.0:
                rationale.append(f"Elevated epistemic spread std ({ensemble_std_bps:.2f} bps).")
        elif (
            unseen_issuer
            or comparable_count < 3
            or (min_comparable_distance is not None and min_comparable_distance > 0.40)
            or len(missing_numeric) > 0
            or ensemble_std_bps > 20.0
        ):
            status = "MEDIUM"
            if unseen_issuer:
                rationale.append("Issuer unseen during training.")
            if comparable_count < 3:
                rationale.append(f"Limited comparable peers ({comparable_count}).")
            if min_comparable_distance is not None and min_comparable_distance > 0.40:
                rationale.append(f"Moderate peer distance ({min_comparable_distance:.4f}).")
            if missing_numeric:
                rationale.append(f"Imputed inputs: {', '.join(missing_numeric)}.")
            if ensemble_std_bps > 20.0:
                rationale.append(f"Moderate epistemic spread std ({ensemble_std_bps:.2f} bps).")
        else:
            status = "HIGH"
            rationale.append(
                "In-distribution feature profile, seen issuer/sector, sufficient close peers, and low epistemic variance."
            )

        assessment = OODAssessment(
            is_ood=is_ood,
            ood_score=ood_score,
            ood_warning_threshold=profile.warning_threshold,
            ood_abstain_threshold=profile.abstain_threshold,
            out_of_range_features=out_of_range,
            unseen_issuer=unseen_issuer,
            unseen_sector=unseen_sector,
            stale_market_data=stale_data,
            comparable_count=comparable_count,
            min_comparable_distance=min_comparable_distance,
            reliability_status=status,
            reliability_rationale=rationale,
            warnings=warnings,
        )
        return assessment, abstained, abstention_reasons

    def assess_ood(self, context: ValuationContext) -> OODDiagnostics:
        """Legacy lightweight contract wrapper."""
        return OODDiagnostics(
            is_ood=False,
            ood_score=0.0,
            ood_threshold=1.0,
            reliability_grade="UNASSESSED",
            warnings=[
                "Use ModelMonitoringEngine.assess_ood_and_reliability with a fitted OODReferenceProfile."
            ],
        )
