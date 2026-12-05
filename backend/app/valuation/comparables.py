"""Module 4: Comparable Bond Selection & Spread Estimation Engine."""

from __future__ import annotations

import math
from collections import Counter
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import pandas as pd

from app.core.config import get_settings
from app.core.exceptions import MissingMarketDataError
from app.schemas.bond import BondInstrument
from app.schemas.common import AuditMetadata, CreditRating, DiscountingMode, LiquidityTier
from app.schemas.market import YieldCurve
from app.schemas.valuation import (
    BondPricingRequest,
    ComparableBondMatch,
    ComparableCandidate,
    ComparableFeatureWeights,
    ComparableFilterConfig,
    ComparableSearchRequest,
    ComparableSearchResponse,
    ComparableSelectionReport,
    ComparableSpreadEstimate,
)
from app.services.synthetic_market import RATING_NOTCH_MAP
from app.valuation.conventions import quantize_money
from app.valuation.deterministic import DeterministicPricingEngine


class ComparableBondEngine:
    """Identifies eligible comparable peers and estimates spread with identifiability checks."""

    RATING_SCALE = 16.0
    DURATION_SCALE = 5.0
    TTM_SCALE = 5.0
    COUPON_SCALE = 0.05

    def __init__(self, pricing_engine: DeterministicPricingEngine | None = None) -> None:
        self._pricing_engine = pricing_engine or DeterministicPricingEngine()

    def search(self, request: ComparableSearchRequest) -> ComparableSearchResponse:
        """Run hard eligibility filtering, weighted KNN retrieval, and spread estimation."""
        candidates = (
            list(request.candidates)
            if request.candidates is not None
            else self.load_default_candidates(as_of_date=request.valuation_date)
        )

        target_ttm = (request.instrument.maturity_date - request.valuation_date).days / 365.0
        warnings: list[str] = []
        if target_ttm <= 0.0:
            return self._empty_response(
                request=request,
                total_input=len(candidates),
                duplicates_removed=0,
                filter_counts={"target_already_matured": len(candidates)},
                warnings=["Target bond maturity_date is not after valuation_date."],
            )

        target_duration = self._resolve_target_duration(request, warnings)

        # 1. Deduplicate candidates deterministically (keep freshest valid record per instrument_id)
        deduped, duplicates_removed = self._deduplicate_candidates(candidates)

        # 2. Apply strict hard eligibility filters (cannot be bypassed by similarity scores)
        eligible, filter_counts = self._apply_hard_filters(
            target=request.instrument,
            target_ttm=target_ttm,
            candidates=deduped,
            filters=request.filters,
        )

        if not eligible:
            warnings.append("No eligible comparable bonds satisfied all hard filter constraints.")
            return self._empty_response(
                request=request,
                total_input=len(candidates),
                duplicates_removed=duplicates_removed,
                filter_counts=filter_counts,
                warnings=warnings,
            )

        # 3. Compute normalized weighted feature distances
        scored = self._score_candidates(
            target=request.instrument,
            target_ttm=target_ttm,
            target_duration=target_duration,
            eligible=eligible,
            weights=request.weights,
            warnings=warnings,
        )

        # Sort deterministically by (distance, days_since_last_trade, instrument_id)
        scored.sort(key=lambda item: (item[1], item[0].days_since_last_trade, item[0].instrument_id))
        selected = scored[: request.top_k]

        # 4. Inverse-distance weighting with safe minimum distance clamp
        min_d = request.filters.min_distance
        power = request.filters.distance_power
        raw_weights = [1.0 / (max(dist, min_d) ** power) for _, dist, _ in selected]
        weight_sum = sum(raw_weights)
        norm_weights = [w / weight_sum for w in raw_weights]

        matches: list[ComparableBondMatch] = []
        for (cand, dist, contrib), weight in zip(selected, norm_weights):
            assert cand.observed_spread_bps is not None
            clean_price = (
                quantize_money(cand.observed_clean_price)
                if cand.observed_clean_price is not None
                else Decimal("0.0000")
            )
            matches.append(
                ComparableBondMatch(
                    instrument_id=cand.instrument_id,
                    issuer_id=cand.issuer_id,
                    issuer_name=cand.issuer_name,
                    currency=cand.currency,
                    sector=cand.sector,
                    credit_rating=cand.credit_rating,
                    seniority=cand.seniority,
                    liquidity_tier=cand.liquidity_tier,
                    similarity_score=round(1.0 / (1.0 + dist), 6),
                    distance=round(dist, 6),
                    weight=round(weight, 6),
                    observed_spread_bps=round(cand.observed_spread_bps, 4),
                    observed_clean_price=clean_price,
                    trade_recency_days=cand.days_since_last_trade,
                    bid_ask_spread_bps=cand.bid_ask_spread_bps,
                    feature_contributions={k: round(v, 6) for k, v in contrib.items()},
                )
            )

        # 5. Estimate composite spread, check credit/liquidity identifiability, and price baseline
        spread_estimate = self._estimate_spread_and_baseline(
            request=request,
            selected=selected,
            norm_weights=norm_weights,
            warnings=warnings,
        )

        min_dist = selected[0][1]
        is_ood = min_dist > request.filters.ood_distance_threshold
        if is_ood:
            warnings.append(
                f"Out-of-distribution alert: closest comparable bond distance {min_dist:.4f} "
                f"exceeds threshold {request.filters.ood_distance_threshold:.4f}."
            )
        unique_peer_issuers = {m.issuer_id for m in matches if m.issuer_id is not None}
        if len(matches) >= 2 and len(unique_peer_issuers) == 1:
            warnings.append(
                "Issuer concentration warning: all selected comparable peers belong to a single issuer."
            )

        settings = get_settings()
        return ComparableSearchResponse(
            instrument_id=request.instrument.instrument_id,
            valuation_date=request.valuation_date,
            comparables=matches,
            spread_estimate=spread_estimate,
            report=ComparableSelectionReport(
                total_candidates_input=len(candidates),
                duplicates_removed=duplicates_removed,
                eligible_candidates_count=len(eligible),
                selected_count=len(matches),
                filtered_out_reasons=filter_counts,
                is_ood=is_ood,
                min_peer_distance=round(min_dist, 6),
                warnings=list(dict.fromkeys(warnings)),
            ),
            audit=AuditMetadata(
                engine_version=settings.app_version,
                data_snapshot_id=request.benchmark_curve.curve_id if request.benchmark_curve else None,
            ),
        )

    def find_comparables(
        self,
        instrument: BondInstrument,
        valuation_date: date,
        top_k: int = 5,
        candidates: list[ComparableCandidate] | None = None,
    ) -> list[ComparableBondMatch]:
        """Convenience wrapper returning ranked ComparableBondMatch peers."""
        response = self.search(
            ComparableSearchRequest(
                instrument=instrument,
                valuation_date=valuation_date,
                top_k=top_k,
                candidates=candidates,
            )
        )
        return response.comparables

    @staticmethod
    def load_default_candidates(
        *,
        as_of_date: date | None = None,
        dataset_path: Path | None = None,
    ) -> list[ComparableCandidate]:
        """Load synthetic observable market CSV into ComparableCandidate objects."""
        settings = get_settings()
        csv_path = dataset_path or (settings.data_dir / "synthetic" / "synthetic_bonds_market.csv")
        if not csv_path.exists() and dataset_path is None:
            repo_root_fallback = (
                Path(__file__).resolve().parents[3]
                / settings.data_dir
                / "synthetic"
                / "synthetic_bonds_market.csv"
            )
            if repo_root_fallback.exists():
                csv_path = repo_root_fallback
        if not csv_path.exists():
            raise MissingMarketDataError(
                f"Comparable market dataset not found at '{csv_path}'. "
                "Generate the synthetic dataset or supply explicit candidates.",
                details={"expected_path": str(csv_path)},
            )

        return list(_load_candidates_cached(str(csv_path.resolve()), csv_path.stat().st_mtime_ns, as_of_date))

    def _resolve_target_duration(
        self,
        request: ComparableSearchRequest,
        warnings: list[str],
    ) -> float:
        if request.target_modified_duration is not None:
            return request.target_modified_duration
        if request.benchmark_curve is not None:
            priced = self._pricing_engine.price(
                BondPricingRequest(
                    instrument=request.instrument,
                    settlement_date=request.valuation_date,
                    discount_mode=DiscountingMode.YIELD_CURVE,
                    yield_curve=request.benchmark_curve,
                )
            )
            return priced.modified_duration
        if request.flat_benchmark_yield is not None:
            priced = self._pricing_engine.price(
                BondPricingRequest(
                    instrument=request.instrument,
                    settlement_date=request.valuation_date,
                    discount_mode=DiscountingMode.FLAT_YIELD,
                    flat_yield=request.flat_benchmark_yield,
                )
            )
            return priced.modified_duration

        # Fallback: price at target coupon rate only if no curve/duration supplied, and warn explicitly
        proxy_yield = max(0.01, request.instrument.coupon_rate)
        priced = self._pricing_engine.price(
            BondPricingRequest(
                instrument=request.instrument,
                settlement_date=request.valuation_date,
                discount_mode=DiscountingMode.FLAT_YIELD,
                flat_yield=proxy_yield,
            )
        )
        warnings.append(
            "Target modified duration was not provided and no benchmark curve was supplied; "
            "duration estimated at coupon-rate proxy yield for distance ranking only."
        )
        return priced.modified_duration

    @staticmethod
    def _deduplicate_candidates(
        candidates: list[ComparableCandidate],
    ) -> tuple[list[ComparableCandidate], int]:
        """Keep one canonical observation per instrument_id (freshest with non-null spread)."""
        best_by_id: dict[str, ComparableCandidate] = {}
        duplicates = 0

        for cand in candidates:
            existing = best_by_id.get(cand.instrument_id)
            if existing is None:
                best_by_id[cand.instrument_id] = cand
                continue

            duplicates += 1
            cand_valid = cand.observed_spread_bps is not None and math.isfinite(
                cand.observed_spread_bps
            )
            existing_valid = existing.observed_spread_bps is not None and math.isfinite(
                existing.observed_spread_bps
            )
            if cand_valid and not existing_valid:
                best_by_id[cand.instrument_id] = cand
            elif cand_valid == existing_valid and cand.days_since_last_trade < existing.days_since_last_trade:
                best_by_id[cand.instrument_id] = cand

        return list(best_by_id.values()), duplicates

    @staticmethod
    def _apply_hard_filters(
        *,
        target: BondInstrument,
        target_ttm: float,
        candidates: list[ComparableCandidate],
        filters: ComparableFilterConfig,
    ) -> tuple[list[ComparableCandidate], dict[str, int]]:
        eligible: list[ComparableCandidate] = []
        reasons: Counter[str] = Counter()

        for cand in candidates:
            if filters.exclude_self_instrument_id and cand.instrument_id == target.instrument_id:
                reasons["self_instrument_excluded"] += 1
                continue
            if filters.require_same_currency and cand.currency.upper() != target.currency.upper():
                reasons["currency_mismatch"] += 1
                continue
            if filters.require_compatible_coupon_type and cand.coupon_type != target.coupon_type.value:
                reasons["instrument_type_mismatch"] += 1
                continue
            if filters.require_compatible_seniority and cand.seniority != target.seniority.value:
                reasons["seniority_mismatch"] += 1
                continue
            if filters.require_same_sector and cand.sector != target.sector:
                reasons["sector_mismatch"] += 1
                continue
            if filters.exclude_same_issuer and target.issuer_id and cand.issuer_id == target.issuer_id:
                reasons["same_issuer_excluded"] += 1
                continue
            if abs(cand.time_to_maturity_years - target_ttm) > filters.max_maturity_diff_years:
                reasons["maturity_out_of_range"] += 1
                continue
            if (
                cand.observed_spread_bps is None
                or not math.isfinite(cand.observed_spread_bps)
                or cand.modified_duration is None
                or not math.isfinite(cand.modified_duration)
                or cand.credit_rating == CreditRating.UNRATED.value
            ):
                reasons["missing_required_features"] += 1
                continue
            if cand.days_since_last_trade > filters.max_staleness_days:
                reasons["stale_observation"] += 1
                continue

            eligible.append(cand)

        return eligible, dict(sorted(reasons.items()))

    def _score_candidates(
        self,
        *,
        target: BondInstrument,
        target_ttm: float,
        target_duration: float,
        eligible: list[ComparableCandidate],
        weights: ComparableFeatureWeights,
        warnings: list[str],
    ) -> list[tuple[ComparableCandidate, float, dict[str, float]]]:
        total_w = (
            weights.rating
            + weights.duration
            + weights.time_to_maturity
            + weights.coupon
            + weights.sector
            + weights.issuer
        )
        w_norm = {
            "rating": weights.rating / total_w,
            "duration": weights.duration / total_w,
            "time_to_maturity": weights.time_to_maturity / total_w,
            "coupon": weights.coupon / total_w,
            "sector": weights.sector / total_w,
            "issuer": weights.issuer / total_w,
        }

        target_notch: int | None = RATING_NOTCH_MAP.get(target.credit_rating)
        if target_notch is None:
            warnings.append(
                "Target instrument is UNRATED; rating distance penalized at 1.0 without silent substitution."
            )

        scored: list[tuple[ComparableCandidate, float, dict[str, float]]] = []
        for cand in eligible:
            assert cand.modified_duration is not None

            cand_notch = RATING_NOTCH_MAP.get(CreditRating(cand.credit_rating))
            if target_notch is None or cand_notch is None:
                d_rating = 1.0
            else:
                d_rating = abs(target_notch - cand_notch) / self.RATING_SCALE

            d_dur = abs(target_duration - cand.modified_duration) / self.DURATION_SCALE
            d_ttm = abs(target_ttm - cand.time_to_maturity_years) / self.TTM_SCALE
            d_cpn = abs(target.coupon_rate - cand.coupon_rate) / self.COUPON_SCALE
            d_sec = 0.0 if cand.sector == target.sector else 1.0
            d_iss = (
                0.0
                if (target.issuer_id is not None and cand.issuer_id == target.issuer_id)
                else 1.0
            )

            contrib = {
                "rating": w_norm["rating"] * (d_rating**2),
                "duration": w_norm["duration"] * (d_dur**2),
                "time_to_maturity": w_norm["time_to_maturity"] * (d_ttm**2),
                "coupon": w_norm["coupon"] * (d_cpn**2),
                "sector": w_norm["sector"] * (d_sec**2),
                "issuer": w_norm["issuer"] * (d_iss**2),
            }
            distance = math.sqrt(sum(contrib.values()))
            scored.append((cand, distance, contrib))

        return scored

    def _estimate_spread_and_baseline(
        self,
        *,
        request: ComparableSearchRequest,
        selected: list[tuple[ComparableCandidate, float, dict[str, float]]],
        norm_weights: list[float],
        warnings: list[str],
    ) -> ComparableSpreadEstimate:
        total_spread = sum(
            w * float(cand.observed_spread_bps)  # type: ignore[arg-type]
            for (cand, _, _), w in zip(selected, norm_weights)
        )

        # Identifiability check: credit vs liquidity separation requires >= 2 peers spanning
        # both liquid (LIQUID/SEMI_LIQUID) and illiquid (ILLIQUID/HIGHLY_ILLIQUID) tiers.
        liquid_indices = [
            i
            for i, (cand, _, _) in enumerate(selected)
            if cand.liquidity_tier in (LiquidityTier.LIQUID.value, LiquidityTier.SEMI_LIQUID.value)
        ]
        illiquid_indices = [
            i
            for i, (cand, _, _) in enumerate(selected)
            if cand.liquidity_tier in (LiquidityTier.ILLIQUID.value, LiquidityTier.HIGHLY_ILLIQUID.value)
        ]

        if len(selected) >= 2 and liquid_indices and illiquid_indices:
            liq_w_sum = sum(norm_weights[i] for i in liquid_indices)
            ill_w_sum = sum(norm_weights[i] for i in illiquid_indices)
            credit_anchor = sum(
                (norm_weights[i] / liq_w_sum) * float(selected[i][0].observed_spread_bps)  # type: ignore[arg-type]
                for i in liquid_indices
            )
            illiquid_anchor = sum(
                (norm_weights[i] / ill_w_sum) * float(selected[i][0].observed_spread_bps)  # type: ignore[arg-type]
                for i in illiquid_indices
            )
            decomp_identifiable = True
            est_credit = round(credit_anchor, 4)
            est_liq_prem = round(max(0.0, illiquid_anchor - credit_anchor), 4)
            limitation = None
        else:
            decomp_identifiable = False
            est_credit = None
            est_liq_prem = None
            limitation = (
                "Observed comparable spreads reflect composite credit + liquidity spreads without "
                "cross-tier contrast in the selected peer set; credit and liquidity components are "
                "not independently identifiable from these comparables alone."
            )
            warnings.append(limitation)

        baseline_clean: Decimal | None = None
        baseline_dirty: Decimal | None = None
        baseline_ytm: float | None = None

        if request.benchmark_curve is not None:
            priced = self._pricing_engine.price(
                BondPricingRequest(
                    instrument=request.instrument,
                    settlement_date=request.valuation_date,
                    discount_mode=DiscountingMode.YIELD_CURVE,
                    yield_curve=request.benchmark_curve,
                    spread_bps=total_spread,
                )
            )
            baseline_clean = priced.clean_price
            baseline_dirty = priced.dirty_price
            baseline_ytm = priced.ytm_pct
        elif request.flat_benchmark_yield is not None:
            priced = self._pricing_engine.price(
                BondPricingRequest(
                    instrument=request.instrument,
                    settlement_date=request.valuation_date,
                    discount_mode=DiscountingMode.FLAT_YIELD,
                    flat_yield=request.flat_benchmark_yield,
                    spread_bps=total_spread,
                )
            )
            baseline_clean = priced.clean_price
            baseline_dirty = priced.dirty_price
            baseline_ytm = priced.ytm_pct

        return ComparableSpreadEstimate(
            estimated_total_spread_bps=round(total_spread, 4),
            decomposition_identifiable=decomp_identifiable,
            estimated_credit_spread_bps=est_credit,
            estimated_liquidity_premium_bps=est_liq_prem,
            identifiability_limitation=limitation,
            baseline_clean_price=baseline_clean,
            baseline_dirty_price=baseline_dirty,
            baseline_ytm_pct=baseline_ytm,
        )

    @staticmethod
    def _empty_response(
        *,
        request: ComparableSearchRequest,
        total_input: int,
        duplicates_removed: int,
        filter_counts: dict[str, int],
        warnings: list[str],
    ) -> ComparableSearchResponse:
        settings = get_settings()
        return ComparableSearchResponse(
            instrument_id=request.instrument.instrument_id,
            valuation_date=request.valuation_date,
            comparables=[],
            spread_estimate=ComparableSpreadEstimate(
                estimated_total_spread_bps=None,
                decomposition_identifiable=False,
                identifiability_limitation="No eligible comparable bonds available for spread estimation.",
            ),
            report=ComparableSelectionReport(
                total_candidates_input=total_input,
                duplicates_removed=duplicates_removed,
                eligible_candidates_count=0,
                selected_count=0,
                filtered_out_reasons=filter_counts,
                is_ood=True,
                min_peer_distance=None,
                warnings=warnings,
            ),
            audit=AuditMetadata(engine_version=settings.app_version),
        )


@lru_cache(maxsize=16)
def _load_candidates_cached(
    csv_path_str: str,
    _mtime_ns: int,
    as_of_date: date | None,
) -> tuple[ComparableCandidate, ...]:
    """Cache parsed candidate objects keyed by resolved path, file mtime, and as_of_date."""
    df = pd.read_csv(csv_path_str)
    if as_of_date is not None and "observation_date" in df.columns:
        target_iso = as_of_date.isoformat()
        on_or_before = df[df["observation_date"] <= target_iso]
        if not on_or_before.empty:
            latest_date = on_or_before["observation_date"].max()
            df = on_or_before[on_or_before["observation_date"] == latest_date]

    candidates: list[ComparableCandidate] = []
    for row in df.to_dict(orient="records"):
        obs_spread = row.get("observed_spread_bps")
        obs_price = row.get("observed_clean_price")
        mod_dur = row.get("modified_duration")
        bid_ask = row.get("bid_ask_spread_bps")
        obs_date_raw = row.get("observation_date")

        candidates.append(
            ComparableCandidate(
                instrument_id=str(row["instrument_id"]),
                issuer_id=str(row["issuer_id"]),
                issuer_name=str(row.get("issuer_name", "Unspecified Issuer")),
                sector=str(row["sector"]),
                currency=str(row["currency"]),
                coupon_type=str(row.get("coupon_type", "FIXED")),
                seniority=str(row["seniority"]),
                credit_rating=str(row["credit_rating"]),
                liquidity_tier=str(row.get("liquidity_tier", "LIQUID")),
                coupon_rate=float(row["coupon_rate"]),
                time_to_maturity_years=float(row["time_to_maturity_years"]),
                modified_duration=None if pd.isna(mod_dur) else float(mod_dur),
                observed_spread_bps=None if pd.isna(obs_spread) else float(obs_spread),
                observed_clean_price=(
                    None if pd.isna(obs_price) else Decimal(str(obs_price))
                ),
                days_since_last_trade=int(row.get("days_since_last_trade", 0)),
                bid_ask_spread_bps=None if pd.isna(bid_ask) else float(bid_ask),
                observation_date=(
                    None if pd.isna(obs_date_raw) else date.fromisoformat(str(obs_date_raw))
                ),
            )
        )
    return tuple(candidates)
