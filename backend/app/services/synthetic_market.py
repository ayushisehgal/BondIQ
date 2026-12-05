"""Configurable synthetic fixed-income market generator with known ground truth and illiquidity."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.common import (
    CompoundingFrequency,
    CouponType,
    CreditRating,
    CurveCompounding,
    DayCountConvention,
    ExtrapolationPolicy,
    LiquidityTier,
    Seniority,
)
from app.schemas.market import YieldCurve, YieldCurvePoint
from app.services.market_data import YieldCurveModel
from app.valuation.conventions import periods_per_year, quantize_money

# Ordinal credit notch mapping (1 = AAA ... 17 = CCC). UNRATED mapped separately.
RATING_NOTCH_MAP: dict[CreditRating, int] = {
    CreditRating.AAA: 1,
    CreditRating.AA_PLUS: 2,
    CreditRating.AA: 3,
    CreditRating.AA_MINUS: 4,
    CreditRating.A_PLUS: 5,
    CreditRating.A: 6,
    CreditRating.A_MINUS: 7,
    CreditRating.BBB_PLUS: 8,
    CreditRating.BBB: 9,
    CreditRating.BBB_MINUS: 10,
    CreditRating.BB_PLUS: 11,
    CreditRating.BB: 12,
    CreditRating.BB_MINUS: 13,
    CreditRating.B_PLUS: 14,
    CreditRating.B: 15,
    CreditRating.B_MINUS: 16,
    CreditRating.CCC: 17,
}

SECTORS: tuple[str, ...] = (
    "Financials",
    "Infrastructure",
    "Energy",
    "Utilities",
    "Manufacturing",
    "Telecom",
    "RealEstate",
    "Healthcare",
)

SECTOR_SPREAD_ADDON_BPS: dict[str, float] = {
    "Utilities": 8.0,
    "Healthcare": 12.0,
    "Telecom": 18.0,
    "Manufacturing": 22.0,
    "Financials": 28.0,
    "Energy": 30.0,
    "Infrastructure": 34.0,
    "RealEstate": 52.0,
}

SENIORITY_SPREAD_MULTIPLIER: dict[Seniority, float] = {
    Seniority.SENIOR_SECURED: 0.85,
    Seniority.SENIOR_UNSECURED: 1.00,
    Seniority.SUBORDINATED: 1.45,
    Seniority.JUNIOR_SUBORDINATED: 1.85,
}

LIQUIDITY_BASE_SPREAD_BPS: dict[LiquidityTier, float] = {
    LiquidityTier.LIQUID: 8.0,
    LiquidityTier.SEMI_LIQUID: 28.0,
    LiquidityTier.ILLIQUID: 72.0,
    LiquidityTier.HIGHLY_ILLIQUID: 135.0,
}

CURRENCY_BASE_RATE: dict[str, float] = {
    "INR": 0.064,
    "USD": 0.042,
    "EUR": 0.029,
}

CURRENCY_DAY_COUNT: dict[str, DayCountConvention] = {
    "INR": DayCountConvention.ACT_365,
    "USD": DayCountConvention.THIRTY_360,
    "EUR": DayCountConvention.ACT_ACT_ICMA,
}


@dataclass(frozen=True, slots=True)
class IlliquidityConfig:
    """Configurable parameters governing synthetic market illiquidity and staleness."""

    missing_history_prob_illiquid: float = 0.22
    missing_history_prob_highly_illiquid: float = 0.45
    stale_threshold_days: int = 14
    shock_probability: float = 0.08
    shock_spread_mean_bps: float = 55.0
    shock_spread_std_bps: float = 20.0
    stale_noise_std_bps: float = 14.0


@dataclass(frozen=True, slots=True)
class SyntheticGeneratorConfig:
    """Configuration for deterministic synthetic fixed-income market dataset generation."""

    n_observations: int = 10_500
    n_issuers: int = 90
    n_bonds: int = 1_800
    n_dates: int = 12
    seed: int = 42
    start_observation_date: date = date(2025, 7, 15)
    observation_step_days: int = 30
    illiquidity: IlliquidityConfig = IlliquidityConfig()


@dataclass(frozen=True, slots=True)
class SyntheticDatasetArtifacts:
    """In-memory and on-disk outputs of a synthetic dataset generation run."""

    market_df: pd.DataFrame
    ground_truth_df: pd.DataFrame
    metadata: dict[str, Any]
    quality_report: dict[str, Any]


def build_synthetic_benchmark_curve(
    currency: str,
    as_of_date: date,
    rate_shift: float = 0.0,
    slope_shift: float = 0.0,
) -> YieldCurve:
    """Construct a deterministic synthetic sovereign/OIS zero curve for a currency and date."""
    base = CURRENCY_BASE_RATE.get(currency, 0.05) + rate_shift
    tenors = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0)
    points = []
    for t in tenors:
        # Smooth upward term structure with mild curvature
        term_addon = (0.0065 + slope_shift) * (1.0 - math.exp(-0.28 * t))
        rate = max(0.005, round(base + term_addon, 6))
        points.append(YieldCurvePoint(tenor_years=t, rate=rate))
    return YieldCurve(
        curve_id=f"SYNTH_{currency}_{as_of_date.isoformat()}",
        version="1.0.0",
        currency=currency,
        as_of_date=as_of_date,
        compounding=CurveCompounding.CONTINUOUS,
        extrapolation_policy=ExtrapolationPolicy.FLAT_WITH_WARNING,
        source="SYNTHETIC_ASSUMPTION",
        points=points,
    )


def _fast_dcf_price_and_duration(
    *,
    face_value: float,
    coupon_rate: float,
    freq: CompoundingFrequency,
    ttm_years: float,
    curve_model: YieldCurveModel,
    total_spread_bps: float,
    accrued_interest: float,
) -> tuple[float, float, float, float]:
    """
    Compute deterministic DCF dirty/clean price, modified duration, and equivalent YTM.

    Uses the exact same YieldCurveModel discount factors and compounding formulas as
    DeterministicPricingEngine while running vectorized over regular periods for 10k+ scale.
    """
    if freq == CompoundingFrequency.ZERO or coupon_rate == 0.0:
        payment_times = np.array([ttm_years], dtype=np.float64)
        cash_flows = np.array([face_value], dtype=np.float64)
        m = 1
    else:
        m = periods_per_year(freq) or 2
        n_periods = max(1, int(math.ceil(ttm_years * m)))
        dt = 1.0 / m
        first_t = ttm_years - (n_periods - 1) * dt
        if first_t <= 1e-6:
            first_t = dt
            n_periods = max(1, n_periods - 1)
        payment_times = np.array([first_t + k * dt for k in range(n_periods)], dtype=np.float64)
        coupon_pmt = face_value * coupon_rate / m
        cash_flows = np.full(n_periods, coupon_pmt, dtype=np.float64)
        cash_flows[-1] += face_value

    spread_dec = total_spread_bps / 10_000.0
    rates = np.array(
        [curve_model.rate_at(float(t))[0] + spread_dec for t in payment_times],
        dtype=np.float64,
    )
    dfs = np.exp(-rates * payment_times)
    pvs = cash_flows * dfs
    dirty_price = float(np.sum(pvs))
    clean_price = max(1.0, dirty_price - accrued_interest)
    macaulay_dur = float(np.sum(payment_times * pvs) / dirty_price)

    # Approximate equivalent periodic yield for modified duration & YTM reporting
    weighted_zero = float(np.sum(rates * payment_times * pvs) / np.sum(payment_times * pvs))
    periodic_ytm = m * (math.exp(weighted_zero / m) - 1.0)
    mod_dur = macaulay_dur / (1.0 + periodic_ytm / m)
    return dirty_price, clean_price, mod_dur, periodic_ytm * 100.0


class SyntheticMarketGenerator:
    """Reproducible generator for synthetic liquid & illiquid corporate bond markets."""

    GENERATOR_VERSION = "1.0.0"

    LEAKAGE_EXCLUDED_COLUMNS: tuple[str, ...] = (
        "true_credit_spread_bps",
        "true_liquidity_spread_bps",
        "true_liquidity_shock_bps",
        "true_total_spread_bps",
        "true_fair_clean_price",
        "true_fair_dirty_price",
        "true_ytm_pct",
    )

    def __init__(self, config: SyntheticGeneratorConfig | None = None) -> None:
        self.config = config or SyntheticGeneratorConfig()

    def generate(self) -> SyntheticDatasetArtifacts:
        """Generate reproducible observable market data, separated ground truth, and reports."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        # 1. Generate Issuer Universe
        issuers = self._generate_issuers(rng, cfg.n_issuers)

        # 2. Generate Static Bond Master Universe
        bonds = self._generate_bond_master(rng, cfg.n_bonds, issuers)

        # 3. Generate Historical Observation Dates & Macro Regimes
        obs_dates = [
            cfg.start_observation_date + timedelta(days=i * cfg.observation_step_days)
            for i in range(cfg.n_dates)
        ]

        # Macro state per observation date
        macro_states: list[dict[str, Any]] = []
        rate_level = 0.0
        slope_level = 0.0
        for idx, obs_date in enumerate(obs_dates):
            rate_level += float(rng.normal(0.0, 0.0012))
            slope_level += float(rng.normal(0.0, 0.0006))
            vix = float(np.clip(14.0 + rng.normal(0.0, 3.5) + (6.0 if idx in (4, 9) else 0.0), 10.0, 42.0))
            regime = "STRESS" if vix >= 22.0 else ("ELEVATED" if vix >= 17.5 else "NORMAL")
            macro_states.append(
                {
                    "observation_date": obs_date,
                    "rate_shift": rate_level,
                    "slope_shift": slope_level,
                    "market_volatility_index": round(vix, 2),
                    "credit_regime": regime,
                }
            )

        # Prebuild YieldCurveModels per (currency, date)
        curve_cache: dict[tuple[str, date], YieldCurveModel] = {}
        for m_state in macro_states:
            for ccy in CURRENCY_BASE_RATE:
                curve = build_synthetic_benchmark_curve(
                    ccy,
                    m_state["observation_date"],
                    rate_shift=m_state["rate_shift"],
                    slope_shift=m_state["slope_shift"],
                )
                curve_cache[(ccy, m_state["observation_date"])] = YieldCurveModel(curve)

        # 4. Sample Bond x Date Observations (>= n_observations)
        market_rows: list[dict[str, Any]] = []
        truth_rows: list[dict[str, Any]] = []

        # Create balanced panel + extra sampled observations to hit exact n_observations
        bond_indices = np.arange(len(bonds))
        obs_pairs: list[tuple[int, int]] = []
        for d_idx in range(len(macro_states)):
            for b_idx in bond_indices:
                obs_pairs.append((int(b_idx), d_idx))
        rng.shuffle(obs_pairs)

        # Trim or expand deterministically to match cfg.n_observations
        if len(obs_pairs) < cfg.n_observations:
            extra_needed = cfg.n_observations - len(obs_pairs)
            extra_b = rng.integers(0, len(bonds), size=extra_needed)
            extra_d = rng.integers(0, len(macro_states), size=extra_needed)
            for b_i, d_i in zip(extra_b, extra_d):
                obs_pairs.append((int(b_i), int(d_i)))

        obs_counter = 0
        for b_idx, d_idx in obs_pairs:
            if len(market_rows) >= cfg.n_observations:
                break

            bond = bonds[b_idx]
            m_state = macro_states[d_idx]
            obs_date: date = m_state["observation_date"]

            # Skip bonds not yet issued or already matured on obs_date
            if obs_date < bond["issue_date"] or obs_date >= bond["maturity_date"]:
                continue

            obs_counter += 1
            obs_id = f"OBS_{obs_counter:06d}"
            ttm_days = (bond["maturity_date"] - obs_date).days
            ttm_years = round(ttm_days / 365.0, 6)
            if ttm_years <= 0.15:
                continue

            curve_model = curve_cache[(bond["currency"], obs_date)]
            bench_rate, _ = curve_model.rate_at(min(max(ttm_years, curve_model.min_tenor), curve_model.max_tenor))

            # --- True Underlying Credit & Liquidity Spreads (Ground Truth Only) ---
            rating_enum = CreditRating(bond["credit_rating"])
            notch = RATING_NOTCH_MAP[rating_enum]
            seniority_enum = Seniority(bond["seniority"])
            liq_enum = LiquidityTier(bond["liquidity_tier"])

            vol_mult = 1.0 + 0.025 * (m_state["market_volatility_index"] - 14.0)
            base_credit = 18.0 + 11.5 * (notch ** 1.48)
            term_credit = (4.5 + 1.8 * notch) * math.log1p(ttm_years)
            sector_addon = SECTOR_SPREAD_ADDON_BPS[bond["sector"]]
            leverage_addon = 18.0 * max(0.0, bond["issuer_leverage"] - 2.0)
            seniority_mult = SENIORITY_SPREAD_MULTIPLIER[seniority_enum]
            credit_noise = float(rng.normal(0.0, 6.0 + 0.8 * notch))

            true_credit_bps = max(
                10.0,
                (base_credit + term_credit + sector_addon + leverage_addon) * seniority_mult * vol_mult
                + credit_noise,
            )

            size_factor = max(0.6, 1.35 - 0.12 * math.log10(max(1e6, bond["outstanding_amount"]) / 1e6))
            liq_base = LIQUIDITY_BASE_SPREAD_BPS[liq_enum] * size_factor * (1.0 + 0.04 * ttm_years)
            is_shock = bool(
                liq_enum in (LiquidityTier.ILLIQUID, LiquidityTier.HIGHLY_ILLIQUID)
                and rng.random() < (cfg.illiquidity.shock_probability * (1.8 if m_state["credit_regime"] == "STRESS" else 1.0))
            )
            shock_bps = (
                float(np.clip(rng.normal(cfg.illiquidity.shock_spread_mean_bps, cfg.illiquidity.shock_spread_std_bps), 15.0, 180.0))
                if is_shock
                else 0.0
            )
            liq_noise = float(rng.normal(0.0, 4.0 if liq_enum == LiquidityTier.LIQUID else 10.0))
            true_liquidity_bps = max(2.0, liq_base * vol_mult + shock_bps + liq_noise)
            true_total_bps = true_credit_bps + true_liquidity_bps

            # Accrued interest approximation only on elapsed days since last coupon boundary
            freq_enum = CompoundingFrequency(bond["frequency"])
            m_periods = periods_per_year(freq_enum) or 1
            accrued_approx = (
                0.0
                if freq_enum == CompoundingFrequency.ZERO
                else float(bond["face_value"])
                * bond["coupon_rate"]
                * (((obs_date - bond["issue_date"]).days % max(1, int(365 / m_periods))) / 365.0)
            )

            true_dirty, true_clean, mod_dur, true_ytm_pct = _fast_dcf_price_and_duration(
                face_value=float(bond["face_value"]),
                coupon_rate=bond["coupon_rate"],
                freq=freq_enum,
                ttm_years=ttm_years,
                curve_model=curve_model,
                total_spread_bps=true_total_bps,
                accrued_interest=accrued_approx,
            )

            # --- Illiquidity & Staleness Observation Simulation ---
            days_since_trade, trade_count_30d, bid_ask_bps, is_stale, obs_spread, obs_clean = (
                self._simulate_observation(
                    rng=rng,
                    liq_tier=liq_enum,
                    true_total_bps=true_total_bps,
                    true_clean=true_clean,
                    mod_dur=mod_dur,
                    is_shock=is_shock,
                    cfg=cfg.illiquidity,
                )
            )

            market_rows.append(
                {
                    "observation_id": obs_id,
                    "instrument_id": bond["instrument_id"],
                    "issuer_id": bond["issuer_id"],
                    "issuer_name": bond["issuer_name"],
                    "sector": bond["sector"],
                    "currency": bond["currency"],
                    "issue_date": bond["issue_date"].isoformat(),
                    "observation_date": obs_date.isoformat(),
                    "maturity_date": bond["maturity_date"].isoformat(),
                    "face_value": float(bond["face_value"]),
                    "redemption_value": float(bond["face_value"]),
                    "coupon_rate": bond["coupon_rate"],
                    "coupon_type": bond["coupon_type"],
                    "frequency": bond["frequency"],
                    "day_count": bond["day_count"],
                    "credit_rating": bond["credit_rating"],
                    "seniority": bond["seniority"],
                    "liquidity_tier": bond["liquidity_tier"],
                    "outstanding_amount": bond["outstanding_amount"],
                    "issuer_leverage": bond["issuer_leverage"],
                    "time_to_maturity_years": ttm_years,
                    "modified_duration": round(mod_dur, 6),
                    "benchmark_yield_pct": round(bench_rate * 100.0, 6),
                    "market_volatility_index": m_state["market_volatility_index"],
                    "credit_regime": m_state["credit_regime"],
                    "days_since_last_trade": days_since_trade,
                    "trade_count_30d": trade_count_30d,
                    "bid_ask_spread_bps": round(bid_ask_bps, 2),
                    "observed_spread_bps": None if obs_spread is None else round(obs_spread, 4),
                    "observed_clean_price": None if obs_clean is None else float(quantize_money(obs_clean)),
                    "is_stale_observation": is_stale,
                    "data_origin": "SYNTHETIC_OBSERVABLE",
                }
            )

            truth_rows.append(
                {
                    "observation_id": obs_id,
                    "instrument_id": bond["instrument_id"],
                    "observation_date": obs_date.isoformat(),
                    "true_credit_spread_bps": round(true_credit_bps, 4),
                    "true_liquidity_spread_bps": round(true_liquidity_bps, 4),
                    "true_liquidity_shock_bps": round(shock_bps, 4),
                    "true_total_spread_bps": round(true_total_bps, 4),
                    "true_fair_clean_price": float(quantize_money(true_clean)),
                    "true_fair_dirty_price": float(quantize_money(true_dirty)),
                    "true_ytm_pct": round(true_ytm_pct, 6),
                    "synthetic_assumption_tag": "SYNTHETIC_GROUND_TRUTH",
                }
            )

        market_df = pd.DataFrame(market_rows)
        ground_truth_df = pd.DataFrame(truth_rows)

        metadata = self._build_metadata(market_df, cfg)
        quality_report = self._build_quality_report(market_df, ground_truth_df)
        return SyntheticDatasetArtifacts(
            market_df=market_df,
            ground_truth_df=ground_truth_df,
            metadata=metadata,
            quality_report=quality_report,
        )

    def save_artifacts(
        self,
        artifacts: SyntheticDatasetArtifacts,
        output_dir: Path,
    ) -> dict[str, Path]:
        """Persist synthetic market CSV, separated ground truth CSV, metadata, and quality report."""
        output_dir.mkdir(parents=True, exist_ok=True)
        market_path = output_dir / "synthetic_bonds_market.csv"
        truth_path = output_dir / "synthetic_bonds_ground_truth.csv"
        meta_path = output_dir / "synthetic_dataset_metadata.json"
        quality_path = output_dir / "synthetic_data_quality_report.json"

        artifacts.market_df.to_csv(market_path, index=False)
        artifacts.ground_truth_df.to_csv(truth_path, index=False)
        meta_path.write_text(json.dumps(artifacts.metadata, indent=2), encoding="utf-8")
        quality_path.write_text(json.dumps(artifacts.quality_report, indent=2), encoding="utf-8")

        return {
            "market_csv": market_path,
            "ground_truth_csv": truth_path,
            "metadata_json": meta_path,
            "quality_report_json": quality_path,
        }

    @staticmethod
    def _generate_issuers(rng: np.random.Generator, n_issuers: int) -> list[dict[str, Any]]:
        issuers = []
        ratings = list(RATING_NOTCH_MAP.keys())
        rating_weights = np.array(
            [0.04, 0.05, 0.07, 0.09, 0.11, 0.13, 0.12, 0.10, 0.09, 0.06, 0.04, 0.03, 0.02, 0.02, 0.015, 0.01, 0.005]
        )
        rating_weights /= rating_weights.sum()

        for i in range(1, n_issuers + 1):
            sector = str(SECTORS[int(rng.integers(0, len(SECTORS)))])
            base_rating = ratings[int(rng.choice(len(ratings), p=rating_weights))]
            notch = RATING_NOTCH_MAP[base_rating]
            leverage = round(float(np.clip(1.4 + 0.28 * notch + rng.normal(0.0, 0.6), 0.8, 8.5)), 3)
            issuers.append(
                {
                    "issuer_id": f"ISS_{i:04d}",
                    "issuer_name": f"Synthetic {sector} Corp {i:02d}",
                    "sector": sector,
                    "base_rating": base_rating,
                    "issuer_leverage": leverage,
                }
            )
        return issuers

    @staticmethod
    def _generate_bond_master(
        rng: np.random.Generator,
        n_bonds: int,
        issuers: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        bonds: list[dict[str, Any]] = []
        currencies = ("INR", "USD", "EUR")
        ccy_probs = (0.55, 0.30, 0.15)
        freqs = (
            CompoundingFrequency.ANNUAL,
            CompoundingFrequency.SEMI_ANNUAL,
            CompoundingFrequency.QUARTERLY,
            CompoundingFrequency.ZERO,
        )
        freq_probs = (0.25, 0.50, 0.15, 0.10)
        seniorities = (
            Seniority.SENIOR_SECURED,
            Seniority.SENIOR_UNSECURED,
            Seniority.SUBORDINATED,
            Seniority.JUNIOR_SUBORDINATED,
        )
        sen_probs = (0.30, 0.48, 0.16, 0.06)
        liq_tiers = (
            LiquidityTier.LIQUID,
            LiquidityTier.SEMI_LIQUID,
            LiquidityTier.ILLIQUID,
            LiquidityTier.HIGHLY_ILLIQUID,
        )
        liq_probs = (0.35, 0.25, 0.25, 0.15)

        anchor_date = date(2025, 1, 1)
        for idx in range(1, n_bonds + 1):
            issuer = issuers[int(rng.integers(0, len(issuers)))]
            ccy = str(rng.choice(currencies, p=ccy_probs))
            freq = CompoundingFrequency(str(rng.choice([f.value for f in freqs], p=freq_probs)))
            seniority = Seniority(str(rng.choice([s.value for s in seniorities], p=sen_probs)))
            liq = LiquidityTier(str(rng.choice([l.value for l in liq_tiers], p=liq_probs)))

            issue_offset_days = int(rng.integers(-1460, 180))
            issue_date = anchor_date + timedelta(days=issue_offset_days)
            tenor_years = int(rng.choice([2, 3, 4, 5, 7, 10, 12, 15]))
            maturity_date = issue_date + timedelta(days=365 * tenor_years)

            if freq == CompoundingFrequency.ZERO:
                coupon_type = CouponType.ZERO_COUPON.value
                coupon_rate = 0.0
            else:
                coupon_type = CouponType.FIXED.value
                notch = RATING_NOTCH_MAP[issuer["base_rating"]]
                raw_coupon = CURRENCY_BASE_RATE[ccy] + 0.008 + 0.003 * notch + float(rng.normal(0.0, 0.006))
                coupon_rate = round(float(np.clip(raw_coupon, 0.02, 0.18)), 4)

            outstanding = float(round(10.0 ** rng.uniform(7.0, 9.6), 2))
            bonds.append(
                {
                    "instrument_id": f"SYN_{ccy}_{idx:05d}",
                    "issuer_id": issuer["issuer_id"],
                    "issuer_name": issuer["issuer_name"],
                    "sector": issuer["sector"],
                    "currency": ccy,
                    "issue_date": issue_date,
                    "maturity_date": maturity_date,
                    "face_value": Decimal("1000.00"),
                    "coupon_rate": coupon_rate,
                    "coupon_type": coupon_type,
                    "frequency": freq.value,
                    "day_count": CURRENCY_DAY_COUNT[ccy].value,
                    "credit_rating": issuer["base_rating"].value,
                    "seniority": seniority.value,
                    "liquidity_tier": liq.value,
                    "outstanding_amount": outstanding,
                    "issuer_leverage": issuer["issuer_leverage"],
                }
            )
        return bonds

    @staticmethod
    def _simulate_observation(
        *,
        rng: np.random.Generator,
        liq_tier: LiquidityTier,
        true_total_bps: float,
        true_clean: float,
        mod_dur: float,
        is_shock: bool,
        cfg: IlliquidityConfig,
    ) -> tuple[int, int, float, bool, float | None, float | None]:
        if liq_tier == LiquidityTier.LIQUID:
            days_since = int(rng.integers(0, 4))
            trades_30d = int(rng.integers(18, 95))
            bid_ask = float(np.clip(rng.normal(6.0, 2.0), 2.0, 15.0))
            missing_prob = 0.0
        elif liq_tier == LiquidityTier.SEMI_LIQUID:
            days_since = int(rng.integers(2, 18))
            trades_30d = int(rng.integers(3, 20))
            bid_ask = float(np.clip(rng.normal(18.0, 5.0), 8.0, 40.0))
            missing_prob = 0.05
        elif liq_tier == LiquidityTier.ILLIQUID:
            days_since = int(rng.integers(10, 75))
            trades_30d = int(rng.integers(0, 4))
            bid_ask = float(np.clip(rng.normal(48.0, 14.0), 20.0, 110.0))
            missing_prob = cfg.missing_history_prob_illiquid
        else:
            days_since = int(rng.integers(30, 180))
            trades_30d = int(rng.choice([0, 0, 0, 1]))
            bid_ask = float(np.clip(rng.normal(95.0, 28.0), 40.0, 220.0))
            missing_prob = cfg.missing_history_prob_highly_illiquid

        if is_shock:
            bid_ask *= 1.6

        is_stale = days_since > cfg.stale_threshold_days
        if rng.random() < missing_prob:
            return days_since, trades_30d, bid_ask, is_stale, None, None

        staleness_drift = (
            float(rng.normal(0.0, cfg.stale_noise_std_bps * math.sqrt(days_since / 30.0)))
            if is_stale
            else float(rng.normal(0.0, 2.5))
        )
        obs_spread = max(5.0, true_total_bps + staleness_drift)
        price_shift = -mod_dur * true_clean * ((obs_spread - true_total_bps) / 10_000.0)
        obs_clean = max(5.0, true_clean + price_shift)
        return days_since, trades_30d, bid_ask, is_stale, obs_spread, obs_clean

    def _build_metadata(self, market_df: pd.DataFrame, cfg: SyntheticGeneratorConfig) -> dict[str, Any]:
        return {
            "generator_version": self.GENERATOR_VERSION,
            "data_origin": "SYNTHETIC_DATASET",
            "seed": cfg.seed,
            "row_count": int(len(market_df)),
            "unique_bonds": int(market_df["instrument_id"].nunique()),
            "unique_issuers": int(market_df["issuer_id"].nunique()),
            "unique_observation_dates": int(market_df["observation_date"].nunique()),
            "currencies": market_df["currency"].value_counts().to_dict(),
            "liquidity_tiers": market_df["liquidity_tier"].value_counts().to_dict(),
            "sectors": market_df["sector"].value_counts().to_dict(),
            "credit_ratings": market_df["credit_rating"].value_counts().to_dict(),
            "illiquidity_config": asdict(cfg.illiquidity),
            "leakage_excluded_columns": list(self.LEAKAGE_EXCLUDED_COLUMNS),
            "disclaimer": (
                "All spreads, curves, and prices in this dataset are synthetically generated "
                "using controlled economic assumptions and deterministic DCF pricing. Ground-truth "
                "parameters are stored in a separate file to prevent target leakage."
            ),
        }

    @staticmethod
    def _build_quality_report(
        market_df: pd.DataFrame,
        ground_truth_df: pd.DataFrame,
    ) -> dict[str, Any]:
        missing_counts = {col: int(market_df[col].isna().sum()) for col in market_df.columns}
        missing_rates = {
            col: round(float(market_df[col].isna().mean()), 6) for col in market_df.columns
        }
        duplicate_obs = int(market_df.duplicated(subset=["instrument_id", "observation_date"]).sum())

        return {
            "total_rows": int(len(market_df)),
            "ground_truth_rows": int(len(ground_truth_df)),
            "row_alignment_verified": bool(len(market_df) == len(ground_truth_df)),
            "duplicate_instrument_date_pairs": duplicate_obs,
            "stale_observation_count": int(market_df["is_stale_observation"].sum()),
            "stale_observation_rate": round(float(market_df["is_stale_observation"].mean()), 6),
            "missing_observed_spread_count": int(market_df["observed_spread_bps"].isna().sum()),
            "missing_counts_by_column": missing_counts,
            "missing_rates_by_column": missing_rates,
            "numeric_ranges": {
                "coupon_rate_min": float(market_df["coupon_rate"].min()),
                "coupon_rate_max": float(market_df["coupon_rate"].max()),
                "time_to_maturity_min": float(market_df["time_to_maturity_years"].min()),
                "time_to_maturity_max": float(market_df["time_to_maturity_years"].max()),
                "true_credit_spread_bps_min": float(ground_truth_df["true_credit_spread_bps"].min()),
                "true_credit_spread_bps_max": float(ground_truth_df["true_credit_spread_bps"].max()),
                "true_liquidity_spread_bps_min": float(ground_truth_df["true_liquidity_spread_bps"].min()),
                "true_liquidity_spread_bps_max": float(ground_truth_df["true_liquidity_spread_bps"].max()),
            },
        }
