"""Tests for reproducible synthetic market generation, illiquidity, and leakage prevention."""

from __future__ import annotations

import pandas as pd

from app.services.synthetic_market import (
    RATING_NOTCH_MAP,
    SyntheticGeneratorConfig,
    SyntheticMarketGenerator,
)
from app.schemas.common import CreditRating


def test_synthetic_generator_is_deterministic_by_seed() -> None:
    cfg = SyntheticGeneratorConfig(n_observations=600, n_bonds=120, n_dates=8, seed=1234)
    art_1 = SyntheticMarketGenerator(cfg).generate()
    art_2 = SyntheticMarketGenerator(cfg).generate()

    pd.testing.assert_frame_equal(art_1.market_df, art_2.market_df)
    pd.testing.assert_frame_equal(art_1.ground_truth_df, art_2.ground_truth_df)
    assert art_1.metadata == art_2.metadata


def test_synthetic_generator_excludes_ground_truth_from_market_features() -> None:
    cfg = SyntheticGeneratorConfig(n_observations=500, n_bonds=100, n_dates=8, seed=77)
    gen = SyntheticMarketGenerator(cfg)
    artifacts = gen.generate()

    market_cols = set(artifacts.market_df.columns)
    for leaky_col in gen.LEAKAGE_EXCLUDED_COLUMNS:
        assert leaky_col not in market_cols
        assert leaky_col in artifacts.ground_truth_df.columns

    assert len(artifacts.market_df) == 500
    assert len(artifacts.ground_truth_df) == 500
    assert artifacts.quality_report["duplicate_instrument_date_pairs"] == 0


def test_synthetic_dataset_exhibits_economic_spread_relationships_and_illiquidity() -> None:
    cfg = SyntheticGeneratorConfig(n_observations=1_200, n_bonds=240, n_dates=8, seed=99)
    artifacts = SyntheticMarketGenerator(cfg).generate()

    merged = artifacts.market_df.merge(
        artifacts.ground_truth_df,
        on=["observation_id", "instrument_id", "observation_date"],
    )
    merged["notch"] = merged["credit_rating"].map(lambda r: RATING_NOTCH_MAP[CreditRating(r)])

    # Worse credit rating notch -> higher average credit spread
    high_grade = merged[merged["notch"] <= 4]["true_credit_spread_bps"].mean()
    sub_inv_grade = merged[merged["notch"] >= 11]["true_credit_spread_bps"].mean()
    assert sub_inv_grade > high_grade

    # More illiquid tiers -> higher liquidity spread and wider bid-ask spreads
    liq_spread = merged[merged["liquidity_tier"] == "LIQUID"]["true_liquidity_spread_bps"].mean()
    hi_ill_spread = merged[merged["liquidity_tier"] == "HIGHLY_ILLIQUID"][
        "true_liquidity_spread_bps"
    ].mean()
    assert hi_ill_spread > liq_spread

    # Missing history and staleness exist in observable dataset
    assert artifacts.market_df["observed_spread_bps"].isna().sum() > 0
    assert int(artifacts.market_df["is_stale_observation"].sum()) > 0
