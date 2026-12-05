"""Leakage-free feature engineering, comparable enrichment, and chronological/issuer splits."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.schemas.common import CreditRating
from app.services.synthetic_market import RATING_NOTCH_MAP

FEATURE_SCHEMA_VERSION = "1.0.0"

NUMERIC_FEATURES: tuple[str, ...] = (
    "coupon_rate",
    "time_to_maturity_years",
    "modified_duration",
    "credit_rating_notch",
    "benchmark_yield_pct",
    "market_volatility_index",
    "comparable_spread_bps",
    "comparable_count",
    "comparable_avg_distance",
    "trade_count_30d",
    "days_since_last_trade",
    "bid_ask_spread_bps",
    "log_outstanding_amount",
    "is_stale_observation_num",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "sector",
    "seniority",
    "currency",
    "liquidity_tier",
    "frequency",
)

ALL_FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LEAKAGE_FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "true_credit_spread_bps",
        "true_liquidity_spread_bps",
        "true_liquidity_shock_bps",
        "true_total_spread_bps",
        "true_fair_clean_price",
        "true_fair_dirty_price",
        "true_ytm_pct",
        "observed_spread_bps",
        "observed_clean_price",
    }
)


@dataclass(frozen=True, slots=True)
class DatasetSplits:
    """Strict chronological and issuer-grouped dataset splits."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_seen_df: pd.DataFrame
    test_unseen_issuer_df: pd.DataFrame
    split_summary: dict[str, Any]


def assert_no_target_leakage(columns: list[str] | tuple[str, ...] | pd.Index) -> None:
    """Raise ValueError if any ground-truth or contemporaneous target column appears in features."""
    overlap = set(columns).intersection(LEAKAGE_FORBIDDEN_COLUMNS)
    if overlap:
        raise ValueError(f"Target leakage detected in feature columns: {sorted(overlap)}")


def map_rating_to_notch(rating_value: str | None) -> float:
    """Map credit rating string to ordinal notch (1..17), or NaN if UNRATED/missing."""
    if rating_value is None or pd.isna(rating_value):
        return float("nan")
    try:
        enum_val = CreditRating(str(rating_value))
    except ValueError:
        return float("nan")
    notch = RATING_NOTCH_MAP.get(enum_val)
    return float(notch) if notch is not None else float("nan")


def compute_point_in_time_comparable_features(
    market_df: pd.DataFrame,
    *,
    candidate_pool_df: pd.DataFrame | None = None,
    top_k: int = 5,
    max_maturity_diff_years: float = 5.0,
    max_staleness_days: int = 60,
    min_distance: float = 1e-4,
) -> pd.DataFrame:
    """
    Compute strictly causal, point-in-time comparable bond features for each target row.

    Enforces:
    1. Temporal causality: candidate observation_date <= target observation_date (NEVER future data).
    2. Freshness & deduplication: for each peer instrument_id with effective staleness
       ``days_since_last_trade + (target_date - candidate_date).days <= max_staleness_days``,
       keep only its freshest observation on or before target_date.
    3. Structural & self-exclusion constraints: same (currency, coupon_type, seniority),
       finite observed_spread_bps/duration/rating, maturity diff <= max_maturity_diff_years,
       and excludes target instrument_id.
    4. Never accesses ground-truth ``true_*`` columns.
    """
    df = market_df.copy()
    pool_df = (market_df if candidate_pool_df is None else candidate_pool_df).copy()
    n = len(df)
    comp_spread = np.full(n, np.nan, dtype=np.float64)
    comp_count = np.zeros(n, dtype=np.int64)
    comp_avg_dist = np.full(n, np.nan, dtype=np.float64)

    if n == 0 or len(pool_df) == 0:
        df["comparable_spread_bps"] = comp_spread
        df["comparable_count"] = comp_count
        df["comparable_avg_distance"] = comp_avg_dist
        return df

    # Target arrays
    t_dates = pd.to_datetime(df["observation_date"]).to_numpy(dtype="datetime64[D]")
    t_notches = np.array([map_rating_to_notch(r) for r in df["credit_rating"]], dtype=np.float64)
    t_ttms = df["time_to_maturity_years"].to_numpy(dtype=np.float64)
    t_durs = df["modified_duration"].to_numpy(dtype=np.float64)
    t_cpns = df["coupon_rate"].to_numpy(dtype=np.float64)
    t_sectors = df["sector"].astype(str).to_numpy()
    t_issuers = df["issuer_id"].astype(str).to_numpy()
    t_inst_ids = df["instrument_id"].astype(str).to_numpy()

    # Candidate pool arrays (only observable market fields)
    p_dates = pd.to_datetime(pool_df["observation_date"]).to_numpy(dtype="datetime64[D]")
    p_notches = np.array([map_rating_to_notch(r) for r in pool_df["credit_rating"]], dtype=np.float64)
    p_ttms = pool_df["time_to_maturity_years"].to_numpy(dtype=np.float64)
    p_durs = pool_df["modified_duration"].to_numpy(dtype=np.float64)
    p_cpns = pool_df["coupon_rate"].to_numpy(dtype=np.float64)
    p_sectors = pool_df["sector"].astype(str).to_numpy()
    p_issuers = pool_df["issuer_id"].astype(str).to_numpy()
    p_inst_ids = pool_df["instrument_id"].astype(str).to_numpy()
    p_spreads = pool_df["observed_spread_bps"].to_numpy(dtype=np.float64)
    p_staleness = pool_df["days_since_last_trade"].to_numpy(dtype=np.int64)

    p_valid_base = (
        np.isfinite(p_spreads)
        & np.isfinite(p_durs)
        & np.isfinite(p_notches)
        & (p_staleness <= max_staleness_days)
    )

    # Index target rows and candidate rows by structural bucket (currency, coupon_type, seniority)
    t_struct = df.groupby(["currency", "coupon_type", "seniority"], sort=False).groups
    p_struct = pool_df.groupby(["currency", "coupon_type", "seniority"], sort=False).groups

    w_rat, w_dur, w_ttm, w_cpn, w_sec, w_iss = 0.30, 0.25, 0.20, 0.10, 0.10, 0.05

    t_pos_map = {idx: pos for pos, idx in enumerate(df.index)}
    p_pos_map = {idx: pos for pos, idx in enumerate(pool_df.index)}

    for struct_key, t_idx_obj in t_struct.items():
        if struct_key not in p_struct:
            continue
        t_positions = np.asarray([t_pos_map[i] for i in t_idx_obj], dtype=np.int64)
        raw_p_positions = np.asarray([p_pos_map[i] for i in p_struct[struct_key]], dtype=np.int64)
        raw_p_positions = raw_p_positions[p_valid_base[raw_p_positions]]
        if len(raw_p_positions) == 0:
            continue

        # Process each distinct target observation_date inside this structural bucket
        unique_t_dates = np.unique(t_dates[t_positions])
        for target_d in unique_t_dates:
            # Strict causality: candidate observation_date <= target_d
            date_diff_days = (target_d - p_dates[raw_p_positions]).astype(np.int64)
            causal_mask = (date_diff_days >= 0) & (
                (p_staleness[raw_p_positions] + date_diff_days) <= max_staleness_days
            )
            causal_p = raw_p_positions[causal_mask]
            if len(causal_p) == 0:
                continue

            # Deduplicate per instrument_id keeping freshest observation <= target_d
            if len(causal_p) > 1:
                order = np.argsort(p_dates[causal_p], kind="mergesort")[::-1]
                causal_p_sorted = causal_p[order]
                _, first_seen = np.unique(p_inst_ids[causal_p_sorted], return_index=True)
                cand_idxs = causal_p_sorted[np.sort(first_seen)]
            else:
                cand_idxs = causal_p

            day_t_positions = t_positions[t_dates[t_positions] == target_d]
            for target_i in day_t_positions:
                peer_mask = (p_inst_ids[cand_idxs] != t_inst_ids[target_i]) & (
                    np.abs(p_ttms[cand_idxs] - t_ttms[target_i]) <= max_maturity_diff_years
                )
                peers = cand_idxs[peer_mask]
                if len(peers) == 0:
                    continue

                t_notch = t_notches[target_i]
                d_rat = np.where(
                    np.isnan(t_notch), 1.0, np.abs(t_notch - p_notches[peers]) / 16.0
                )
                d_dur = np.abs(t_durs[target_i] - p_durs[peers]) / 5.0
                d_ttm = np.abs(t_ttms[target_i] - p_ttms[peers]) / 5.0
                d_cpn = np.abs(t_cpns[target_i] - p_cpns[peers]) / 0.05
                d_sec = (p_sectors[peers] != t_sectors[target_i]).astype(np.float64)
                d_iss = (p_issuers[peers] != t_issuers[target_i]).astype(np.float64)

                dists = np.sqrt(
                    w_rat * (d_rat**2)
                    + w_dur * (d_dur**2)
                    + w_ttm * (d_ttm**2)
                    + w_cpn * (d_cpn**2)
                    + w_sec * (d_sec**2)
                    + w_iss * (d_iss**2)
                )

                if len(dists) > top_k:
                    top_pos = np.argpartition(dists, top_k)[:top_k]
                    top_pos = top_pos[np.argsort(dists[top_pos], kind="mergesort")]
                else:
                    top_pos = np.argsort(dists, kind="mergesort")

                top_dists = dists[top_pos]
                top_spreads = p_spreads[peers[top_pos]]
                inv_w = 1.0 / np.maximum(top_dists, min_distance)
                inv_w /= inv_w.sum()

                comp_spread[target_i] = float(np.sum(inv_w * top_spreads))
                comp_count[target_i] = int(len(top_dists))
                comp_avg_dist[target_i] = float(np.mean(top_dists))

    df["comparable_spread_bps"] = comp_spread
    df["comparable_count"] = comp_count
    df["comparable_avg_distance"] = comp_avg_dist
    return df


def enrich_splits_with_point_in_time_comparables(
    splits: DatasetSplits,
    *,
    top_k: int = 5,
    max_maturity_diff_years: float = 5.0,
    max_staleness_days: int = 60,
    min_distance: float = 1e-4,
) -> DatasetSplits:
    """
    Compute point-in-time comparable features AFTER chronological & issuer partitioning.

    Isolation guarantees:
    - ``train_df`` peers only come from ``train_df`` (``obs_date <= target_date``).
    - ``val_df`` peers only come from ``train_df + val_df`` (never test dates or unseen issuers).
    - ``test_seen_df`` peers come from ``train_df + val_df + test_seen_df`` (``obs_date <= target_date``).
    - ``test_unseen_issuer_df`` peers come strictly from the observed seen-issuer pool
      (``train_df + val_df + test_seen_df`` with ``obs_date <= target_date``), preventing
      unseen issuers from referencing future or cross-unseen observations.
    """
    train_pool = splits.train_df
    val_pool = pd.concat([splits.train_df, splits.val_df], ignore_index=True)
    seen_market_pool = pd.concat(
        [splits.train_df, splits.val_df, splits.test_seen_df], ignore_index=True
    )

    kwargs = {
        "top_k": top_k,
        "max_maturity_diff_years": max_maturity_diff_years,
        "max_staleness_days": max_staleness_days,
        "min_distance": min_distance,
    }
    train_enriched = compute_point_in_time_comparable_features(
        splits.train_df, candidate_pool_df=train_pool, **kwargs
    )
    val_enriched = compute_point_in_time_comparable_features(
        splits.val_df, candidate_pool_df=val_pool, **kwargs
    )
    test_seen_enriched = compute_point_in_time_comparable_features(
        splits.test_seen_df, candidate_pool_df=seen_market_pool, **kwargs
    )
    test_unseen_enriched = compute_point_in_time_comparable_features(
        splits.test_unseen_issuer_df, candidate_pool_df=seen_market_pool, **kwargs
    )

    updated_summary = dict(splits.split_summary)
    updated_summary["comparable_isolation"] = (
        "Split-first causal peer enrichment: train sees train<=t; val sees train+val<=t; "
        "test_seen & test_unseen see seen-issuer pool<=t only."
    )
    return DatasetSplits(
        train_df=train_enriched,
        val_df=val_enriched,
        test_seen_df=test_seen_enriched,
        test_unseen_issuer_df=test_unseen_enriched,
        split_summary=updated_summary,
    )


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly ordered, leakage-free feature matrix X from market observations."""
    out = pd.DataFrame(index=df.index)

    out["coupon_rate"] = pd.to_numeric(df["coupon_rate"], errors="coerce")
    out["time_to_maturity_years"] = pd.to_numeric(df["time_to_maturity_years"], errors="coerce")
    out["modified_duration"] = pd.to_numeric(df["modified_duration"], errors="coerce")
    out["credit_rating_notch"] = df["credit_rating"].map(map_rating_to_notch)
    out["benchmark_yield_pct"] = pd.to_numeric(df["benchmark_yield_pct"], errors="coerce")
    out["market_volatility_index"] = pd.to_numeric(df["market_volatility_index"], errors="coerce")
    out["comparable_spread_bps"] = pd.to_numeric(df["comparable_spread_bps"], errors="coerce")
    out["comparable_count"] = pd.to_numeric(df["comparable_count"], errors="coerce")
    out["comparable_avg_distance"] = pd.to_numeric(df["comparable_avg_distance"], errors="coerce")
    out["trade_count_30d"] = pd.to_numeric(df["trade_count_30d"], errors="coerce")
    out["days_since_last_trade"] = pd.to_numeric(df["days_since_last_trade"], errors="coerce")
    out["bid_ask_spread_bps"] = pd.to_numeric(df["bid_ask_spread_bps"], errors="coerce")

    outstanding = pd.to_numeric(df["outstanding_amount"], errors="coerce")
    out["log_outstanding_amount"] = np.where(
        outstanding > 0.0, np.log10(np.maximum(outstanding, 1.0)), np.nan
    )
    out["is_stale_observation_num"] = df["is_stale_observation"].astype(float)

    for col in CATEGORICAL_FEATURES:
        series = df[col].where(df[col].notna(), "MISSING").astype(str)
        out[col] = series

    ordered = out[list(ALL_FEATURE_COLUMNS)]
    assert_no_target_leakage(ordered.columns)
    return ordered


def build_single_feature_row(
    *,
    coupon_rate: float,
    time_to_maturity_years: float,
    modified_duration: float,
    credit_rating: str,
    benchmark_yield_pct: float,
    market_volatility_index: float | None,
    comparable_spread_bps: float | None,
    comparable_count: int,
    comparable_avg_distance: float | None,
    trade_count_30d: int | None,
    days_since_last_trade: int | None,
    bid_ask_spread_bps: float | None,
    outstanding_amount: float | None,
    is_stale_observation: bool | None,
    sector: str,
    seniority: str,
    currency: str,
    liquidity_tier: str,
    frequency: str,
) -> pd.DataFrame:
    """Construct a single-row feature DataFrame in exact schema order without silent defaults."""
    row: dict[str, Any] = {
        "coupon_rate": coupon_rate,
        "time_to_maturity_years": time_to_maturity_years,
        "modified_duration": modified_duration,
        "credit_rating_notch": map_rating_to_notch(credit_rating),
        "benchmark_yield_pct": benchmark_yield_pct,
        "market_volatility_index": (
            float("nan") if market_volatility_index is None else float(market_volatility_index)
        ),
        "comparable_spread_bps": (
            float("nan") if comparable_spread_bps is None else float(comparable_spread_bps)
        ),
        "comparable_count": float(comparable_count),
        "comparable_avg_distance": (
            float("nan") if comparable_avg_distance is None else float(comparable_avg_distance)
        ),
        "trade_count_30d": float("nan") if trade_count_30d is None else float(trade_count_30d),
        "days_since_last_trade": (
            float("nan") if days_since_last_trade is None else float(days_since_last_trade)
        ),
        "bid_ask_spread_bps": (
            float("nan") if bid_ask_spread_bps is None else float(bid_ask_spread_bps)
        ),
        "log_outstanding_amount": (
            math.log10(outstanding_amount)
            if outstanding_amount is not None and outstanding_amount > 0.0
            else float("nan")
        ),
        "is_stale_observation_num": (
            float("nan") if is_stale_observation is None else float(int(is_stale_observation))
        ),
        "sector": sector,
        "seniority": seniority,
        "currency": currency,
        "liquidity_tier": liquidity_tier,
        "frequency": frequency,
    }
    frame = pd.DataFrame([row], columns=list(ALL_FEATURE_COLUMNS))
    assert_no_target_leakage(frame.columns)
    return frame


def build_preprocessor(*, scale_numeric: bool = True) -> ColumnTransformer:
    """Create reproducible scikit-learn ColumnTransformer handling missingness & unknown categories."""
    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), list(NUMERIC_FEATURES)),
            ("cat", cat_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def create_chronological_issuer_splits(
    df: pd.DataFrame,
    *,
    seed: int = 42,
    unseen_issuer_fraction: float = 0.15,
) -> DatasetSplits:
    """
    Split dataset chronologically and by issuer group without temporal leakage.

    - Chronological split: earliest ~60% of sorted observation dates -> train window,
      next ~17% -> validation window, final ~23% -> test window.
    - Issuer-grouped split: ~15% of unique issuers are held out from training entirely
      and evaluated on future dates as the unseen-issuer generalization test set.
    """
    unique_dates = sorted(df["observation_date"].astype(str).unique().tolist())
    if len(unique_dates) < 4:
        raise ValueError("At least 4 distinct observation dates are required for chronological splits.")

    n_dates = len(unique_dates)
    n_train = max(2, int(round(0.58 * n_dates)))
    n_val = max(1, int(round(0.17 * n_dates)))
    if n_train + n_val >= n_dates:
        n_train = n_dates - 2
        n_val = 1

    train_dates = set(unique_dates[:n_train])
    val_dates = set(unique_dates[n_train : n_train + n_val])
    test_dates = set(unique_dates[n_train + n_val :])

    unique_issuers = sorted(df["issuer_id"].astype(str).unique().tolist())
    rng = np.random.default_rng(seed)
    shuffled_issuers = list(unique_issuers)
    rng.shuffle(shuffled_issuers)
    n_unseen = max(1, int(round(unseen_issuer_fraction * len(unique_issuers))))
    unseen_issuers = set(shuffled_issuers[:n_unseen])
    seen_issuers = set(shuffled_issuers[n_unseen:])

    obs_str = df["observation_date"].astype(str)
    iss_str = df["issuer_id"].astype(str)

    train_df = df[obs_str.isin(train_dates) & iss_str.isin(seen_issuers)].copy()
    val_df = df[obs_str.isin(val_dates) & iss_str.isin(seen_issuers)].copy()
    test_seen_df = df[obs_str.isin(test_dates) & iss_str.isin(seen_issuers)].copy()
    test_unseen_issuer_df = df[obs_str.isin(test_dates) & iss_str.isin(unseen_issuers)].copy()

    # Verify strict chronological ordering and issuer separation
    assert max(train_dates) < min(val_dates) < min(test_dates)
    assert set(train_df["issuer_id"]).isdisjoint(set(test_unseen_issuer_df["issuer_id"]))

    split_summary = {
        "methodology": (
            "Chronological date-ordered train/validation/test split combined with "
            "issuer-grouped unseen-issuer holdout on future test dates."
        ),
        "train_dates": sorted(train_dates),
        "val_dates": sorted(val_dates),
        "test_dates": sorted(test_dates),
        "seen_issuer_count": len(seen_issuers),
        "unseen_issuer_count": len(unseen_issuers),
        "row_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test_seen_issuers": int(len(test_seen_df)),
            "test_unseen_issuers": int(len(test_unseen_issuer_df)),
        },
    }

    return DatasetSplits(
        train_df=train_df,
        val_df=val_df,
        test_seen_df=test_seen_df,
        test_unseen_issuer_df=test_unseen_issuer_df,
        split_summary=split_summary,
    )
