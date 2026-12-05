"""SHAP explainability utilities aggregating encoded features to domain-level attributions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from app.ml.features import ALL_FEATURE_COLUMNS, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from app.schemas.valuation import FeatureAttribution

CAUSALITY_DISCLAIMER = (
    "SHAP attributions quantify associational feature contributions to the model's "
    "predicted spread relative to the training baseline and must not be interpreted as proof of causality."
)


def map_transformed_name_to_domain_feature(transformed_name: str) -> str:
    """Map ColumnTransformer output feature names back to canonical domain feature names."""
    if transformed_name.startswith("num__missingindicator_"):
        raw = transformed_name.removeprefix("num__missingindicator_")
        return raw
    if transformed_name.startswith("num__"):
        return transformed_name.removeprefix("num__")
    if transformed_name.startswith("cat__"):
        raw = transformed_name.removeprefix("cat__")
        for cat in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            if raw.startswith(f"{cat}_"):
                return cat
        return raw
    return transformed_name


def build_shap_explainer(
    pipeline: Pipeline,
    background_trans: np.ndarray | None = None,
) -> Any:
    """Build and cache a SHAP explainer matching the fitted regressor type."""
    model = pipeline.named_steps["model"]
    if isinstance(model, DummyRegressor):
        return None
    if isinstance(model, LinearRegression):
        return shap.LinearExplainer(model, background_trans) if background_trans is not None else None
    return shap.TreeExplainer(model)


def compute_shap_matrix(
    pipeline: Pipeline,
    features_df: pd.DataFrame,
    background_trans: np.ndarray | None = None,
    explainer: Any | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Compute raw SHAP matrix on preprocessed features and return mapped domain feature names."""
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    x_trans = np.asarray(prep.transform(features_df), dtype=np.float64)
    transformed_names = list(prep.get_feature_names_out())
    domain_names = [map_transformed_name_to_domain_feature(name) for name in transformed_names]

    if isinstance(model, DummyRegressor):
        return np.zeros_like(x_trans, dtype=np.float64), domain_names

    if isinstance(model, LinearRegression):
        bg = background_trans if background_trans is not None else x_trans
        active_exp = explainer if explainer is not None else shap.LinearExplainer(model, bg)
        shap_vals = np.asarray(active_exp.shap_values(x_trans), dtype=np.float64)
        return shap_vals, domain_names

    active_exp = explainer if explainer is not None else shap.TreeExplainer(model)
    shap_vals = np.asarray(active_exp.shap_values(x_trans), dtype=np.float64)
    return shap_vals, domain_names


def aggregate_shap_by_domain_feature(
    shap_matrix: np.ndarray,
    domain_names: list[str],
) -> dict[str, np.ndarray]:
    """Sum SHAP contributions across one-hot and missing-indicator columns per domain feature."""
    n_rows = shap_matrix.shape[0]
    aggregated: dict[str, np.ndarray] = {
        col: np.zeros(n_rows, dtype=np.float64) for col in ALL_FEATURE_COLUMNS
    }
    for j, domain_col in enumerate(domain_names):
        if domain_col in aggregated:
            aggregated[domain_col] += shap_matrix[:, j]
    return aggregated


def compute_global_shap_importance(
    pipeline: Pipeline,
    sample_df: pd.DataFrame,
    background_trans: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute global mean(|SHAP|) importance in basis points across domain features."""
    shap_mat, domain_names = compute_shap_matrix(
        pipeline, sample_df, background_trans=background_trans
    )
    agg = aggregate_shap_by_domain_feature(shap_mat, domain_names)
    rows = [
        {
            "feature_name": feat,
            "mean_abs_shap_bps": round(float(np.mean(np.abs(vals))), 4),
        }
        for feat, vals in agg.items()
    ]
    rows.sort(key=lambda item: item["mean_abs_shap_bps"], reverse=True)
    return rows


def explain_single_prediction(
    pipeline: Pipeline,
    row_df: pd.DataFrame,
    background_trans: np.ndarray | None = None,
    top_n: int = 8,
    explainer: Any | None = None,
) -> tuple[list[FeatureAttribution], list[FeatureAttribution], list[FeatureAttribution]]:
    """
    Compute local SHAP attributions for a single bond valuation.

    Returns (all_top_attributions, factors_increasing_spread, factors_decreasing_spread).
    """
    shap_mat, domain_names = compute_shap_matrix(
        pipeline, row_df, background_trans=background_trans, explainer=explainer
    )
    agg = aggregate_shap_by_domain_feature(shap_mat, domain_names)

    raw_row = row_df.iloc[0]
    all_items: list[FeatureAttribution] = []
    for feat in ALL_FEATURE_COLUMNS:
        raw_val = raw_row[feat]
        if feat in NUMERIC_FEATURES:
            display_val: float | str = (
                "MISSING" if pd.isna(raw_val) else round(float(raw_val), 6)
            )
        else:
            display_val = str(raw_val)

        shap_bps = round(float(agg[feat][0]), 4)
        all_items.append(
            FeatureAttribution(
                feature_name=feat,
                feature_value=display_val,
                shap_value_bps=shap_bps,
            )
        )

    all_sorted = sorted(all_items, key=lambda x: abs(x.shap_value_bps), reverse=True)[:top_n]
    increasing = sorted(
        [item for item in all_items if item.shap_value_bps > 0.0],
        key=lambda x: x.shap_value_bps,
        reverse=True,
    )[:5]
    decreasing = sorted(
        [item for item in all_items if item.shap_value_bps < 0.0],
        key=lambda x: x.shap_value_bps,
    )[:5]
    return all_sorted, increasing, decreasing
