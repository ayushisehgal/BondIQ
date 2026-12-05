"""Calibrate BondIQ uncertainty engine, evaluate regime coverage, and save calibration plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.uncertainty.calibrator import UncertaintyCalibratorTrainer  # noqa: E402


def _generate_calibration_plots(diagnostics: dict[str, object], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    regimes: dict[str, dict[str, object]] = diagnostics["regimes"]  # type: ignore[assignment]

    # Plot 1: Nominal vs Empirical Coverage across 4 regimes
    regime_labels = {
        "iid_test": "IID Test",
        "future_time_seen_issuers": "Future Time",
        "unseen_issuers": "Unseen Issuers",
        "simulated_stress_periods": "Stress Periods",
    }
    nominal_levels = [0.80, 0.90, 0.95]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax1 = axes[0]
    for r_key, r_label in regime_labels.items():
        emp = [
            regimes[r_key]["levels"][f"{int(round(c * 100))}%"]["empirical_coverage"]  # type: ignore[index]
            for c in nominal_levels
        ]
        ax1.plot(nominal_levels, emp, marker="o", linewidth=2, label=r_label)
    ax1.plot([0.78, 0.97], [0.78, 0.97], linestyle="--", color="black", label="Ideal Calibration")
    ax1.set_title("Conformal Calibration Curve Across Evaluation Regimes")
    ax1.set_xlabel("Nominal Coverage (1 - alpha)")
    ax1.set_ylabel("Empirical Coverage")
    ax1.set_ylim(0.55, 1.02)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8)

    # Plot 2: 90% Stratified Coverage by Liquidity Tier (IID vs Future vs Stress)
    ax2 = axes[1]
    tiers = ["LIQUID", "SEMI_LIQUID", "ILLIQUID", "HIGHLY_ILLIQUID"]
    x = np.arange(len(tiers))
    width = 0.25
    for idx, (r_key, r_label) in enumerate(
        [
            ("iid_test", "IID Test"),
            ("future_time_seen_issuers", "Future Time"),
            ("simulated_stress_periods", "Stress Periods"),
        ]
    ):
        strata = regimes[r_key]["levels"]["90%"]["stratified"]["liquidity_tier"]  # type: ignore[index]
        vals = [strata.get(t, {}).get("empirical_coverage", 0.0) for t in tiers]
        ax2.bar(x + (idx - 1) * width, vals, width=width, label=r_label)
    ax2.axhline(0.90, linestyle="--", color="black", linewidth=1.2, label="90% Target")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Liquid", "Semi-Liq", "Illiquid", "Highly Illiq"], fontsize=8)
    ax2.set_ylim(0.5, 1.05)
    ax2.set_ylabel("Empirical Coverage (90% Nominal)")
    ax2.set_title("90% Interval Coverage by Liquidity Tier")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    cov_plot = out_dir / "calibration_coverage_plot.png"
    fig.savefig(cov_plot, dpi=150)
    plt.close(fig)

    # Plot 3: Average Width & Winkler Interval Score across nominal levels
    fig2, ax3 = plt.subplots(figsize=(7, 4.5))
    levels_str = ["80%", "90%", "95%"]
    widths = [regimes["future_time_seen_issuers"]["levels"][l]["avg_interval_width_bps"] for l in levels_str]  # type: ignore[index]
    scores = [regimes["future_time_seen_issuers"]["levels"][l]["interval_score"] for l in levels_str]  # type: ignore[index]
    x2 = np.arange(len(levels_str))
    ax3.bar(x2 - 0.18, widths, width=0.35, label="Avg Width (bps)")
    ax3.bar(x2 + 0.18, scores, width=0.35, label="Winkler Interval Score")
    ax3.set_xticks(x2)
    ax3.set_xticklabels(levels_str)
    ax3.set_title("Interval Sharpness vs Winkler Score (Future Chronological Test)")
    ax3.set_ylabel("Basis Points")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend()
    plt.tight_layout()
    width_plot = out_dir / "interval_width_vs_error_plot.png"
    fig2.savefig(width_plot, dpi=150)
    plt.close(fig2)

    return [cov_plot, width_plot]


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate BondIQ uncertainty engine.")
    parser.add_argument(
        "--market-csv",
        type=Path,
        default=REPO_ROOT / "data" / "synthetic" / "synthetic_bonds_market.csv",
    )
    parser.add_argument(
        "--ground-truth-csv",
        type=Path,
        default=REPO_ROOT / "data" / "synthetic" / "synthetic_bonds_ground_truth.csv",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "models" / "bondiq-spread-v1.0.0",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "uncertainty",
    )
    parser.add_argument("--n-bootstraps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    trainer = UncertaintyCalibratorTrainer(n_bootstraps=args.n_bootstraps, seed=args.seed)
    res = trainer.train_and_calibrate(
        market_csv_path=args.market_csv,
        ground_truth_csv_path=args.ground_truth_csv,
        model_dir=args.model_dir,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    diag_path = args.output_dir / "calibration_diagnostics.json"
    diag_path.write_text(json.dumps(res.diagnostics, indent=2), encoding="utf-8")
    plots = _generate_calibration_plots(res.diagnostics, args.output_dir)

    print(f"Uncertainty calibration complete (version={res.calibration_version}).")
    print(f"Calibration sample size: {res.diagnostics['calibration_sample_size']} | Quantiles: {res.diagnostics['conformal_quantiles_bps']}")
    for regime_name, regime_data in res.diagnostics["regimes"].items():
        lvl90 = regime_data["levels"]["90%"]
        print(
            f"  {regime_name:<26} | n={regime_data['sample_count']:4d} | MAE={regime_data['mae_bps']:5.2f} "
            f"| 90% Cov={lvl90['empirical_coverage']:.4f} (err={lvl90['coverage_error']:+.4f}) "
            f"| Width={lvl90['avg_interval_width_bps']:6.2f} | Score={lvl90['interval_score']:6.2f}"
        )
    print(f"Diagnostics JSON: {diag_path}")
    for p in plots:
        print(f"Plot saved: {p}")


if __name__ == "__main__":
    main()
