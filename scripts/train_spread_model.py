"""Train, evaluate, explain, and version BondIQ ML spread models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.trainer import SpreadModelTrainer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BondIQ ML spread models.")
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
        "--artifacts-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "models",
    )
    parser.add_argument("--model-version", type=str, default="bondiq-spread-v1.0.0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    trainer = SpreadModelTrainer(seed=args.seed)
    result = trainer.train_and_evaluate(
        market_csv_path=args.market_csv,
        ground_truth_csv_path=args.ground_truth_csv,
        artifacts_root=args.artifacts_dir,
        model_version=args.model_version,
    )

    print(f"Trained and saved model version: {result.model_version}")
    print(f"Artifact directory: {result.artifact_dir}")
    for exp_name, exp in result.metadata["experiments"].items():
        print(f"\n=== Experiment: {exp_name} (Selected: {exp['selected_model']}) ===")
        for model_name, splits in exp["models"].items():
            val = splits["validation"]
            seen = splits["test_seen_issuers"]
            unseen = splits["test_unseen_issuers"]
            print(
                f"  {model_name:<20} | Val RMSE={val['rmse_bps']:7.2f} MAE={val['mae_bps']:6.2f} R2={val['r2']:6.4f} "
                f"| TestSeen RMSE={seen['rmse_bps']:7.2f} | UnseenIssuer RMSE={unseen['rmse_bps']:7.2f}"
            )

    summary_path = result.artifact_dir / "experiment_summary.json"
    summary_path.write_text(json.dumps(result.metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
