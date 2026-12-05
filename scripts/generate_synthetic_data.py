"""Generate reproducible synthetic bond-market datasets, ground truth, and reports."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas.bond import BondInstrument  # noqa: E402
from app.schemas.common import (  # noqa: E402
    CompoundingFrequency,
    CreditRating,
    DayCountConvention,
    LiquidityTier,
    Seniority,
)
from app.schemas.valuation import ComparableSearchRequest  # noqa: E402
from app.services.synthetic_market import (  # noqa: E402
    SyntheticGeneratorConfig,
    SyntheticMarketGenerator,
    build_synthetic_benchmark_curve,
)
from app.valuation.comparables import ComparableBondEngine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BondIQ synthetic market dataset.")
    parser.add_argument("--observations", type=int, default=10_500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "synthetic",
    )
    args = parser.parse_args()

    generator = SyntheticMarketGenerator(
        SyntheticGeneratorConfig(
            n_observations=args.observations,
            seed=args.seed,
        )
    )
    artifacts = generator.generate()
    paths = generator.save_artifacts(artifacts, args.output_dir)

    # Produce a sample comparable selection report on an illiquid synthetic-style bond
    obs_date = date(2026, 6, 10)
    sample_target = BondInstrument(
        instrument_id="TARGET_ILLIQUID_INR_01",
        issuer_id="ISS_0001",
        issuer_name="Target Illiquid Infra Bond",
        sector="Infrastructure",
        currency="INR",
        issue_date=date(2023, 6, 10),
        maturity_date=date(2029, 6, 10),
        face_value=Decimal("1000.00"),
        coupon_rate=0.088,
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365,
        credit_rating=CreditRating.A_MINUS,
        seniority=Seniority.SENIOR_UNSECURED,
        liquidity_tier=LiquidityTier.ILLIQUID,
    )
    comp_engine = ComparableBondEngine()
    candidates = comp_engine.load_default_candidates(
        as_of_date=obs_date,
        dataset_path=paths["market_csv"],
    )
    sample_report = comp_engine.search(
        ComparableSearchRequest(
            instrument=sample_target,
            valuation_date=obs_date,
            top_k=5,
            benchmark_curve=build_synthetic_benchmark_curve("INR", obs_date),
            candidates=candidates,
        )
    )
    report_path = args.output_dir / "sample_comparable_selection_report.json"
    report_path.write_text(
        json.dumps(sample_report.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )

    print(f"Generated {len(artifacts.market_df)} synthetic observations (seed={args.seed}).")
    for name, path in paths.items():
        print(f"  - {name}: {path}")
    print(f"  - sample_comparable_report: {report_path}")


if __name__ == "__main__":
    main()
