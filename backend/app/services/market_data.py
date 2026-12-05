"""Module 1: Market Data Engine & Yield Curve Abstraction."""

from __future__ import annotations

import math
from datetime import date

import numpy as np

from app.core.exceptions import CurveExtrapolationError, MissingMarketDataError
from app.schemas.common import CurveCompounding, ExtrapolationPolicy
from app.schemas.market import MarketSnapshot, YieldCurve
from app.valuation.conventions import periods_per_year


class YieldCurveModel:
    """Deterministic zero-rate curve supporting linear interpolation and explicit extrapolation."""

    def __init__(self, curve: YieldCurve) -> None:
        self.curve = curve
        self._tenors = np.array([pt.tenor_years for pt in curve.points], dtype=np.float64)
        self._rates = np.array([pt.rate for pt in curve.points], dtype=np.float64)

        if not np.all(np.isfinite(self._tenors)) or not np.all(np.isfinite(self._rates)):
            raise MissingMarketDataError("Yield curve contains non-finite tenors or rates.")

    @property
    def min_tenor(self) -> float:
        return float(self._tenors[0])

    @property
    def max_tenor(self) -> float:
        return float(self._tenors[-1])

    def rate_at(
        self,
        tenor_years: float,
        *,
        extrapolation_override: ExtrapolationPolicy | None = None,
    ) -> tuple[float, str | None]:
        """Interpolate zero rate at tenor_years; never silently extrapolate outside bounds."""
        if tenor_years <= 0.0:
            raise MissingMarketDataError(
                "Tenor must be strictly positive for yield curve lookup.",
                details={"tenor_years": tenor_years},
            )

        policy = extrapolation_override or self.curve.extrapolation_policy
        warning: str | None = None

        if tenor_years < self.min_tenor or tenor_years > self.max_tenor:
            bound_desc = (
                f"tenor {tenor_years:.6f}y is outside supported curve range "
                f"[{self.min_tenor:.4f}y, {self.max_tenor:.4f}y] for curve {self.curve.curve_id}"
            )
            if policy == ExtrapolationPolicy.RAISE:
                raise CurveExtrapolationError(
                    f"Curve extrapolation disallowed: {bound_desc}.",
                    details={
                        "curve_id": self.curve.curve_id,
                        "curve_version": self.curve.version,
                        "tenor_years": tenor_years,
                        "min_tenor": self.min_tenor,
                        "max_tenor": self.max_tenor,
                    },
                )
            if policy == ExtrapolationPolicy.FLAT_WITH_WARNING:
                clamped = self._rates[0] if tenor_years < self.min_tenor else self._rates[-1]
                warning = f"Flat extrapolation applied: {bound_desc}."
                return float(clamped), warning

            if policy == ExtrapolationPolicy.LINEAR_WITH_WARNING:
                if tenor_years < self.min_tenor:
                    slope = (self._rates[1] - self._rates[0]) / (self._tenors[1] - self._tenors[0])
                    extrapolated = self._rates[0] + slope * (tenor_years - self._tenors[0])
                else:
                    slope = (self._rates[-1] - self._rates[-2]) / (
                        self._tenors[-1] - self._tenors[-2]
                    )
                    extrapolated = self._rates[-1] + slope * (tenor_years - self._tenors[-1])
                warning = f"Linear extrapolation applied: {bound_desc}."
                return float(extrapolated), warning

        interpolated = float(np.interp(tenor_years, self._tenors, self._rates))
        return interpolated, warning

    def discount_factor(
        self,
        tenor_years: float,
        *,
        spread_bps: float = 0.0,
        extrapolation_override: ExtrapolationPolicy | None = None,
    ) -> tuple[float, float, str | None]:
        """Return (discount_factor, effective_rate, optional_warning) at tenor_years."""
        base_rate, warning = self.rate_at(
            tenor_years, extrapolation_override=extrapolation_override
        )
        effective_rate = base_rate + (spread_bps / 10_000.0)
        df = compute_discount_factor(
            rate=effective_rate,
            tenor_years=tenor_years,
            compounding=self.curve.compounding,
        )
        return df, effective_rate, warning


def compute_discount_factor(
    rate: float,
    tenor_years: float,
    compounding: CurveCompounding | str,
    periods: int | None = None,
) -> float:
    """Compute positive discount factor DF(t) under explicit compounding convention."""
    if tenor_years < 0.0:
        raise ValueError("tenor_years must be non-negative")
    if tenor_years == 0.0:
        return 1.0

    if compounding == CurveCompounding.CONTINUOUS or periods is None:
        return math.exp(-rate * tenor_years)

    if 1.0 + (rate / periods) <= 0.0:
        raise ValueError(
            f"Invalid periodic rate {rate} for {periods} periods/year (1 + r/m <= 0)"
        )
    return (1.0 + rate / periods) ** (-periods * tenor_years)


class MarketDataEngine:
    """Versioned store and validator for benchmark yield curves and market snapshots."""

    def __init__(self) -> None:
        self._curves: dict[tuple[str, date, str], YieldCurve] = {}
        self._snapshots: dict[str, MarketSnapshot] = {}

    def register_curve(self, curve: YieldCurve) -> None:
        """Register a versioned benchmark yield curve."""
        key = (curve.currency.upper(), curve.as_of_date, curve.version)
        self._curves[key] = curve

    def register_snapshot(self, snapshot: MarketSnapshot) -> None:
        """Register an immutable market snapshot and its benchmark curve."""
        self._snapshots[snapshot.snapshot_id] = snapshot
        self.register_curve(snapshot.benchmark_curve)

    def get_benchmark_curve(
        self,
        currency: str,
        as_of_date: date,
        version: str = "1.0.0",
    ) -> YieldCurve:
        """Fetch benchmark yield curve or fail explicitly if missing."""
        key = (currency.upper(), as_of_date, version)
        if key not in self._curves:
            raise MissingMarketDataError(
                f"No benchmark yield curve registered for {currency.upper()} on {as_of_date.isoformat()} (v{version}).",
                details={"currency": currency, "as_of_date": as_of_date.isoformat(), "version": version},
            )
        return self._curves[key]

    def get_market_snapshot(self, snapshot_id: str) -> MarketSnapshot:
        """Load an immutable market snapshot by identifier or fail explicitly."""
        if snapshot_id not in self._snapshots:
            raise MissingMarketDataError(
                f"Market snapshot '{snapshot_id}' was not found.",
                details={"snapshot_id": snapshot_id},
            )
        return self._snapshots[snapshot_id]

    @staticmethod
    def build_curve_model(curve: YieldCurve) -> YieldCurveModel:
        """Wrap a validated YieldCurve schema in a deterministic YieldCurveModel."""
        return YieldCurveModel(curve)
