# BondIQ Deterministic Pricing Conventions & API Reference

## 1. Numeric Precision Boundary (`float64` vs `Decimal`)

- **Internal numerical math (`float64`):** Discount factors, linear zero-rate interpolation, Brent's root-finding (`scipy.optimize.brentq`) for Yield to Maturity (YTM), duration, convexity, and DV01 execute in IEEE-754 `float64`.
- **Monetary settlement (`Decimal`):** Contractual coupon amounts, principal redemption, accrued interest, per-cash-flow present values, dirty price, and clean price are quantized using `Decimal` with `ROUND_HALF_UP` to `0.0001` (4 decimal places).
- **Clean/Dirty Identity:** `clean_price` is computed in `Decimal` as `dirty_price - accrued_interest` so that `clean_price + accrued_interest == dirty_price` holds identically after settlement rounding.

---

## 2. Day-Count & Schedule Conventions

All date arithmetic uses **QuantLib** calendars and day counters (no 30-day month approximations):

| BondIQ Enum | QuantLib Implementation | Typical Use |
|---|---|---|
| `ACT/ACT_ISDA` | `ql.ActualActual(ql.ActualActual.ISDA)` | Sovereign / ISDA swaps |
| `ACT/ACT_ICMA` | `ql.ActualActual(ql.ActualActual.ISMA)` | Fixed-rate government & corporate bonds (with notional reference periods for stubs) |
| `ACT/365` | `ql.Actual365Fixed()` | Indian corporate/G-Sec conventions & money markets |
| `ACT/360` | `ql.Actual360()` | Money market & floating-rate benchmarks |
| `30/360` | `ql.Thirty360(ql.Thirty360.BondBasis)` | US corporate / agency bonds |

- Schedules are generated via `QuantLib.Schedule` with `DateGeneration.Backward`, which automatically handles **front stub periods** when `(maturity_date - issue_date)` is not an integer multiple of the coupon period.
- Supported frequencies: `ANNUAL` (1/yr), `SEMI_ANNUAL` (2/yr), `QUARTERLY` (4/yr), `MONTHLY` (12/yr), and `ZERO` (single redemption cash flow at maturity).

---

## 3. Discounting & Compounding Mathematics

For each contractual future cash flow $CF_i$ occurring at $t_i > 0$ years from `settlement_date`:

$$PV_i = CF_i \times DF(t_i), \qquad \text{Dirty Price} = \sum_i PV_i$$

1. **Flat Yield (`FLAT_YIELD`, compounding frequency $m \in \{1, 2, 4, 12\}$):**
   $$DF(t_i) = \left(1 + \frac{y}{m}\right)^{-m t_i}$$
2. **Continuous Zero Rate (`CONTINUOUS_ZERO`):**
   $$DF(t_i) = e^{-r t_i}$$
3. **Interpolated Benchmark Yield Curve (`YIELD_CURVE`):**
   - Linearly interpolates zero rates across observed tenors $[t_{\min}, t_{\max}]$.
   - Applies explicit compounding (`CONTINUOUS`, `ANNUAL`, `SEMI_ANNUAL`, or `QUARTERLY`) plus optional `spread_bps`.
   - **Extrapolation Policy:** Never extrapolates silently. `RAISE` (default) returns HTTP `422` (`CURVE_EXTRAPOLATION_DENIED`); `FLAT_WITH_WARNING` and `LINEAR_WITH_WARNING` attach explicit warning strings.

### Duration, Convexity & DV01
- **Macaulay Duration:** $D_{\text{Mac}} = \frac{\sum_i t_i PV_i}{\text{Dirty Price}}$
- **Modified Duration:** $D_{\text{Mod}} = -\frac{1}{P}\frac{\partial P}{\partial y}$ (equals $\frac{D_{\text{Mac}}}{1 + y/m}$ for flat periodic yield, or $D_{\text{Mac}}$ for continuous compounding)
- **Convexity:** $C = \frac{1}{P}\frac{\partial^2 P}{\partial y^2}$
- **DV01:** $\text{DV01} = D_{\text{Mod}} \times \text{Dirty Price} \times 10^{-4}$

---

## 4. Sample Request & Response (`POST /api/v1/bonds/price`)

### Sample Request
```json
{
  "instrument": {
    "instrument_id": "SAMPLE_CORP_850_2029",
    "issuer_id": "ISSUER_INFRA_01",
    "issuer_name": "Sample Infra Finance Ltd",
    "face_value": "1000.00",
    "redemption_value": "1000.00",
    "coupon_rate": 0.085,
    "issue_date": "2024-06-15",
    "maturity_date": "2029-06-15",
    "frequency": "SEMI_ANNUAL",
    "day_count": "ACT/365",
    "currency": "INR",
    "credit_rating": "AA-",
    "seniority": "SENIOR_SECURED",
    "business_day_convention": "UNADJUSTED",
    "payment_calendar": "NULL"
  },
  "settlement_date": "2026-12-15",
  "discount_mode": "FLAT_YIELD",
  "flat_yield": 0.085,
  "spread_bps": 0.0
}
```

### Sample Endpoints
- `POST /api/v1/bonds/cashflows` — Returns `CashFlowSchedule` (`accrued_interest`, `cash_flows`, `warnings`).
- `POST /api/v1/bonds/price` — Returns `BondPricingResponse` (`clean_price`, `dirty_price`, `ytm_pct`, `macaulay_duration`, `modified_duration`, `convexity`, `dv01`, `discounted_cash_flows`).
- `POST /api/v1/bonds/sensitivity` — Returns `BondSensitivityResponse` comparing full repricing at `-50, -25, +25, +50` bps against duration and duration+convexity estimates.
