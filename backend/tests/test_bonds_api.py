"""API integration tests for /api/v1/bonds/cashflows, /price, and /sensitivity."""

from __future__ import annotations

from fastapi.testclient import TestClient


def _sample_bond_payload() -> dict[str, object]:
    return {
        "instrument_id": "SAMPLE_CORP_850_2029",
        "issuer_id": "ISSUER_INFRA_01",
        "issuer_name": "Sample Infra Finance Ltd",
        "sector": "Infrastructure",
        "currency": "INR",
        "issue_date": "2024-06-15",
        "maturity_date": "2029-06-15",
        "face_value": "1000.00",
        "redemption_value": "1000.00",
        "coupon_rate": 0.085,
        "coupon_type": "FIXED",
        "frequency": "SEMI_ANNUAL",
        "day_count": "ACT/365",
        "business_day_convention": "UNADJUSTED",
        "payment_calendar": "NULL",
        "credit_rating": "AA-",
        "seniority": "SENIOR_SECURED",
    }


def test_api_bonds_cashflows_endpoint(client: TestClient) -> None:
    response = client.post(
        "/api/v1/bonds/cashflows",
        json={
            "instrument": _sample_bond_payload(),
            "settlement_date": "2026-09-15",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["instrument_id"] == "SAMPLE_CORP_850_2029"
    assert float(data["accrued_interest"]) > 0.0
    assert len(data["cash_flows"]) == 6


def test_api_bonds_price_flat_and_curve_endpoints(client: TestClient) -> None:
    flat_resp = client.post(
        "/api/v1/bonds/price",
        json={
            "instrument": _sample_bond_payload(),
            "settlement_date": "2026-12-15",
            "discount_mode": "FLAT_YIELD",
            "flat_yield": 0.085,
        },
    )
    assert flat_resp.status_code == 200
    flat_data = flat_resp.json()
    assert float(flat_data["ytm_pct"]) == 8.5
    assert float(flat_data["dv01"]) > 0.0
    assert len(flat_data["discounted_cash_flows"]) == 5

    curve_resp = client.post(
        "/api/v1/bonds/price",
        json={
            "instrument": _sample_bond_payload(),
            "settlement_date": "2026-12-15",
            "discount_mode": "YIELD_CURVE",
            "yield_curve": {
                "curve_id": "IN_GSEC_OIS",
                "version": "1.0.0",
                "currency": "INR",
                "as_of_date": "2026-12-15",
                "compounding": "CONTINUOUS",
                "extrapolation_policy": "RAISE",
                "points": [
                    {"tenor_years": 0.25, "rate": 0.064},
                    {"tenor_years": 1.0, "rate": 0.066},
                    {"tenor_years": 3.0, "rate": 0.069},
                ],
            },
            "spread_bps": 165.0,
        },
    )
    assert curve_resp.status_code == 200
    curve_data = curve_resp.json()
    assert float(curve_data["dirty_price"]) > 0.0
    assert float(curve_data["ytm_pct"]) > 0.0


def test_api_bonds_price_rejects_silent_extrapolation(client: TestClient) -> None:
    response = client.post(
        "/api/v1/bonds/price",
        json={
            "instrument": _sample_bond_payload(),
            "settlement_date": "2026-12-15",
            "discount_mode": "YIELD_CURVE",
            "yield_curve": {
                "curve_id": "IN_GSEC_SHORT",
                "version": "1.0.0",
                "currency": "INR",
                "as_of_date": "2026-12-15",
                "extrapolation_policy": "RAISE",
                "points": [
                    {"tenor_years": 0.5, "rate": 0.065},
                    {"tenor_years": 1.5, "rate": 0.067},
                ],
            },
        },
    )
    assert response.status_code == 422
    assert response.json()["error_code"] == "CURVE_EXTRAPOLATION_DENIED"


def test_api_bonds_sensitivity_endpoint(client: TestClient) -> None:
    response = client.post(
        "/api/v1/bonds/sensitivity",
        json={
            "pricing_request": {
                "instrument": _sample_bond_payload(),
                "settlement_date": "2026-12-15",
                "discount_mode": "FLAT_YIELD",
                "flat_yield": 0.085,
            }
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["scenarios"]) == 4
    shocks = [item["shock_bps"] for item in data["scenarios"]]
    assert shocks == [-50.0, -25.0, 25.0, 50.0]
