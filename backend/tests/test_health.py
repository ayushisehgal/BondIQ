"""Tests for health check, root endpoint, and architectural module registry."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_root_endpoint_returns_service_metadata(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "BondIQ"
    assert payload["health"] == "/api/v1/health"


def test_health_endpoint_reports_all_ten_modules(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "BondIQ"
    assert len(payload["modules"]) == 10
    module_ids = [mod["module_id"] for mod in payload["modules"]]
    assert module_ids == list(range(1, 11))
    assert any(dep["name"] == "postgresql" for dep in payload["dependencies"])


def test_modules_endpoint_lists_registry(client: TestClient) -> None:
    response = client.get("/api/v1/modules")
    assert response.status_code == 200
    modules = response.json()
    assert len(modules) == 10
    assert modules[8]["name"] == "REST API Layer"
    assert modules[8]["status"] == "ready"
