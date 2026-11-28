from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    # Health endpoint returns mode at top-level (no 'data' wrapper)
    assert "mode" in body
    assert body["mode"] in ("demo", "live", "mock")


def test_list_fires():
    r = client.get("/api/fires")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 3
    assert data[0]["confidence"] in ("low", "nominal", "high")


def test_predicted_spread():
    r = client.get("/api/predicted-spread")
    assert r.status_code == 200
    assert all(0 <= z["probability"] <= 1 for z in r.json())


def test_smoke_risk():
    r = client.get("/api/smoke-risk")
    assert r.status_code == 200
    assert len(r.json()) >= 1


def test_list_villages():
    r = client.get("/api/villages")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 3
    assert all("factors" in v for v in data)


def test_get_village_found():
    r = client.get("/api/villages/v3")
    assert r.status_code == 200
    assert r.json()["dangerRating"] == "extreme"


def test_get_village_not_found():
    r = client.get("/api/villages/does-not-exist")
    assert r.status_code == 404


def test_shelters():
    r = client.get("/api/shelters")
    assert r.status_code == 200
    shelters = r.json()
    # Shelter dataset expanded to multi-region (Uttarakhand, J&K, HP, Punjab)
    assert len(shelters) >= 6, f"Expected >= 6 shelters, got {len(shelters)}"
    # All must be reference data with unknown availability and no fabricated capacity
    for s in shelters:
        assert s.get("source") == "reference", f"Shelter {s['id']} missing reference source"
        assert s.get("availability") == "unknown"
        assert s.get("capacity") is None


def test_evacuation_routes():
    r = client.get("/api/evacuation-routes")
    assert r.status_code == 200
    # In DEMO mode: may return sample routes. In LIVE mode: returns [].
    # Both are valid — just check it is a list.
    assert isinstance(r.json(), list)


def test_telemetry():
    r = client.get("/api/telemetry")
    assert r.status_code == 200
    body = r.json()
    # Telemetry must include fire count
    assert "activeFireCount" in body
    assert isinstance(body["activeFireCount"], int)


def test_danger_rating():
    r = client.get("/api/danger-rating")
    assert r.status_code == 200
    assert r.json()["rating"] in ("low", "moderate", "high", "very-high", "extreme")


def test_refresh_requires_api_key():
    r = client.post("/api/refresh")
    assert r.status_code == 401


def test_refresh_with_wrong_key():
    r = client.post("/api/refresh", headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_refresh_with_correct_key():
    from app.security import _request_log
    _request_log.clear()
    r = client.post("/api/refresh", headers={"X-API-Key": "dev-only-change-me"})
    assert r.status_code == 200
    body = r.json()
    # Refresh endpoint indicates action taken
    assert "status" in body
    assert body["status"] in ("mock_mode", "refresh_triggered", "ok")


def test_refresh_rate_limit():
    from app.security import _request_log
    _request_log.clear()  # isolate from any requests made by earlier tests

    headers = {"X-API-Key": "dev-only-change-me"}
    # First 5 should succeed (limit is 5/min), 6th should be rate-limited
    for _ in range(5):
        r = client.post("/api/refresh", headers=headers)
        assert r.status_code == 200
    r = client.post("/api/refresh", headers=headers)
    assert r.status_code == 429
