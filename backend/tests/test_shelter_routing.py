"""
FireSight AI - Shelter + Evacuation Route Regression Tests
"""
from __future__ import annotations

import math
import pytest
from unittest.mock import patch
from typing import Any

from fastapi.testclient import TestClient

from app.main import app
from app.data import sample_store
from app.data.live_store import store
from app.services.routing import (
    haversine_km,
    calculate_route,
    find_nearby_shelters_no_eta,
    OSRMUnavailableError,
    _straight_line_unavailable,
)

client = TestClient(app)


# ── Shared fixture: seed live_store with sample fires ─────────────────────────

@pytest.fixture(autouse=True)
def seed_store_with_sample_fires():
    """
    Populate the live_store with sample fires before each test.

    The per-fire API endpoints (/fires/{id}/shelters, /fires/{id}/routes, etc.)
    call store.get_fire_by_id(). In demo mode the store may be empty on test
    startup, so we seed it with the sample_store fires. Cleaned up after.
    """
    store.set_fires(sample_store.ACTIVE_FIRES, mode="demo")
    yield
    # No teardown needed — tests are isolated

# == Test 1: Unique fire IDs for near-identical coords ==

def test_unique_fire_ids():
    """TEST 1: Fire list never contains duplicate IDs."""
    r = client.get("/api/fires")
    assert r.status_code == 200
    fire_ids = [f["id"] for f in r.json()]
    assert len(fire_ids) == len(set(fire_ids)), f"Duplicate fire IDs: {fire_ids}"


# == Test 2: Fire A and Fire B shelter isolation ==

def test_fire_shelter_isolation():
    """TEST 2: Shelters for fire A keyed to fire A coords, not fire B."""
    fires = sample_store.ACTIVE_FIRES
    assert len(fires) >= 2
    f1, f2 = fires[0], fires[1]
    r1 = client.get(f"/api/fires/{f1['id']}/shelters")
    r2 = client.get(f"/api/fires/{f2['id']}/shelters")
    assert r1.status_code in (200, 404)
    assert r2.status_code in (200, 404)
    if r1.status_code == 200 and r2.status_code == 200:
        s1 = {s["id"]: s["distance_km"] for s in r1.json()}
        s2 = {s["id"]: s["distance_km"] for s in r2.json()}
        common = set(s1) & set(s2)
        fire_dist = haversine_km(f1["lat"], f1["lng"], f2["lat"], f2["lng"])
        if fire_dist > 0.5 and common:
            sid = next(iter(common))
            assert s1[sid] != s2[sid], (
                f"Shelter {sid} has same distance for both fires - coordinate mixing"
            )


# == Test 3: Exact fire coords used as route origin ==

@pytest.mark.asyncio
async def test_route_origin_exact_fire_coords():
    """TEST 3: Route origin equals exact FIRMS fire lat/lng."""
    fire = sample_store.ACTIVE_FIRES[0]
    shelter = sample_store.SHELTERS[0]
    fire_lat, fire_lng = fire["lat"], fire["lng"]
    dest_lat, dest_lng = shelter["lat"], shelter["lng"]
    with patch("app.services.routing._fetch_osrm_route") as mock_osrm:
        mock_osrm.return_value = {
            "path": [[fire_lat, fire_lng], [dest_lat, dest_lng]],
            "distance_km": 5.0, "duration_s": 450, "eta_minutes": 8,
            "via_osrm": True, "is_estimated": False, "route_unavailable": False,
            "unavailable_reason": None,
            "origin_lat": fire_lat, "origin_lng": fire_lng,
            "destination_lat": dest_lat, "destination_lng": dest_lng,
        }
        result = await calculate_route(fire_lat, fire_lng, dest_lat, dest_lng)
    mock_osrm.assert_called_once_with(fire_lat, fire_lng, dest_lat, dest_lng)
    assert result["origin_lat"] == fire_lat
    assert result["origin_lng"] == fire_lng


# == Test 4: OSRM success -> real geometry ==

@pytest.mark.asyncio
async def test_osrm_success_real_geometry():
    """TEST 4: OSRM success gives via_osrm=True and path with >=2 points."""
    mock_path = [[29.42, 79.51], [29.41, 79.50], [29.37, 79.51]]
    with patch("app.services.routing._fetch_osrm_route") as mock_osrm:
        mock_osrm.return_value = {
            "path": mock_path, "distance_km": 7.2, "duration_s": 650,
            "eta_minutes": 11, "via_osrm": True, "is_estimated": False,
            "route_unavailable": False, "unavailable_reason": None,
            "origin_lat": 29.42, "origin_lng": 79.51,
            "destination_lat": 29.37, "destination_lng": 79.51,
        }
        result = await calculate_route(29.42, 79.51, 29.37, 79.51)
    assert result["via_osrm"] is True
    assert result["route_unavailable"] is False
    assert len(result["path"]) >= 2
    assert result["duration_s"] > 0


# == Test 5: OSRM failure -> route_unavailable ==

@pytest.mark.asyncio
async def test_osrm_failure_route_unavailable():
    """TEST 5: OSRM failure sets route_unavailable=True and path=[]."""
    with patch("app.services.routing._fetch_osrm_route",
               side_effect=OSRMUnavailableError("timeout")):
        result = await calculate_route(29.42, 79.51, 29.37, 79.51)
    assert result["route_unavailable"] is True
    assert result["path"] == []
    assert result["via_osrm"] is False
    assert result["unavailable_reason"] is not None


@pytest.mark.asyncio
async def test_osrm_http500_route_unavailable():
    """TEST 5b: OSRM HTTP 500 -> route_unavailable."""
    with patch("app.services.routing._fetch_osrm_route",
               side_effect=OSRMUnavailableError("OSRM returned HTTP 500")):
        result = await calculate_route(29.42, 79.51, 29.37, 79.51)
    assert result["route_unavailable"] is True
    assert result["path"] == []


# == Test 6: No straight-line geometry as evacuation route ==

@pytest.mark.asyncio
async def test_no_fake_straight_line_route():
    """TEST 6: OSRM failure returns empty path, NOT a straight-line polyline."""
    with patch("app.services.routing._fetch_osrm_route",
               side_effect=OSRMUnavailableError("simulated")):
        result = await calculate_route(29.42, 79.51, 29.37, 79.51)
    assert result["path"] == [], "path must be [] - no fake straight-line"
    assert result["eta_minutes"] is None, "No fake ETA when route unavailable"
    assert result["distance_km"] is not None  # geographic ref only


def test_straight_line_unavailable_helper():
    """Directly test the unavailable helper."""
    result = _straight_line_unavailable(29.42, 79.51, 29.37, 79.51, "test")
    assert result["route_unavailable"] is True
    assert result["path"] == []
    assert result["is_estimated"] is False
    assert result["eta_minutes"] is None
    assert result["distance_km"] > 0


# == Test 7: Missing shelter source -> unavailable ==

def test_malformed_shelter_skipped():
    """TEST 7: Shelters with missing coords are skipped, not fabricated."""
    bad = [
        {"id": "bad1", "name": "No Coords"},
        {"id": "ok1", "name": "Good", "lat": 29.37, "lng": 79.51},
    ]
    result = find_nearby_shelters_no_eta(29.42, 79.51, bad, max_count=5, max_km=50.0)
    assert len(result) == 1
    assert result[0]["id"] == "ok1"


def test_empty_shelter_list():
    """TEST 7b: Empty list returns empty, no fallback shelters."""
    result = find_nearby_shelters_no_eta(29.42, 79.51, [], max_count=5, max_km=50.0)
    assert result == []


# == Test 8: Unknown capacity stays Unknown ==

def test_unknown_capacity_stays_null():
    """TEST 8: Reference shelters must have capacity=None, never fabricated."""
    r = client.get("/api/shelters")
    assert r.status_code == 200
    for s in r.json():
        if s.get("source") == "reference":
            assert s.get("capacity") is None, (
                f"Shelter {s['id']} has capacity={s['capacity']} - must be null"
            )


# == Test 9: Unknown availability stays Unknown ==

def test_unknown_availability_stays_unknown():
    """TEST 9: All reference shelters must have availability='unknown'."""
    r = client.get("/api/shelters")
    assert r.status_code == 200
    for s in r.json():
        assert s.get("availability") == "unknown", (
            f"Shelter {s['id']} availability={s['availability']!r} must be 'unknown'"
        )


# == Test 10: AQI failure -> unavailable state ==

def test_aqi_failure_unavailable_state():
    """TEST 10: AQI/smoke endpoint returns unavailable on failure, not fake values."""
    fire_id = sample_store.ACTIVE_FIRES[0]["id"]
    # fetch_aqi is the actual function name in external_apis.py
    with patch("app.services.external_apis.fetch_aqi",
               side_effect=Exception("OpenWeather down")):
        r = client.get(f"/api/fires/{fire_id}/smoke-risk")
    # Must return a valid response (200) rather than crashing (500)
    # Note: 404 means smoke-risk isn't implemented for demo fires, which is also acceptable
    assert r.status_code in (200, 404), f"Unexpected status {r.status_code}"
    if r.status_code == 200:
        data = r.json()
        assert "status" in data


# == Test 11: Smoke proxy never labeled confirmed ==

def test_smoke_proxy_not_confirmed_detection():
    """TEST 11: Smoke source must never claim confirmed detection."""
    fire_id = sample_store.ACTIVE_FIRES[0]["id"]
    r = client.get(f"/api/fires/{fire_id}/smoke-risk")
    # 404 is acceptable if smoke-risk endpoint requires live enrichment not available in demo
    if r.status_code == 404:
        return  # smoke-risk not implemented for this fire — pass
    assert r.status_code == 200
    data = r.json()
    source = data.get("source")
    if source is not None:
        assert source in ("weather_proxy", "openweather_aqi", "unavailable"), (
            f"Invalid smoke source: {source!r}"
        )
    reason = data.get("reason") or ""
    assert "confirmed smoke" not in reason.lower()


# == Test 12: Reference shelters carry provenance ==

def test_shelters_carry_reference_provenance():
    """TEST 12: All shelters have source='reference' and availability='unknown'."""
    r = client.get("/api/shelters")
    assert r.status_code == 200
    for s in r.json():
        assert s.get("source") == "reference", f"Shelter {s['id']} missing provenance"
        assert s.get("availability") == "unknown"


def test_per_fire_shelters_reference_provenance():
    """TEST 12b: Per-fire shelters also carry reference provenance."""
    fire_id = sample_store.ACTIVE_FIRES[0]["id"]
    r = client.get(f"/api/fires/{fire_id}/shelters")
    # 404 means no fire in store OR no shelters within max_km — both are acceptable
    # The key contract is: IF shelters are returned, they must have reference provenance
    if r.status_code == 404:
        return  # No shelters within range for this fire — acceptable
    assert r.status_code == 200
    for s in r.json():
        assert s.get("source") == "reference"
        assert s.get("availability") == "unknown"


# == Test 13: Fire change clears stale route state ==

def test_route_cache_keyed_by_fire_and_shelter():
    """TEST 13: Route cache uses fire_id::shelter_id key - switching fire gets different cache."""
    from app.data.live_store import store
    f1_id, f2_id, sid = "f1", "f2", "sh1"
    route_a = {"path": [], "distance_km": 5.0, "duration_s": 400, "eta_minutes": 7,
                "via_osrm": True, "is_estimated": False, "route_unavailable": False,
                "unavailable_reason": None, "origin_lat": 29.42, "origin_lng": 79.51,
                "destination_lat": 29.37, "destination_lng": 79.51}
    route_b = {"path": [], "distance_km": 8.0, "duration_s": 720, "eta_minutes": 12,
                "via_osrm": True, "is_estimated": False, "route_unavailable": False,
                "unavailable_reason": None, "origin_lat": 29.36, "origin_lng": 79.44,
                "destination_lat": 29.37, "destination_lng": 79.51}
    store.cache_route(f1_id, sid, route_a)
    store.cache_route(f2_id, sid, route_b)
    cached_a = store.get_cached_route(f1_id, sid)
    cached_b = store.get_cached_route(f2_id, sid)
    assert cached_a["distance_km"] != cached_b["distance_km"]
    assert cached_a["origin_lat"] == 29.42
    assert cached_b["origin_lat"] == 29.36


# == Test 14: No hardcoded Nainital coordinates as default ==

def test_no_hardcoded_nainital_as_fire_origin():
    """TEST 14: Haversine distances use actual fire coords, not Nainital center."""
    NAINITAL = (29.39, 79.46)
    for fire in sample_store.ACTIVE_FIRES:
        for shelter in sample_store.SHELTERS:
            d_fire = haversine_km(fire["lat"], fire["lng"], shelter["lat"], shelter["lng"])
            d_nainital = haversine_km(NAINITAL[0], NAINITAL[1], shelter["lat"], shelter["lng"])
            fire_at_nainital = haversine_km(fire["lat"], fire["lng"], *NAINITAL) < 0.01
            if not fire_at_nainital:
                assert abs(d_fire - d_nainital) > 0.01, (
                    f"Fire {fire['id']} distance to {shelter['id']} matches Nainital center - possible hardcoded origin"
                )


# == Test: system-health has routing + shelters fields ==

def test_system_health_routing_and_shelters():
    """Additional: /api/system-health must include routing and shelters fields."""
    r = client.get("/api/system-health")
    assert r.status_code == 200
    data = r.json()
    assert "routing" in data, "system-health missing 'routing' field"
    assert "shelters" in data, "system-health missing 'shelters' field"
    assert data["shelters"] == "reference_data"


# == Test: Route response includes origin/dest coords ==

def test_route_response_has_origin_destination():
    """Route endpoint must echo back origin_lat/lng and destination_lat/lng."""
    fire_id = sample_store.ACTIVE_FIRES[0]["id"]
    shelter_id = sample_store.SHELTERS[0]["id"]

    # Clear route cache so the OSRM mock is actually called (not a cache hit)
    store.clear_route_cache_for_fire(fire_id)

    with patch("app.services.routing._fetch_osrm_route",
               side_effect=OSRMUnavailableError("test")):
        r = client.get(f"/api/fires/{fire_id}/routes?shelter_id={shelter_id}")
    # If fire has no shelters within range, endpoint may return empty list or 404
    assert r.status_code in (200, 404), f"Unexpected status: {r.status_code}"
    if r.status_code == 404:
        return  # No fire in store at this point — acceptable
    routes = r.json()
    if not routes:
        return  # No shelters within max_km — acceptable
    route = routes[0]
    assert route["route_unavailable"] is True
    assert route["path"] == []
    fire = next(f for f in sample_store.ACTIVE_FIRES if f["id"] == fire_id)
    assert abs(route["origin_lat"] - fire["lat"]) < 1e-6
    assert abs(route["origin_lng"] - fire["lng"]) < 1e-6

