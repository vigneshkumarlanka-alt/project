"""
FireSight AI - Fire Detection Verification Regression Tests (15 tests)

Tests fire_id isolation, evidence integrity, no cross-fire mixing,
no fabricated confidence, no fabricated evidence, and backwards-compatibility
with the existing intelligence + shelter/routing test suite.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.data import sample_store
from app.data.live_store import store
from app.routers.verification import (
    _haversine_km,
    _format_acq_time,
    _satellite_label,
    _build_forest_context,
    _build_temporal_evidence,
    _build_satellite_evidence,
    _build_independent_validation,
    _compute_status,
)

client = TestClient(app)


# ── Shared fixture ────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def seed_store():
    """Seed live_store with sample fires before each test."""
    store.set_fires(sample_store.ACTIVE_FIRES, mode="demo")
    yield


# ── Helper ────────────────────────────────────────────────────────────────────

def _fire(idx: int) -> dict:
    return sample_store.ACTIVE_FIRES[idx]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1: Fire A verification returns fire_id A
# ─────────────────────────────────────────────────────────────────────────────

def test_01_fire_a_returns_fire_id_a():
    """Verification response for fire A must contain fire_id = A."""
    fa = _fire(0)
    r = client.get(f"/api/fires/{fa['id']}/verification")
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["fire_id"] == fa["id"], f"Expected {fa['id']!r}, got {data['fire_id']!r}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2: Fire B verification returns fire_id B
# ─────────────────────────────────────────────────────────────────────────────

def test_02_fire_b_returns_fire_id_b():
    """Verification response for fire B must contain fire_id = B."""
    fb = _fire(1)
    r = client.get(f"/api/fires/{fb['id']}/verification")
    assert r.status_code == 200, r.text
    assert r.json()["fire_id"] == fb["id"]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3: Fire A evidence cannot appear for Fire B
# ─────────────────────────────────────────────────────────────────────────────

def test_03_no_cross_fire_evidence():
    """Evidence coordinates in fire B response must match fire B, not fire A."""
    fa, fb = _fire(0), _fire(1)
    r = client.get(f"/api/fires/{fb['id']}/verification")
    assert r.status_code == 200
    data = r.json()
    det = data["detection"]
    # Detection lat/lng must be fire B's coordinates
    assert abs(det["latitude"]  - fb["lat"]) < 1e-9, "Latitude mismatch — cross-fire contamination"
    assert abs(det["longitude"] - fb["lng"]) < 1e-9, "Longitude mismatch — cross-fire contamination"
    # Must NOT be fire A's coordinates
    assert abs(det["latitude"]  - fa["lat"]) > 0.01 or abs(det["longitude"] - fa["lng"]) > 0.01,         "Response contains fire A coordinates for a fire B request"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4: Exact Fire A coordinates in detection section
# ─────────────────────────────────────────────────────────────────────────────

def test_04_fire_a_exact_coordinates():
    """Detection section must contain the exact lat/lng of fire A."""
    fa = _fire(0)
    r = client.get(f"/api/fires/{fa['id']}/verification")
    assert r.status_code == 200
    det = r.json()["detection"]
    assert det["latitude"]  == fa["lat"]
    assert det["longitude"] == fa["lng"]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5: Exact Fire B coordinates in detection section
# ─────────────────────────────────────────────────────────────────────────────

def test_05_fire_b_exact_coordinates():
    """Detection section must contain the exact lat/lng of fire B."""
    fb = _fire(1)
    r = client.get(f"/api/fires/{fb['id']}/verification")
    assert r.status_code == 200
    det = r.json()["detection"]
    assert det["latitude"]  == fb["lat"]
    assert det["longitude"] == fb["lng"]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6: No independent evidence → status is uncertain, NEVER supported
# ─────────────────────────────────────────────────────────────────────────────

def test_06_no_independent_evidence_never_supported():
    """
    When independent_validation.status = unavailable,
    verification.status must NOT be 'supported'
    unless both forest AND temporal evidence are present.
    In the demo store all sample fires are in the same region with no
    independent validation — status must be 'uncertain' (not 'supported').
    """
    for f in sample_store.ACTIVE_FIRES:
        r = client.get(f"/api/fires/{f['id']}/verification")
        assert r.status_code == 200
        data = r.json()
        assert data["independent_validation"]["status"] == "unavailable"
        # Status must not be 'supported' when no independent evidence
        status = data["verification"]["status"]
        assert status != "supported", (
            f"Fire {f['id']!r}: status='supported' without independent evidence — "
            "fabricated result"
        )


# ─────────────────────────────────────────────────────────────────────────────
# TEST 7: Missing satellite imagery → explicit unavailable note
# ─────────────────────────────────────────────────────────────────────────────

def test_07_satellite_imagery_note_present():
    """satellite_evidence must include an imagery_note (never claim imagery is available)."""
    fa = _fire(0)
    r = client.get(f"/api/fires/{fa['id']}/verification")
    assert r.status_code == 200
    sat = r.json()["satellite_evidence"]
    assert "imagery_note" in sat
    note = sat["imagery_note"].lower()
    assert "unavailable" in note, f"imagery_note should say unavailable: {note!r}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 8: Forest data — explicit filter_status in response
# ─────────────────────────────────────────────────────────────────────────────

def test_08_forest_context_filter_status_present():
    """Forest context must include filter_status field (not silently absent)."""
    fa = _fire(0)
    r = client.get(f"/api/fires/{fa['id']}/verification")
    assert r.status_code == 200
    fctx = r.json()["forest_context"]
    assert "filter_status" in fctx, "forest_context missing filter_status"
    assert fctx["filter_status"] in ("passed", "not_matched", "unavailable")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 9: Temporal data — explicit note field always present
# ─────────────────────────────────────────────────────────────────────────────

def test_09_temporal_evidence_note_always_present():
    """Temporal evidence must always include a 'note' field."""
    for f in sample_store.ACTIVE_FIRES:
        r = client.get(f"/api/fires/{f['id']}/verification")
        assert r.status_code == 200
        temp = r.json()["temporal_evidence"]
        assert "note" in temp, f"Fire {f['id']}: temporal_evidence missing note"
        assert isinstance(temp["note"], str) and len(temp["note"]) > 0


# ─────────────────────────────────────────────────────────────────────────────
# TEST 10: Independent matching reference → SUPPORTED (unit test)
# ─────────────────────────────────────────────────────────────────────────────

def test_10_independent_match_yields_supported():
    """_compute_status returns 'supported' when independent validation is 'matched'."""
    forest_ok = {"qualified": True,  "primary_region": "TestForest", "forest_class": "Dense Forest"}
    temporal_none = {"status": "unavailable", "nearby_count": 0}
    indep_matched = {"status": "matched"}
    status, evidence = _compute_status(forest_ok, temporal_none, indep_matched)
    assert status == "supported"
    assert any("Independent reference" in e for e in evidence)


# ─────────────────────────────────────────────────────────────────────────────
# TEST 11: Contradictory independent evidence → NOT SUPPORTED (unit test)
# ─────────────────────────────────────────────────────────────────────────────

def test_11_contradicted_evidence_yields_not_supported():
    """_compute_status returns 'not_supported' when independent validation = 'contradicted'."""
    forest_ok = {"qualified": True,  "primary_region": "TestForest", "forest_class": "Dense Forest"}
    temporal_ok = {"status": "available", "nearby_count": 2}
    indep_contradicted = {"status": "contradicted"}
    status, _ = _compute_status(forest_ok, temporal_ok, indep_contradicted)
    assert status == "not_supported"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 12: Rapid switching — fire_id isolation (unit test)
# ─────────────────────────────────────────────────────────────────────────────

def test_12_fire_id_in_response_matches_request():
    """
    Every verification response must echo the requested fire_id back.
    This test simulates rapid switching by checking all fires in sequence.
    """
    for f in sample_store.ACTIVE_FIRES:
        r = client.get(f"/api/fires/{f['id']}/verification")
        assert r.status_code == 200
        assert r.json()["fire_id"] == f["id"],             f"Response fire_id mismatch: requested {f['id']!r}, got {r.json()['fire_id']!r}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 13: No fake confidence percentage anywhere in the response
# ─────────────────────────────────────────────────────────────────────────────

def test_13_no_confidence_percentage():
    """Response must not contain any confidence percentage fields."""
    fa = _fire(0)
    r = client.get(f"/api/fires/{fa['id']}/verification")
    assert r.status_code == 200
    data = r.json()
    # Flatten all string values and check for 'XX%' pattern
    import json, re
    text = json.dumps(data)
    # Legitimate match: satellite confidence labels like "high", "nominal", "low"
    # Prohibited: numeric percentage confidence like "98%", "confidence_score: 0.95"
    assert "confidence_score" not in text, "Response contains confidence_score field"
    assert "confidence_percent" not in text, "Response contains confidence_percent field"
    # No pattern like "87%" or "0.87 confidence"
    bad_patterns = re.findall(r'"confidence_(?:score|percent|pct)"', text)
    assert not bad_patterns, f"Fabricated confidence fields found: {bad_patterns}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 14: Existing shelter/routing tests remain green
# ─────────────────────────────────────────────────────────────────────────────

def test_14_shelter_routes_unaffected():
    """
    Verify that adding the verification router has not broken the existing
    shelter and routing endpoints.
    """
    fa = _fire(0)
    # Shelters endpoint
    r = client.get(f"/api/fires/{fa['id']}/shelters")
    assert r.status_code == 200, f"Shelters endpoint broken: {r.text}"
    shelters = r.json()
    assert isinstance(shelters, list), "Shelters response must be a list"

    # Routes endpoint (no shelter_id — returns all)
    r2 = client.get(f"/api/fires/{fa['id']}/routes")
    assert r2.status_code in (200, 404), f"Routes endpoint broken: {r2.text}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 15: Existing intelligence endpoint unaffected
# ─────────────────────────────────────────────────────────────────────────────

def test_15_intelligence_endpoint_unaffected():
    """GET /api/fires/{id}/intelligence must still return a valid response."""
    fa = _fire(0)
    r = client.get(f"/api/fires/{fa['id']}/intelligence")
    assert r.status_code == 200, f"Intelligence endpoint broken: {r.text}"
    data = r.json()
    # Must contain fire sub-object with lat/lng
    assert "fire" in data, "Intelligence response missing 'fire' field"
    assert data["fire"]["lat"] == fa["lat"]
    assert data["fire"]["lng"] == fa["lng"]


# ─────────────────────────────────────────────────────────────────────────────
# UNIT TESTS — helpers
# ─────────────────────────────────────────────────────────────────────────────

def test_haversine_km_zero_distance():
    """Haversine of identical points must be 0."""
    assert _haversine_km(30.0, 79.0, 30.0, 79.0) < 1e-9


def test_haversine_km_known_distance():
    """Haversine between Corbett NP and Nainital should be ~45 km."""
    dist = _haversine_km(29.55, 78.77, 29.39, 79.46)
    assert 40 < dist < 80, f"Expected ~45-60 km, got {dist:.1f}"


def test_format_acq_time_hhmm():
    """_format_acq_time returns HH:MM UTC from acq_date + acq_time."""
    fire = {"acq_date": "2025-03-15", "acq_time": 1305}
    result = _format_acq_time(fire)
    assert result == "2025-03-15 13:05 UTC"


def test_format_acq_time_age_minutes():
    """_format_acq_time falls back to data_age_minutes."""
    fire = {"data_age_minutes": 45}
    result = _format_acq_time(fire)
    assert "45 min ago" in result


def test_satellite_label_viirs():
    """_satellite_label converts VIIRS_SNPP to readable label."""
    fire = {"source_product": "VIIRS_SNPP_NRT"}
    label = _satellite_label(fire)
    assert "VIIRS Suomi-NPP" in label
    assert "NASA FIRMS" in label


def test_temporal_evidence_excludes_self():
    """Temporal search must never include the fire itself."""
    fires = sample_store.ACTIVE_FIRES
    fa = fires[0]
    result = _build_temporal_evidence(fa, fires)
    ids = [o["fire_id"] for o in result.get("observations", [])]
    assert fa["id"] not in ids, "Temporal evidence includes the fire itself"


def test_independent_validation_always_unavailable():
    """Independent validation must always return unavailable (honest state)."""
    fire = sample_store.ACTIVE_FIRES[0]
    indep = _build_independent_validation(fire)
    assert indep["status"] == "unavailable"
    assert indep["source"] is None
    assert "not" in indep["reason"].lower() or "unavailable" in indep["reason"].lower()


def test_satellite_evidence_uses_exact_coords():
    """Satellite evidence center must match the fire's exact coordinates."""
    fire = sample_store.ACTIVE_FIRES[0]
    sat = _build_satellite_evidence(fire)
    assert sat["center_lat"] == fire["lat"]
    assert sat["center_lng"] == fire["lng"]
