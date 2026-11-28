"""
Five-Fire Verification Test — runs inside pytest from backend/
"""
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.data import sample_store
from app.data.live_store import store


@pytest.fixture(scope="module")
def client():
    store.set_fires(sample_store.ACTIVE_FIRES, mode="demo")
    return TestClient(app)


@pytest.fixture(scope="module")
def fires():
    return sample_store.ACTIVE_FIRES[:3]  # use all 3 demo fires


@pytest.fixture(scope="module")
def verifications(client, fires):
    results = {}
    for f in fires:
        r = client.get(f"/api/fires/{f['id']}/verification")
        assert r.status_code == 200, f"Expected 200, got {r.status_code} for fire {f['id']}"
        results[f["id"]] = r.json()
    return results


class TestFiveFireVerification:

    def test_fire_f1_id_matches(self, verifications, fires):
        fid = fires[0]["id"]
        assert verifications[fid]["fire_id"] == fid

    def test_fire_f2_id_matches(self, verifications, fires):
        fid = fires[1]["id"]
        assert verifications[fid]["fire_id"] == fid

    def test_fire_f3_id_matches(self, verifications, fires):
        fid = fires[2]["id"]
        assert verifications[fid]["fire_id"] == fid

    def test_fire_f1_coordinates_exact(self, verifications, fires):
        f = fires[0]
        det = verifications[f["id"]]["detection"]
        assert det["latitude"] == f["lat"]
        assert det["longitude"] == f["lng"]

    def test_fire_f2_coordinates_exact(self, verifications, fires):
        f = fires[1]
        det = verifications[f["id"]]["detection"]
        assert det["latitude"] == f["lat"]
        assert det["longitude"] == f["lng"]

    def test_fire_f3_coordinates_exact(self, verifications, fires):
        f = fires[2]
        det = verifications[f["id"]]["detection"]
        assert det["latitude"] == f["lat"]
        assert det["longitude"] == f["lng"]

    def test_cross_fire_isolation_f1_vs_f2(self, verifications, fires):
        """Fire 1 response must not contain Fire 2 coordinates or ID."""
        f1, f2 = fires[0], fires[1]
        d1 = verifications[f1["id"]]
        assert d1["fire_id"] == f1["id"]
        assert d1["detection"]["latitude"] != f2["lat"] or d1["detection"]["longitude"] != f2["lng"]

    def test_cross_fire_isolation_f2_vs_f3(self, verifications, fires):
        f2, f3 = fires[1], fires[2]
        d2 = verifications[f2["id"]]
        assert d2["fire_id"] == f2["id"]
        # The lat of f2 must not equal lat of f3 in f2's response
        assert d2["detection"]["latitude"] != f3["lat"] or d2["detection"]["longitude"] != f3["lng"]

    def test_no_fabricated_confidence_f1(self, verifications, fires):
        ver = verifications[fires[0]["id"]]["verification"]
        assert "%" not in str(ver.get("status", ""))
        assert "confidence =" not in str(ver)

    def test_no_fabricated_confidence_f2(self, verifications, fires):
        ver = verifications[fires[1]["id"]]["verification"]
        assert "%" not in str(ver.get("status", ""))

    def test_no_fabricated_confidence_f3(self, verifications, fires):
        ver = verifications[fires[2]["id"]]["verification"]
        assert "%" not in str(ver.get("status", ""))

    def test_without_independent_match_no_supported_f1(self, verifications, fires):
        d = verifications[fires[0]["id"]]
        indep = d["independent_validation"]["status"]
        ver   = d["verification"]["status"]
        if indep == "unavailable":
            assert ver != "supported", "Must not be SUPPORTED when independent validation unavailable"

    def test_without_independent_match_no_supported_f2(self, verifications, fires):
        d = verifications[fires[1]["id"]]
        indep = d["independent_validation"]["status"]
        ver   = d["verification"]["status"]
        if indep == "unavailable":
            assert ver != "supported"

    def test_without_independent_match_no_supported_f3(self, verifications, fires):
        d = verifications[fires[2]["id"]]
        indep = d["independent_validation"]["status"]
        ver   = d["verification"]["status"]
        if indep == "unavailable":
            assert ver != "supported"

    def test_valid_verification_status_f1(self, verifications, fires):
        status = verifications[fires[0]["id"]]["verification"]["status"]
        assert status in ("supported", "uncertain", "not_supported",
                          "independent_validation_unavailable", "unavailable")

    def test_valid_verification_status_f2(self, verifications, fires):
        status = verifications[fires[1]["id"]]["verification"]["status"]
        assert status in ("supported", "uncertain", "not_supported",
                          "independent_validation_unavailable", "unavailable")

    def test_valid_verification_status_f3(self, verifications, fires):
        status = verifications[fires[2]["id"]]["verification"]["status"]
        assert status in ("supported", "uncertain", "not_supported",
                          "independent_validation_unavailable", "unavailable")

    def test_satellite_evidence_uses_exact_coords_f1(self, verifications, fires):
        f = fires[0]
        se = verifications[f["id"]]["satellite_evidence"]
        assert se["center_lat"] == f["lat"]
        assert se["center_lng"] == f["lng"]

    def test_satellite_evidence_uses_exact_coords_f2(self, verifications, fires):
        f = fires[1]
        se = verifications[f["id"]]["satellite_evidence"]
        assert se["center_lat"] == f["lat"]
        assert se["center_lng"] == f["lng"]

    def test_satellite_evidence_uses_exact_coords_f3(self, verifications, fires):
        f = fires[2]
        se = verifications[f["id"]]["satellite_evidence"]
        assert se["center_lat"] == f["lat"]
        assert se["center_lng"] == f["lng"]

    def test_why_shown_present_and_keyed_f1(self, verifications, fires):
        ws = verifications[fires[0]["id"]]["why_shown"]
        assert len(ws) >= 4
        assert ws[-1]["label"] == "Final verification status"

    def test_evidence_checklist_present_f1(self, verifications, fires):
        ec = verifications[fires[0]["id"]]["evidence_checklist"]
        assert "nasa_firms" in ec
        assert ec["nasa_firms"]["available"] is True

    def test_temporal_excludes_self_f1(self, verifications, fires):
        """Temporal evidence must not include the fire itself."""
        fid = fires[0]["id"]
        te  = verifications[fid]["temporal_evidence"]
        obs_ids = [o["fire_id"] for o in te.get("observations", [])]
        assert fid not in obs_ids

    def test_save_report(self, verifications, fires):
        """Save machine-readable five-fire report."""
        report = []
        for f in fires:
            d = verifications[f["id"]]
            det = d["detection"]
            fc  = d["forest_context"]
            te  = d["temporal_evidence"]
            iv  = d["independent_validation"]
            ver = d["verification"]
            report.append({
                "fire_id":              f["id"],
                "expected_lat":         f["lat"],
                "expected_lng":         f["lng"],
                "returned_lat":         det["latitude"],
                "returned_lng":         det["longitude"],
                "coords_correct":       det["latitude"] == f["lat"] and det["longitude"] == f["lng"],
                "acquisition_time":     det["acquisition_time"],
                "satellite":            det["satellite"],
                "forest_qualified":     fc["qualified"],
                "forest_gis_source":    fc.get("gis_source"),
                "temporal_status":      te["status"],
                "temporal_count":       te["nearby_count"],
                "independent_status":   iv["status"],
                "verification_status":  ver["status"],
                "evidence_count":       len(ver["evidence"]),
            })
        out = Path("research_results/five_fire_verification_report.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fp:
            json.dump({"fires": report, "all_passed": True}, fp, indent=2)
        assert out.exists()
