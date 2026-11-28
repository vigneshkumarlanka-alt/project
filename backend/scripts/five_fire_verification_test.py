"""
Five-Fire Verification Test Script
===================================
Tests the verification endpoint against 5 sample FIRMS fires.
Records each result independently, verifies fire_id isolation,
coordinate accuracy, and that no cross-fire evidence occurs.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient
from app.main import app
from app.data import sample_store
from app.data.live_store import store

# Seed demo fires
store.set_fires(sample_store.ACTIVE_FIRES, mode="demo")
client = TestClient(app)

fires = sample_store.ACTIVE_FIRES
print("=" * 70)
print("FIVE-FIRE VERIFICATION TEST")
print("=" * 70)

results = []
all_passed = True

for i, f in enumerate(fires[:5]):
    fid = f["id"]
    r = client.get(f"/api/fires/{fid}/verification")

    result = {
        "fire_number": i + 1,
        "fire_id": fid,
        "expected_lat": f["lat"],
        "expected_lng": f["lng"],
    }

    if r.status_code != 200:
        print(f"\nFIRE {i+1} [{fid}]: HTTP ERROR {r.status_code}")
        result["status"] = "HTTP_ERROR"
        result["http_status"] = r.status_code
        results.append(result)
        all_passed = False
        continue

    d = r.json()
    det = d["detection"]
    fc  = d["forest_context"]
    te  = d["temporal_evidence"]
    iv  = d["independent_validation"]
    ver = d["verification"]
    ec  = d["evidence_checklist"]

    # Checks
    fire_id_match   = d["fire_id"] == fid
    lat_match       = det["latitude"] == f["lat"]
    lng_match       = det["longitude"] == f["lng"]
    no_confidence   = "confidence =" not in str(ver) and "98%" not in str(ver)
    valid_status    = ver["status"] in ("supported", "uncertain", "not_supported",
                                        "independent_validation_unavailable", "unavailable")
    indep_status    = iv["status"]
    # If no independent match, must NOT be "supported"
    no_fabrication  = not (indep_status == "unavailable" and ver["status"] == "supported")

    checks_passed = all([fire_id_match, lat_match, lng_match, no_confidence,
                         valid_status, no_fabrication])
    if not checks_passed:
        all_passed = False

    result.update({
        "fire_id_returned":     d["fire_id"],
        "fire_id_match":        fire_id_match,
        "coordinates": {
            "lat_returned":     det["latitude"],
            "lng_returned":     det["longitude"],
            "lat_match":        lat_match,
            "lng_match":        lng_match,
        },
        "acquisition_time":     det["acquisition_time"],
        "satellite":            det["satellite"],
        "forest": {
            "qualified":        fc["qualified"],
            "gis_source":       fc.get("gis_source"),
            "filter_status":    fc.get("filter_status"),
        },
        "temporal": {
            "status":           te["status"],
            "nearby_count":     te["nearby_count"],
        },
        "independent_validation": {
            "status":           iv["status"],
        },
        "verification_status":  ver["status"],
        "evidence_count":       len(ver["evidence"]),
        "evidence_checklist": {
            "firms":            ec["nasa_firms"]["available"],
            "forest":           ec["forest_qualification"]["available"],
            "temporal":         ec["temporal_evidence"]["available"],
            "independent":      ec["independent_reference"]["available"],
            "ground":           ec["ground_observation"]["available"],
        },
        "checks": {
            "fire_id_correct":  fire_id_match,
            "coords_correct":   lat_match and lng_match,
            "no_fake_confidence": no_confidence,
            "valid_status":     valid_status,
            "no_fabrication":   no_fabrication,
            "all_passed":       checks_passed,
        },
    })
    results.append(result)

    status_icon = "PASS" if checks_passed else "FAIL"
    print(f"\n[{status_icon}] FIRE {i+1}: {fid}")
    print(f"  fire_id match     : {fire_id_match}")
    print(f"  coords            : lat={det['latitude']} lng={det['longitude']}")
    print(f"  coords match      : lat={lat_match} lng={lng_match}")
    print(f"  acq_time          : {det['acquisition_time']}")
    print(f"  satellite         : {det['satellite']}")
    print(f"  forest_qualified  : {fc['qualified']}")
    print(f"  temporal_status   : {te['status']} ({te['nearby_count']} detections)")
    print(f"  indep_validation  : {iv['status']}")
    print(f"  verification      : {ver['status']}")
    print(f"  no_fake_confidence: {no_confidence}")
    print(f"  no_fabrication    : {no_fabrication}")

# Cross-fire isolation test
print("\n" + "=" * 70)
print("CROSS-FIRE ISOLATION TEST")
print("=" * 70)
if len(fires) >= 2:
    fa, fb = fires[0], fires[1]
    ra = client.get(f"/api/fires/{fa['id']}/verification").json()
    rb = client.get(f"/api/fires/{fb['id']}/verification").json()
    isolated = (ra["fire_id"] == fa["id"] and
                rb["fire_id"] == fb["id"] and
                ra["detection"]["latitude"] == fa["lat"] and
                rb["detection"]["latitude"] == fb["lat"])
    print(f"  Fire A id={fa['id']}: returned fire_id={ra['fire_id']}, "
          f"lat={ra['detection']['latitude']} (expected {fa['lat']})")
    print(f"  Fire B id={fb['id']}: returned fire_id={rb['fire_id']}, "
          f"lat={rb['detection']['latitude']} (expected {fb['lat']})")
    print(f"  Cross-fire isolation: {'PASS' if isolated else 'FAIL'}")
    if not isolated:
        all_passed = False

print("\n" + "=" * 70)
print(f"OVERALL: {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
print("=" * 70)

# Save report
report = {
    "test_name": "Five-Fire Verification Test",
    "total_fires_tested": len(results),
    "all_passed": all_passed,
    "fires": results,
}
out_path = Path("research_results/five_fire_verification_report.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(report, f, indent=2)
print(f"\nReport saved: {out_path}")
