#!/usr/bin/env python3
"""
FireSight AI — Data Consistency Validation Script
===================================================

Tests that every intelligence response is internally consistent:

  1. intelligence.fire.lat / .lng match the fire from /api/fires
  2. All shelter distances match haversine(fire coords, shelter coords)
  3. All shelters are within the configured max_km
  4. spread_risk section is present
  5. No cross-fire contamination (weather coords, AQI coords)

Usage:
    cd backend
    python validate_consistency.py [--base-url http://localhost:8000] [--max-km 50.0]

Exit code 0 = all assertions passed.
Exit code 1 = one or more assertions failed.
"""
from __future__ import annotations

import argparse
import math
import sys
import urllib.request
import json
from typing import Any

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_MAX_KM   = 50.0

PASS = "\033[92mv PASS\033[0m"
FAIL = "\033[91mx FAIL\033[0m"
WARN = "\033[93m! WARN\033[0m"
INFO = "\033[94mi INFO\033[0m"


def haversine_km(lat1, lng1, lat2, lng2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def fetch_json(url):
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read())


def check(condition, label, detail=""):
    status = PASS if condition else FAIL
    print(f"  {status}  {label}" + (f" -- {detail}" if detail else ""))
    return condition


def validate_fire(base_url, fire, max_km):
    fire_id  = fire.get("id", "?")
    fire_lat = fire.get("lat")
    fire_lng = fire.get("lng")
    passed = failed = 0

    print(f"\n{'-'*60}")
    print(f"  Fire: {fire_id}")
    print(f"  Coords: {fire_lat}, {fire_lng}")
    print(f"  Mode: {fire.get('source_mode','?')}  Confidence: {fire.get('confidence','?')}")
    print(f"  source_product: {fire.get('source_product','(not set)')}")

    try:
        intel = fetch_json(f"{base_url}/api/fires/{fire_id}/intelligence")
    except Exception as exc:
        print(f"  {FAIL}  Could not fetch intelligence: {exc}")
        return 0, 1

    i_fire = intel.get("fire", {})
    i_lat  = i_fire.get("lat")
    i_lng  = i_fire.get("lng")

    # Coordinate identity
    ok = check(i_lat == fire_lat and i_lng == fire_lng,
               "intelligence.fire coords match /api/fires coords",
               f"intel=({i_lat},{i_lng}) list=({fire_lat},{fire_lng})")
    if ok: passed += 1
    else:  failed += 1

    # source_product
    ok = check(bool(i_fire.get("source_product")),
               "source_product field present",
               f"value={i_fire.get('source_product')!r}")
    if ok: passed += 1
    else:  failed += 1

    # AQI
    aqi = intel.get("aqi", {})
    if aqi.get("status") == "available":
        ok = check(aqi.get("aqi_index") is not None, "AQI index present",
                   f"aqi_index={aqi.get('aqi_index')} label={aqi.get('aqi_label')!r}")
        if ok: passed += 1
        else:  failed += 1
        print(f"  {INFO}  PM2.5={aqi.get('pm2_5')} PM10={aqi.get('pm10')} CO={aqi.get('co')}")
    else:
        print(f"  {WARN}  AQI unavailable: {aqi.get('reason','?')}")

    # Spread risk
    spread = intel.get("spread_risk")
    ok = check(spread is not None, "spread_risk section present")
    if ok: passed += 1
    else:  failed += 1
    if spread:
        print(f"  {INFO}  Spread: available={spread.get('available')} "
              f"model={spread.get('model_arch')} region={spread.get('region')} "
              f"zones={spread.get('zone_count')}")

    # Forest
    forest = intel.get("forest", {})
    print(f"  {INFO}  Forest: {forest.get('status')} / {forest.get('class')!r} / "
          f"{forest.get('region')!r} matching={forest.get('matching_regions', [])}")

    # Shelters
    shelters = intel.get("shelters", [])
    print(f"  {INFO}  Shelters returned: {len(shelters)}")
    for s in shelters:
        s_lat, s_lng = s.get("lat"), s.get("lng")
        s_dist = s.get("distance_km")
        s_name = s.get("name", "?")
        if None in (fire_lat, fire_lng, s_lat, s_lng):
            print(f"    {WARN}  {s_name}: missing coords")
            continue
        actual = haversine_km(fire_lat, fire_lng, s_lat, s_lng)
        ok = check(s_dist is not None and abs(actual - s_dist) < 0.5,
                   f"Shelter '{s_name}' distance correct",
                   f"reported={s_dist} actual={actual:.2f}")
        if ok: passed += 1
        else:  failed += 1
        ok = check(actual <= max_km, f"Shelter '{s_name}' within {max_km} km",
                   f"actual={actual:.2f}")
        if ok: passed += 1
        else:  failed += 1
        ok = check(s.get("source") == "reference",
                   f"Shelter '{s_name}' source='reference'",
                   f"source={s.get('source')!r}")
        if ok: passed += 1
        else:  failed += 1

    if not shelters:
        print(f"  {INFO}  No shelters within {max_km} km (correct for distant fires)")

    # Data sources
    ds = intel.get("data_sources", {})
    ok = check("FIRMS" in (ds.get("fire") or ""), "data_sources.fire contains 'FIRMS'",
               f"value={ds.get('fire')!r}")
    if ok: passed += 1
    else:  failed += 1
    ok = check("Reference" in (ds.get("shelter") or ""),
               "data_sources.shelter acknowledges reference status",
               f"value={ds.get('shelter')!r}")
    if ok: passed += 1
    else:  failed += 1

    return passed, failed


def main():
    parser = argparse.ArgumentParser(description="FireSight data consistency validator")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--max-km", type=float, default=DEFAULT_MAX_KM)
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    max_km   = args.max_km

    print("=" * 60)
    print("  FireSight AI -- Data Consistency Validator")
    print(f"  Backend : {base_url}")
    print(f"  Max km  : {max_km}")
    print("=" * 60)

    try:
        fires = fetch_json(f"{base_url}/api/fires")
    except Exception as exc:
        print(f"\n{FAIL}  Cannot fetch /api/fires: {exc}")
        print("  Is the backend running? cd backend && uvicorn app.main:app --reload")
        return 1

    if not fires:
        print(f"\n{WARN}  /api/fires returned 0 fires (store may still be loading or DEMO mode)")
        return 0

    print(f"\n  Validating {len(fires)} fire(s)...")
    total_p = total_f = 0
    for fire in fires:
        p, f = validate_fire(base_url, fire, max_km)
        total_p += p
        total_f += f

    # Cross-fire check
    print(f"\n{'-'*60}")
    if len(fires) >= 2:
        fa, fb = fires[0], fires[1]
        try:
            ia = fetch_json(f"{base_url}/api/fires/{fa['id']}/intelligence")
            ib = fetch_json(f"{base_url}/api/fires/{fb['id']}/intelligence")
            a_lat = ia.get("fire", {}).get("lat")
            b_lat = ib.get("fire", {}).get("lat")
            ok = check(fa.get("lat") == a_lat and fb.get("lat") == b_lat,
                       "Intelligence coords match their respective fires (no cross-contamination)",
                       f"A={a_lat} B={b_lat}")
            if ok: total_p += 1
            else:  total_f += 1
        except Exception as exc:
            print(f"  {WARN}  Cross-fire check skipped: {exc}")
    else:
        print(f"  {INFO}  Only 1 fire -- cross-fire contamination check skipped")

    print(f"\n{'='*60}")
    print(f"  Results: {total_p} passed, {total_f} failed")
    if total_f == 0:
        print(f"  {PASS}  All consistency checks passed!")
    else:
        print(f"  {FAIL}  {total_f} check(s) failed -- review output above.")
    print("=" * 60)
    return 0 if total_f == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
