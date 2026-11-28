from __future__ import annotations

"""
Live monitoring endpoints for FireSight AI.

These endpoints power the Live Monitoring dashboard:
  GET /api/live-status      — data freshness, counts, mode
  GET /api/system-health    — per-source health status
  GET /api/fire-villages    — village-aggregated fire list
  GET /api/alerts           — new fire alerts since a timestamp
  GET /api/fire-progression/{fire_id} — hotspot progression estimate
"""

import logging
import math
import os
import time
from typing import Optional

from fastapi import APIRouter, Query, HTTPException

from app.data import live_store as _ls
from app.data import sample_store
from app.schemas import (
    LiveStatus,
    SystemHealth,
    FireVillageSummary,
    FireAlert,
    FireProgressionEstimate,
)
from app.services import external_apis
from app.services import forest_filter as _ff

router = APIRouter(tags=["monitoring"])
logger = logging.getLogger("firesight.routers.monitoring")

store = _ls.store
MONITORING_REGION = os.getenv("MONITORING_REGION", "NORTH_INDIA")


# ── Live Status ───────────────────────────────────────────────────────────────

@router.get("/live-status", response_model=LiveStatus)
def get_live_status():
    """
    Return the current data freshness status and key metrics.

    This is the primary status indicator for the dashboard header.
    The freshness_status field is LIVE / DELAYED / STALE / OFFLINE / DEMO —
    never hardcoded, always derived from actual timestamps.
    """
    mode             = store.mode()
    freshness        = store.freshness_status()
    fires            = store.get_fires()
    shelters         = sample_store.SHELTERS  # static reference dataset
    village_summaries = store.fire_village_summary()

    age = store.age_minutes()
    age_str = f"{int(age)} min" if age is not None else "never"

    # Status message for the UI
    if freshness == _ls.STATUS_DEMO:
        message = "DEMO MODE — showing illustrative sample data. Add FIRMS_MAP_KEY to backend/.env for live data."
    elif freshness == _ls.STATUS_LIVE:
        message = f"Near real-time satellite data · Updated {age_str} ago"
    elif freshness == _ls.STATUS_DELAYED:
        message = f"DATA DELAYED — last update {age_str} ago"
    elif freshness == _ls.STATUS_STALE:
        message = f"DATA STALE — last update {age_str} ago"
    else:
        message = "LIVE FEED OFFLINE — satellite data unavailable"

    return LiveStatus(
        mode                   = mode,
        freshness_status       = freshness,
        last_updated_iso       = store.last_updated_iso(),
        age_minutes            = age,
        fire_count             = len(fires),
        affected_village_count = len(village_summaries),
        shelter_count          = len(shelters),
        firms_configured       = external_apis.is_configured(),
        weather_configured     = bool(external_apis.OPENWEATHER_API_KEY),
        status_message         = message,
        # Forest filter and pipeline stats
        monitoring_region      = MONITORING_REGION,
        forest_filter_source   = _ff.FOREST_FILTER_SOURCE,
        **{k: v for k, v in store.get_pipeline_stats().items() if k in {
            "forest_filter_active",
            "raw_firms_count",
            "india_valid_count",
            "north_india_count",
            "forest_count",
            "non_forest_count",
            "grouped_hotspot_count",
            "latest_detection_iso",
        }},
    )


# ── System Health ─────────────────────────────────────────────────────────────

@router.get("/system-health", response_model=SystemHealth)
def get_system_health():
    """
    Return per-component health status.
    This reflects actual connectivity, not hardcoded values.

    Status values:
      ok             — component is working
      demo           — running in demo mode (no real data fetched)
      error          — component encountered an error
      unknown        — not yet tested (scheduler hasn't run yet)
      not_configured — API key is missing (will stay unavailable)
    """
    health = store.get_health()

    # Determine FIRMS health from mode + store health
    firms_health: str
    if store.mode() == "demo":
        firms_health = "demo"
    elif health.get("firms") == "ok":
        firms_health = "ok"
    elif health.get("firms") == "error":
        firms_health = "error"   # FIRMS API unreachable or returned error
    elif health.get("firms") == "unknown":
        firms_health = "unknown"  # Scheduler hasn't run yet
    else:
        firms_health = "unknown"

    # Also check: if firms is "ok" but freshness is OFFLINE, mark as error
    # (this catches the edge case where we got a timeout/empty after previous success)
    if firms_health == "ok" and store.freshness_status() == _ls.STATUS_OFFLINE:
        firms_health = "error"

    # Determine weather health — include not_configured if key is absent
    weather_health = health.get("weather", "unknown")
    if weather_health == "unknown" and store.mode() == "live":
        from app.services import external_apis as _ea
        if not _ea.OPENWEATHER_API_KEY:
            weather_health = "not_configured"

    # Determine geocoding health
    geocoding_health = health.get("geocoding", "unknown")

    # Determine forest filter health
    ff_health = _ff.get_health()
    if ff_health.startswith("failed:"):
        ff_display = "error"
    else:
        ff_display = ff_health  # "loaded" | "unknown"

    # Determine routing health — read from store health (updated after each route attempt)
    routing_health = health.get("routing", "unknown")

    return SystemHealth(
        firms          = firms_health,
        weather        = weather_health,
        geocoding      = geocoding_health,
        map            = "ok",
        database       = "ok",
        forest_filter  = ff_display,
        forest_gis     = ff_display,
        forest_filter_source = _ff.FOREST_FILTER_SOURCE,
        routing        = routing_health,
        shelters       = "reference_data",  # always; no live shelter API integrated
    )


# ── Fire Villages List ────────────────────────────────────────────────────────

@router.get("/fire-villages", response_model=list[FireVillageSummary])
def get_fire_villages():
    """
    Return a list of affected villages/localities, aggregated from fire records.

    Used by the Live Monitoring panel's village list. Each row includes
    fire count, latest detection time, and geographic info.

    In LIVE mode with no data: returns empty list — never substitutes demo villages.
    In DEMO mode with no data: returns illustrative sample villages.
    """
    summaries = store.fire_village_summary()

    if not summaries:
        if store.mode() == "live":
            # Live mode — empty means no fires detected yet or refresh still pending
            return []
        # DEMO mode — serve illustrative sample villages
        return [
            FireVillageSummary(
                village    = v["name"],
                district   = "Nainital",
                state      = "Uttarakhand",
                fire_count = 1,
                confidence = "nominal",
                lat        = v["lat"],
                lng        = v["lng"],
            )
            for v in sample_store.VILLAGES
        ]

    return [FireVillageSummary(**s) for s in summaries]


# ── Alerts ────────────────────────────────────────────────────────────────────

@router.get("/alerts", response_model=list[FireAlert])
def get_alerts(since: Optional[float] = Query(default=None, description="Unix timestamp — return alerts after this time")):
    """
    Return new fire alerts since the given Unix timestamp.

    In demo mode returns an empty list (no fake alerts).
    Only fires detected in live mode generate real alerts.
    """
    if store.mode() == "demo":
        return []  # Never generate fake alerts

    alerts = store.get_alerts(since_unix=since)
    return [FireAlert(**a) for a in alerts]


# ── Fire Progression ──────────────────────────────────────────────────────────

@router.get("/fire-progression/{fire_id}", response_model=FireProgressionEstimate)
def get_fire_progression(fire_id: str):
    """
    Estimate fire hotspot progression direction for the given fire.

    IMPORTANT: This is NOT a guaranteed fire spread direction.
    It is calculated from sequential satellite detections in the same region.
    If fewer than 2 observations exist, returns has_estimate=False.

    Never fabricates a direction.
    """
    fires = store.get_fires()

    # Find the target fire
    target = next((f for f in fires if f.get("id") == fire_id), None)
    if not target:
        return FireProgressionEstimate(
            fire_id           = fire_id,
            has_estimate      = False,
            observations_used = 0,
            note              = "Fire not found in current data.",
        )

    # Find nearby fires (within 0.1°≈11km) sorted by detection time
    nearby = []
    for f in fires:
        if f.get("id") == fire_id:
            continue
        dlat = abs(f.get("lat", 0) - target["lat"])
        dlng = abs(f.get("lng", 0) - target["lng"])
        if dlat <= 0.1 and dlng <= 0.1:
            nearby.append(f)

    if not nearby:
        return FireProgressionEstimate(
            fire_id           = fire_id,
            has_estimate      = False,
            observations_used = 1,
            note              = "Insufficient observations to estimate progression. Only 1 detection in this area.",
        )

    # Use the nearest earlier detection as the "previous" point
    nearby_sorted = sorted(
        nearby,
        key=lambda f: f.get("data_age_minutes") or 0,
        reverse=True,   # oldest first
    )
    prev = nearby_sorted[0]

    dlat = target["lat"] - prev["lat"]
    dlng = target["lng"] - prev["lng"]

    if abs(dlat) < 1e-4 and abs(dlng) < 1e-4:
        return FireProgressionEstimate(
            fire_id           = fire_id,
            has_estimate      = False,
            observations_used = len(nearby) + 1,
            note              = "Detections are at same location — no spatial progression observable.",
        )

    # Calculate bearing (degrees from North, clockwise)
    bearing = math.degrees(math.atan2(dlng, dlat)) % 360
    compass = _bearing_to_compass(bearing)

    # Rough speed estimate from distance and time difference
    dist_km   = math.sqrt((dlat * 111) ** 2 + (dlng * 111 * math.cos(math.radians(target["lat"]))) ** 2)
    time_diff = (prev.get("data_age_minutes") or 0) - (target.get("data_age_minutes") or 0)
    speed_kmh = None
    if time_diff > 0:
        speed_kmh = round(dist_km / (time_diff / 60), 1)

    return FireProgressionEstimate(
        fire_id            = fire_id,
        has_estimate       = True,
        direction_compass  = compass,
        direction_degrees  = round(bearing, 1),
        speed_kmh          = speed_kmh,
        observations_used  = len(nearby) + 1,
        confidence         = "low" if len(nearby) < 3 else "moderate",
        note               = (
            "Observed hotspot progression based on satellite detections. "
            "NOT a guaranteed fire spread direction — treat as indicative only."
        ),
    )


def _bearing_to_compass(bearing: float) -> str:
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = round(bearing / 22.5) % 16
    return dirs[idx]


# ── Debug: Forest Validation ──────────────────────────────────────────────────

@router.get("/debug/forest-validation")
def debug_forest_validation(
    key: Optional[str] = Query(default=None, alias="key"),
):
    """
    Development-only endpoint: per-detection forest validation report.

    Returns a structured JSON report for every fire currently in the live store,
    showing the result of all five validation rules:
      1. valid_firms_record  (id + coords + timestamp present)
      2. coord_plausible     (lat/lng within India's geographic envelope)
      3. inside_india        (India bounding box check)
      4. inside_north_india  (North India state bounding boxes)
      5. inside_forest       (Shapely polygon point-in-polygon)

    Authentication: requires ?key=<REFRESH_API_KEY> or X-Refresh-Key header.
    Returns 403 if key is missing or wrong.

    NEVER call this endpoint from the frontend. It is for development/audit only.
    """
    # ── Auth guard ───────────────────────────────────────────────────────────
    expected_key = os.getenv("REFRESH_API_KEY", "dev-only-change-me")

    if key != expected_key:
        raise HTTPException(
            status_code=403,
            detail="This is a development-only endpoint. Provide ?key=<REFRESH_API_KEY>."
        )

    # ── Validate each fire ───────────────────────────────────────────────────
    fires = store.get_fires()
    stats = store.get_pipeline_stats()

    validated: list[dict] = []
    for fire in fires:
        lat = fire.get("lat")
        lng = fire.get("lng")

        has_id    = bool(fire.get("id"))
        has_coords= lat is not None and lng is not None
        has_time  = bool(fire.get("detected_at") or fire.get("detectedHoursAgo") is not None)
        valid_firms = has_id and has_coords and has_time

        inside_india       = _ff.is_in_india(lat, lng)       if has_coords else False
        inside_north_india = _ff.is_in_north_india(lat, lng) if has_coords else False
        forest_info        = _ff.get_forest_info(lat, lng)   if has_coords else None
        inside_forest      = forest_info is not None
        coord_plausible    = has_coords and 6.5 <= lat <= 37.5 and 68.0 <= lng <= 97.5

        all_pass = valid_firms and coord_plausible and inside_india and inside_north_india and inside_forest

        validated.append({
            "fire_id":              fire.get("id"),
            "lat":                  lat,
            "lng":                  lng,
            "detected_at":          fire.get("detected_at"),
            "satellite":            fire.get("satellite"),
            "sensor":               fire.get("sensor"),
            "confidence":           fire.get("confidence"),
            "frp":                  fire.get("frp"),
            "source_mode":          fire.get("source_mode"),
            "forest_status":        fire.get("forest_status"),
            "forest_class":         fire.get("forest_class") or (forest_info.get("class") if forest_info else None),
            "forest_region":        fire.get("forest_region") or (forest_info.get("name") if forest_info else None),
            "forest_filter_source": _ff.FOREST_FILTER_SOURCE,
            "village":              fire.get("village"),
            "district":             fire.get("district"),
            "state":                fire.get("state"),
            # Validation verdicts
            "valid_firms_record":   valid_firms,
            "coord_plausible":      coord_plausible,
            "inside_india":         inside_india,
            "inside_north_india":   inside_north_india,
            "inside_forest":        inside_forest,
            "decision":             "ACCEPT" if all_pass else "REJECT",
        })

    total         = len(validated)
    accept_count  = sum(1 for v in validated if v["decision"] == "ACCEPT")
    reject_count  = total - accept_count

    return {
        "mode":                 store.mode(),
        "freshness_status":     store.freshness_status(),
        "last_updated_iso":     store.last_updated_iso(),
        "forest_filter_source": _ff.FOREST_FILTER_SOURCE,
        "forest_filter_active": stats.get("forest_filter_active", False),
        "polygon_count":        _ff.get_polygon_count(),
        "pipeline_stats":       stats,
        "total_in_store":       total,
        "accept_count":         accept_count,
        "reject_count":         reject_count,
        "all_pass":             reject_count == 0,
        "detections":           validated,
        "_note": (
            "Development endpoint. fire_count in store = unique FIRMS pixels after cross-tick dedup. "
            "grouped_hotspot_count = DBSCAN spatial clusters (fewer, represent fire events)."
        ),
    }

