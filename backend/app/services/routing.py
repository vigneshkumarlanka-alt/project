from __future__ import annotations

"""
Routing service for FireSight AI.

Calculates evacuation routes from a fire location to nearby shelters.

Primary: OSRM Demo Server (router.project-osrm.org) — real road-based routing,
         no API key required (public service; rate-limit respectfully).

Fallback: When OSRM is unreachable — route_unavailable=True is returned.
          A straight-line Haversine distance is still computed for the
          *distance_km* field only (clearly flagged as geographic, not road).
          No path geometry is returned on failure — the frontend must NOT
          draw a substitute line.

Never draws a fake route and claims it is accurate.
Never blocks when unavailable — returns route_unavailable with a reason.
"""

import asyncio
import logging
import math
from typing import Any

import httpx

logger = logging.getLogger("firesight.routing")

OSRM_BASE = "https://router.project-osrm.org/route/v1/driving"
OSRM_TIMEOUT = 12.0  # seconds — public server can be slow


# ── Haversine helpers ─────────────────────────────────────────────────────────

def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Straight-line geographic distance between two points in kilometres (WGS-84).

    This is NOT a road distance. It must never be labeled as such.
    """
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def eta_minutes(distance_km: float, speed_kmh: float = 40.0) -> int:
    """Rough ETA assuming given average speed (default 40 km/h for mountain roads).

    This is a Haversine-based arithmetic estimate and must NOT be presented
    as an actual road travel time. Use OSRM route duration_s for real ETAs.
    """
    return max(1, round((distance_km / speed_kmh) * 60))


# ── OSRM route fetch ──────────────────────────────────────────────────────────

async def _fetch_osrm_route(
    origin_lat: float, origin_lng: float,
    dest_lat: float, dest_lng: float,
) -> dict[str, Any]:
    """
    Call OSRM and return a decoded route dict.

    Returns:
        {
            "path": [[lat, lng], ...],        # polyline points (Leaflet format)
            "distance_km": float,             # road distance from OSRM
            "duration_s": int,                # road travel time from OSRM (seconds)
            "eta_minutes": int,               # duration_s / 60 (rounded)
            "via_osrm": True,
            "is_estimated": False,
            "route_unavailable": False,
            "origin_lat": float,              # echo back for validation
            "origin_lng": float,
            "destination_lat": float,
            "destination_lng": float,
        }

    Raises OSRMUnavailableError on any failure.
    """
    # OSRM expects: /route/v1/driving/{lng},{lat};{lng},{lat}
    coords = f"{origin_lng},{origin_lat};{dest_lng},{dest_lat}"
    url = f"{OSRM_BASE}/{coords}"
    params = {
        "overview": "full",
        "geometries": "geojson",
        "steps": "false",
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url, params=params, timeout=OSRM_TIMEOUT)
    except httpx.TimeoutException:
        raise OSRMUnavailableError("OSRM request timed out")
    except Exception as exc:
        raise OSRMUnavailableError(f"OSRM network error: {exc}") from exc

    if response.status_code != 200:
        raise OSRMUnavailableError(f"OSRM returned HTTP {response.status_code}")

    data = response.json()
    if data.get("code") != "Ok":
        raise OSRMUnavailableError(f"OSRM code={data.get('code')}: {data.get('message', 'unknown')}")

    route = data["routes"][0]
    geometry = route["geometry"]["coordinates"]  # [[lng, lat], ...]

    # Convert to [[lat, lng], ...] for Leaflet
    path = [[pt[1], pt[0]] for pt in geometry]

    distance_m = route.get("distance", 0)
    distance_km = round(distance_m / 1000, 2)
    duration_s = int(round(route.get("duration", 0)))
    eta_min = max(1, round(duration_s / 60))

    return {
        "path": path,
        "distance_km": distance_km,
        "duration_s": duration_s,
        "eta_minutes": eta_min,
        "via_osrm": True,
        "is_estimated": False,
        "route_unavailable": False,
        "unavailable_reason": None,
        "origin_lat": origin_lat,
        "origin_lng": origin_lng,
        "destination_lat": dest_lat,
        "destination_lng": dest_lng,
    }


class OSRMUnavailableError(Exception):
    """OSRM route could not be calculated."""


# ── Straight-line fallback — distance ONLY, no path geometry ─────────────────

def _straight_line_unavailable(
    origin_lat: float, origin_lng: float,
    dest_lat: float, dest_lng: float,
    reason: str,
) -> dict[str, Any]:
    """
    Return a route_unavailable dict when OSRM is unreachable.

    IMPORTANT: This sets route_unavailable=True and path=[].
    The frontend MUST NOT draw any line for this response.

    distance_km here is a Haversine geographic straight-line distance —
    it is included only so the UI can show "geographic distance: X.X km"
    as a fallback label. It must NEVER be presented as road distance.
    """
    dist = haversine_km(origin_lat, origin_lng, dest_lat, dest_lng)
    return {
        "path": [],             # empty — do NOT draw any route line
        "distance_km": round(dist, 2),   # geographic straight-line only
        "duration_s": None,
        "eta_minutes": None,    # no ETA — we have no road data
        "via_osrm": False,
        "is_estimated": False,
        "route_unavailable": True,
        "unavailable_reason": reason,
        "origin_lat": origin_lat,
        "origin_lng": origin_lng,
        "destination_lat": dest_lat,
        "destination_lng": dest_lng,
    }


# ── Public API ────────────────────────────────────────────────────────────────

async def calculate_route(
    origin_lat: float, origin_lng: float,
    dest_lat: float, dest_lng: float,
) -> dict[str, Any]:
    """
    Calculate an evacuation route between two coordinates.

    1. Tries OSRM (real road routing).
    2. If OSRM fails for ANY reason: returns route_unavailable=True with
       a geographic distance_km (Haversine) for reference.
       path=[] — the frontend must NOT render a substitute line.

    Returns a dict suitable for JSON serialisation with fields:
        path, distance_km, duration_s, eta_minutes, via_osrm, is_estimated,
        route_unavailable, unavailable_reason,
        origin_lat, origin_lng, destination_lat, destination_lng
    """
    try:
        route = await _fetch_osrm_route(origin_lat, origin_lng, dest_lat, dest_lng)
        logger.debug(
            "OSRM route: %s,%s → %s,%s → %.1f km %d min",
            origin_lat, origin_lng, dest_lat, dest_lng,
            route["distance_km"], route["eta_minutes"],
        )
        return route
    except OSRMUnavailableError as exc:
        logger.warning("OSRM unavailable: %s — returning route_unavailable (no fake line)", exc)
        return _straight_line_unavailable(
            origin_lat, origin_lng, dest_lat, dest_lng,
            reason=f"Routing service unavailable: {exc}",
        )
    except Exception as exc:
        logger.error("Routing error: %s", exc)
        return _straight_line_unavailable(
            origin_lat, origin_lng, dest_lat, dest_lng,
            reason=f"Route calculation failed: {exc}",
        )


def find_nearby_shelters(
    fire_lat: float, fire_lng: float,
    shelters: list[dict[Any, Any]],
    max_count: int = 5,
    max_km: float = 50.0,
) -> list[dict[Any, Any]]:
    """
    Return shelters sorted by straight-line distance from the fire.

    Args:
        fire_lat/lng: exact FIRMS fire coordinates
        shelters: list of shelter dicts with lat, lng fields
        max_count: maximum number of shelters to return
        max_km: exclude shelters farther than this

    Returns list of shelter dicts with added distance_km and eta_minutes fields.
    Note: eta_minutes is a rough arithmetic estimate (distance / 40 km/h) —
    use OSRM routes for accurate road ETAs.
    """
    enriched = []
    for s in shelters:
        try:
            dist = haversine_km(fire_lat, fire_lng, s["lat"], s["lng"])
            if dist <= max_km:
                enriched.append({
                    **s,
                    "distance_km": round(dist, 2),
                    "eta_minutes": eta_minutes(dist),
                })
        except (KeyError, TypeError):
            continue

    enriched.sort(key=lambda x: x["distance_km"])
    return enriched[:max_count]


def _zone_classification(dist_km: float) -> str:
    """Return zone label for shelter based on straight-line distance from fire.

    Operational target band: 5–15 km.
    < 5 km  → "within_5km"     (very close — still show, label actual distance)
    5–15 km → "operational"    (preferred 5–15 km zone)
    > 15 km → "beyond_15km"    (outside preferred zone — show as fallback only)
    """
    if dist_km < 5.0:
        return "within_5km"
    elif dist_km <= 15.0:
        return "operational"
    else:
        return "beyond_15km"


def find_nearby_shelters_no_eta(
    fire_lat: float, fire_lng: float,
    shelters: list[dict[Any, Any]],
    max_count: int = 5,
    max_km: float = 50.0,
) -> list[dict[Any, Any]]:
    """
    Return shelters sorted by straight-line distance — WITHOUT an eta_minutes field.

    This is the preferred function for the shelter API endpoint. ETAs are
    arithmetic-only (distance / 40 km/h) and should NOT be presented as
    real evacuation ETAs. OSRM route responses carry accurate road ETAs.

    Shelters outside max_km are EXCLUDED. Returns [] if none are within range.
    IMPORTANT: Do NOT bypass max_km — if empty, the UI must show
    "No nearby reference shelter found", not a fallback to distant shelters.

    The distance_km returned is a Haversine straight-line geographic distance.
    It must be labeled as such in the UI — never as "road distance".

    Each shelter is tagged with zone_classification:
      "within_5km"  → closer than 5 km
      "operational" → 5–15 km preferred operational band
      "beyond_15km" → outside the 5–15 km target band (still shown, clearly labeled)
    """
    enriched = []
    for s in shelters:
        try:
            dist = haversine_km(fire_lat, fire_lng, s["lat"], s["lng"])
            if dist <= max_km:
                enriched.append({
                    **s,
                    "distance_km":         round(dist, 2),
                    "zone_classification": _zone_classification(dist),
                    # No eta_minutes — use /fires/{id}/routes for OSRM road ETA
                    "source":              s.get("source", "reference"),
                    "availability":        s.get("availability", "unknown"),
                })
        except (KeyError, TypeError):
            continue

    enriched.sort(key=lambda x: x["distance_km"])
    return enriched[:max_count]

