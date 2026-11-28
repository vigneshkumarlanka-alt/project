from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.data import sample_store
from app.data import live_store as _ls
from app.schemas import Shelter, NearbyShelter, FireShelterRoute

router = APIRouter(tags=["shelters-routes"])
logger = logging.getLogger("firesight.routers.shelters")

store = _ls.store

# Configurable shelter search radius — set SHELTER_MAX_RADIUS_KM in backend/.env
# Default: 50 km. This is the hard cutoff; no shelter farther than this is returned.
# IMPORTANT: Do NOT increase this to fill an empty result — if no shelters are
# within the configured radius, return [] and let the UI say "No nearby shelter found."
_DEFAULT_SHELTER_MAX_KM = float(os.getenv("SHELTER_MAX_RADIUS_KM", "50.0"))


# ── Global shelter list ───────────────────────────────────────────────────────

@router.get("/shelters", response_model=list[Shelter])
def list_shelters():
    """
    Return all known shelters.

    These are reference locations (government buildings, schools, community halls)
    pre-loaded from the static reference dataset. Availability is unverified.
    source_mode="demo" indicates reference/sample data.
    """
    return sample_store.SHELTERS


# ── Legacy evacuation routes (kept for backward compatibility) ────────────────

@router.get("/evacuation-routes")
def list_evacuation_routes():
    """
    Legacy endpoint — kept for backward compatibility.

    In LIVE mode: returns empty list. Use /api/fires/{fire_id}/routes for real routing.
    In DEMO mode: returns sample evacuation routes.
    """
    import os
    use_mock = os.getenv("USE_MOCK_DATA", "true").strip().lower() != "false"
    if use_mock:
        return sample_store.EVACUATION_ROUTES
    # Live mode — per-fire routes via /api/fires/{id}/routes are authoritative
    return []


# ── Per-fire shelter lookup ───────────────────────────────────────────────────

@router.get("/fires/{fire_id}/shelters", response_model=list[NearbyShelter])
def get_fire_shelters(
    fire_id: str,
    max_count: int = Query(default=5, ge=1, le=20),
    max_km: float = Query(default=_DEFAULT_SHELTER_MAX_KM, ge=1.0, le=500.0,
                          description="Maximum search radius in km. Default set by SHELTER_MAX_RADIUS_KM env var."),
):
    """
    Return reference shelters nearest to a specific fire, sorted by straight-line distance.

    IMPORTANT: These are REFERENCE shelter locations, NOT confirmed emergency shelters.
    - source="reference": pre-loaded reference dataset (Uttarakhand pilot)
    - availability="unknown": no real-time availability data
    - No ETA is returned — use /fires/{fire_id}/routes for OSRM road ETAs
    - Shelters outside max_km are EXCLUDED — returns [] if none are within range

    Returns an empty list if no shelters are within max_km of this fire.
    """
    fire = store.get_fire_by_id(fire_id)
    if not fire:
        raise HTTPException(status_code=404, detail=f"Fire '{fire_id}' not found")

    from app.services.routing import find_nearby_shelters_no_eta
    nearby = find_nearby_shelters_no_eta(
        fire_lat=fire["lat"],
        fire_lng=fire["lng"],
        shelters=sample_store.SHELTERS,
        max_count=max_count,
        max_km=max_km,
    )

    return [NearbyShelter(**s) for s in nearby]


# ── Per-fire route calculation ────────────────────────────────────────────────

@router.get("/fires/{fire_id}/routes", response_model=list[FireShelterRoute])
async def get_fire_routes(
    fire_id: str,
    shelter_id: Optional[str] = Query(default=None, description="Specific shelter ID, or omit for all nearby"),
    max_count: int = Query(default=3, ge=1, le=10),
    max_km: float = Query(default=50.0, ge=1.0, le=200.0),
):
    """
    Calculate evacuation routes from a fire to nearby shelters.

    If shelter_id is provided: returns only that shelter's route.
    If omitted: returns routes to the nearest `max_count` shelters.

    Route quality:
    - via_osrm=True:          Real road-based route from OSRM public server.
    - route_unavailable=True: OSRM failed; path=[] is returned (no fake line).
                              distance_km is Haversine (geographic only).
    - is_estimated:           Always False — no fake estimated routes.

    Routes are cached for 60 minutes per fire+shelter pair.
    Routes are calculated on-demand, not pre-computed.

    IMPORTANT: These are ESTIMATED EVACUATION ROUTES.
    Always verify local road conditions and official guidance.
    """
    fire = store.get_fire_by_id(fire_id)
    if not fire:
        raise HTTPException(status_code=404, detail=f"Fire '{fire_id}' not found")

    from app.services.routing import find_nearby_shelters, calculate_route, haversine_km, eta_minutes

    # Determine which shelters to route to
    if shelter_id:
        shelter = next((s for s in sample_store.SHELTERS if s["id"] == shelter_id), None)
        if not shelter:
            raise HTTPException(status_code=404, detail=f"Shelter '{shelter_id}' not found")
        targets = [{
            **shelter,
            "distance_km": 0.0,
            "eta_minutes": 0,
        }]
        # Enrich with actual distance
        dist = haversine_km(fire["lat"], fire["lng"], shelter["lat"], shelter["lng"])
        targets[0]["distance_km"] = round(dist, 2)
        targets[0]["eta_minutes"] = eta_minutes(dist)
    else:
        targets = find_nearby_shelters(
            fire_lat=fire["lat"],
            fire_lng=fire["lng"],
            shelters=sample_store.SHELTERS,
            max_count=max_count,
            max_km=max_km,
        )

    if not targets:
        return []

    results: list[FireShelterRoute] = []

    for s in targets:
        sid = s["id"]

        # Check cache first
        cached = store.get_cached_route(fire_id, sid)
        if cached:
            logger.debug("Route cache hit: fire=%s shelter=%s", fire_id, sid)
            results.append(FireShelterRoute(**{**cached, "fire_id": fire_id, "shelter_id": sid, "shelter_name": s["name"]}))
            continue

        # Calculate route — origin is ALWAYS the exact fire coordinates
        try:
            route_data = await calculate_route(
                origin_lat=fire["lat"],
                origin_lng=fire["lng"],
                dest_lat=s["lat"],
                dest_lng=s["lng"],
            )
        except Exception as exc:
            logger.error("Route calculation failed for fire=%s shelter=%s: %s", fire_id, sid, exc)
            route_data = {
                "path": [],
                "distance_km": s.get("distance_km"),
                "duration_s": None,
                "eta_minutes": None,
                "via_osrm": False,
                "is_estimated": False,
                "route_unavailable": True,
                "unavailable_reason": f"Route calculation error: {exc}",
                "origin_lat": fire["lat"],
                "origin_lng": fire["lng"],
                "destination_lat": s["lat"],
                "destination_lng": s["lng"],
            }

        # Update routing health in the store based on outcome
        try:
            routing_status = "live" if route_data.get("via_osrm") else "error"
            store.set_health("routing", routing_status)
        except Exception:
            pass  # never let health-tracking break route responses


        # Cache the result
        store.cache_route(fire_id, sid, route_data)

        results.append(FireShelterRoute(
            fire_id=fire_id,
            shelter_id=sid,
            shelter_name=s["name"],
            **route_data,
        ))

    return results
