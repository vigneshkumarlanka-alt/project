from __future__ import annotations

import logging
from fastapi import APIRouter, HTTPException
from app.data import sample_store
from app.data import live_store as _ls
from app.schemas import Village

router = APIRouter(tags=["villages"])
logger = logging.getLogger("firesight.routers.villages")

store = _ls.store


@router.get("/villages", response_model=list[Village])
def list_villages():
    """
    Return village list.

    In LIVE mode: derives villages from actual fire geocoding results in live_store.
    If live_store has no fires yet, returns empty list — never substitutes demo villages.
    Villages named "Sample Village A/B/C" can ONLY appear in DEMO mode.

    In DEMO mode: returns sample villages clearly labeled.
    """
    if store.mode() == "live":
        fires = store.get_fires()
        if not fires:
            # No fires yet — live mode, no demo substitution
            return []

        # Build a village list from geocoded fire locations
        seen: set[str] = set()
        villages: list[dict] = []
        for i, f in enumerate(fires):
            name = f.get("village")
            if not name or name == "unavailable":
                # Show "Locality unavailable" — never substitute a sample village
                name = None  # Village schema requires a name; use coordinate fallback
                coord_name = f"Fire zone ({f.get('lat', 0):.3f}, {f.get('lng', 0):.3f})"
                display_name = coord_name
            else:
                display_name = name

            key = f"{f.get('lat', 0):.3f},{f.get('lng', 0):.3f}"
            if key in seen:
                continue
            seen.add(key)

            # Build a Village-compatible dict from fire data.
            # smokeRisk, aqi, spreadRisk are NOT computed in live mode —
            # return the lowest safe defaults rather than fabricating "moderate".
            villages.append({
                "id":             f"v_fire_{f.get('id', i)}",
                "name":           display_name,
                "lat":            f.get("lat", 0.0),
                "lng":            f.get("lng", 0.0),
                "fireDistanceKm": 0.0,         # fire IS the location
                "smokeRisk":      "low",        # not computed — conservative default
                "aqi":            0,            # not computed
                "spreadRisk":     "low",        # not computed — conservative default
                "dangerRating":   _confidence_to_danger(f.get("confidence", "nominal")),
                "factors":        [],           # not computed in village list endpoint
            })

        return villages

    # DEMO mode — serve sample villages (labeled with source_mode via schema)
    return sample_store.VILLAGES


@router.get("/villages/{village_id}", response_model=Village)
def get_village(village_id: str):
    """
    Return a single village by ID.

    In LIVE mode: looks up the fire-derived village from live_store only.
    Does NOT fall back to sample_store in LIVE mode to prevent sample village
    names from appearing in live UI.

    In DEMO mode: serves from sample_store.
    """
    mode = store.mode()

    if mode == "live":
        fires = store.get_fires()
        for i, f in enumerate(fires):
            fid = f"v_fire_{f.get('id', i)}"
            if fid == village_id:
                name = f.get("village")
                if not name or name == "unavailable":
                    name = f"Fire zone ({f.get('lat', 0):.3f}, {f.get('lng', 0):.3f})"
                return {
                    "id":             fid,
                    "name":           name,
                    "lat":            f.get("lat", 0.0),
                    "lng":            f.get("lng", 0.0),
                    "fireDistanceKm": 0.0,
                    "smokeRisk":      "low",
                    "aqi":            0,
                    "spreadRisk":     "low",
                    "dangerRating":   _confidence_to_danger(f.get("confidence", "nominal")),
                    "factors":        [],
                }
        raise HTTPException(status_code=404, detail=f"Village '{village_id}' not found")

    # DEMO mode
    for v in sample_store.VILLAGES:
        if v["id"] == village_id:
            return v

    raise HTTPException(status_code=404, detail=f"Village '{village_id}' not found")


def _confidence_to_danger(confidence: str) -> str:
    """Map FIRMS confidence to a rough danger rating for display."""
    return {"high": "high", "nominal": "moderate", "low": "low"}.get(confidence, "moderate")
