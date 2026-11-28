from __future__ import annotations

"""
FireSight AI - Fire Detection Verification Router
=================================================

GET /api/fires/{fire_id}/verification

Returns evidence-based verification for an individual FIRMS fire detection.
Evidence is keyed strictly to fire_id - never mixes evidence across fires.

Evidence hierarchy:
  1. NASA FIRMS detection metadata  -- always present if fire exists
  2. Forest GIS qualification        -- from fire forest_status metadata
  3. Temporal evidence               -- nearby fires in 24h window (live store)
  4. Independent validation          -- third-party incident records (unavailable)

RULES:
  - Never fabricate evidence
  - Never produce SUPPORTED without real supporting evidence
  - Never use arbitrary confidence percentages
  - Every evidence item must come from real data
"""

import logging
import math
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException
from app.data.live_store import store as _live_store

logger = logging.getLogger("firesight.routers.verification")

router = APIRouter(tags=["verification"])


# ---------------------------------------------------------------------------
# Haversine distance
# ---------------------------------------------------------------------------

def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# Format helpers
# ---------------------------------------------------------------------------

def _format_acq_time(fire: dict) -> Optional[str]:
    acq_date = fire.get("acq_date")
    acq_time = fire.get("acq_time")
    if acq_date and acq_time:
        t = str(acq_time).zfill(4)
        return f"{acq_date} {t[:2]}:{t[2:]} UTC"
    if fire.get("detected_at"):
        return fire["detected_at"]
    age = fire.get("data_age_minutes")
    if age is not None:
        if age < 1:
            return "Just detected (< 1 min ago)"
        elif age < 60:
            return f"Approx. {round(age)} min ago"
        else:
            return f"Approx. {age / 60:.1f} h ago"
    h = fire.get("detectedHoursAgo")
    if h is not None:
        return f"Approx. {h}h ago" if h > 0 else "Just detected"
    return None


def _satellite_label(fire: dict) -> str:
    product = fire.get("source_product", "")
    if product:
        label = (product
                 .replace("VIIRS_SNPP", "VIIRS Suomi-NPP")
                 .replace("VIIRS_NOAA20", "VIIRS NOAA-20")
                 .replace("MODIS_NRT", "MODIS NRT")
                 .replace("MODIS_SP", "MODIS SP")
                 .replace("_NRT", " (NRT)")
                 .replace("_SP", " (SP)")
                 .replace("_", " "))
        return f"NASA FIRMS - {label}"
    parts = [p for p in [fire.get("satellite"), fire.get("sensor")] if p]
    return f"NASA FIRMS - {' / '.join(parts)}" if parts else "NASA FIRMS - Near Real-Time"


# ---------------------------------------------------------------------------
# Evidence builders
# ---------------------------------------------------------------------------

def _build_forest_context(fire: dict) -> dict:
    forest_status = fire.get("forest_status")
    forest_class  = fire.get("forest_class")
    forest_region = fire.get("forest_region")
    forest_regions = fire.get("forest_regions", [])
    gis_source    = fire.get("forest_gis_source", "development_approximation")

    # Re-run filter if not stamped (e.g. demo fire)
    if not forest_status and fire.get("lat") and fire.get("lng"):
        try:
            from app.services.forest_filter import (
                get_forest_info, FOREST_FILTER_AVAILABLE, FOREST_FILTER_SOURCE,
            )
            if FOREST_FILTER_AVAILABLE:
                info = get_forest_info(fire["lat"], fire["lng"])
                if info:
                    forest_status  = "forest"
                    forest_class   = info.get("class")
                    forest_region  = info.get("name")
                    forest_regions = info.get("matching_regions", [])
                    gis_source     = info.get("gis_source", FOREST_FILTER_SOURCE)
                else:
                    forest_status = "non_forest"
        except Exception as exc:
            logger.warning("Forest re-check failed at verification: %s", exc)

    from app.services.forest_filter import GIS_DISCLAIMER

    if forest_status == "forest":
        return {
            "qualified":        True,
            "status":           "forest",
            "forest_class":     forest_class or "Forest",
            "primary_region":   forest_region or "Known forest zone",
            "all_regions":      forest_regions,
            "gis_source":       gis_source,
            "gis_source_label": (
                "FireSight Development Forest GIS Layer (approximate - not official FSI data)"
                if gis_source == "development_approximation"
                else gis_source
            ),
            "gis_disclaimer":   GIS_DISCLAIMER,
            "filter_status":    "passed",
            "note": (
                "This detection PASSED the FireSight forest GIS spatial filter. "
                "It falls within an approximate forest polygon. This is a "
                "development GIS approximation, NOT an authoritative FSI "
                "land-cover determination."
            ),
        }
    elif forest_status == "non_forest":
        return {
            "qualified":      False,
            "status":         "non_forest",
            "forest_class":   None,
            "primary_region": None,
            "all_regions":    [],
            "gis_source":     gis_source,
            "gis_disclaimer": GIS_DISCLAIMER,
            "filter_status":  "not_matched",
            "note": (
                "This detection did NOT match any forest polygon in the current "
                "GIS layer. It may represent agricultural burning, industrial "
                "heat, or a detection at the boundary of the forest zone."
            ),
        }
    else:
        return {
            "qualified":      None,
            "status":         "unknown",
            "forest_class":   None,
            "primary_region": None,
            "all_regions":    [],
            "gis_source":     gis_source,
            "gis_disclaimer": GIS_DISCLAIMER,
            "filter_status":  "unavailable",
            "note": "Forest qualification status unavailable for this detection.",
        }


def _build_temporal_evidence(fire: dict, all_fires: list) -> dict:
    RADIUS_KM = 10.0
    fire_lat = fire.get("lat")
    fire_lng = fire.get("lng")
    fire_id  = fire.get("id")

    if fire_lat is None or fire_lng is None:
        return {
            "status": "unavailable", "nearby_count": 0, "observations": [],
            "note": "Fire coordinates unavailable - temporal search skipped.",
        }
    if not all_fires:
        return {
            "status": "unavailable", "nearby_count": 0, "observations": [],
            "note": "No fires in live store for temporal comparison.",
        }

    observations = []
    for f in all_fires:
        if f.get("id") == fire_id:
            continue
        f_lat, f_lng = f.get("lat"), f.get("lng")
        if f_lat is None or f_lng is None:
            continue
        dist = _haversine_km(fire_lat, fire_lng, f_lat, f_lng)
        if dist <= RADIUS_KM:
            observations.append({
                "fire_id":     f.get("id", "unknown"),
                "lat":         round(f_lat, 6),
                "lng":         round(f_lng, 6),
                "distance_km": round(dist, 2),
                "confidence":  f.get("confidence", "unknown"),
                "age_str":     _format_acq_time(f) or "Unknown time",
                "satellite":   _satellite_label(f),
            })

    observations.sort(key=lambda o: o["distance_km"])

    if observations:
        return {
            "status": "available",
            "nearby_count": len(observations),
            "observations": observations[:6],
            "note": (
                f"{len(observations)} additional FIRMS detection(s) within {RADIUS_KM:.0f} km. "
                "Repeated satellite detections provide additional temporal evidence - "
                "they do NOT independently confirm a wildfire."
            ),
        }
    return {
        "status": "unavailable",
        "nearby_count": 0,
        "observations": [],
        "note": (
            f"No additional FIRMS detections within {RADIUS_KM:.0f} km "
            "in the current data window. Absence does not mean the fire is false."
        ),
    }


def _build_satellite_evidence(fire: dict) -> dict:
    lat, lng = fire.get("lat"), fire.get("lng")
    if lat is None or lng is None:
        return {"status": "unavailable", "reason": "Fire coordinates unavailable.", "center_lat": None, "center_lng": None}
    return {
        "status": "available",
        "source": "OpenStreetMap (base map) - interactive evidence map",
        "center_lat": lat,
        "center_lng": lng,
        "recommended_zoom": 13,
        "note": (
            "Interactive map centred on exact FIRMS detection coordinates. "
            "Base imagery: OpenStreetMap. "
            "FIRMS-timestamped satellite imagery for the exact acquisition time "
            "is not available through public APIs without NASA Earthdata authentication."
        ),
        "imagery_note": (
            "Satellite imagery for the exact detection time is unavailable. "
            "Geographic context is shown via OpenStreetMap base tiles."
        ),
    }


def _build_independent_validation(fire: dict) -> dict:
    return {
        "status": "unavailable",
        "source": None,
        "spatial_difference_km": None,
        "temporal_difference_hours": None,
        "reason": (
            "No independent ground-truth database is currently integrated. "
            "Sources evaluated: NDMA incident API (not publicly accessible), "
            "State DFO records (no public API), ISRO/NRSC burned-area product "
            "(offline batch, not real-time). "
            "Absence of an independent match does NOT mean the detection is false."
        ),
        "note": (
            "Absence of a public web report or news article does not establish "
            "that the satellite detection is false. "
            "Search engines are not wildfire ground-truth databases."
        ),
    }


def _compute_status(
    forest_ctx: dict,
    temporal: dict,
    independent: dict,
) -> tuple[str, list[str]]:
    evidence = ["NASA FIRMS satellite thermal anomaly detection"]

    forest_ok = forest_ctx.get("qualified") is True
    if forest_ok:
        evidence.append(
            f"Forest GIS qualification: {forest_ctx.get('primary_region', 'known forest zone')} "
            f"({forest_ctx.get('forest_class', 'forest')})"
        )
    elif forest_ctx.get("qualified") is False:
        evidence.append(
            "Forest GIS: detection outside known forest polygons "
            "(may be agricultural burning or non-forest thermal event)"
        )

    temporal_ok = temporal.get("status") == "available"
    if temporal_ok:
        n = temporal.get("nearby_count", 0)
        evidence.append(f"Temporal evidence: {n} additional detection(s) within 10 km")

    indep_contradicted = independent.get("status") == "contradicted"
    if indep_contradicted:
        return "not_supported", evidence

    indep_ok = independent.get("status") == "matched"
    if indep_ok:
        evidence.append("Independent reference record matched")
        return "supported", evidence

    # Without independent validation, maximum status is UNCERTAIN.
    # Forest + temporal evidence is supporting — not sufficient for SUPPORTED.
    # This is scientifically correct: satellite thermal anomalies + GIS
    # approximations cannot independently confirm a wildfire.
    if forest_ok or temporal_ok:
        return "uncertain", evidence

    return "uncertain", evidence  # FIRMS only — minimum uncertain state



# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@router.get("/fires/{fire_id}/verification")
async def get_fire_verification(fire_id: str):
    """
    Evidence-based verification for a specific FIRMS fire detection.
    Strictly keyed to fire_id - never mixes evidence from different fires.
    Never fabricates evidence or produces SUPPORTED without real corroboration.
    """
    fire = _live_store.get_fire_by_id(fire_id)
    if not fire:
        raise HTTPException(404, detail=f"Fire '{fire_id}' not found.")

    lat = fire.get("lat")
    lng = fire.get("lng")

    detection = {
        "fire_id":          fire_id,
        "source":           "NASA FIRMS (Fire Information for Resource Management System)",
        "latitude":         lat,
        "longitude":        lng,
        "acquisition_time": _format_acq_time(fire),
        "acq_date":         fire.get("acq_date"),
        "acq_time":         fire.get("acq_time"),
        "satellite":        _satellite_label(fire),
        "satellite_raw":    fire.get("satellite"),
        "sensor":           fire.get("sensor"),
        "source_product":   fire.get("source_product"),
        "confidence":       fire.get("confidence"),
        "frp_mw":           fire.get("frp"),
        "status":           "Satellite thermal anomaly detection",
        "note": (
            "A NASA FIRMS detection is a satellite-derived thermal anomaly. "
            "It indicates elevated surface temperature consistent with fire. "
            "It is NOT automatically proof of a confirmed wildfire."
        ),
    }

    forest_context       = _build_forest_context(fire)
    all_fires            = _live_store.get_fires()
    temporal_evidence    = _build_temporal_evidence(fire, all_fires)
    satellite_evidence   = _build_satellite_evidence(fire)
    independent_validation = _build_independent_validation(fire)

    status, evidence_items = _compute_status(
        forest_context, temporal_evidence, independent_validation
    )

    evidence_checklist = {
        "nasa_firms":           {"available": True,  "label": "NASA FIRMS satellite detection"},
        "forest_qualification": {"available": forest_context.get("qualified") is True, "label": "Forest GIS qualification", "detail": forest_context.get("filter_status")},
        "satellite_context":    {"available": satellite_evidence.get("status") == "available", "label": "Satellite / map context"},
        "temporal_evidence":    {"available": temporal_evidence.get("status") == "available", "label": "Temporal detection evidence"},
        "independent_reference":{"available": independent_validation.get("status") == "matched", "label": "Independent reference match"},
        "ground_observation":   {"available": False, "label": "Ground observation", "detail": "Not available"},
    }

    why_shown = [
        {"step": 1, "label": "NASA FIRMS thermal anomaly",
         "detail": f"Satellite thermal anomaly detected at ({lat:.6f}, {lng:.6f}) via {_satellite_label(fire)}. Acquisition: {detection['acquisition_time'] or 'time unavailable'}."},
        {"step": 2, "label": "Forest GIS qualification",
         "detail": (f"PASSED - {forest_context.get('primary_region')} ({forest_context.get('forest_class')})" if forest_context.get("qualified") is True else f"NOT MATCHED - {forest_context.get('note', '')}" if forest_context.get("qualified") is False else "UNAVAILABLE")},
        {"step": 3, "label": "Temporal evidence",
         "detail": (f"{temporal_evidence.get('nearby_count', 0)} additional detection(s) within 10 km." if temporal_evidence.get("status") == "available" else "No additional nearby detections in current data window.")},
        {"step": 4, "label": "Independent validation",
         "detail": "No independent ground-truth record available for this detection. This is an honest unavailable state."},
        {"step": 5, "label": "Final verification status", "detail": status.upper()},
    ]

    return {
        "fire_id":                fire_id,
        "verified_at":            datetime.now(timezone.utc).isoformat(),
        "detection":              detection,
        "forest_context":         forest_context,
        "temporal_evidence":      temporal_evidence,
        "satellite_evidence":     satellite_evidence,
        "independent_validation": independent_validation,
        "verification":           {"status": status, "evidence": evidence_items},
        "evidence_checklist":     evidence_checklist,
        "why_shown":              why_shown,
    }
