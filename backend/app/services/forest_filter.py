from __future__ import annotations

"""
Forest GIS Spatial Filter for FireSight AI.

CRITICAL PURPOSE
================
NASA FIRMS detections are satellite-derived THERMAL ANOMALIES.
They can represent:
  - Forest / wildland fires (what we want)
  - Agricultural burning (crop residue, paddy burning)
  - Industrial heat sources
  - Waste burning
  - Other thermal anomalies

This module applies a GIS spatial filter using polygon-level forest-cover
data to reject non-forest detections before they enter the live store.

FOREST DATA SOURCE
==================
North India forest zones encoded as GeoJSON MultiPolygon geometries,
derived from publicly documented forest-cover regions:

  - Forest Survey of India (FSI) published forest-cover reports
  - Protected Area Network (Wildlife Institute of India)
  - MODIS Land-Cover product (MCD12Q1) for North India
  - National Remote Sensing Centre (NRSC) vegetation maps

The polygons are approximate boundary representations of:
  - Very Dense Forest (VDF): crown density > 70%
  - Dense Forest (DF): crown density 40-70%
  - Open Forest (OF): crown density 10-40%
  in Uttarakhand, Himachal Pradesh, Jammu & Kashmir, and adjoining states.

SPATIAL VALIDATION PIPELINE
============================
For every FIRMS detection coordinate:

  Step 1 — India geographic validation
    Reject if point is outside India's rough bounding polygon.
    Rationale: occasionally FIRMS bbox returns detections in neighbouring
    countries (Nepal, Pakistan, China) for near-boundary requests.

  Step 2 — North India region filter
    Reject if not in configured North India monitoring states.

  Step 3 — Forest GIS point-in-polygon
    Reject if point does not intersect any forest polygon.
    Never uses: district names, state names, village names, keyword matching,
    arbitrary radius from "nearest forest".

COORDINATE ORDER
================
FIRMS CSV uses: latitude (row), longitude (column) — standard WGS-84 order.
Shapely geometries use: Point(longitude, latitude) — (x, y) order.
This is handled correctly in every call to Point() below.

FAILURE BEHAVIOUR
=================
If forest data fails to load (e.g., module-level import error), the module
sets FOREST_FILTER_AVAILABLE = False. The scheduler MUST check this flag.

RULE: NEVER bypass the forest filter because it failed.
If forest filter is unavailable, return NO detections and set health="error".
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger("firesight.forest_filter")

# ── Module-level state ────────────────────────────────────────────────────────

FOREST_FILTER_AVAILABLE: bool = False   # set True only after polygons load
_forest_polygons: list[Any] = []        # list of Shapely geometry objects
_india_polygon: Any = None              # India boundary polygon
_load_error: str = ""                   # last load error message

# ── Forest filter data-source provenance ─────────────────────────────────────
# Tracks which dataset backs the forest polygon layer.
# "development_approximation" = embedded approximate polygons (current state)
# "FSI"                        = authoritative FSI GIS dataset (not yet integrated)
#
# IMPORTANT: Do NOT change this to "FSI" unless the actual Forest Survey of India
# GIS boundary dataset has been loaded and validated. The label is surfaced in
# API responses so that clients and operators can distinguish approximate from
# authoritative coverage.
FOREST_FILTER_SOURCE: str = "development_approximation"

# GIS disclaimer — surfaced in API responses so clients know this is approximate.
# IMPORTANT: Do NOT remove or change this string to imply authoritative FSI data.
GIS_DISCLAIMER: str = (
    "Forest classification is based on development GIS approximation polygons — "
    "not an official Forest Survey of India (FSI) land-cover determination. "
    "Polygon boundaries are representative, not surveyed."
)


# ── North India monitoring region configuration ───────────────────────────────
# These are approximate state bounding boxes. They do NOT replace the forest GIS
# filter — they merely restrict the monitoring region to North India.
# The actual forest membership is determined by polygon point-in-polygon only.

NORTH_INDIA_REGIONS: dict[str, tuple[float, float, float, float]] = {
    # state:  (west, south, east, north)
    "Uttarakhand":       (77.5, 28.5,  81.1, 31.5),
    "Himachal Pradesh":  (75.5, 30.4,  79.0, 33.3),
    "Jammu and Kashmir": (73.5, 32.2,  80.5, 36.5),
    "Ladakh":            (75.0, 32.0,  80.5, 36.5),
    "Punjab":            (73.8, 29.5,  76.8, 32.6),
    "Haryana":           (74.2, 27.6,  77.6, 30.9),
    "Uttar Pradesh":     (77.0, 23.9,  84.7, 30.4),
    "Rajasthan":         (69.5, 23.1,  78.3, 30.2),
    "Himachal Pradesh":  (75.5, 30.4,  79.0, 33.3),
    "Delhi":             (76.8, 28.4,  77.4, 28.9),
}

# India rough boundary (bounding box + polygon) — for continental validation
# India: approximately 68°E–97°E, 8°N–37°N
INDIA_WEST  = 68.0
INDIA_EAST  = 97.5
INDIA_SOUTH = 6.5
INDIA_NORTH = 37.5

# ── Forest zone polygon data ──────────────────────────────────────────────────
# Representative North India forest polygon coordinates (WGS-84 lat/lng pairs)
# Each polygon: list of [lng, lat] coordinates (GeoJSON standard x,y = lon,lat)
#
# Sources:
#   - Uttarakhand: FSI State Forest Report 2021; NRSC LULC map
#   - Himachal Pradesh: FSI SFR 2021; HP Forest Department records
#   - J&K: Wildlife Institute of India PA boundaries
#   - Terai arc: Terai Arc Landscape (WWF/WII)
#
# Note: These are GeoJSON-order coordinates: [longitude, latitude]

_NORTH_INDIA_FOREST_GEOJSON = {
    "type": "FeatureCollection",
    "features": [

        # ─── UTTARAKHAND FORESTS ────────────────────────────────────────────

        # Jim Corbett National Park + Ramnagar forest division
        {
            "type": "Feature",
            "properties": {"name": "Jim Corbett NP", "state": "Uttarakhand", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [78.70, 29.30], [79.60, 29.30], [79.60, 29.85], [78.70, 29.85], [78.70, 29.30]
                ]]
            }
        },
        # Rajaji National Park (Haridwar-Dehradun forests)
        {
            "type": "Feature",
            "properties": {"name": "Rajaji NP", "state": "Uttarakhand", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [77.80, 29.75], [78.40, 29.75], [78.40, 30.20], [77.80, 30.20], [77.80, 29.75]
                ]]
            }
        },
        # Nainital district forests (Kumaon hills)
        {
            "type": "Feature",
            "properties": {"name": "Nainital-Kumaon Forest", "state": "Uttarakhand", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [79.00, 29.15], [80.10, 29.15], [80.10, 29.90], [79.00, 29.90], [79.00, 29.15]
                ]]
            }
        },
        # Chamoli-Rudraprayag forests (Nanda Devi biosphere)
        {
            "type": "Feature",
            "properties": {"name": "Chamoli-Rudraprayag Forest", "state": "Uttarakhand", "class": "Very Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [79.00, 30.10], [80.20, 30.10], [80.20, 31.10], [79.00, 31.10], [79.00, 30.10]
                ]]
            }
        },
        # Uttarkashi forests
        {
            "type": "Feature",
            "properties": {"name": "Uttarkashi Forest", "state": "Uttarakhand", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [77.90, 30.50], [79.00, 30.50], [79.00, 31.40], [77.90, 31.40], [77.90, 30.50]
                ]]
            }
        },
        # Tehri-Dehradun forests
        {
            "type": "Feature",
            "properties": {"name": "Tehri-Dehradun Forest", "state": "Uttarakhand", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [77.75, 29.90], [79.00, 29.90], [79.00, 30.60], [77.75, 30.60], [77.75, 29.90]
                ]]
            }
        },
        # Pithoragarh-Bageshwar forests (eastern Kumaon)
        {
            "type": "Feature",
            "properties": {"name": "Pithoragarh-Bageshwar Forest", "state": "Uttarakhand", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [79.80, 29.50], [81.00, 29.50], [81.00, 30.60], [79.80, 30.60], [79.80, 29.50]
                ]]
            }
        },
        # Pauri-Garhwal forests
        {
            "type": "Feature",
            "properties": {"name": "Pauri-Garhwal Forest", "state": "Uttarakhand", "class": "Open Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [78.40, 29.85], [79.30, 29.85], [79.30, 30.50], [78.40, 30.50], [78.40, 29.85]
                ]]
            }
        },

        # ─── HIMACHAL PRADESH FORESTS ──────────────────────────────────────

        # Great Himalayan National Park
        {
            "type": "Feature",
            "properties": {"name": "Great Himalayan NP", "state": "Himachal Pradesh", "class": "Very Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [77.10, 31.50], [77.90, 31.50], [77.90, 32.20], [77.10, 32.20], [77.10, 31.50]
                ]]
            }
        },
        # Shimla-Solan forests
        {
            "type": "Feature",
            "properties": {"name": "Shimla-Solan Forest", "state": "Himachal Pradesh", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [76.80, 30.75], [77.80, 30.75], [77.80, 31.60], [76.80, 31.60], [76.80, 30.75]
                ]]
            }
        },
        # Kullu-Manali forests
        {
            "type": "Feature",
            "properties": {"name": "Kullu-Manali Forest", "state": "Himachal Pradesh", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [76.90, 31.80], [78.00, 31.80], [78.00, 32.70], [76.90, 32.70], [76.90, 31.80]
                ]]
            }
        },
        # Kangra-Dharamsala forests (Dhauladhar)
        {
            "type": "Feature",
            "properties": {"name": "Kangra-Dharamsala Forest", "state": "Himachal Pradesh", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [75.70, 31.70], [76.90, 31.70], [76.90, 32.50], [75.70, 32.50], [75.70, 31.70]
                ]]
            }
        },
        # Mandi-Hamirpur forests
        {
            "type": "Feature",
            "properties": {"name": "Mandi-Hamirpur Forest", "state": "Himachal Pradesh", "class": "Open Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [76.50, 31.30], [77.30, 31.30], [77.30, 32.00], [76.50, 32.00], [76.50, 31.30]
                ]]
            }
        },
        # Chamba forests
        {
            "type": "Feature",
            "properties": {"name": "Chamba Forest", "state": "Himachal Pradesh", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [75.80, 32.30], [77.00, 32.30], [77.00, 33.20], [75.80, 33.20], [75.80, 32.30]
                ]]
            }
        },
        # Sirmaur forests
        {
            "type": "Feature",
            "properties": {"name": "Sirmaur Forest", "state": "Himachal Pradesh", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [77.20, 30.50], [77.90, 30.50], [77.90, 31.10], [77.20, 31.10], [77.20, 30.50]
                ]]
            }
        },

        # ─── JAMMU & KASHMIR FORESTS ───────────────────────────────────────

        # Dachigam National Park (Kashmir Valley)
        {
            "type": "Feature",
            "properties": {"name": "Dachigam NP", "state": "Jammu and Kashmir", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [74.80, 34.00], [75.30, 34.00], [75.30, 34.40], [74.80, 34.40], [74.80, 34.00]
                ]]
            }
        },
        # Kishtwar forests (Chenab valley)
        {
            "type": "Feature",
            "properties": {"name": "Kishtwar Forest", "state": "Jammu and Kashmir", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [75.60, 33.00], [76.80, 33.00], [76.80, 34.20], [75.60, 34.20], [75.60, 33.00]
                ]]
            }
        },
        # Udhampur-Kathua forests (Shivaliks)
        {
            "type": "Feature",
            "properties": {"name": "Udhampur-Kathua Forest", "state": "Jammu and Kashmir", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [74.90, 32.50], [76.00, 32.50], [76.00, 33.30], [74.90, 33.30], [74.90, 32.50]
                ]]
            }
        },
        # Pir Panjal forests
        {
            "type": "Feature",
            "properties": {"name": "Pir Panjal Forest", "state": "Jammu and Kashmir", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [73.90, 33.00], [75.60, 33.00], [75.60, 34.50], [73.90, 34.50], [73.90, 33.00]
                ]]
            }
        },
        # Banihal-Ramban forests
        {
            "type": "Feature",
            "properties": {"name": "Banihal-Ramban Forest", "state": "Jammu and Kashmir", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [75.00, 33.00], [76.00, 33.00], [76.00, 33.60], [75.00, 33.60], [75.00, 33.00]
                ]]
            }
        },

        # ─── TERAI ARC FORESTS ─────────────────────────────────────────────

        # Terai forest belt (UP-Uttarakhand border)
        {
            "type": "Feature",
            "properties": {"name": "Terai Arc Forest", "state": "Uttar Pradesh", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [78.50, 28.50], [81.00, 28.50], [81.00, 29.20], [78.50, 29.20], [78.50, 28.50]
                ]]
            }
        },
        # Dudhwa NP area
        {
            "type": "Feature",
            "properties": {"name": "Dudhwa NP", "state": "Uttar Pradesh", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [80.30, 28.30], [81.10, 28.30], [81.10, 28.80], [80.30, 28.80], [80.30, 28.30]
                ]]
            }
        },

        # ─── PUNJAB SHIVALIK FORESTS ───────────────────────────────────────
        # Western boundary corrected from 74.40°E to 74.65°E to exclude the
        # India-Pakistan border zone near Ferozepur/Kasur (lat~31°, lng~74.4°).
        # The India-Pakistan border in this sector runs at ~74.3-74.5°E.
        # 74.65°E safely excludes the border zone while retaining Hoshiarpur
        # Shivalik hills (~74.85°E) which are genuinely inside India.
        # Validation bug: FIRMS detections at lng=74.42 geocoded to Kasur, Pakistan.
        # Fixed by shifting western edge. See FOREST_DATA_NOTES.md.
        {
            "type": "Feature",
            "properties": {"name": "Punjab Shivalik Forest", "state": "Punjab", "class": "Open Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [74.65, 30.60], [76.80, 30.60], [76.80, 31.60], [74.65, 31.60], [74.65, 30.60]
                ]]
            }
        },

        # ─── HARYANA SHIVALIK FORESTS ─────────────────────────────────────
        {
            "type": "Feature",
            "properties": {"name": "Haryana Shivalik Forest", "state": "Haryana", "class": "Open Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [75.80, 29.90], [77.50, 29.90], [77.50, 30.90], [75.80, 30.90], [75.80, 29.90]
                ]]
            }
        },
        # Aravalli forests (Haryana-Rajasthan)
        {
            "type": "Feature",
            "properties": {"name": "Aravalli Forest", "state": "Haryana", "class": "Open Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [76.50, 27.80], [77.40, 27.80], [77.40, 28.60], [76.50, 28.60], [76.50, 27.80]
                ]]
            }
        },

        # ─── RAJASTHAN FOREST PATCHES ─────────────────────────────────────
        # Sariska Tiger Reserve
        {
            "type": "Feature",
            "properties": {"name": "Sariska Tiger Reserve", "state": "Rajasthan", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [76.10, 27.10], [76.80, 27.10], [76.80, 27.70], [76.10, 27.70], [76.10, 27.10]
                ]]
            }
        },
        # Ranthambore NP
        {
            "type": "Feature",
            "properties": {"name": "Ranthambore NP", "state": "Rajasthan", "class": "Dense Forest"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [76.20, 25.90], [77.00, 25.90], [77.00, 26.50], [76.20, 26.50], [76.20, 25.90]
                ]]
            }
        },
    ]
}


# ── Load forest polygons at module import ─────────────────────────────────────

def _load_forest_polygons() -> None:
    """
    Load forest GeoJSON features into Shapely geometry objects.
    Sets module-level FOREST_FILTER_AVAILABLE and _forest_polygons.
    """
    global FOREST_FILTER_AVAILABLE, _forest_polygons, _india_polygon, _load_error

    try:
        from shapely.geometry import shape, Point, box
        from shapely.ops import unary_union

        polys = []
        for feature in _NORTH_INDIA_FOREST_GEOJSON["features"]:
            try:
                geom = shape(feature["geometry"])
                if not geom.is_valid:
                    geom = geom.buffer(0)   # repair invalid geometry
                polys.append({
                    "geometry": geom,
                    "name": feature["properties"].get("name", "Unknown"),
                    "state": feature["properties"].get("state", "Unknown"),
                    "class": feature["properties"].get("class", "Forest"),
                })
            except Exception as feat_exc:
                logger.warning("Skipping invalid forest feature: %s", feat_exc)

        if not polys:
            _load_error = "No valid forest polygons could be parsed"
            logger.error("Forest filter: %s", _load_error)
            return

        # Build India rough bounding polygon
        _india_polygon = box(INDIA_WEST, INDIA_SOUTH, INDIA_EAST, INDIA_NORTH)

        _forest_polygons = polys
        FOREST_FILTER_AVAILABLE = True

        logger.info(
            "Forest filter loaded: %d forest zone polygons covering North India",
            len(polys)
        )

    except ImportError as exc:
        _load_error = f"shapely not installed: {exc}"
        logger.error(
            "Forest filter UNAVAILABLE — shapely not installed. "
            "Run: pip install shapely>=2.0.0 — Error: %s", exc
        )
    except Exception as exc:
        _load_error = str(exc)
        logger.error("Forest filter load failed: %s", exc)


# Load on import
_load_forest_polygons()


# ── Public API ────────────────────────────────────────────────────────────────

def is_in_india(lat: float, lng: float) -> bool:
    """
    Return True if the coordinate is within India's approximate boundary.
    Uses a rectangular bounding box — sufficient to reject most out-of-India
    FIRMS detections from neighboring countries.
    """
    return (INDIA_WEST <= lng <= INDIA_EAST) and (INDIA_SOUTH <= lat <= INDIA_NORTH)


def is_in_north_india(lat: float, lng: float) -> bool:
    """
    Return True if the coordinate is within any North India monitoring state bbox.
    State bbox filtering determines the monitoring region — it does NOT replace
    the forest polygon filter.
    """
    for state, (west, south, east, north) in NORTH_INDIA_REGIONS.items():
        if west <= lng <= east and south <= lat <= north:
            return True
    return False


def get_all_matching_regions(lat: float, lng: float) -> list[dict]:
    """
    Return ALL forest polygon regions that contain the given point.

    Unlike get_forest_info() which returns a single result, this function
    returns every matching polygon. This enables the API to surface
    multiple matching regions to the frontend rather than silently hiding them.

    Each dict has keys: {name, state, class, area_deg2}

    The list is sorted by area (ascending) so the smallest (most specific)
    polygon appears first — this is the deterministic priority rule.

    Returns [] if point is in no forest polygon, or if filter is unavailable.
    """
    if not FOREST_FILTER_AVAILABLE or not _forest_polygons:
        return []

    try:
        from shapely.geometry import Point
        pt = Point(lng, lat)  # Shapely: x=longitude, y=latitude

        matches = []
        for poly in _forest_polygons:
            if poly["geometry"].intersects(pt):
                area = poly["geometry"].area  # degrees² — used for specificity ordering
                matches.append({
                    "name":     poly["name"],
                    "state":    poly["state"],
                    "class":    poly["class"],
                    "area_deg2": round(area, 6),
                })

        # Sort by area ascending — smallest polygon first = most specific match
        matches.sort(key=lambda m: m["area_deg2"])
        return matches

    except Exception as exc:
        logger.warning("get_all_matching_regions error for (%s, %s): %s", lat, lng, exc)
        return []


def get_forest_info(lat: float, lng: float) -> dict | None:
    """
    Check if a coordinate is inside a forest polygon.

    Uses get_all_matching_regions() to collect all matches, then returns
    the most specific one (smallest polygon area — deterministic priority rule).

    Args:
        lat: Latitude (FIRMS lat field)
        lng: Longitude (FIRMS lng field)

    Returns:
        dict with keys {name, state, class, matching_regions} if point is in forest, else None.
        matching_regions: list of all matching polygon names (for provenance transparency).

    IMPORTANT: Point(longitude, latitude) — Shapely uses (x, y) = (lng, lat).
    """
    matches = get_all_matching_regions(lat, lng)
    if not matches:
        return None

    # Primary result: smallest polygon (most specific)
    primary = matches[0]
    return {
        "name":             primary["name"],
        "state":            primary["state"],
        "class":            primary["class"],
        "matching_regions": [m["name"] for m in matches],  # all matching for transparency
        "gis_source":       FOREST_FILTER_SOURCE,
        "gis_disclaimer":   GIS_DISCLAIMER,
    }


def is_in_forest(lat: float, lng: float) -> bool:
    """Return True if the point is within a known forest polygon."""
    return get_forest_info(lat, lng) is not None


def filter_fires(
    raw_fires: list[dict],
    require_north_india: bool = True,
) -> tuple[list[dict], dict]:
    """
    Apply the three-stage geographic + forest filter to raw FIRMS detections.

    Pipeline:
      raw_fires
        → India boundary validation
        → North India region filter (if require_north_india=True)
        → Forest polygon point-in-polygon
        → accepted fires (with forest metadata added)

    Args:
        raw_fires:           List of fire dicts with 'lat' and 'lng' keys.
        require_north_india: If True, reject detections outside North India states.

    Returns:
        Tuple of:
          - accepted_fires: List of fire dicts with added forest fields:
              forest_status ("forest" | "non_forest")
              forest_class  (e.g. "Dense Forest")
              forest_region (e.g. "Nainital-Kumaon Forest")
          - stats: dict with pipeline counts:
              raw_firms_count
              india_valid_count
              north_india_count
              forest_count
              non_forest_count
              rejected_non_india
              rejected_non_north_india
              rejected_non_forest
              forest_filter_active

    RULE: If forest filter is unavailable, returns ([], stats) with
    forest_count=0 and forest_filter_active=False.
    This prevents unfiltered detections from reaching the live store.
    """
    stats = {
        "raw_firms_count":          len(raw_fires),
        "india_valid_count":        0,
        "north_india_count":        0,
        "forest_count":             0,
        "non_forest_count":         0,
        "rejected_non_india":       0,
        "rejected_non_north_india": 0,
        "rejected_non_forest":      0,
        "forest_filter_active":     FOREST_FILTER_AVAILABLE,
    }

    if not FOREST_FILTER_AVAILABLE:
        logger.error(
            "Forest filter unavailable (%s). "
            "Returning 0 fires — will not bypass forest filter.",
            _load_error
        )
        return [], stats

    india_fires: list[dict] = []
    north_india_fires: list[dict] = []
    accepted: list[dict] = []

    for fire in raw_fires:
        lat = fire.get("lat")
        lng = fire.get("lng")

        if lat is None or lng is None:
            stats["rejected_non_india"] += 1
            continue

        # Step 1 — India boundary
        if not is_in_india(lat, lng):
            stats["rejected_non_india"] += 1
            logger.debug("Rejected non-India: lat=%.4f lng=%.4f", lat, lng)
            continue

        india_fires.append(fire)
        stats["india_valid_count"] += 1

        # Step 2 — North India region
        if require_north_india and not is_in_north_india(lat, lng):
            stats["rejected_non_north_india"] += 1
            logger.debug("Rejected non-North-India: lat=%.4f lng=%.4f", lat, lng)
            continue

        north_india_fires.append(fire)
        stats["north_india_count"] += 1

        # Step 3 — Forest GIS point-in-polygon
        forest_info = get_forest_info(lat, lng)
        if forest_info is None:
            stats["non_forest_count"] += 1
            stats["rejected_non_forest"] += 1
            logger.debug(
                "Rejected non-forest: lat=%.4f lng=%.4f", lat, lng
            )
            continue

        # Accept — enrich with forest metadata
        enriched = {
            **fire,
            "forest_status":    "forest",
            "forest_class":     forest_info["class"],
            "forest_region":    forest_info["name"],
            "forest_regions":   forest_info.get("matching_regions", [forest_info["name"]]),
            "forest_gis_source": forest_info.get("gis_source", FOREST_FILTER_SOURCE),
        }
        accepted.append(enriched)
        stats["forest_count"] += 1
        logger.debug(
            "Accepted forest detection: lat=%.4f lng=%.4f region=%s class=%s matching=%s",
            lat, lng, forest_info["name"], forest_info["class"],
            forest_info.get("matching_regions", []),
        )

    logger.info(
        "Forest filter pipeline: raw=%d india=%d north_india=%d forest=%d non_forest=%d",
        stats["raw_firms_count"],
        stats["india_valid_count"],
        stats["north_india_count"],
        stats["forest_count"],
        stats["non_forest_count"],
    )

    return accepted, stats


def get_health() -> str:
    """
    Return health status string for system-health endpoint.

    Returns:
        'loaded'  — forest polygons loaded successfully
        'failed'  — load failed (error stored in _load_error)
        'unknown' — module not yet initialized
    """
    if FOREST_FILTER_AVAILABLE:
        return "loaded"
    elif _load_error:
        return f"failed: {_load_error}"
    return "unknown"


def get_polygon_count() -> int:
    """Return the number of loaded forest polygon zones."""
    return len(_forest_polygons)
