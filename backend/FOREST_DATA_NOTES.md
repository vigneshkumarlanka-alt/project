# FireSight AI — Forest Data Layer Documentation

## Current Status

```
forest_filter_source: "development_approximation"
```

This value is read at runtime from `app/services/forest_filter.py` and is exposed in:
- `GET /api/live-status`  → `.forest_filter_source`
- `GET /api/system-health` → `.forest_filter_source`
- `GET /api/debug/forest-validation` → `.forest_filter_source` (dev key required)
- AppHeader `ForestFilterBadge` → "Approx. forest-region layer"

---

## What the Current Forest Layer Is

**Type:** Embedded approximate polygon dataset (GeoJSON-derived Python structures)  
**Location:** `backend/app/services/forest_filter.py` — the `_load_forest_polygons()` function  
**Format:** List of `{name, state, class, geometry}` dicts with Shapely `Polygon` objects  

The polygons are approximate bounding shapes representing major forest divisions
in North India — primarily Uttarakhand, Himachal Pradesh, and Jammu & Kashmir.

These were constructed from publicly available forest division administrative data
and reference maps, NOT from a precise GIS boundary survey.

---

## What the Current Forest Layer Is NOT

- **NOT** the official Forest Survey of India (FSI) boundary dataset
- **NOT** derived from satellite land-cover classification (MODIS, Sentinel-2, etc.)
- **NOT** legal forest boundary data under the Forest Conservation Act
- **NOT** National Remote Sensing Centre (NRSC) land-use / land-cover data

---

## Forest Classes Available

The current dataset provides a `class` field for each polygon. Possible values depend
on the polygon definitions in `_load_forest_polygons()`. Typical values include:

- `"Dense Forest"`
- `"Moderately Dense Forest"`
- `"Open Forest"`

> **Verification:** Run `python scripts/validate_forest_detections.py` to see the
> actual classes present in the live dataset for the current refresh cycle.

If a detection falls in a polygon that has a class field, that class is returned
directly in the API response (`forest_class`). It is **never invented** — if the
polygon has no class, the API returns `null`.

---

## Geographic Coverage

| Region | States |
|--------|--------|
| Western Himalayas | Jammu & Kashmir, Himachal Pradesh |
| Central Himalayas | Uttarakhand (Kumaon, Garhwal) |
| Terai Forest Belt | Southern Uttarakhand (Terai-Bhabar) |
| Sub-Himalayan | Shivalik ranges, Doon Valley |

The filter is **NOT** applied to peninsular India, Northeast India, or central India —
those are outside the monitoring region by design.

---

## Limitations

| Limitation | Impact |
|-----------|--------|
| Approximate polygon boundaries (±5–15 km accuracy) | Some detections near forest edges may be incorrectly accepted or rejected |
| No sub-compartment precision | Cannot distinguish between forest compartment interiors and edges |
| No temporal validity | Polygons do not reflect current forest cover — deforestation is not tracked |
| No legal forest classification | Cannot distinguish Reserved Forest, Protected Forest, or Village Forest |
| Static dataset | Does not update unless manually replaced |

---

## Boundary Accuracy Estimate

Based on the approximate polygon construction method:
- **Interior of large forest zones:** ≥95% correct classification
- **Within 5 km of polygon boundaries:** 70–85% correct
- **Near complex terrain (ridges, valleys):** lower confidence

This means approximately **5–15% of marginal detections** (near polygon edges) may be
misclassified in either direction. This is a known limitation of the
`development_approximation` layer.

---

## Migration Plan: Authoritative FSI Data

To replace this layer with an authoritative dataset, the following must happen:

### Option A — Forest Survey of India (FSI) Open Data

1. Obtain the FSI forest cover shapefile from the **India State of Forest Report (ISFR)** portal:
   - URL: https://fsi.nic.in/forest-report
   - Typically available at 1:50,000 scale
2. The shapefile uses WGS84 (EPSG:4326) — compatible with Shapely directly
3. Replace `_load_forest_polygons()` to read from the FSI shapefile using `fiona` or `geopandas`
4. Update `FOREST_FILTER_SOURCE = "FSI"` in `forest_filter.py`
5. Update `AppHeader` label: "Approx. forest-region layer" → "Official FSI boundary"

### Option B — NRSC Land Use / Land Cover

1. Obtain NRSC LULC data for North India forest classes
2. Extract forest pixels, convert to polygon (union of adjacent rasters)
3. Same Shapely loading pipeline applies

### Migration Guard

**DO NOT** change `FOREST_FILTER_SOURCE` to `"FSI"` unless the actual FSI shapefile
has been loaded and the polygon quality has been manually verified. The string is
intentionally non-default to prevent accidental mislabeling.

```python
# forest_filter.py — only change after actual FSI data is loaded and tested:
FOREST_FILTER_SOURCE: str = "development_approximation"
```

---

## Impact on FireSight AI Claims

Given the current `development_approximation` layer:

### The system CAN validly claim:
- "Forest thermal anomalies detected in North India monitoring regions"
- "Detection passed approximate forest-region spatial filter"
- "Approximate forest-region layer active (development approximation)"

### The system MUST NOT claim:
- "Officially verified forest fire"
- "FSI boundary confirmed forest detection"
- "Legal forest territory detection"

This constraint is enforced in the UI via the `ForestFilterBadge` source label
and in the API via the `forest_filter_source` field in all status responses.

---

*Last updated: 2026-09-15 — Phase 2 Forest Detection Validation*  
*Maintained by: FireSight AI Development Team*
