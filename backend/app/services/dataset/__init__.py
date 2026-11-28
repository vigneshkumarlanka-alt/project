"""
FireSight AI — ML Dataset Package (Phase 3A)
=============================================

This package constructs a reproducible, leakage-resistant ML-ready dataset
from the Phase 2 FIRMS feasibility audit results.

Canonical region and split definitions live here so all sub-modules share
the same constants without circular imports.

IMPORTANT — Methodological notes
---------------------------------
1. SOURCE DATA: VIIRS S-NPP Standard Processing (quality-controlled archive).
   FIRMS detections are NOT complete ground-truth fire perimeters. They are
   satellite-observation-derived proxies subject to:
   - Cloud cover / smoke obscuration
   - Satellite overpass timing (~2 passes/day for VIIRS)
   - Detection confidence thresholds
   - Spatial resolution limits (375 m at nadir)
   - Missed sub-canopy fires
   The dataset target should always be described as a
   "satellite-observation-derived proxy target", not ground truth.

2. CENTROID APPROXIMATION (Phase 3A): Daily rasters are built from Phase 2
   event centroids, not raw detection positions. For multi-detection events,
   multiple hotspot positions are collapsed to the cluster centroid. This
   underestimates spatial extent within events. Phase 3B can replace this
   with raw detection re-fetch from FIRMS.

3. SPLIT DESIGN: Year-based chronological splits (2021=TRAIN, 2022=VAL,
   2023=TEST). Input and target timesteps for each sequence are fully
   contained within the split's calendar year, preventing temporal leakage.
"""

from __future__ import annotations

# -----------------------------------------------------------------------
# Canonical pilot region definitions
# -----------------------------------------------------------------------
# Bounding boxes: (west, south, east, north) WGS-84 decimal degrees.
# Same as Phase 2 audit — do not change without re-running Phase 2.
REGIONS: dict[str, dict] = {
    "Nainital": {
        "bbox": (78.9, 29.1, 80.0, 29.7),
        "state": "Uttarakhand",
        "notes": "Hill district; Kumaon division; fire season Mar–Jun",
    },
    "Almora": {
        "bbox": (79.0, 29.4, 80.0, 30.0),
        "state": "Uttarakhand",
        "notes": "Overlaps Nainital on S edge; dense chir-pine forests",
    },
    "Champawat": {
        "bbox": (80.0, 29.0, 80.7, 29.9),
        "state": "Uttarakhand",
        "notes": "Nepal border district; elevation 1000–3000 m",
    },
    "Bijapur": {
        "bbox": (80.5, 17.5, 81.3, 18.8),
        "state": "Chhattisgarh",
        "notes": "Bastar division; tropical dry-deciduous; fire season Feb–May",
    },
}

# -----------------------------------------------------------------------
# Canonical split definitions — MUST NOT be changed after dataset is built
# -----------------------------------------------------------------------
SPLIT_YEARS: dict[str, int] = {
    "train": 2021,
    "val":   2022,
    "test":  2023,
}

YEAR_TO_SPLIT: dict[int, str] = {v: k for k, v in SPLIT_YEARS.items()}

# -----------------------------------------------------------------------
# Dataset version — bump when pipeline or parameters change
# -----------------------------------------------------------------------
DATASET_VERSION = "v1"

# -----------------------------------------------------------------------
# Grid parameters
# -----------------------------------------------------------------------
CELL_SIZE_DEG: float = 0.01   # degrees per cell; ≈1.1 km at 29°N, ≈1.0 km at 18°N
CRS: str = "EPSG:4326"        # WGS-84 geographic

# -----------------------------------------------------------------------
# Sequence parameters
# -----------------------------------------------------------------------
SUPPORTED_SEQ_LENGTHS: tuple[int, ...] = (3, 5)

# -----------------------------------------------------------------------
# Audit period (must match Phase 2 — do not change)
# -----------------------------------------------------------------------
AUDIT_START_YEAR = 2021
AUDIT_END_YEAR   = 2023
