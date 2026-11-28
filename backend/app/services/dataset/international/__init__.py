"""
FireSight AI — International Dataset Package (Phase 3C, Stage 2)
=================================================================

Implements the Australian Black Summer (2019-2020) pretraining dataset.
Uses the SAME fundamental representation as Indian Dataset v1:
  - NASA FIRMS VIIRS_SNPP_SP binary fire masks
  - 0.01° × 0.01° grid cells
  - Daily binary rasters
  - L=3 and L=5 chronological sequences
  - Next-day prediction target

LOCKED DESIGN DECISIONS (authorised by user 2026-09-01)
---------------------------------------------------------
Study region:  Australia — NSW/Victoria Black Summer corridor
Bbox:          (148.0, -36.5, 151.5, -32.0) west/south/east/north WGS-84
FIRMS product: VIIRS_SNPP_SP
Audit period:  2019-09-01 → 2020-03-31 (212 days)

Chronological splits (season-phase based, not year-based):
  TRAIN : 2019-09-01 → 2019-12-31  (122 days — fire build-up and peak)
  VAL   : 2020-01-01 → 2020-01-31  (31 days  — continuing peak)
  TEST  : 2020-02-01 → 2020-03-31  (60 days  — wind-down and suppression)

Spatial patching:
  Full grid:  450 rows × 350 cols (at 0.01°)
  Patch size: 128 × 128 cells (deterministic, no randomness)
  Patch grid: 4 row-strips × 3 col-strips = 12 spatial patches
  Padding:    Zero-padding at right/top edges; padding mask tracked per patch

KNOWN LIMITATIONS (documented)
-------------------------------
1. Centroid approximation: same as Phase 3A — one lit cell per event per day.
   For large Australian fires (max 55-day duration, multi-km extent), this
   severely underestimates spatial coverage. Documented explicitly.
2. Thin VAL split: L=3 yields ~9 sequences, L=5 yields ~5 sequences.
   Use longer early-stopping patience to compensate.
3. The international dataset is NOT directly comparable to Indian dataset
   in scale (207K detections vs 10-17K per Indian region per year).

DATA PROVENANCE
---------------
Source:          NASA FIRMS VIIRS_SNPP_SP
Raw file:        data/feasibility/international/australia_raw.json
Acquisition:     2026-09-01 (live API call — documented in feasibility report)
Processing:      Phase 3C Stage 2 builder
Clustering:      BallTree haversine + union-find (eps_km=5, eps_days=2)
Rasterization:   Event centroid → grid cell (centroid approximation)
"""
from __future__ import annotations

from datetime import date

# ─────────────────────────────────────────────────────────────────────────────
# International region definition
# ─────────────────────────────────────────────────────────────────────────────
INTL_REGION: dict = {
    "name":        "Australia_NSW_BlackSummer",
    "country":     "Australia",
    "bbox":        (148.0, -36.5, 151.5, -32.0),   # west, south, east, north
    "source":      "VIIRS_SNPP_SP",
    "description": (
        "NSW/Victoria fireground corridor — 2019-2020 Black Summer. "
        "Major fronts: North Coast NSW, Snowy Mountains, East Gippsland VIC."
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# Chronological splits (date-based, not year-based)
# ─────────────────────────────────────────────────────────────────────────────
INTL_SPLITS: dict[str, tuple[date, date]] = {
    "train": (date(2019, 9, 1),  date(2019, 12, 31)),
    "val":   (date(2020, 1, 1),  date(2020, 1, 31)),
    "test":  (date(2020, 2, 1),  date(2020, 3, 31)),
}

INTL_SPLIT_RATIONALE: dict[str, str] = {
    "train": "Sep–Dec 2019: fire build-up and peak (temporally earliest)",
    "val":   "Jan 2020: continuing peak, temporally separate from training",
    "test":  "Feb–Mar 2020: wind-down and suppression, fully held out",
}

INTL_VAL_LIMITATION: str = (
    "The VAL split covers only January 2020 (31 days). At stride=1 this yields "
    "~9 L=3 sequences and ~5 L=5 sequences — sufficient for early-stopping "
    "signal but not for robust hyperparameter comparison. "
    "This limitation is explicitly documented and must be reported in the paper."
)

# ─────────────────────────────────────────────────────────────────────────────
# Spatial patching parameters
# ─────────────────────────────────────────────────────────────────────────────
PATCH_SIZE: int = 128     # cells per patch side (H and W)

# ─────────────────────────────────────────────────────────────────────────────
# Dataset versioning
# ─────────────────────────────────────────────────────────────────────────────
INTL_DATASET_VERSION: str = "v1"

# ─────────────────────────────────────────────────────────────────────────────
# Sequence parameters (same as Indian dataset)
# ─────────────────────────────────────────────────────────────────────────────
INTL_SEQ_LENGTHS: tuple[int, ...] = (3, 5)

# ─────────────────────────────────────────────────────────────────────────────
# Cell size (identical to Indian dataset)
# ─────────────────────────────────────────────────────────────────────────────
CELL_SIZE_DEG: float = 0.01
