# FireSight AI — Phase 3A ML Dataset

**Version**: v1  
**Built**: 2026-09-01  
**Source**: NASA FIRMS VIIRS_SNPP_SP (2021–2023)  
**Audit period**: 2021-01-01 → 2023-12-31  

## Dataset Structure

```
data/
  raw/                  ← empty (Phase 3B will populate with raw detection JSONL)
  feasibility/          ← Phase 2 outputs (DO NOT MODIFY)
  processed/v1/         ← Daily binary rasters per region/split (.npz)
  datasets/v1/          ← Sequence arrays per region/split/length (.npz)
  metadata/v1/          ← Manifests, schemas, quality report, this README
```

## Grids

| Region | Shape (H×W) | Origin (lat, lon) | N cells |
|---|---|---|---|
| Nainital | 60×110 | (29.10°N, 78.90°E) | 6,600 |
| Almora | 61×100 | (29.40°N, 79.00°E) | 6,100 |
| Champawat | 90×71 | (29.00°N, 80.00°E) | 6,390 |
| Bijapur | 131×80 | (17.50°N, 80.50°E) | 10,480 |

Cell size: **0.01° × 0.01°** (≈1.1 km latitude, ≈0.87–0.97 km longitude).  
CRS: **EPSG:4326** (WGS-84 geographic).  
Row convention: **row 0 = southernmost** (latitude increases with row index).

## Splits

| Split | Year | Rationale |
|---|---|---|
| TRAIN | 2021 | Earliest year — model sees earlier seasons |
| VAL   | 2022 | Middle year — hyperparameter selection |
| TEST  | 2023 | Latest year — held-out final evaluation |

**Leakage prevention**: Input AND target days of each sequence are
fully contained within the split's calendar year.

## Sequences

Format: `X` shape **(N, L, H, W)** uint8, `y` shape **(N, H, W)** uint8.

- `X[i, t, :, :]` = binary raster for input day t of sequence i
- `y[i, :, :]`    = binary raster for prediction day (day L of sequence i)
- Stride: 1 (all overlapping windows; use stride=L for non-overlapping)

## Target Definition

> **IMPORTANT**: The target `y` is a **satellite-observation-derived proxy**,
> NOT ground-truth fire presence. FIRMS detections are subject to cloud cover,
> overpass timing, confidence thresholds, and 375-m spatial resolution limits.
> Do not interpret a zero target cell as confirmed absence of fire.

## Phase 3A Limitation: Centroid Approximation

Daily rasters in Phase 3A are built from Phase 2 event centroids.
A multi-detection event covering multiple grid cells is represented
by ONE lit cell per day (at the cluster centroid).
Phase 3B will replace this with exact per-detection rasterization
using a re-fetch of raw FIRMS data.

## Feature Schema

See `feature_schema.json`. Phase 3A implements only `firms_fire_mask`.
ERA5 weather, NDVI, and SRTM elevation are planned for future phases.
Stub providers raise `FeatureNotAvailableError` — they never silently
return zeros.