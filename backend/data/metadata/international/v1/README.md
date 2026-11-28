# FireSight AI — Phase 3C International Pretraining Dataset

**Version**: v1  
**Built**: 2026-09-01  
**Source**: NASA FIRMS NASA FIRMS VIIRS_SNPP_SP  
**Audit Period**: 2019-09-01 → 2020-03-31  

## Study Region

NSW/Victoria fireground corridor — 2019-2020 Black Summer. Major fronts: North Coast NSW, Snowy Mountains, East Gippsland VIC.

| Property | Value |
|---|---|
| Region | Australia_NSW_BlackSummer |
| Country | Australia |
| Bbox (W,S,E,N) | [148.0, -36.5, 151.5, -32.0] |
| Full grid shape | 450 rows × 350 cols |
| Cell size | 0.01° × 0.01° (≈1.1 km at equator) |

## Spatial Patching

| Property | Value |
|---|---|
| Patch size | 128 × 128 cells |
| Total patches | 12 (4 row-strips × 3 col-strips) |
| Unpadded patches | 6 |
| Padded edge patches | 6 |
| Padding strategy | Zero-padding; padded cells tracked with boolean mask |

## Splits

| Split | Period | Days | Rationale |
|---|---|---|---|
| TRAIN | 2019-09-01 → 2019-12-31 | 122 | Fire build-up and peak |
| VAL   | 2020-01-01 → 2020-01-31 | 31  | Continuing peak, temporally separate |
| TEST  | 2020-02-01 → 2020-03-31 | 60  | Wind-down and suppression |

> **VAL Limitation**: The VAL split covers only January 2020 (31 days). At stride=1 this yields ~9 L=3 sequences and ~5 L=5 sequences — sufficient for early-stopping signal but not for robust hyperparameter comparison. This limitation is explicitly documented and must be reported in the paper.

## Representation

> **CENTROID APPROXIMATION**: Daily rasters use Phase 3A event centroids.
> Each fire event → 1 lit cell per day. For Australian Black Summer fires
> (max 55 days, multi-km fronts), spatial extent is severely underrepresented.
> Target should be described as "predicted fire occurrence probability", not
> "predicted fire perimeter".

## Target Definition

The target `y` is a satellite-observation-derived proxy (NOT ground truth).
FIRMS detections are subject to cloud cover, overpass timing, confidence thresholds,
and 375-m pixel resolution limits.

## Quality

- Critical issues: 0
- Advisory issues (cross-split events): 33
- Quality passed: True
