# FireSight AI — FIRMS Feasibility Report

**Audit period**: 2021-01-01 → 2023-12-31  
**Sensor source**: VIIRS_SNPP_SP (VIIRS Suomi-NPP Standard Processing)  
**Clustering**: DBSCAN eps=5.0 km / 2 days, min_samples=1  

## Per-Region Summary

| Region | Total detections | Unique dates | Events | Events ≥3d | Events ≥5d | Mean dur | Median dur | Max dur | Seqs-3d | Seqs-5d |
|---|---|---|---|---|---|---|---|---|---|---|
| Nainital | 10119 | 512 | 2127 | 204 | 48 | 1.45 | 1 | 32 | 226 | 149 |
| Almora | 10034 | 400 | 1992 | 214 | 47 | 1.5 | 1 | 16 | 174 | 116 |
| Champawat | 10268 | 316 | 1471 | 140 | 39 | 1.48 | 1 | 29 | 141 | 96 |
| Bijapur | 17458 | 599 | 2887 | 309 | 64 | 1.48 | 1 | 23 | 252 | 164 |

## State Aggregates

### Uttarakhand
- Regions: Nainital, Almora, Champawat
- Total detections: 30421
- Unique detection dates: 567
- Events: 5590 (≥3d: 558, ≥5d: 134)
- Duration: mean=1.47d, median=1d, max=32d
- Usable sequences: 3-day=541, 5-day=361

### Chhattisgarh
- Regions: Bijapur
- Total detections: 17458
- Unique detection dates: 599
- Events: 2887 (≥3d: 309, ≥5d: 64)
- Duration: mean=1.48d, median=1d, max=23d
- Usable sequences: 3-day=252, 5-day=164

## Clustering Parameters

- **Spatial threshold (eps_km)**: 5.0 km
- **Temporal threshold (eps_days)**: 2 days
- **Minimum samples**: 1 (isolated detections included as single-detection events)
- **Metric**: Euclidean in combined space-time space (temporal axis scaled so eps_days ≡ eps_km)
- **Coordinate system**: WGS-84 decimal degrees; Haversine distance for spatial component

## Data Quality Notes

### Nainital
- Zero-detection days: 53.2% of audit period
- Potential 7d+ data gap runs: 17
  - 2021-05-28 → 2021-06-06 (10 days)
  - 2021-06-15 → 2021-06-24 (10 days)
  - 2021-07-03 → 2021-10-09 (99 days)
  - 2021-10-17 → 2021-10-26 (10 days)
  - 2021-11-29 → 2021-12-06 (8 days)

### Almora
- Zero-detection days: 63.5% of audit period
- Potential 7d+ data gap runs: 9
  - 2021-05-27 → 2021-06-06 (11 days)
  - 2021-06-10 → 2022-01-02 (207 days)
  - 2022-01-04 → 2022-01-13 (10 days)
  - 2022-01-15 → 2022-01-29 (15 days)
  - 2022-02-03 → 2022-02-10 (8 days)

### Champawat
- Zero-detection days: 71.1% of audit period
- Potential 7d+ data gap runs: 12
  - 2021-06-10 → 2021-12-24 (198 days)
  - 2021-12-26 → 2022-01-14 (20 days)
  - 2022-01-16 → 2022-01-29 (14 days)
  - 2022-01-31 → 2022-03-01 (30 days)
  - 2022-03-13 → 2022-03-20 (8 days)

### Bijapur
- Zero-detection days: 45.3% of audit period
- Potential 7d+ data gap runs: 14
  - 2021-06-22 → 2021-06-28 (7 days)
  - 2021-06-30 → 2021-07-15 (16 days)
  - 2021-07-18 → 2021-08-09 (23 days)
  - 2021-08-13 → 2021-08-22 (10 days)
  - 2021-08-25 → 2021-09-10 (17 days)
