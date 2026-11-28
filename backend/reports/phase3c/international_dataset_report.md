# Phase 3C — International Dataset Report (Stage 2)

**Status**: Dataset construction COMPLETE  
**Version**: v1  
**Built**: 2026-09-01  
**Source**: NASA FIRMS NASA FIRMS VIIRS_SNPP_SP  
**Region**: Australia_NSW_BlackSummer, Australia  

---

## 1. Dataset Statistics

| Metric | Value |
|---|---|
| Total FIRMS detections | 207,375 |
| Total fire events | 759 |
| Full grid shape | 450 rows × 350 cols |
| Patch size | 128 × 128 |
| Total patches | 12 |
| Sequence lengths | [3, 5] |
| Stride | 1 |

## 2. Split Summary

| Split | Period | Days |
|---|---|---|
| TRAIN | 2019-09-01 → 2019-12-31 | 122 |
| VAL   | 2020-01-01 → 2020-01-31 | 31 |
| TEST  | 2020-02-01 → 2020-03-31 | 60 |

## 3. Sequence Counts

| Key | Total | Usable | Pos-Target |
|---|---|---|---|
| test_L3 | 684 | 277 | 170 |
| test_L5 | 660 | 333 | 164 |
| train_L3 | 1,428 | 809 | 602 |
| train_L5 | 1,404 | 924 | 586 |
| val_L3 | 336 | 214 | 160 |
| val_L5 | 312 | 234 | 149 |

## 4. Quality

- Critical issues: 0
- Quality passed: True

## 5. Known Limitations

- **Centroid approximation**: Centroid approximation: one lit cell per event per day. Spatial fire extent is underrepresented.
- **Thin VAL split**: January 2020 only (~9 L=3, ~5 L=5 sequences).

## 6. Files

Datasets: `data/datasets/international/v1/`  
Metadata: `data/metadata/international/v1/`
