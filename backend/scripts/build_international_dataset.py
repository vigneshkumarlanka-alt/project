#!/usr/bin/env python3
"""
Phase 3C Stage 2 — Australian International Dataset Builder CLI

USAGE
-----
  cd backend/
  python3 scripts/build_international_dataset.py [--dry-run] [--version v1]

WHAT THIS DOES
--------------
1. Loads 207,375 raw FIRMS detections from data/feasibility/international/australia_raw.json
2. Clusters into fire events (same parameters as Phase 2 India)
3. Assigns events to chronological splits (TRAIN/VAL/TEST by date range)
4. Builds daily binary rasters for each split (centroid approximation)
5. Tiles each daily raster into 12 deterministic 128×128 patches
6. Constructs L=3 and L=5 sliding-window sequences per patch
7. Saves compressed .npz arrays and per-sequence metadata JSON
8. Writes dataset_manifest.json, split_manifest.json, grid_definitions.json,
   feature_schema.json, patch_manifest.json, quality_report.json, README.md

WHAT THIS DOES NOT DO
----------------------
- Does NOT contact the NASA FIRMS API
- Does NOT train any model
- Does NOT modify the Indian Dataset v1
- Does NOT fabricate any data
- Does NOT start Experiment A, B, C, or D
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("firesight.build_international")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FireSight AI — Phase 3C International Dataset Builder")
    p.add_argument("--version",  default="v1",   help="Dataset version tag (default: v1)")
    p.add_argument("--seq-len",  nargs="+", type=int, default=[3, 5], metavar="L")
    p.add_argument("--stride",   type=int, default=1, help="Sliding-window stride (default: 1)")
    p.add_argument("--raw-json", type=Path, default=None,
                   help="Path to australia_raw.json (default: data/feasibility/international/australia_raw.json)")
    p.add_argument("--output-dir", type=Path, default=None, help="Root data output dir (default: data/)")
    p.add_argument("--dry-run", action="store_true", help="Print plan only, do not write files")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    backend_dir = Path(__file__).resolve().parent.parent

    raw_json  = args.raw_json or (backend_dir / "data" / "feasibility" / "international" / "australia_raw.json")
    output_dir = args.output_dir or (backend_dir / "data")
    reports_dir = backend_dir / "reports" / "phase3c"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not raw_json.exists():
        logger.error("Raw FIRMS JSON not found: %s", raw_json)
        logger.error("Run scripts/international_feasibility.py first to download data.")
        sys.exit(1)

    logger.info("FireSight AI — Phase 3C International Dataset Construction")
    logger.info("Version:    %s", args.version)
    logger.info("Seq lens:   %s", args.seq_len)
    logger.info("Stride:     %d", args.stride)
    logger.info("Raw JSON:   %s", raw_json)
    logger.info("Output dir: %s", output_dir)

    if args.dry_run:
        logger.info("DRY RUN — will not write arrays")
        _dry_run(raw_json)
        return

    from app.services.dataset.international.builder import IntlDatasetBuilder

    builder  = IntlDatasetBuilder(
        raw_json_path=raw_json,
        output_base=output_dir,
        version=args.version,
        seq_lengths=tuple(args.seq_len),
        stride=args.stride,
    )
    manifest = builder.build()

    # Write final report
    _write_report(manifest, reports_dir, output_dir)
    _print_summary(manifest)


def _dry_run(raw_json: Path) -> None:
    import json
    from datetime import date
    from math import ceil
    from app.services.dataset.international import INTL_REGION, INTL_SPLITS, PATCH_SIZE
    from app.services.dataset.grid import RegionGrid
    from app.services.dataset.international.patches import make_patches

    with open(raw_json) as f:
        raw = json.load(f)
    print(f"\nDRY RUN SUMMARY")
    print(f"Raw detections:  {len(raw):,}")
    grid    = RegionGrid(region_name=INTL_REGION["name"], bbox=INTL_REGION["bbox"])
    patches = make_patches(grid, PATCH_SIZE)
    print(f"Grid shape:      {grid.shape}")
    print(f"Patches:         {len(patches)} ({ceil(grid.n_rows/PATCH_SIZE)} × {ceil(grid.n_cols/PATCH_SIZE)})")
    for split, (s, e) in INTL_SPLITS.items():
        print(f"Split {split.upper():6s}:  {s} → {e}  ({(e-s).days+1} days)")


def _write_report(manifest: dict, reports_dir: Path, output_dir: Path) -> None:
    seq = manifest.get("sequence_counts", {})
    splits_info = manifest.get("splits", {})

    rows = "\n".join(
        f"| {k} | {v['n_total']:,} | {v['n_usable']:,} | {v['n_pos_target']:,} |"
        for k, v in sorted(seq.items())
    )

    report = f"""# Phase 3C — International Dataset Report (Stage 2)

**Status**: Dataset construction COMPLETE  
**Version**: {manifest['dataset_version']}  
**Built**: {manifest['build_date'][:10]}  
**Source**: NASA FIRMS {manifest['source']}  
**Region**: {manifest['region']}, {manifest['country']}  

---

## 1. Dataset Statistics

| Metric | Value |
|---|---|
| Total FIRMS detections | {manifest['total_detections']:,} |
| Total fire events | {manifest['total_events']:,} |
| Full grid shape | {manifest['grid_shape'][0]} rows × {manifest['grid_shape'][1]} cols |
| Patch size | {manifest['patch_size']} × {manifest['patch_size']} |
| Total patches | {manifest['n_patches']} |
| Sequence lengths | {manifest['seq_lengths']} |
| Stride | {manifest['stride']} |

## 2. Split Summary

| Split | Period | Days |
|---|---|---|
| TRAIN | {splits_info.get('train', {}).get('start', '?')} → {splits_info.get('train', {}).get('end', '?')} | {splits_info.get('train', {}).get('n_days', '?')} |
| VAL   | {splits_info.get('val', {}).get('start', '?')} → {splits_info.get('val', {}).get('end', '?')} | {splits_info.get('val', {}).get('n_days', '?')} |
| TEST  | {splits_info.get('test', {}).get('start', '?')} → {splits_info.get('test', {}).get('end', '?')} | {splits_info.get('test', {}).get('n_days', '?')} |

## 3. Sequence Counts

| Key | Total | Usable | Pos-Target |
|---|---|---|---|
{rows}

## 4. Quality

- Critical issues: {manifest['quality_issues_critical']}
- Quality passed: {manifest['quality_passed']}

## 5. Known Limitations

- **Centroid approximation**: {manifest['representation_limitation']}
- **Thin VAL split**: January 2020 only (~9 L=3, ~5 L=5 sequences).

## 6. Files

Datasets: `data/datasets/international/{manifest['dataset_version']}/`  
Metadata: `data/metadata/international/{manifest['dataset_version']}/`
"""
    path = reports_dir / "international_dataset_report.md"
    with open(path, "w") as f:
        f.write(report)
    logger.info("Dataset report → %s", path)


def _print_summary(manifest: dict) -> None:
    seq = manifest.get("sequence_counts", {})
    print("\n" + "=" * 70)
    print("  PHASE 3C STAGE 2 — INTERNATIONAL DATASET CONSTRUCTION COMPLETE")
    print("=" * 70)
    print(f"\n  Region:      {manifest['region']}")
    print(f"  Detections:  {manifest['total_detections']:,}")
    print(f"  Events:      {manifest['total_events']:,}")
    print(f"  Grid:        {manifest['grid_shape'][0]}×{manifest['grid_shape'][1]} ({manifest['n_patches']} patches)")
    print(f"  Quality:     {'PASSED' if manifest['quality_passed'] else 'FAILED'}")
    print(f"\n  Sequences:")
    for k in sorted(seq):
        v = seq[k]
        print(f"    {k:14s}: {v['n_total']:6d} total, {v['n_usable']:4d} usable, {v['n_pos_target']:4d} pos-target")
    print(f"\n  Output: data/datasets/international/{manifest['dataset_version']}/")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
