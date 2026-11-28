#!/usr/bin/env python3
"""
Phase 3A Dataset Construction Script — FireSight AI

USAGE
-----
From the backend/ directory:

    python3 scripts/build_dataset.py [OPTIONS]

OPTIONS
-------
    --version VERSION   Dataset version tag (default: v1).
    --seq-len L [L...]  Sequence lengths to build (default: 3 5).
    --stride N          Sliding-window stride in days (default: 1).
    --phase2-dir DIR    Path to Phase 2 audit JSONs (default: data/feasibility/).
    --output-dir DIR    Root output directory (default: data/).
    --dry-run           Run quality checks and print summary without writing arrays.

WHAT THIS SCRIPT DOES
---------------------
1. Loads Phase 2 event JSONs from data/feasibility/.
2. Runs 14 data-quality checks.
3. Assigns events to year-based chronological splits:
     TRAIN=2021, VAL=2022, TEST=2023.
4. Verifies temporal and spatial leakage constraints.
5. Builds daily binary rasters from event centroids (centroid approximation).
6. Constructs sliding-window sequences of length L.
7. Writes compressed numpy arrays, per-sequence metadata, and all manifests.
8. Prints the Phase 3A dataset summary.

WHAT THIS SCRIPT DOES NOT DO
------------------------------
- Does NOT contact the NASA FIRMS API (works entirely offline from Phase 2 JSONs).
- Does NOT train any model.
- Does NOT fabricate features or labels.
- Does NOT randomly shuffle or oversample the dataset.
- Does NOT start Phase 3B or any downstream experiment.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running from backend/ directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("firesight.build_dataset")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FireSight AI — Phase 3A Dataset Builder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--version", default="v1",
        help="Dataset version tag (default: v1)",
    )
    parser.add_argument(
        "--seq-len", nargs="+", type=int, default=[3, 5], metavar="L",
        help="Sequence length(s) to build (default: 3 5)",
    )
    parser.add_argument(
        "--stride", type=int, default=1,
        help="Sliding-window stride in days (default: 1 = overlapping)",
    )
    parser.add_argument(
        "--phase2-dir", type=Path, default=None,
        help="Path to Phase 2 audit JSON directory (default: data/feasibility/)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Root output directory (default: data/)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Quality-check and print summary without writing arrays",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    backend_dir = Path(__file__).resolve().parent.parent

    phase2_dir = args.phase2_dir or (backend_dir / "data" / "feasibility")
    output_dir = args.output_dir or (backend_dir / "data")

    logger.info("FireSight AI — Phase 3A Dataset Construction")
    logger.info("Version      : %s", args.version)
    logger.info("Seq lengths  : %s", args.seq_len)
    logger.info("Stride       : %d", args.stride)
    logger.info("Phase 2 dir  : %s", phase2_dir)
    logger.info("Output dir   : %s", output_dir)
    logger.info("Dry run      : %s", args.dry_run)

    if args.dry_run:
        logger.info("DRY RUN — will not write arrays")

    from app.services.dataset.builder import DatasetBuilder

    builder = DatasetBuilder(
        phase2_dir=phase2_dir,
        output_base=output_dir,
        version=args.version,
        seq_lengths=tuple(args.seq_len),
        stride=args.stride,
    )

    if args.dry_run:
        # Only run quality checks and split assignment
        _dry_run(builder)
        return

    manifest = builder.build()
    _print_summary(manifest)


def _dry_run(builder) -> None:
    """Run quality + split checks and print summary without writing files."""
    import json
    from app.services.dataset.grid import make_region_grids
    from app.services.dataset.quality import (
        QualityReport, check_cross_region_duplicates,
        check_train_test_event_overlap, validate_events,
    )
    from app.services.dataset.splits import (
        assign_all_splits, check_temporal_leakage, check_spatial_leakage,
    )
    from app.services.dataset import REGIONS

    events_by_region = builder._load_phase2_events()
    total = sum(len(e) for e in events_by_region.values())
    quality_report = QualityReport(
        version=builder.version,
        regions_checked=list(REGIONS.keys()),
        total_events_checked=total,
    )
    for region_name, events in events_by_region.items():
        bbox = REGIONS[region_name]["bbox"]
        issues = validate_events(region_name, events, bbox)
        quality_report.record_issues(issues)

    cross_dups = check_cross_region_duplicates(events_by_region)
    quality_report.cross_region_duplicates = cross_dups

    split_assignments = assign_all_splits(events_by_region)
    temporal_issues = check_temporal_leakage(split_assignments)
    spatial_candidates = check_spatial_leakage(split_assignments)
    overlap = check_train_test_event_overlap(split_assignments)
    grids = make_region_grids()

    print("\n" + "=" * 60)
    print("DRY RUN SUMMARY")
    print("=" * 60)
    print(f"Total events checked: {total}")
    print(f"Quality issues:       {len(quality_report.all_issues)}")
    print(f"Cross-region dups:    {len(cross_dups)}")
    print(f"Temporal leakage:     {len(temporal_issues)}")
    print(f"Spatial candidates:   {len(spatial_candidates)}")
    print(f"Train/test overlap:   {len(overlap)}")
    print("\nSplit counts:")
    for region, splits in split_assignments.items():
        for split, evs in splits.items():
            print(f"  {region:12s} {split:5s}: {len(evs):5d} events")
    print("\nGrids:")
    for name, g in grids.items():
        print(f"  {name:12s}: shape={g.shape} n_cells={g.n_cells:,}")
    print("=" * 60 + "\n")


def _print_summary(manifest: dict) -> None:
    print("\n" + "=" * 60)
    print("PHASE 3A DATASET CONSTRUCTION — COMPLETE")
    print("=" * 60)
    print(f"Version       : {manifest['dataset_version']}")
    print(f"Built         : {manifest['build_date']}")
    print(f"Source        : {manifest['source']}")
    print(f"Regions       : {', '.join(manifest['regions'])}")
    print(f"Splits        : TRAIN={manifest['split_years']['train']} "
          f"VAL={manifest['split_years']['val']} "
          f"TEST={manifest['split_years']['test']}")
    print(f"Seq lengths   : {manifest['seq_lengths']}")
    print(f"Stride        : {manifest['stride']}")
    print()
    print("Sequence counts (all regions combined):")
    for k, v in sorted(manifest["sequence_counts"]["total_by_split_len"].items()):
        usable = manifest["sequence_counts"]["usable_by_split_len"].get(k, "?")
        print(f"  {k:20s}: {v:6d} total, {usable:6} usable")
    print()
    q = manifest["quality_summary"]
    print("Quality:")
    print(f"  Overall passed       : {q['passed']}")
    print(f"  Issues               : {q['n_issues']}")
    print(f"  Cross-region dups    : {q['cross_region_duplicates']}")
    print(f"  Temporal leakage     : {q['temporal_leakage_issues']}")
    print(f"  Spatial candidates   : {q['spatial_leakage_candidates']}")
    print(f"  Train/test overlap   : {q['train_test_overlap']}")
    print()
    print(f"Output: {manifest.get('files_written', ['?'])[0].rsplit('/', 4)[0]}/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
