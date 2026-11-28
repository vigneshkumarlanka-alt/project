"""
Dataset builder orchestrator for FireSight AI — Phase 3A.

ORCHESTRATION SEQUENCE
-----------------------
1.  Validate output directory / version tag.
2.  Load Phase 2 event JSON files for all four regions.
3.  Run data-quality checks on event data.
4.  Create RegionGrid objects for all regions.
5.  Assign events to year-based splits (TRAIN=2021, VAL=2022, TEST=2023).
6.  Run temporal and spatial leakage checks.
7.  Check train/test event_id overlap.
8.  For each region × split (year):
        a. Build daily rasters from event centroids (centroid approximation).
        b. Save rasters as a compressed .npz to data/processed/.
9.  For each region × split × seq_len:
        a. Build all sequences (stride=1 default).
        b. Save X/y arrays as .npz to data/datasets/.
        c. Save per-sequence metadata JSON.
10. Write feature schema JSON (data/metadata/).
11. Write split manifest JSON (data/metadata/).
12. Write full quality report JSON (data/metadata/).
13. Write dataset README (data/metadata/).
14. Write dataset manifest JSON summarising everything.

INPUTS  : backend/data/feasibility/*_audit.json  (Phase 2 outputs)
OUTPUTS : backend/data/{processed,datasets,metadata}/  (Phase 3A outputs)

The feasibility/ directory is NEVER modified.
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from app.services.dataset import (
    DATASET_VERSION,
    REGIONS,
    SPLIT_YEARS,
    SUPPORTED_SEQ_LENGTHS,
)
from app.services.dataset.grid import RegionGrid, make_region_grids
from app.services.dataset.quality import (
    QualityReport,
    check_cross_region_duplicates,
    check_train_test_event_overlap,
    validate_events,
)
from app.services.dataset.sequences import (
    SequenceBuilder,
    build_daily_rasters,
    build_sequence_summary,
    sequences_to_arrays,
)
from app.services.dataset.splits import (
    assign_all_splits,
    build_split_manifest,
    check_spatial_leakage,
    check_temporal_leakage,
)
from app.services.dataset.feature_providers import FeatureRegistry

logger = logging.getLogger("firesight.dataset.builder")

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent  # backend/


class DatasetBuilder:
    """
    Orchestrates Phase 3A dataset construction from Phase 2 event JSONs.

    Parameters
    ----------
    phase2_dir  : Path to backend/data/feasibility/ (Phase 2 outputs).
    output_base : Path to backend/data/ (root for all Phase 3A outputs).
    version     : Dataset version string (default "v1"). Bump on any change.
    seq_lengths : Tuple of sequence lengths to build (default (3, 5)).
    stride      : Sliding-window stride (default 1 = all overlapping windows).
    """

    def __init__(
        self,
        phase2_dir: Path | str | None = None,
        output_base: Path | str | None = None,
        version: str = DATASET_VERSION,
        seq_lengths: tuple[int, ...] = SUPPORTED_SEQ_LENGTHS,
        stride: int = 1,
    ):
        self.phase2_dir = Path(phase2_dir) if phase2_dir else BASE_DIR / "data" / "feasibility"
        self.output_base = Path(output_base) if output_base else BASE_DIR / "data"
        self.version = version
        self.seq_lengths = seq_lengths
        self.stride = stride

        # Derived output paths
        self.processed_dir = self.output_base / "processed" / version
        self.datasets_dir  = self.output_base / "datasets"  / version
        self.metadata_dir  = self.output_base / "metadata"  / version

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def build(self) -> dict[str, Any]:
        """
        Run the full Phase 3A dataset construction pipeline.

        Returns a summary dict (also written to metadata/dataset_manifest.json).
        """
        logger.info("=" * 60)
        logger.info("FireSight AI — Phase 3A Dataset Builder")
        logger.info("Version: %s | Seq lengths: %s | Stride: %d",
                    self.version, self.seq_lengths, self.stride)
        logger.info("Phase 2 source: %s", self.phase2_dir)
        logger.info("Output base:    %s", self.output_base)
        logger.info("=" * 60)

        self._create_directories()

        # Step 2: Load Phase 2 events
        events_by_region = self._load_phase2_events()

        # Step 3: Quality checks
        quality_report = self._run_quality_checks(events_by_region)

        # Step 4: Grids
        grids = make_region_grids()
        self._log_grids(grids)

        # Step 5: Split assignment
        split_assignments = assign_all_splits(events_by_region)

        # Step 6: Temporal & spatial leakage checks
        temporal_issues = check_temporal_leakage(split_assignments)
        spatial_candidates = check_spatial_leakage(split_assignments)

        # Step 7: Train/test overlap
        overlap_violations = check_train_test_event_overlap(split_assignments)
        quality_report.train_test_overlap_violations = overlap_violations

        # Fail hard if temporal leakage found (spatial is advisory)
        if temporal_issues:
            raise RuntimeError(
                f"TEMPORAL LEAKAGE DETECTED: {len(temporal_issues)} issues. "
                "Do not proceed with a leaking dataset. Fix split strategy."
            )
        if overlap_violations:
            raise RuntimeError(
                f"TRAIN/TEST OVERLAP DETECTED: {len(overlap_violations)} violations."
            )

        # Step 8: Build daily rasters and Step 9: sequences
        sequence_summaries: dict[str, Any] = {}
        total_sequences: dict[str, int] = {}

        for region_name, region_cfg in REGIONS.items():
            grid = grids[region_name]
            region_events = split_assignments[region_name]
            sequence_summaries[region_name] = {}

            for split_name, split_year in SPLIT_YEARS.items():
                events_in_split = region_events.get(split_name, [])

                # Step 8a: Daily rasters
                rasters = build_daily_rasters(events_in_split, grid, split_year)

                # Save rasters
                raster_path = self._raster_path(region_name, split_name)
                self._save_rasters(rasters, raster_path)

                # Step 9: Sequences for each length
                region_seq_summaries = []
                for L in self.seq_lengths:
                    builder = SequenceBuilder(
                        grid=grid,
                        seq_len=L,
                        year=split_year,
                        split=split_name,
                        stride=self.stride,
                    )
                    sequences = builder.build(rasters)

                    # Pack into arrays
                    X_all, y_all, metadata = sequences_to_arrays(sequences)

                    # Save arrays
                    seq_path = self._sequence_path(region_name, split_name, L)
                    seq_meta_path = self._sequence_meta_path(region_name, split_name, L)
                    self._save_sequences(X_all, y_all, seq_path)
                    self._save_json(metadata, seq_meta_path)

                    # Summary
                    summary = build_sequence_summary(
                        sequences, region_name, split_name, L, self.stride
                    )
                    region_seq_summaries.append(summary)

                    key = f"{region_name}_{split_name}_L{L}"
                    total_sequences[key] = summary["n_total_sequences"]

                sequence_summaries[region_name][split_name] = region_seq_summaries

        # Steps 10–14: Write metadata files
        split_manifest = build_split_manifest(
            split_assignments, temporal_issues, spatial_candidates
        )
        self._save_json(split_manifest, self.metadata_dir / "split_manifest.json")

        feature_schema = FeatureRegistry.to_schema_dict()
        self._save_json(feature_schema, self.metadata_dir / "feature_schema.json")

        quality_dict = quality_report.to_dict()
        self._save_json(quality_dict, self.metadata_dir / "quality_report.json")

        grid_schema = {name: g.to_dict() for name, g in grids.items()}
        self._save_json(grid_schema, self.metadata_dir / "grid_definitions.json")

        dataset_manifest = self._build_dataset_manifest(
            quality_dict, split_manifest, sequence_summaries,
            temporal_issues, spatial_candidates, grids,
        )
        self._save_json(dataset_manifest, self.metadata_dir / "dataset_manifest.json")

        self._write_readme(dataset_manifest, grids)

        logger.info("=" * 60)
        logger.info("Phase 3A dataset construction COMPLETE.")
        logger.info("Outputs: %s", self.output_base)
        logger.info("=" * 60)
        return dataset_manifest

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _create_directories(self) -> None:
        for region_name in REGIONS:
            for split_name in SPLIT_YEARS:
                (self.processed_dir / region_name / split_name).mkdir(parents=True, exist_ok=True)
                (self.datasets_dir / region_name / split_name).mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Output directories created under %s", self.output_base)

    def _load_phase2_events(self) -> dict[str, list[dict[str, Any]]]:
        events_by_region: dict[str, list[dict]] = {}
        for region_name in REGIONS:
            json_path = self.phase2_dir / f"{region_name.lower()}_audit.json"
            if not json_path.exists():
                raise FileNotFoundError(
                    f"Phase 2 audit JSON not found: {json_path}. "
                    "Run scripts/firms_feasibility_audit.py first."
                )
            with open(json_path) as f:
                data = json.load(f)
            events = data.get("events", [])
            events_by_region[region_name] = events
            logger.info("Loaded %d events for %s from %s", len(events), region_name, json_path.name)
        return events_by_region

    def _run_quality_checks(
        self, events_by_region: dict[str, list[dict[str, Any]]]
    ) -> QualityReport:
        total = sum(len(e) for e in events_by_region.values())
        report = QualityReport(
            version=self.version,
            regions_checked=list(REGIONS.keys()),
            total_events_checked=total,
        )
        for region_name, events in events_by_region.items():
            bbox = REGIONS[region_name]["bbox"]
            issues = validate_events(region_name, events, bbox)
            report.record_issues(issues)
            logger.info(
                "Quality check %s: %d events, %d issues",
                region_name, len(events), len(issues),
            )
        cross_dups = check_cross_region_duplicates(events_by_region)
        report.cross_region_duplicates = cross_dups
        logger.info(
            "Cross-region duplicates: %d pairs (expected ≥0 for Nainital/Almora overlap)",
            len(cross_dups),
        )
        return report

    def _log_grids(self, grids: dict[str, RegionGrid]) -> None:
        for name, g in grids.items():
            logger.info(
                "Grid %s: origin=(%.2f°N, %.2f°E) shape=%s n_cells=%d",
                name, g.origin_lat, g.origin_lon, g.shape, g.n_cells,
            )

    def _raster_path(self, region: str, split: str) -> Path:
        return self.processed_dir / region / split / "daily_rasters.npz"

    def _sequence_path(self, region: str, split: str, L: int) -> Path:
        return self.datasets_dir / region / split / f"sequences_L{L}.npz"

    def _sequence_meta_path(self, region: str, split: str, L: int) -> Path:
        return self.datasets_dir / region / split / f"sequences_L{L}_meta.json"

    def _save_rasters(self, rasters: dict[date, np.ndarray], path: Path) -> None:
        dates_sorted = sorted(rasters.keys())
        date_ints = np.array([d.toordinal() for d in dates_sorted], dtype=np.int32)
        raster_stack = np.stack([rasters[d] for d in dates_sorted], axis=0)
        np.savez_compressed(path, dates_ordinal=date_ints, rasters=raster_stack)
        logger.info(
            "Saved rasters: %s | shape=%s | size=%.1f KB",
            path.name, raster_stack.shape, path.stat().st_size / 1024,
        )

    def _save_sequences(
        self, X_all: np.ndarray, y_all: np.ndarray, path: Path
    ) -> None:
        np.savez_compressed(path, X=X_all, y=y_all)
        size_kb = path.stat().st_size / 1024
        logger.info(
            "Saved sequences: %s | X=%s y=%s | size=%.1f KB",
            path.name, X_all.shape, y_all.shape, size_kb,
        )

    def _save_json(self, data: Any, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info("Saved JSON: %s", path.name)

    def _build_dataset_manifest(
        self,
        quality_dict: dict,
        split_manifest: dict,
        sequence_summaries: dict,
        temporal_issues: list,
        spatial_candidates: list,
        grids: dict[str, RegionGrid],
    ) -> dict[str, Any]:
        # Aggregate sequence counts
        total_by_split_len: dict[str, int] = {}
        usable_by_split_len: dict[str, int] = {}
        for region, splits in sequence_summaries.items():
            for split, summaries in splits.items():
                for s in summaries:
                    k = f"L{s['seq_len']}_{split}"
                    total_by_split_len[k] = total_by_split_len.get(k, 0) + s["n_total_sequences"]
                    usable_by_split_len[k] = usable_by_split_len.get(k, 0) + s["n_usable_sequences"]

        return {
            "dataset_version": self.version,
            "build_date": str(date.today()),
            "source": "NASA FIRMS VIIRS_SNPP_SP (2021–2023)",
            "audit_period": "2021-01-01 → 2023-12-31",
            "regions": list(REGIONS.keys()),
            "split_strategy": "year_based_chronological",
            "split_years": SPLIT_YEARS,
            "seq_lengths": list(self.seq_lengths),
            "stride": self.stride,
            "grid_cell_size_deg": 0.01,
            "crs": "EPSG:4326",
            "grids": {name: {"shape": list(g.shape), "n_cells": g.n_cells} for name, g in grids.items()},
            "centroid_approximation_note": (
                "Phase 3A rasters are built from Phase 2 event centroids, not raw "
                "detection positions. Multi-detection events are collapsed to one cell. "
                "Phase 3B will replace this with per-detection rasterization."
            ),
            "target_definition": (
                "Binary raster for day t+1 derived from FIRMS satellite observations. "
                "This is a satellite-observation-derived PROXY TARGET, not ground truth. "
                "Limitations: cloud cover, overpass timing, confidence filtering, "
                "375-m VIIRS pixels, sub-canopy fire misses."
            ),
            "quality_summary": {
                "passed": quality_dict["overall_passed"],
                "n_issues": quality_dict["n_issues_total"],
                "cross_region_duplicates": quality_dict["n_cross_region_duplicates"],
                "temporal_leakage_issues": len(temporal_issues),
                "spatial_leakage_candidates": len(spatial_candidates),
                "train_test_overlap": len(quality_dict.get("train_test_overlap_violations", [])),
            },
            "sequence_counts": {
                "total_by_split_len": total_by_split_len,
                "usable_by_split_len": usable_by_split_len,
            },
            "sequence_summaries": sequence_summaries,
            "files_written": self._enumerate_outputs(),
        }

    def _enumerate_outputs(self) -> list[str]:
        outputs = []
        for region_name in REGIONS:
            for split_name in SPLIT_YEARS:
                outputs.append(str(self._raster_path(region_name, split_name)))
                for L in self.seq_lengths:
                    outputs.append(str(self._sequence_path(region_name, split_name, L)))
                    outputs.append(str(self._sequence_meta_path(region_name, split_name, L)))
        for name in ["split_manifest", "feature_schema", "quality_report",
                     "grid_definitions", "dataset_manifest", "README"]:
            outputs.append(str(self.metadata_dir / f"{name}.json"))
        return outputs

    def _write_readme(self, manifest: dict, grids: dict[str, RegionGrid]) -> None:
        lines = [
            "# FireSight AI — Phase 3A ML Dataset",
            "",
            f"**Version**: {self.version}  ",
            f"**Built**: {manifest['build_date']}  ",
            f"**Source**: {manifest['source']}  ",
            f"**Audit period**: {manifest['audit_period']}  ",
            "",
            "## Dataset Structure",
            "",
            "```",
            "data/",
            "  raw/                  ← empty (Phase 3B will populate with raw detection JSONL)",
            "  feasibility/          ← Phase 2 outputs (DO NOT MODIFY)",
            "  processed/v1/         ← Daily binary rasters per region/split (.npz)",
            "  datasets/v1/          ← Sequence arrays per region/split/length (.npz)",
            "  metadata/v1/          ← Manifests, schemas, quality report, this README",
            "```",
            "",
            "## Grids",
            "",
            "| Region | Shape (H×W) | Origin (lat, lon) | N cells |",
            "|---|---|---|---|",
        ]
        for name, g in grids.items():
            lines.append(
                f"| {name} | {g.n_rows}×{g.n_cols} | "
                f"({g.origin_lat:.2f}°N, {g.origin_lon:.2f}°E) | {g.n_cells:,} |"
            )
        lines += [
            "",
            "Cell size: **0.01° × 0.01°** (≈1.1 km latitude, ≈0.87–0.97 km longitude).  ",
            "CRS: **EPSG:4326** (WGS-84 geographic).  ",
            "Row convention: **row 0 = southernmost** (latitude increases with row index).",
            "",
            "## Splits",
            "",
            "| Split | Year | Rationale |",
            "|---|---|---|",
            "| TRAIN | 2021 | Earliest year — model sees earlier seasons |",
            "| VAL   | 2022 | Middle year — hyperparameter selection |",
            "| TEST  | 2023 | Latest year — held-out final evaluation |",
            "",
            "**Leakage prevention**: Input AND target days of each sequence are",
            "fully contained within the split's calendar year.",
            "",
            "## Sequences",
            "",
            "Format: `X` shape **(N, L, H, W)** uint8, `y` shape **(N, H, W)** uint8.",
            "",
            "- `X[i, t, :, :]` = binary raster for input day t of sequence i",
            "- `y[i, :, :]`    = binary raster for prediction day (day L of sequence i)",
            "- Stride: 1 (all overlapping windows; use stride=L for non-overlapping)",
            "",
            "## Target Definition",
            "",
            "> **IMPORTANT**: The target `y` is a **satellite-observation-derived proxy**,",
            "> NOT ground-truth fire presence. FIRMS detections are subject to cloud cover,",
            "> overpass timing, confidence thresholds, and 375-m spatial resolution limits.",
            "> Do not interpret a zero target cell as confirmed absence of fire.",
            "",
            "## Phase 3A Limitation: Centroid Approximation",
            "",
            "Daily rasters in Phase 3A are built from Phase 2 event centroids.",
            "A multi-detection event covering multiple grid cells is represented",
            "by ONE lit cell per day (at the cluster centroid).",
            "Phase 3B will replace this with exact per-detection rasterization",
            "using a re-fetch of raw FIRMS data.",
            "",
            "## Feature Schema",
            "",
            "See `feature_schema.json`. Phase 3A implements only `firms_fire_mask`.",
            "ERA5 weather, NDVI, and SRTM elevation are planned for future phases.",
            "Stub providers raise `FeatureNotAvailableError` — they never silently",
            "return zeros.",
        ]
        readme_path = self.metadata_dir / "README.md"
        readme_path.write_text("\n".join(lines))
        logger.info("Wrote dataset README: %s", readme_path)
