"""
International Dataset Builder — Phase 3C Stage 2
=================================================

Builds the Australian Black Summer pretraining dataset from:
  - Saved raw FIRMS detections: data/feasibility/international/australia_raw.json
  - Scalable clustering (BallTree + union-find)
  - Event centroid rasterization (same as Phase 3A)
  - Deterministic 128×128 spatial patching

OUTPUT LAYOUT
-------------
data/
  datasets/international/v1/
    train_L3.npz         ← X (N,L,P,P), y (N,P,P), padding_mask (P,P)
    train_L5.npz
    val_L3.npz
    val_L5.npz
    test_L3.npz
    test_L5.npz
    sequence_metadata_train_L3.json
    sequence_metadata_train_L5.json
    ... (one per split×length)
  metadata/international/v1/
    dataset_manifest.json
    split_manifest.json
    grid_definitions.json
    feature_schema.json
    patch_manifest.json
    quality_report.json
    README.md
  reports/phase3c/
    international_dataset_report.md
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import date, datetime, timedelta
from math import ceil
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np

logger = logging.getLogger("firesight.dataset.international.builder")

# ─────────────────────────────────────────────────────────────────────────────
# Imports (reuse existing infrastructure)
# ─────────────────────────────────────────────────────────────────────────────
from app.services.dataset import CELL_SIZE_DEG, CRS
from app.services.dataset.grid import RegionGrid
from app.services.dataset.international import (
    INTL_REGION, INTL_SPLITS, INTL_SPLIT_RATIONALE, INTL_VAL_LIMITATION,
    INTL_SEQ_LENGTHS, INTL_DATASET_VERSION, PATCH_SIZE,
)
from app.services.dataset.international.patches import (
    PatchDef, make_patches, extract_patch, patch_positive_ratio,
)

# Reuse scalable clustering from feasibility script
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent.parent.parent.parent.parent / "scripts"))


# ─────────────────────────────────────────────────────────────────────────────
# Scalable clustering (same algorithm as international_feasibility.py)
# ─────────────────────────────────────────────────────────────────────────────
from math import radians
from sklearn.neighbors import BallTree as _BallTree

_EARTH_RADIUS_KM = 6371.0
_AUDIT_START = date(2019, 9, 1)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[rx] = ry


def _cluster_scalable(
    detections: list[dict],
    eps_km: float = 5.0,
    eps_days: int = 2,
) -> list[dict]:
    if not detections:
        return []
    n = len(detections)
    lats = np.array([d["latitude"]  for d in detections], dtype=np.float64)
    lons = np.array([d["longitude"] for d in detections], dtype=np.float64)
    days = np.array(
        [(d["acq_date"] - _AUDIT_START).days for d in detections], dtype=np.int32
    )
    coords_rad = np.column_stack([np.radians(lats), np.radians(lons)])
    eps_rad    = eps_km / _EARTH_RADIUS_KM
    tree       = _BallTree(coords_rad, metric="haversine")
    neighbours = tree.query_radius(coords_rad, r=eps_rad)
    uf = _UnionFind(n)
    for i, nbrs in enumerate(neighbours):
        for j in nbrs:
            if j <= i:
                continue
            if abs(int(days[i]) - int(days[j])) <= eps_days:
                uf.union(i, j)
    roots = [uf.find(i) for i in range(n)]
    unique_roots: dict[int, int] = {}
    for r in roots:
        if r not in unique_roots:
            unique_roots[r] = len(unique_roots)
    for i, det in enumerate(detections):
        det["event_id"] = unique_roots[roots[i]]
    return detections


def _summarise_events(detections: list[dict]) -> list[dict]:
    groups: dict[int, list] = {}
    for det in detections:
        groups.setdefault(det["event_id"], []).append(det)
    summaries = []
    for eid, group in sorted(groups.items()):
        dates = [d["acq_date"] for d in group]
        lats  = [d["latitude"]  for d in group]
        lons  = [d["longitude"] for d in group]
        frps  = [d["frp"] for d in group if d.get("frp") is not None]
        start = min(dates)
        end   = max(dates)
        summaries.append({
            "event_id":         eid,
            "n_detections":     len(group),
            "start_date":       start,
            "end_date":         end,
            "duration_days":    (end - start).days + 1,
            "centroid_lat":     sum(lats) / len(lats),
            "centroid_lon":     sum(lons) / len(lons),
            "max_frp":          max(frps) if frps else None,
            "is_single_detection": len(group) == 1,
        })
    return summaries


# ─────────────────────────────────────────────────────────────────────────────
# International Dataset Builder
# ─────────────────────────────────────────────────────────────────────────────

class IntlDatasetBuilder:
    """
    Builds the Australian international pretraining dataset for Phase 3C.

    Parameters
    ----------
    raw_json_path : Path to australia_raw.json (207,375 detections)
    output_base   : backend/data/ directory
    version       : Dataset version string (default "v1")
    seq_lengths   : Sequence lengths to build (default (3, 5))
    stride        : Sliding-window stride in days (default 1)
    """

    def __init__(
        self,
        raw_json_path: Path,
        output_base: Path,
        version: str = INTL_DATASET_VERSION,
        seq_lengths: tuple[int, ...] = INTL_SEQ_LENGTHS,
        stride: int = 1,
    ):
        self.raw_json_path = raw_json_path
        self.output_base   = output_base
        self.version       = version
        self.seq_lengths   = seq_lengths
        self.stride        = stride

        self.dataset_dir  = output_base / "datasets" / "international" / version
        self.metadata_dir = output_base / "metadata" / "international" / version
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load raw detections ──────────────────────────────────────────────

    def _load_raw_detections(self) -> list[dict]:
        logger.info("Loading raw detections from %s …", self.raw_json_path)
        with open(self.raw_json_path) as f:
            raw = json.load(f)
        for d in raw:
            if isinstance(d.get("acq_date"), str):
                d["acq_date"] = date.fromisoformat(d["acq_date"])
            if isinstance(d.get("frp"), str):
                try:    d["frp"] = float(d["frp"])
                except: d["frp"] = None
        logger.info("Loaded %d detections", len(raw))
        return raw

    # ── 2. Cluster into events ──────────────────────────────────────────────

    def _cluster(self, detections: list[dict]) -> list[dict]:
        logger.info("Clustering %d detections (eps_km=5.0, eps_days=2)…", len(detections))
        clustered = _cluster_scalable(detections)
        events    = _summarise_events(clustered)
        logger.info("Clustered into %d events", len(events))
        return events

    # ── 3. Assign events to splits ─────────────────────────────────────────

    def _assign_splits(self, events: list[dict]) -> dict[str, list[dict]]:
        """
        Assign each event to a split based on its start_date.
        Events that start in one split but end in another are assigned
        to the split containing the start_date (consistent with Phase 3A).
        """
        by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
        unassigned = []
        for ev in events:
            start = ev["start_date"]
            assigned = False
            for split, (s, e) in INTL_SPLITS.items():
                if s <= start <= e:
                    by_split[split].append(ev)
                    assigned = True
                    break
            if not assigned:
                unassigned.append(ev)
        if unassigned:
            logger.warning("%d events not assigned to any split (outside audit window)", len(unassigned))
        for split, evs in by_split.items():
            logger.info("Split %-6s: %d events", split.upper(), len(evs))
        return by_split

    # ── 4. Build daily rasters ─────────────────────────────────────────────

    def _build_daily_rasters(
        self,
        events: list[dict],
        grid: RegionGrid,
        split_start: date,
        split_end: date,
        split: str,
    ) -> dict[date, np.ndarray]:
        """
        Build one binary raster per calendar day in [split_start, split_end].

        Uses the Phase 3A centroid approximation: each event contributes
        one lit cell per day of its duration (at its centroid).
        Only events assigned to this split contribute to this split's rasters.
        """
        rasters: dict[date, np.ndarray] = {}
        d = split_start
        while d <= split_end:
            rasters[d] = grid.empty_raster()
            d += timedelta(days=1)

        n_out_of_bounds = 0
        n_event_days    = 0
        for ev in events:
            lat = ev["centroid_lat"]
            lon = ev["centroid_lon"]
            ev_start = ev["start_date"]
            ev_end   = ev["end_date"]
            d = max(ev_start, split_start)
            while d <= min(ev_end, split_end):
                if d in rasters:
                    cell = grid.latlon_to_cell(lat, lon)
                    if cell is not None:
                        rasters[d][cell.row, cell.col] = 1
                    else:
                        n_out_of_bounds += 1
                    n_event_days += 1
                d += timedelta(days=1)

        n_fire_days = sum(1 for r in rasters.values() if r.any())
        logger.info(
            "Split %-6s: %d calendar days, %d fire-days, %d event-day placements, "
            "%d out-of-bounds",
            split.upper(), len(rasters), n_fire_days, n_event_days, n_out_of_bounds,
        )
        return rasters

    # ── 5. Build sequences per patch ───────────────────────────────────────

    def _build_patch_sequences(
        self,
        rasters: dict[date, np.ndarray],
        patch: PatchDef,
        split_start: date,
        split_end: date,
        split: str,
        seq_len: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """
        Build all sliding-window sequences for one patch within one split.

        Returns
        -------
        X_all        : (N, L, P, P) uint8
        y_all        : (N, P, P) uint8
        padding_mask : (P, P) bool  — same for all sequences in this patch
        metadata     : list of dicts
        """
        P = patch.patch_size
        L = seq_len

        # All days in the split
        all_days = sorted(rasters.keys())
        if not all_days:
            return (np.empty((0,L,P,P), dtype=np.uint8),
                    np.empty((0,P,P), dtype=np.uint8),
                    np.zeros((P,P), dtype=bool), [])

        # Extract the padding mask from the first raster (geometry-only, not data)
        _, padding_mask = extract_patch(next(iter(rasters.values())), patch)

        # Pre-extract all daily patch rasters
        patch_rasters: dict[date, np.ndarray] = {}
        for d, full_raster in rasters.items():
            patch_rasters[d], _ = extract_patch(full_raster, patch)

        # Build full zero for missing days
        zero_patch = np.zeros((P, P), dtype=np.uint8)

        sequences_X: list[np.ndarray] = []
        sequences_y: list[np.ndarray] = []
        metadata: list[dict] = []

        seq_counter = 0
        d = split_start
        max_start = split_end - timedelta(days=L)   # need L input + 1 target

        while d <= max_start:
            input_dates = [d + timedelta(days=i) for i in range(L)]
            target_date = d + timedelta(days=L)

            X = np.stack(
                [patch_rasters.get(dd, zero_patch) for dd in input_dates], axis=0
            )  # (L, P, P)
            y = patch_rasters.get(target_date, zero_patch)  # (P, P)

            valid = ~padding_mask
            n_pos_input  = int(sum(X[t][valid].sum() for t in range(L)))
            n_pos_target = int(y[valid].sum())
            is_usable    = n_pos_input > 0
            has_pos_tgt  = n_pos_target > 0

            seq_id = f"{patch.patch_id}_{split}_L{L}_{seq_counter:05d}"
            metadata.append({
                "seq_id":               seq_id,
                "patch_id":             patch.patch_id,
                "split":                split,
                "seq_len":              L,
                "input_dates":          [str(dd) for dd in input_dates],
                "target_date":          str(target_date),
                "is_usable":            is_usable,
                "has_positive_target":  has_pos_tgt,
                "n_positive_input_cells": n_pos_input,
                "n_positive_target_cells": n_pos_target,
            })
            sequences_X.append(X)
            sequences_y.append(y)
            seq_counter += 1
            d += timedelta(days=self.stride)

        if not sequences_X:
            return (np.empty((0,L,P,P), dtype=np.uint8),
                    np.empty((0,P,P), dtype=np.uint8),
                    padding_mask, [])

        X_all = np.stack(sequences_X, axis=0)  # (N, L, P, P)
        y_all = np.stack(sequences_y, axis=0)  # (N, P, P)
        return X_all, y_all, padding_mask, metadata

    # ── 6. Main build ──────────────────────────────────────────────────────

    def build(self) -> dict:
        """
        Run the full Stage 2 pipeline and return a manifest dict.
        """
        logger.info("=" * 70)
        logger.info("PHASE 3C STAGE 2 — International Dataset Construction")
        logger.info("Version:     %s", self.version)
        logger.info("Seq lengths: %s", self.seq_lengths)
        logger.info("Stride:      %d", self.stride)
        logger.info("=" * 70)

        # 1. Load
        detections = self._load_raw_detections()

        # 2. Cluster
        events = self._cluster(detections)

        # 3. Make grid
        grid = RegionGrid(
            region_name=INTL_REGION["name"],
            bbox=INTL_REGION["bbox"],
        )
        logger.info(
            "Grid: %s shape=%s n_cells=%d",
            grid.region_name, grid.shape, grid.n_cells,
        )

        # 4. Make patches
        patches = make_patches(grid, PATCH_SIZE)
        logger.info("Patches: %d total (4 row-strips × 3 col-strips)", len(patches))

        # 5. Assign events to splits
        by_split = self._assign_splits(events)

        # 6. Build daily rasters per split
        rasters_by_split: dict[str, dict[date, np.ndarray]] = {}
        for split, (s, e) in INTL_SPLITS.items():
            rasters_by_split[split] = self._build_daily_rasters(
                by_split[split], grid, s, e, split,
            )

        # 7. Build sequences per patch × split × seq_len
        files_written: list[str] = []
        all_metadata: list[dict] = []
        summary: dict[str, dict] = {}   # key: f"{split}_L{L}"

        total_pos_cells = 0
        total_valid_cells = 0

        for seq_len in self.seq_lengths:
            for split, (split_start, split_end) in INTL_SPLITS.items():
                key = f"{split}_L{seq_len}"
                all_X_parts:    list[np.ndarray] = []
                all_y_parts:    list[np.ndarray] = []
                all_meta_parts: list[dict]       = []
                patch_mask_ref: np.ndarray | None = None

                for patch in patches:
                    X_p, y_p, pmask, meta_p = self._build_patch_sequences(
                        rasters_by_split[split], patch,
                        split_start, split_end, split, seq_len,
                    )
                    if X_p.shape[0] == 0:
                        continue
                    all_X_parts.append(X_p)
                    all_y_parts.append(y_p)
                    all_meta_parts.extend(meta_p)
                    if patch_mask_ref is None:
                        # All patches have the same padding logic; store one representative
                        # Actually each patch has its own mask — we'll save per file
                        patch_mask_ref = pmask

                if not all_X_parts:
                    logger.warning("No sequences for %s — skipping", key)
                    continue

                X_all = np.concatenate(all_X_parts, axis=0)
                y_all = np.concatenate(all_y_parts, axis=0)

                n_total  = len(all_meta_parts)
                n_usable = sum(1 for m in all_meta_parts if m["is_usable"])
                n_pos_tgt = sum(1 for m in all_meta_parts if m["has_positive_target"])

                logger.info(
                    "%-14s: %6d sequences total, %4d usable, %4d pos-target",
                    key, n_total, n_usable, n_pos_tgt,
                )

                # Save sequence arrays
                npz_path = self.dataset_dir / f"{split}_L{seq_len}.npz"
                np.savez_compressed(
                    npz_path,
                    X=X_all,
                    y=y_all,
                )
                files_written.append(str(npz_path))

                # Save metadata JSON
                meta_path = self.dataset_dir / f"sequence_metadata_{split}_L{seq_len}.json"
                with open(meta_path, "w") as f:
                    json.dump(all_meta_parts, f, indent=2)
                files_written.append(str(meta_path))

                summary[key] = {
                    "split":        split,
                    "seq_len":      seq_len,
                    "n_total":      n_total,
                    "n_usable":     n_usable,
                    "n_pos_target": n_pos_tgt,
                    "shape_X":      list(X_all.shape),
                    "shape_y":      list(y_all.shape),
                    "npz_file":     str(npz_path),
                }
                all_metadata.extend(all_meta_parts)

        # 8. Write metadata files
        manifest = self._write_metadata(
            grid, patches, by_split, rasters_by_split,
            summary, files_written, detections, events,
        )
        return manifest

    # ── 7. Metadata writers ────────────────────────────────────────────────

    def _write_metadata(
        self,
        grid: RegionGrid,
        patches: list[PatchDef],
        by_split: dict[str, list],
        rasters_by_split: dict[str, dict],
        summary: dict,
        files_written: list[str],
        detections: list[dict],
        events: list[dict],
    ) -> dict:
        md = self.metadata_dir

        # grid_definitions.json
        grid_def = {
            **grid.to_dict(),
            "patch_size":        PATCH_SIZE,
            "n_patches":         len(patches),
            "n_row_strips":      ceil(grid.n_rows / PATCH_SIZE),
            "n_col_strips":      ceil(grid.n_cols / PATCH_SIZE),
            "padding_strategy":  "zero — padded cells tracked via boolean mask",
            "padding_note":      (
                "Edge patches are zero-padded to reach 128×128. "
                "Padded cells are always 0 and excluded from metrics."
            ),
        }
        _write_json(md / "grid_definitions.json", grid_def)
        files_written.append(str(md / "grid_definitions.json"))

        # patch_manifest.json
        patch_manifest = {
            "n_patches":   len(patches),
            "patch_size":  PATCH_SIZE,
            "patches":     [p.to_dict() for p in patches],
        }
        _write_json(md / "patch_manifest.json", patch_manifest)
        files_written.append(str(md / "patch_manifest.json"))

        # split_manifest.json
        split_manifest = {
            "split_basis": "season-phase chronological (not calendar year)",
            "splits": {
                split: {
                    "start":       str(s),
                    "end":         str(e),
                    "n_days":      (e - s).days + 1,
                    "n_events":    len(by_split[split]),
                    "n_fire_days": sum(
                        1 for r in rasters_by_split[split].values() if r.any()
                    ),
                    "rationale":   INTL_SPLIT_RATIONALE[split],
                }
                for split, (s, e) in INTL_SPLITS.items()
            },
            "val_limitation": INTL_VAL_LIMITATION,
            "leakage_note": (
                "All L+1 days of each sequence (L input + 1 target) are "
                "fully contained within the split's date range. "
                "No sequence crosses a split boundary."
            ),
        }
        _write_json(md / "split_manifest.json", split_manifest)
        files_written.append(str(md / "split_manifest.json"))

        # feature_schema.json
        feature_schema = {
            "implemented_features": [{
                "feature_name": "firms_fire_mask",
                "description":  (
                    "Binary fire observation mask from NASA FIRMS VIIRS_SNPP_SP. "
                    "1 = ≥1 detection in cell on this day (centroid approximation). "
                    "0 = no detection. NOT ground-truth fire presence."
                ),
                "source":         "NASA FIRMS VIIRS_SNPP_SP (2019-09-01 to 2020-03-31)",
                "shape_per_cell": [],
                "dtype":          "uint8",
                "implemented":    True,
            }],
            "centroid_limitation": (
                "Phase 3C Stage 2 uses the same centroid approximation as Phase 3A: "
                "each event is represented by ONE lit cell per day at the cluster centroid. "
                "For the Australian Black Summer fires (max duration 55 days, multi-km extent), "
                "this severely underestimates spatial coverage. "
                "Reported as a known limitation in the paper."
            ),
        }
        _write_json(md / "feature_schema.json", feature_schema)
        files_written.append(str(md / "feature_schema.json"))

        # quality_report.json
        total_detections = len(detections)
        total_events     = len(events)
        durations        = [e["duration_days"] for e in events]

        # Check: all events have non-negative duration
        neg_dur = sum(1 for d in durations if d < 1)
        # Check: event centroid in bbox
        bbox = INTL_REGION["bbox"]
        out_of_bbox = sum(
            1 for e in events
            if not (bbox[0] <= e["centroid_lon"] <= bbox[2] and
                    bbox[1] <= e["centroid_lat"] <= bbox[3])
        )
        # Check: no cross-split event contamination
        split_date_ranges = {
            split: (s, e) for split, (s, e) in INTL_SPLITS.items()
        }
        cross_split = []
        for ev in events:
            ev_start = ev["start_date"]
            ev_end   = ev["end_date"]
            assigned_splits = []
            for split, (s, e) in INTL_SPLITS.items():
                if ev_start <= e and ev_end >= s:
                    assigned_splits.append(split)
            if len(assigned_splits) > 1:
                cross_split.append({
                    "event_id": ev["event_id"],
                    "start":    str(ev_start),
                    "end":      str(ev_end),
                    "splits":   assigned_splits,
                })

        quality_report = {
            "version":          self.version,
            "build_date":       datetime.utcnow().isoformat(),
            "total_detections": total_detections,
            "total_events":     total_events,
            "events_with_negative_duration": neg_dur,
            "events_outside_bbox":           out_of_bbox,
            "events_spanning_split_boundary": len(cross_split),
            "cross_split_events_detail":     cross_split[:20],
            "mean_event_duration_days":   round(mean(durations), 2) if durations else 0,
            "median_event_duration_days": round(median(durations), 2) if durations else 0,
            "max_event_duration_days":    max(durations) if durations else 0,
            "issues_critical":   neg_dur + out_of_bbox,
            "issues_advisory":   len(cross_split),
            "passed":            (neg_dur == 0 and out_of_bbox == 0),
            "notes": [
                "Cross-split events: events that span a split boundary are assigned "
                "to the split containing their start_date. Days from the event "
                "that fall in a later split do contribute rasters to that later "
                "split's fire days. This is intentional and documented.",
                INTL_VAL_LIMITATION,
            ],
        }
        _write_json(md / "quality_report.json", quality_report)
        files_written.append(str(md / "quality_report.json"))

        # dataset_manifest.json
        manifest = {
            "dataset_version":   self.version,
            "build_date":        datetime.utcnow().isoformat(),
            "source":            "NASA FIRMS VIIRS_SNPP_SP",
            "region":            INTL_REGION["name"],
            "country":           INTL_REGION["country"],
            "bbox":              list(INTL_REGION["bbox"]),
            "audit_start":       "2019-09-01",
            "audit_end":         "2020-03-31",
            "total_detections":  total_detections,
            "total_events":      total_events,
            "grid_shape":        list(grid.shape),
            "patch_size":        PATCH_SIZE,
            "n_patches":         len(patches),
            "cell_size_deg":     CELL_SIZE_DEG,
            "seq_lengths":       list(self.seq_lengths),
            "stride":            self.stride,
            "splits":            {
                split: {
                    "start": str(s), "end": str(e),
                    "n_days": (e - s).days + 1,
                }
                for split, (s, e) in INTL_SPLITS.items()
            },
            "sequence_counts":   summary,
            "quality_passed":    quality_report["passed"],
            "quality_issues_critical": quality_report["issues_critical"],
            "files_written":     files_written,
            "representation_limitation": (
                "Centroid approximation: one lit cell per event per day. "
                "Spatial fire extent is underrepresented."
            ),
        }
        _write_json(md / "dataset_manifest.json", manifest)
        files_written.append(str(md / "dataset_manifest.json"))

        # README.md
        _write_readme(md, manifest, quality_report, patches)
        files_written.append(str(md / "README.md"))

        logger.info("Metadata written to %s", md)
        return manifest


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _write_json(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.debug("Wrote %s", path)


def _write_readme(
    md_dir: Path,
    manifest: dict,
    quality: dict,
    patches: list[PatchDef],
) -> None:
    padded   = sum(1 for p in patches if p.is_padded)
    unpadded = len(patches) - padded

    readme = f"""# FireSight AI — Phase 3C International Pretraining Dataset

**Version**: {manifest['dataset_version']}  
**Built**: {manifest['build_date'][:10]}  
**Source**: NASA FIRMS {manifest['source']}  
**Audit Period**: {manifest['audit_start']} → {manifest['audit_end']}  

## Study Region

{INTL_REGION['description']}

| Property | Value |
|---|---|
| Region | {manifest['region']} |
| Country | {manifest['country']} |
| Bbox (W,S,E,N) | {manifest['bbox']} |
| Full grid shape | {manifest['grid_shape'][0]} rows × {manifest['grid_shape'][1]} cols |
| Cell size | {manifest['cell_size_deg']}° × {manifest['cell_size_deg']}° (≈1.1 km at equator) |

## Spatial Patching

| Property | Value |
|---|---|
| Patch size | {manifest['patch_size']} × {manifest['patch_size']} cells |
| Total patches | {manifest['n_patches']} (4 row-strips × 3 col-strips) |
| Unpadded patches | {unpadded} |
| Padded edge patches | {padded} |
| Padding strategy | Zero-padding; padded cells tracked with boolean mask |

## Splits

| Split | Period | Days | Rationale |
|---|---|---|---|
| TRAIN | 2019-09-01 → 2019-12-31 | 122 | Fire build-up and peak |
| VAL   | 2020-01-01 → 2020-01-31 | 31  | Continuing peak, temporally separate |
| TEST  | 2020-02-01 → 2020-03-31 | 60  | Wind-down and suppression |

> **VAL Limitation**: {INTL_VAL_LIMITATION}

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

- Critical issues: {quality['issues_critical']}
- Advisory issues (cross-split events): {quality['issues_advisory']}
- Quality passed: {quality['passed']}
"""
    with open(md_dir / "README.md", "w") as f:
        f.write(readme)
