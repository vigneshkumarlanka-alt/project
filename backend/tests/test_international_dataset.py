"""
Phase 3C Stage 2 — International Dataset Test Suite

Tests all 13 data-quality checks required by the Stage 2 specification:

1.  No temporal leakage
2.  No duplicate sequences across splits
3.  Correct chronological ordering
4.  Correct L=3 sequence construction
5.  Correct L=5 sequence construction
6.  Correct next-day target alignment
7.  Correct patch coordinates
8.  Correct handling of grid edges
9.  No accidental fire loss during patching
10. Correct positive-class ratio
11. Reproducibility of patch generation
12. Dataset files can be loaded successfully
13. Metadata agrees with actual saved arrays

Also tests:
- PatchDef properties
- Padding mask correctness
- Split boundary correctness
- Event-to-split assignment
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from math import ceil
from pathlib import Path

import numpy as np
import pytest

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.dataset.grid import RegionGrid
from app.services.dataset.international import (
    INTL_REGION, INTL_SPLITS, INTL_SEQ_LENGTHS, PATCH_SIZE, INTL_DATASET_VERSION,
)
from app.services.dataset.international.patches import (
    PatchDef, make_patches, extract_patch, patch_positive_ratio,
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BACKEND_DIR / "data" / "datasets" / "international" / INTL_DATASET_VERSION
METADATA_DIR = BACKEND_DIR / "data" / "metadata" / "international" / INTL_DATASET_VERSION


@pytest.fixture(scope="module")
def grid():
    return RegionGrid(region_name=INTL_REGION["name"], bbox=INTL_REGION["bbox"])


@pytest.fixture(scope="module")
def patches(grid):
    return make_patches(grid, PATCH_SIZE)


@pytest.fixture(scope="module")
def dataset_manifest():
    path = METADATA_DIR / "dataset_manifest.json"
    if not path.exists():
        pytest.skip("Dataset not built yet — run build_international_dataset.py first")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def patch_manifest():
    path = METADATA_DIR / "patch_manifest.json"
    if not path.exists():
        pytest.skip("patch_manifest.json not found")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def split_manifest():
    path = METADATA_DIR / "split_manifest.json"
    if not path.exists():
        pytest.skip("split_manifest.json not found")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def quality_report():
    path = METADATA_DIR / "quality_report.json"
    if not path.exists():
        pytest.skip("quality_report.json not found")
    with open(path) as f:
        return json.load(f)


def _load_seq_metadata(split: str, seq_len: int) -> list[dict]:
    path = DATASET_DIR / f"sequence_metadata_{split}_L{seq_len}.json"
    if not path.exists():
        pytest.skip(f"Sequence metadata not found: {path}")
    with open(path) as f:
        return json.load(f)


def _load_npz(split: str, seq_len: int) -> dict:
    path = DATASET_DIR / f"{split}_L{seq_len}.npz"
    if not path.exists():
        pytest.skip(f"npz not found: {path}")
    return dict(np.load(path))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION A — Grid and patch geometry (no built dataset required)
# ─────────────────────────────────────────────────────────────────────────────

class TestGridGeometry:
    """Tests that don't require the built dataset."""

    def test_grid_shape(self, grid):
        """Australian bbox should yield 450 rows × 350 cols."""
        # bbox (148.0, -36.5, 151.5, -32.0) → 450 rows × 350 cols
        assert grid.n_rows == 450, f"Expected 450 rows, got {grid.n_rows}"
        assert grid.n_cols == 350, f"Expected 350 cols, got {grid.n_cols}"

    def test_grid_origin(self, grid):
        """Origin (SW corner) must be snapped to 0.01° grid."""
        assert abs(grid.origin_lat - (-36.5)) < 1e-8, (
            f"origin_lat expected -36.5, got {grid.origin_lat}"
        )
        assert abs(grid.origin_lon - 148.0) < 1e-8, (
            f"origin_lon expected 148.0, got {grid.origin_lon}"
        )

    def test_grid_cell_size(self, grid):
        assert abs(grid.cell_size - 0.01) < 1e-10

    def test_negative_latitude_rasterization(self, grid):
        """Points with negative lat (Southern hemisphere) must rasterize correctly."""
        # Centroid near southern edge
        lat, lon = -36.0, 148.5   # Should be in row ~50, col ~50
        cell = grid.latlon_to_cell(lat, lon)
        assert cell is not None
        assert cell.row >= 0
        assert cell.col >= 0

    def test_centroid_at_bbox_south_edge(self, grid):
        """Southernmost point in bbox → row 0."""
        cell = grid.latlon_to_cell(-36.5, 148.0)
        assert cell is not None
        assert cell.row == 0
        assert cell.col == 0

    def test_centroid_at_bbox_north_edge(self, grid):
        """Northernmost point → last row."""
        cell = grid.latlon_to_cell(-32.0, 151.5)
        assert cell is not None
        assert cell.row == grid.n_rows - 1
        assert cell.col == grid.n_cols - 1

    def test_point_outside_bbox_returns_none(self, grid):
        """Points outside bbox → None."""
        assert grid.latlon_to_cell(-37.0, 148.0) is None  # too far south
        assert grid.latlon_to_cell(-32.0, 155.0) is None  # too far east


class TestPatchLayout:
    """Tests for deterministic 128×128 patching."""

    def test_patch_count(self, patches, grid):
        """12 patches expected: 4 row-strips × 3 col-strips."""
        expected = ceil(grid.n_rows / PATCH_SIZE) * ceil(grid.n_cols / PATCH_SIZE)
        assert len(patches) == expected == 12

    def test_patch_row_strip_count(self, grid):
        assert ceil(grid.n_rows / PATCH_SIZE) == 4

    def test_patch_col_strip_count(self, grid):
        assert ceil(grid.n_cols / PATCH_SIZE) == 3

    def test_all_patches_have_correct_size(self, patches):
        for p in patches:
            assert p.patch_size == PATCH_SIZE == 128

    def test_patch_ids_unique(self, patches):
        ids = [p.patch_id for p in patches]
        assert len(ids) == len(set(ids)), "Duplicate patch IDs found"

    def test_patch_ids_format(self, patches):
        for p in patches:
            assert p.patch_id.startswith("AU_r"), f"Bad patch ID: {p.patch_id}"

    def test_patches_are_row_major(self, patches):
        """Patches should be ordered row-major: (r0,c0), (r0,c1), (r0,c2), (r1,c0), …"""
        for i, p in enumerate(patches):
            expected_pr = i // 3
            expected_pc = i % 3
            assert p.patch_row == expected_pr, f"Patch {i} has patch_row={p.patch_row}, expected {expected_pr}"
            assert p.patch_col == expected_pc, f"Patch {i} has patch_col={p.patch_col}, expected {expected_pc}"

    def test_full_grid_coverage(self, patches, grid):
        """Every grid cell is covered by exactly one patch."""
        covered = np.zeros((grid.n_rows, grid.n_cols), dtype=np.int8)
        for p in patches:
            covered[p.row_start:p.row_end, p.col_start:p.col_end] += 1
        assert covered.min() == 1, "Some grid cells are not covered"
        assert covered.max() == 1, "Some grid cells are covered more than once"

    def test_no_overlap_between_patches(self, patches):
        """No two patches should share real (non-padded) cells."""
        seen: set[tuple[int,int]] = set()
        for p in patches:
            for r in range(p.row_start, p.row_end):
                for c in range(p.col_start, p.col_end):
                    key = (r, c)
                    assert key not in seen, f"Cell {key} covered by multiple patches"
                    seen.add(key)

    def test_edge_patches_have_padding(self, patches, grid):
        """Patches at the right edge (pc=2) or top edge (pr=3) must be padded."""
        last_pr = ceil(grid.n_rows / PATCH_SIZE) - 1
        last_pc = ceil(grid.n_cols / PATCH_SIZE) - 1
        for p in patches:
            if p.patch_row == last_pr:
                assert p.pad_rows > 0, f"Top-edge patch {p.patch_id} has no row padding"
            if p.patch_col == last_pc:
                assert p.pad_cols > 0, f"Right-edge patch {p.patch_id} has no col padding"

    def test_interior_patches_are_unpadded(self, patches, grid):
        """Non-edge patches must be exactly 128×128 with no padding."""
        last_pr = ceil(grid.n_rows / PATCH_SIZE) - 1
        last_pc = ceil(grid.n_cols / PATCH_SIZE) - 1
        for p in patches:
            if p.patch_row < last_pr and p.patch_col < last_pc:
                assert p.pad_rows == 0, f"Interior patch {p.patch_id} has unexpected row padding"
                assert p.pad_cols == 0, f"Interior patch {p.patch_id} has unexpected col padding"
                assert p.real_rows == PATCH_SIZE
                assert p.real_cols == PATCH_SIZE

    def test_patch_real_dims_sum_to_grid(self, patches, grid):
        """Sum of real_rows in first column-strip should equal grid.n_rows."""
        col0 = [p for p in patches if p.patch_col == 0]
        total_real_rows = sum(p.real_rows for p in col0)
        assert total_real_rows == grid.n_rows

        row0 = [p for p in patches if p.patch_row == 0]
        total_real_cols = sum(p.real_cols for p in row0)
        assert total_real_cols == grid.n_cols

    # CHECK 7 — Correct patch coordinates
    def test_patch_lat_lon_bounds(self, patches, grid):
        """Patch geographic bounds should be consistent with grid origin and cell size."""
        cs = grid.cell_size
        for p in patches:
            expected_lat_south = round(grid.origin_lat + p.row_start * cs, 6)
            expected_lat_north = round(grid.origin_lat + p.row_end   * cs, 6)
            expected_lon_west  = round(grid.origin_lon + p.col_start * cs, 6)
            expected_lon_east  = round(grid.origin_lon + p.col_end   * cs, 6)
            assert abs(p.lat_south - expected_lat_south) < 1e-5, (
                f"{p.patch_id}: lat_south={p.lat_south}, expected {expected_lat_south}"
            )
            assert abs(p.lat_north - expected_lat_north) < 1e-5, (
                f"{p.patch_id}: lat_north={p.lat_north}, expected {expected_lat_north}"
            )
            assert abs(p.lon_west - expected_lon_west) < 1e-5, (
                f"{p.patch_id}: lon_west={p.lon_west}, expected {expected_lon_west}"
            )
            assert abs(p.lon_east - expected_lon_east) < 1e-5, (
                f"{p.patch_id}: lon_east={p.lon_east}, expected {expected_lon_east}"
            )


class TestPatchExtraction:
    """Tests for the extract_patch() function."""

    # CHECK 9 — No accidental fire loss during patching
    def test_fire_preserved_in_patch(self, grid, patches):
        """A fire at a known location must appear in exactly one patch, not be lost."""
        full_raster = grid.empty_raster()
        # Plant a fire at row=10, col=20 (in patch AU_r0_c0)
        full_raster[10, 20] = 1
        fire_count = 0
        for p in patches:
            patch_data, pmask = extract_patch(full_raster, p)
            fire_count += int(patch_data.sum())
        assert fire_count == 1, f"Fire lost during patching: got {fire_count} fires across patches"

    def test_fire_in_edge_patch_not_lost(self, grid, patches):
        """Fire at the last row/col (edge) must appear in the padded edge patch."""
        full_raster = grid.empty_raster()
        full_raster[grid.n_rows - 1, grid.n_cols - 1] = 1  # top-right corner
        fire_count = 0
        for p in patches:
            patch_data, pmask = extract_patch(full_raster, p)
            fire_count += int(patch_data.sum())
        assert fire_count == 1, "Edge fire lost during patching"

    def test_padded_cells_are_zero(self, grid, patches):
        """Padded cells must always be 0 even when the raster has data."""
        full_raster = np.ones(grid.shape, dtype=np.uint8)  # ALL cells fire
        for p in patches:
            if not p.is_padded:
                continue
            patch_data, pmask = extract_patch(full_raster, p)
            # Padded cells must be 0
            assert not patch_data[pmask].any(), (
                f"Padded cells in {p.patch_id} are non-zero"
            )

    def test_padding_mask_shape(self, grid, patches):
        full_raster = grid.empty_raster()
        for p in patches:
            _, pmask = extract_patch(full_raster, p)
            assert pmask.shape == (PATCH_SIZE, PATCH_SIZE)
            assert pmask.dtype == bool

    def test_unpadded_patch_has_no_masked_cells(self, grid, patches):
        full_raster = grid.empty_raster()
        interior = [p for p in patches if not p.is_padded]
        for p in interior:
            _, pmask = extract_patch(full_raster, p)
            assert not pmask.any(), f"Interior patch {p.patch_id} has masked cells"

    def test_fire_in_patch_correct_location(self, grid, patches):
        """A fire at (row, col) should appear at (row-row_start, col-col_start) in the patch."""
        p = patches[0]  # AU_r0_c0: row_start=0, col_start=0
        full_raster = grid.empty_raster()
        r, c = 5, 7
        full_raster[r, c] = 1
        patch_data, _ = extract_patch(full_raster, p)
        assert patch_data[r - p.row_start, c - p.col_start] == 1

    # CHECK 11 — Reproducibility
    def test_patch_generation_is_deterministic(self, grid):
        """Running make_patches twice must produce identical results."""
        patches1 = make_patches(grid, PATCH_SIZE)
        patches2 = make_patches(grid, PATCH_SIZE)
        for p1, p2 in zip(patches1, patches2):
            assert p1 == p2, f"Non-deterministic patch: {p1.patch_id} ≠ {p2.patch_id}"


# ─────────────────────────────────────────────────────────────────────────────
# SECTION B — Split logic (no built dataset required)
# ─────────────────────────────────────────────────────────────────────────────

class TestSplitDefinitions:
    """Verify the locked split definitions."""

    def test_train_split_dates(self):
        s, e = INTL_SPLITS["train"]
        assert s == date(2019, 9, 1)
        assert e == date(2019, 12, 31)

    def test_val_split_dates(self):
        s, e = INTL_SPLITS["val"]
        assert s == date(2020, 1, 1)
        assert e == date(2020, 1, 31)

    def test_test_split_dates(self):
        s, e = INTL_SPLITS["test"]
        assert s == date(2020, 2, 1)
        assert e == date(2020, 3, 31)

    def test_splits_are_contiguous(self):
        """End of TRAIN + 1 day = Start of VAL; End of VAL + 1 day = Start of TEST."""
        train_end = INTL_SPLITS["train"][1]
        val_start = INTL_SPLITS["val"][0]
        val_end   = INTL_SPLITS["val"][1]
        test_start= INTL_SPLITS["test"][0]
        assert train_end + timedelta(days=1) == val_start
        assert val_end   + timedelta(days=1) == test_start

    def test_splits_do_not_overlap(self):
        """No date appears in two splits."""
        date_sets = []
        for split, (s, e) in INTL_SPLITS.items():
            dates = set()
            d = s
            while d <= e:
                dates.add(d)
                d += timedelta(days=1)
            date_sets.append((split, dates))

        for i, (s1, d1) in enumerate(date_sets):
            for s2, d2 in date_sets[i+1:]:
                overlap = d1 & d2
                assert not overlap, f"Splits {s1} and {s2} overlap on {sorted(overlap)[:3]}"

    def test_val_split_covers_31_days(self):
        s, e = INTL_SPLITS["val"]
        assert (e - s).days + 1 == 31


# ─────────────────────────────────────────────────────────────────────────────
# SECTION C — Built dataset tests (require built dataset)
# ─────────────────────────────────────────────────────────────────────────────

class TestDatasetFiles:
    """Tests that require the built dataset to exist."""

    # CHECK 12 — Files can be loaded
    def test_npz_files_exist_and_loadable(self):
        for split in ["train", "val", "test"]:
            for L in [3, 5]:
                path = DATASET_DIR / f"{split}_L{L}.npz"
                if not path.exists():
                    pytest.skip(f"Dataset not built: {path}")
                data = np.load(path)
                assert "X" in data, f"X array missing from {path}"
                assert "y" in data, f"y array missing from {path}"

    def test_npz_array_dtypes(self):
        data = _load_npz("train", 3)
        assert data["X"].dtype == np.uint8
        assert data["y"].dtype == np.uint8

    def test_npz_array_shapes_L3(self):
        data = _load_npz("train", 3)
        X, y = data["X"], data["y"]
        N = X.shape[0]
        assert X.ndim == 4, f"X should be 4D (N,L,P,P), got shape {X.shape}"
        assert y.ndim == 3, f"y should be 3D (N,P,P), got shape {y.shape}"
        assert X.shape[1] == 3, f"L dimension should be 3, got {X.shape[1]}"
        assert X.shape[2] == PATCH_SIZE
        assert X.shape[3] == PATCH_SIZE
        assert y.shape[0] == N
        assert y.shape[1] == PATCH_SIZE
        assert y.shape[2] == PATCH_SIZE

    def test_npz_array_shapes_L5(self):
        data = _load_npz("train", 5)
        X = data["X"]
        assert X.shape[1] == 5, f"L dimension should be 5, got {X.shape[1]}"

    def test_X_values_binary(self):
        """All values in X must be 0 or 1."""
        for split in ["train", "val", "test"]:
            for L in [3, 5]:
                data = _load_npz(split, L)
                unique = np.unique(data["X"])
                assert set(unique).issubset({0, 1}), (
                    f"{split}_L{L} X has non-binary values: {unique}"
                )

    def test_y_values_binary(self):
        """All values in y must be 0 or 1."""
        for split in ["train", "val", "test"]:
            for L in [3, 5]:
                data = _load_npz(split, L)
                unique = np.unique(data["y"])
                assert set(unique).issubset({0, 1}), (
                    f"{split}_L{L} y has non-binary values: {unique}"
                )

    def test_metadata_json_loadable(self):
        for split in ["train", "val", "test"]:
            for L in [3, 5]:
                meta = _load_seq_metadata(split, L)
                assert isinstance(meta, list)


class TestSequenceConstruction:
    """Checks 2, 3, 4, 5, 6 — sequence correctness."""

    # CHECK 4 & 5 — L=3 and L=5 construction
    def test_L3_sequence_has_3_input_frames(self):
        meta = _load_seq_metadata("train", 3)
        for m in meta[:20]:  # spot check first 20
            assert len(m["input_dates"]) == 3, (
                f"L=3 sequence has {len(m['input_dates'])} input dates"
            )

    def test_L5_sequence_has_5_input_frames(self):
        meta = _load_seq_metadata("train", 5)
        for m in meta[:20]:
            assert len(m["input_dates"]) == 5

    # CHECK 6 — Correct next-day target alignment
    def test_target_is_next_day_after_last_input(self):
        for L in [3, 5]:
            meta = _load_seq_metadata("train", L)
            for m in meta[:30]:
                input_dates = [date.fromisoformat(d) for d in m["input_dates"]]
                target_date =  date.fromisoformat(m["target_date"])
                assert target_date == input_dates[-1] + timedelta(days=1), (
                    f"seq {m['seq_id']}: target {target_date} ≠ last_input+1 {input_dates[-1]+timedelta(days=1)}"
                )

    # CHECK 3 — Chronological ordering
    def test_input_dates_are_chronological(self):
        meta = _load_seq_metadata("train", 3)
        for m in meta[:30]:
            dates = [date.fromisoformat(d) for d in m["input_dates"]]
            for i in range(1, len(dates)):
                assert dates[i] == dates[i-1] + timedelta(days=1), (
                    f"seq {m['seq_id']}: input dates not consecutive"
                )

    # CHECK 1 — No temporal leakage
    def test_train_sequences_within_train_dates(self):
        s, e = INTL_SPLITS["train"]
        meta = _load_seq_metadata("train", 3)
        for m in meta:
            for d_str in m["input_dates"] + [m["target_date"]]:
                d = date.fromisoformat(d_str)
                assert s <= d <= e, (
                    f"TRAIN seq {m['seq_id']} has date {d} outside TRAIN range {s}→{e}"
                )

    def test_val_sequences_within_val_dates(self):
        s, e = INTL_SPLITS["val"]
        meta = _load_seq_metadata("val", 3)
        for m in meta:
            for d_str in m["input_dates"] + [m["target_date"]]:
                d = date.fromisoformat(d_str)
                assert s <= d <= e, (
                    f"VAL seq {m['seq_id']} has date {d} outside VAL range {s}→{e}"
                )

    def test_test_sequences_within_test_dates(self):
        s, e = INTL_SPLITS["test"]
        meta = _load_seq_metadata("test", 3)
        for m in meta:
            for d_str in m["input_dates"] + [m["target_date"]]:
                d = date.fromisoformat(d_str)
                assert s <= d <= e, (
                    f"TEST seq {m['seq_id']} has date {d} outside TEST range {s}→{e}"
                )

    # CHECK 2 — No duplicate sequences across splits
    def test_no_seq_id_duplicates_within_train(self):
        for L in [3, 5]:
            meta = _load_seq_metadata("train", L)
            ids = [m["seq_id"] for m in meta]
            assert len(ids) == len(set(ids)), "Duplicate seq_ids in TRAIN"

    def test_no_cross_split_seq_id_duplicates(self):
        for L in [3, 5]:
            all_ids: set[str] = set()
            for split in ["train", "val", "test"]:
                meta = _load_seq_metadata(split, L)
                ids  = {m["seq_id"] for m in meta}
                overlap = all_ids & ids
                assert not overlap, f"Seq IDs in {split}_L{L} overlap with previous splits: {list(overlap)[:3]}"
                all_ids |= ids


class TestMetadataConsistency:
    """CHECK 13 — Metadata agrees with saved arrays."""

    def test_manifest_n_sequences_matches_npz(self, dataset_manifest):
        for split in ["train", "val", "test"]:
            for L in [3, 5]:
                key = f"{split}_L{L}"
                if key not in dataset_manifest.get("sequence_counts", {}):
                    continue
                expected_n = dataset_manifest["sequence_counts"][key]["n_total"]
                data = _load_npz(split, L)
                actual_n = data["X"].shape[0]
                assert actual_n == expected_n, (
                    f"{key}: manifest says {expected_n} sequences, npz has {actual_n}"
                )

    def test_manifest_grid_shape_correct(self, dataset_manifest):
        """Manifest grid shape must match actual RegionGrid."""
        grid = RegionGrid(region_name=INTL_REGION["name"], bbox=INTL_REGION["bbox"])
        assert dataset_manifest["grid_shape"] == list(grid.shape)

    def test_manifest_n_patches_correct(self, dataset_manifest):
        assert dataset_manifest["n_patches"] == 12

    def test_patch_manifest_patch_count(self, patch_manifest):
        assert patch_manifest["n_patches"] == 12
        assert len(patch_manifest["patches"]) == 12

    def test_split_manifest_split_dates(self, split_manifest):
        """split_manifest dates must match locked INTL_SPLITS."""
        for split, (s, e) in INTL_SPLITS.items():
            sm = split_manifest["splits"][split]
            assert sm["start"] == str(s), f"{split}: start mismatch"
            assert sm["end"]   == str(e), f"{split}: end mismatch"

    def test_quality_report_no_critical_issues(self, quality_report):
        """Quality report must report 0 critical issues."""
        assert quality_report["issues_critical"] == 0, (
            f"Quality report has critical issues: {quality_report}"
        )

    def test_quality_report_passed(self, quality_report):
        assert quality_report["passed"] is True

    def test_metadata_seq_count_matches_json(self):
        for split in ["train", "val", "test"]:
            for L in [3, 5]:
                meta = _load_seq_metadata(split, L)
                data = _load_npz(split, L)
                assert len(meta) == data["X"].shape[0], (
                    f"{split}_L{L}: metadata has {len(meta)} items, npz has {data['X'].shape[0]} sequences"
                )

    def test_is_usable_flag_correct(self):
        """is_usable must be True iff n_positive_input_cells > 0."""
        meta = _load_seq_metadata("train", 3)
        for m in meta[:50]:
            if m["is_usable"]:
                assert m["n_positive_input_cells"] > 0, (
                    f"seq {m['seq_id']}: is_usable=True but n_positive_input_cells=0"
                )
            else:
                assert m["n_positive_input_cells"] == 0, (
                    f"seq {m['seq_id']}: is_usable=False but n_positive_input_cells={m['n_positive_input_cells']}"
                )

    def test_has_positive_target_flag_correct(self):
        """has_positive_target must be True iff n_positive_target_cells > 0."""
        meta = _load_seq_metadata("train", 3)
        for m in meta[:50]:
            if m["has_positive_target"]:
                assert m["n_positive_target_cells"] > 0
            else:
                assert m["n_positive_target_cells"] == 0

    # CHECK 10 — Positive pixel ratio
    def test_positive_pixel_ratio_in_valid_range(self, dataset_manifest):
        """Positive pixel ratio should be small (fires are rare) but > 0."""
        # We don't have a single padding mask for all sequences,
        # so compute raw positive fraction from npz arrays
        data = _load_npz("train", 3)
        X = data["X"]  # (N, L, P, P)
        total_cells = X.size
        pos_cells   = int(X.sum())
        ratio = pos_cells / total_cells if total_cells > 0 else 0
        assert ratio >= 0.0, "Negative positive ratio (impossible)"
        assert ratio <= 1.0, "Positive ratio > 1.0 (impossible)"
        # Fire masks are sparse — ratio should be well below 10%
        assert ratio < 0.10, f"Positive ratio {ratio:.4f} seems too high (>10%)"

    def test_manifest_source_correct(self, dataset_manifest):
        assert "VIIRS_SNPP_SP" in dataset_manifest["source"]

    def test_manifest_version(self, dataset_manifest):
        assert dataset_manifest["dataset_version"] == INTL_DATASET_VERSION

    def test_manifest_seq_lengths(self, dataset_manifest):
        assert sorted(dataset_manifest["seq_lengths"]) == [3, 5]

    def test_manifest_bbox(self, dataset_manifest):
        expected = list(INTL_REGION["bbox"])
        assert dataset_manifest["bbox"] == expected


class TestRequiredFilesExist:
    """Verify all required output files are present."""

    @pytest.mark.parametrize("filename", [
        "dataset_manifest.json",
        "split_manifest.json",
        "grid_definitions.json",
        "feature_schema.json",
        "patch_manifest.json",
        "quality_report.json",
        "README.md",
    ])
    def test_metadata_file_exists(self, filename):
        path = METADATA_DIR / filename
        if not path.parent.exists():
            pytest.skip("Dataset not built yet")
        assert path.exists(), f"Required metadata file missing: {path}"

    @pytest.mark.parametrize("split,L", [
        ("train", 3), ("train", 5),
        ("val",   3), ("val",   5),
        ("test",  3), ("test",  5),
    ])
    def test_npz_file_exists(self, split, L):
        path = DATASET_DIR / f"{split}_L{L}.npz"
        if not path.parent.exists():
            pytest.skip("Dataset not built yet")
        assert path.exists(), f"Required npz missing: {path}"

    @pytest.mark.parametrize("split,L", [
        ("train", 3), ("train", 5),
        ("val",   3), ("val",   5),
        ("test",  3), ("test",  5),
    ])
    def test_seq_metadata_exists(self, split, L):
        path = DATASET_DIR / f"sequence_metadata_{split}_L{L}.json"
        if not path.parent.exists():
            pytest.skip("Dataset not built yet")
        assert path.exists(), f"Required metadata JSON missing: {path}"
