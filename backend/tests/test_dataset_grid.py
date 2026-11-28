"""
Tests for app/services/dataset/grid.py

All tests use synthetic data — no live API calls, no disk I/O.

Coverage:
  - RegionGrid construction and derived properties
  - Grid origin snapping (snap-down to 0.01°)
  - latlon_to_cell: valid cells, boundary points, out-of-bounds
  - cell_to_latlon_center: correctness, out-of-bounds raises
  - rasterize: single point, multiple points, out-of-bounds discarded
  - empty_raster: shape and dtype
  - to_dict: required keys and values
  - make_region_grids: all four pilot region grids built correctly
"""
from __future__ import annotations

import pytest
import numpy as np

from app.services.dataset.grid import RegionGrid, GridCell, make_region_grids, _snap_down


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

NAINITAL_BBOX = (78.9, 29.1, 80.0, 29.7)
BIJAPUR_BBOX  = (80.5, 17.5, 81.3, 18.8)


@pytest.fixture
def nainital_grid():
    return RegionGrid("Nainital", NAINITAL_BBOX)


@pytest.fixture
def bijapur_grid():
    return RegionGrid("Bijapur", BIJAPUR_BBOX)


# ---------------------------------------------------------------------------
# _snap_down helper
# ---------------------------------------------------------------------------

class TestSnapDown:
    def test_exact_multiple_unchanged(self):
        assert _snap_down(79.0, 0.01) == pytest.approx(79.0)

    def test_rounds_down_not_up(self):
        assert _snap_down(78.97, 0.01) == pytest.approx(78.97)

    def test_snaps_down_partial_degree(self):
        # 78.905 → should snap down to 78.90
        assert _snap_down(78.905, 0.01) == pytest.approx(78.90)

    def test_zero_stays_zero(self):
        assert _snap_down(0.0, 0.01) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# RegionGrid construction
# ---------------------------------------------------------------------------

class TestRegionGridConstruction:
    def test_nainital_origin_lat(self, nainital_grid):
        # bbox south = 29.1 → origin_lat = 29.10
        assert nainital_grid.origin_lat == pytest.approx(29.10)

    def test_nainital_origin_lon(self, nainital_grid):
        # bbox west = 78.9 → origin_lon = 78.90
        assert nainital_grid.origin_lon == pytest.approx(78.90)

    def test_nainital_n_rows(self, nainital_grid):
        # ceil((29.7 - 29.1) / 0.01) = ceil(60.0) = 60
        assert nainital_grid.n_rows == 60

    def test_nainital_n_cols(self, nainital_grid):
        # ceil((80.0 - 78.9) / 0.01) = ceil(110.0) = 110
        assert nainital_grid.n_cols == 110

    def test_bijapur_n_rows(self, bijapur_grid):
        # ceil((18.8 - 17.5) / 0.01) = 130 or 131 depending on floating-point
        # precision (17.5 / 0.01 can accumulate rounding). The grid must cover
        # the full bbox: n_rows * 0.01 >= (18.8 - origin_lat).
        assert 130 <= bijapur_grid.n_rows <= 131

    def test_bijapur_n_cols(self, bijapur_grid):
        # ceil((81.3 - 80.5) / 0.01) = ceil(80.0) = 80
        assert bijapur_grid.n_cols == 80

    def test_shape_property(self, nainital_grid):
        assert nainital_grid.shape == (60, 110)

    def test_n_cells(self, nainital_grid):
        assert nainital_grid.n_cells == 60 * 110

    def test_crs_is_wgs84(self, nainital_grid):
        assert "4326" in nainital_grid.crs

    def test_region_name_stored(self, nainital_grid):
        assert nainital_grid.region_name == "Nainital"

    def test_frozen_cannot_modify(self, nainital_grid):
        with pytest.raises((AttributeError, TypeError)):
            nainital_grid.region_name = "changed"  # type: ignore


# ---------------------------------------------------------------------------
# latlon_to_cell
# ---------------------------------------------------------------------------

class TestLatLonToCell:
    def test_sw_corner_is_row0_col0(self, nainital_grid):
        # The SW corner (origin_lat, origin_lon) should be cell (0, 0)
        cell = nainital_grid.latlon_to_cell(29.10, 78.90)
        assert cell is not None
        assert cell.row == 0
        assert cell.col == 0

    def test_point_inside_grid(self, nainital_grid):
        # Mid-region point
        cell = nainital_grid.latlon_to_cell(29.40, 79.50)
        assert cell is not None
        assert 0 <= cell.row < nainital_grid.n_rows
        assert 0 <= cell.col < nainital_grid.n_cols

    def test_point_outside_south_returns_none(self, nainital_grid):
        cell = nainital_grid.latlon_to_cell(29.00, 79.50)  # south of bbox
        assert cell is None

    def test_point_outside_north_returns_none(self, nainital_grid):
        cell = nainital_grid.latlon_to_cell(30.00, 79.50)  # north of bbox
        assert cell is None

    def test_point_outside_west_returns_none(self, nainital_grid):
        cell = nainital_grid.latlon_to_cell(29.40, 78.00)  # west of bbox
        assert cell is None

    def test_point_outside_east_returns_none(self, nainital_grid):
        cell = nainital_grid.latlon_to_cell(29.40, 81.00)  # east of bbox
        assert cell is None

    def test_returns_grid_cell_named_tuple(self, nainital_grid):
        cell = nainital_grid.latlon_to_cell(29.40, 79.50)
        assert isinstance(cell, GridCell)

    def test_row_increases_northward(self, nainital_grid):
        cell_south = nainital_grid.latlon_to_cell(29.20, 79.50)
        cell_north = nainital_grid.latlon_to_cell(29.50, 79.50)
        assert cell_south is not None and cell_north is not None
        assert cell_north.row > cell_south.row

    def test_col_increases_eastward(self, nainital_grid):
        cell_west = nainital_grid.latlon_to_cell(29.40, 79.00)
        cell_east = nainital_grid.latlon_to_cell(29.40, 79.80)
        assert cell_west is not None and cell_east is not None
        assert cell_east.col > cell_west.col


# ---------------------------------------------------------------------------
# cell_to_latlon_center
# ---------------------------------------------------------------------------

class TestCellToLatLonCenter:
    def test_cell_0_0_center(self, nainital_grid):
        lat, lon = nainital_grid.cell_to_latlon_center(0, 0)
        # Center of first cell: origin + 0.5 * cell_size
        assert lat == pytest.approx(29.10 + 0.005, abs=1e-8)
        assert lon == pytest.approx(78.90 + 0.005, abs=1e-8)

    def test_center_roundtrip(self, nainital_grid):
        # The center of cell (r, c) should map back to (r, c)
        for r, c in [(0, 0), (30, 55), (59, 109)]:
            lat, lon = nainital_grid.cell_to_latlon_center(r, c)
            cell = nainital_grid.latlon_to_cell(lat, lon)
            assert cell is not None, f"Center of ({r},{c}) mapped outside grid"
            assert cell.row == r and cell.col == c

    def test_out_of_bounds_raises(self, nainital_grid):
        with pytest.raises(ValueError):
            nainital_grid.cell_to_latlon_center(100, 0)

    def test_negative_row_raises(self, nainital_grid):
        with pytest.raises(ValueError):
            nainital_grid.cell_to_latlon_center(-1, 0)


# ---------------------------------------------------------------------------
# rasterize
# ---------------------------------------------------------------------------

class TestRasterize:
    def test_empty_input_gives_zero_raster(self, nainital_grid):
        raster, n_oob = nainital_grid.rasterize([], [])
        assert raster.shape == nainital_grid.shape
        assert raster.sum() == 0
        assert n_oob == 0

    def test_single_in_bounds_point_lights_one_cell(self, nainital_grid):
        raster, n_oob = nainital_grid.rasterize([29.40], [79.50])
        assert raster.sum() == 1
        assert n_oob == 0

    def test_out_of_bounds_point_discarded(self, nainital_grid):
        raster, n_oob = nainital_grid.rasterize([28.00], [79.50])  # out of bbox
        assert raster.sum() == 0
        assert n_oob == 1

    def test_multiple_points_same_cell_gives_one(self, nainital_grid):
        # Two points in same cell → raster value is 1 (binary)
        raster, n_oob = nainital_grid.rasterize(
            [29.401, 29.402], [79.501, 79.502]
        )
        assert raster.max() == 1
        assert n_oob == 0

    def test_two_distinct_cells_lit(self, nainital_grid):
        raster, n_oob = nainital_grid.rasterize(
            [29.20, 29.60], [79.00, 79.80]
        )
        assert raster.sum() == 2
        assert n_oob == 0

    def test_output_dtype_is_uint8(self, nainital_grid):
        raster, _ = nainital_grid.rasterize([29.40], [79.50])
        assert raster.dtype == np.uint8

    def test_raster_shape_matches_grid(self, nainital_grid):
        raster, _ = nainital_grid.rasterize([29.40], [79.50])
        assert raster.shape == nainital_grid.shape


# ---------------------------------------------------------------------------
# empty_raster
# ---------------------------------------------------------------------------

class TestEmptyRaster:
    def test_all_zeros(self, nainital_grid):
        r = nainital_grid.empty_raster()
        assert r.sum() == 0

    def test_correct_shape(self, nainital_grid):
        r = nainital_grid.empty_raster()
        assert r.shape == nainital_grid.shape

    def test_dtype_uint8(self, nainital_grid):
        r = nainital_grid.empty_raster()
        assert r.dtype == np.uint8


# ---------------------------------------------------------------------------
# to_dict
# ---------------------------------------------------------------------------

class TestToDict:
    REQUIRED_KEYS = [
        "region_name", "bbox", "crs", "cell_size_deg",
        "origin_lat", "origin_lon", "n_rows", "n_cols",
        "n_cells", "row_convention",
    ]

    def test_required_keys_present(self, nainital_grid):
        d = nainital_grid.to_dict()
        for key in self.REQUIRED_KEYS:
            assert key in d, f"Missing key: {key}"

    def test_n_cells_consistent(self, nainital_grid):
        d = nainital_grid.to_dict()
        assert d["n_cells"] == d["n_rows"] * d["n_cols"]

    def test_bbox_is_list(self, nainital_grid):
        d = nainital_grid.to_dict()
        assert isinstance(d["bbox"], list)
        assert len(d["bbox"]) == 4


# ---------------------------------------------------------------------------
# make_region_grids
# ---------------------------------------------------------------------------

class TestMakeRegionGrids:
    def test_all_four_regions_present(self):
        grids = make_region_grids()
        assert set(grids.keys()) == {"Nainital", "Almora", "Champawat", "Bijapur"}

    def test_all_grids_are_region_grid(self):
        grids = make_region_grids()
        for g in grids.values():
            assert isinstance(g, RegionGrid)

    def test_grid_shapes_reasonable(self):
        grids = make_region_grids()
        for name, g in grids.items():
            # All grids should have at least 50×50 cells
            assert g.n_rows >= 50, f"{name} has only {g.n_rows} rows"
            assert g.n_cols >= 50, f"{name} has only {g.n_cols} cols"

    def test_bijapur_south_of_uttarakhand(self):
        grids = make_region_grids()
        bij_lat = grids["Bijapur"].origin_lat
        nan_lat = grids["Nainital"].origin_lat
        assert bij_lat < nan_lat  # Bijapur is much further south

    def test_champawat_east_of_nainital(self):
        grids = make_region_grids()
        champ_lon = grids["Champawat"].origin_lon
        nain_lon = grids["Nainital"].origin_lon
        assert champ_lon > nain_lon
