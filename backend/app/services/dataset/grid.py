"""
Geographic grid module for FireSight AI — Phase 3A Dataset Construction.

PURPOSE
-------
Defines RegionGrid: a frozen, reproducible geographic grid covering one
pilot region. All rasterization of FIRMS detections happens here.

GRID DESIGN
-----------
CRS:         WGS-84 (EPSG:4326) — geographic, not projected.
Cell size:   0.01° × 0.01°
             At 29°N (Uttarakhand): ≈1.11 km latitude, ≈0.97 km longitude.
             At 18°N (Bijapur):     ≈1.11 km latitude, ≈1.05 km longitude.
             Closest round-degree increment above the 1 km design target.
Grid origin: SW corner, snapped to the nearest 0.01° grid line at or below
             the bbox south/west edges.
Row order:   Row 0 = southernmost row (latitude increases with row index).
             This is the "south-up" convention used by numpy arrays.

RASTERIZATION
-------------
A FIRMS detection at (lat, lon) maps to cell (row, col) where:
  row = floor((lat - origin_lat) / cell_size)
  col = floor((lon - origin_lon) / cell_size)
Detections outside the grid bounds are silently discarded and counted.
Multiple detections in the same cell on the same day produce a single 1
(binary fire / no-fire raster; FRP aggregation is left to Phase 3B).

LIMITATION (Phase 3A centroid approximation)
--------------------------------------------
Phase 3A builds daily rasters from Phase 2 event centroids, not from
individual raw FIRMS detections. For a multi-detection event, all
detections from that event are collapsed to one centroid location.
This means a fire covering 5 km² is represented by 1 lit cell instead of
potentially 10+ cells. The centroid is the arithmetic mean of all
detection lat/lon positions in the cluster.

This is documented here and in the dataset README. Phase 3B can replace
this with per-detection rasterization once raw detections are re-fetched.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from math import floor, ceil
from typing import NamedTuple, Optional

import numpy as np

from app.services.dataset import CELL_SIZE_DEG, CRS

logger = logging.getLogger("firesight.dataset.grid")


# ---------------------------------------------------------------------------
# Grid cell address
# ---------------------------------------------------------------------------

class GridCell(NamedTuple):
    """Zero-indexed (row, col) address within a RegionGrid."""
    row: int
    col: int


# ---------------------------------------------------------------------------
# RegionGrid
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RegionGrid:
    """
    Immutable geographic grid covering one pilot region.

    All attributes are derived from bbox and cell_size — the grid is
    fully reproducible given these two inputs.

    Parameters
    ----------
    region_name : str
        Human-readable name (e.g. "Nainital").
    bbox : tuple[float, float, float, float]
        (west, south, east, north) in decimal degrees WGS-84.
    cell_size : float
        Cell side length in degrees (default 0.01).
    """
    region_name: str
    bbox: tuple[float, float, float, float]   # (W, S, E, N)
    cell_size: float = CELL_SIZE_DEG

    # Derived properties — computed at construction time via __post_init__
    # We use a private dict to store them because the dataclass is frozen.
    _derived: dict = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self):
        west, south, east, north = self.bbox
        # Snap origin to nearest grid line at-or-below bbox edges
        origin_lon = _snap_down(west, self.cell_size)
        origin_lat = _snap_down(south, self.cell_size)
        n_rows = ceil((north - origin_lat) / self.cell_size)
        n_cols = ceil((east - origin_lon) / self.cell_size)
        object.__setattr__(self, "_derived", {
            "origin_lat": origin_lat,
            "origin_lon": origin_lon,
            "n_rows": n_rows,
            "n_cols": n_cols,
        })

    # ------------------------------------------------------------------
    # Derived grid properties
    # ------------------------------------------------------------------

    @property
    def origin_lat(self) -> float:
        """Latitude of the grid's southern edge (bottom of row 0)."""
        return self._derived["origin_lat"]

    @property
    def origin_lon(self) -> float:
        """Longitude of the grid's western edge (left of col 0)."""
        return self._derived["origin_lon"]

    @property
    def n_rows(self) -> int:
        """Number of rows (latitude direction, south-to-north)."""
        return self._derived["n_rows"]

    @property
    def n_cols(self) -> int:
        """Number of columns (longitude direction, west-to-east)."""
        return self._derived["n_cols"]

    @property
    def shape(self) -> tuple[int, int]:
        """(n_rows, n_cols) grid dimensions."""
        return (self.n_rows, self.n_cols)

    @property
    def n_cells(self) -> int:
        """Total number of cells."""
        return self.n_rows * self.n_cols

    @property
    def crs(self) -> str:
        return CRS

    # ------------------------------------------------------------------
    # Coordinate mapping
    # ------------------------------------------------------------------

    def latlon_to_cell(self, lat: float, lon: float) -> Optional[GridCell]:
        """
        Map a WGS-84 (lat, lon) point to a grid cell address.

        Returns None if the point falls outside this grid's bounds.
        Points exactly on the north/east boundary edge are placed in the
        last valid row/col (boundary-inclusive on all four sides).
        """
        row = int(floor((lat - self.origin_lat) / self.cell_size))
        col = int(floor((lon - self.origin_lon) / self.cell_size))
        # Clamp boundary detections
        if lat == self.origin_lat + self.n_rows * self.cell_size:
            row = self.n_rows - 1
        if lon == self.origin_lon + self.n_cols * self.cell_size:
            col = self.n_cols - 1
        if 0 <= row < self.n_rows and 0 <= col < self.n_cols:
            return GridCell(row, col)
        return None

    def cell_to_latlon_center(self, row: int, col: int) -> tuple[float, float]:
        """
        Return the (lat, lon) of the CENTER of cell (row, col).

        Raises ValueError if (row, col) is out of bounds.
        """
        if not (0 <= row < self.n_rows and 0 <= col < self.n_cols):
            raise ValueError(
                f"Cell ({row}, {col}) out of bounds for grid {self.region_name} "
                f"with shape {self.shape}"
            )
        lat = self.origin_lat + (row + 0.5) * self.cell_size
        lon = self.origin_lon + (col + 0.5) * self.cell_size
        return (round(lat, 10), round(lon, 10))

    # ------------------------------------------------------------------
    # Rasterization
    # ------------------------------------------------------------------

    def rasterize(
        self,
        lats: list[float],
        lons: list[float],
    ) -> tuple[np.ndarray, int]:
        """
        Rasterize a set of (lat, lon) points into a binary grid raster.

        Points outside the grid bounds are silently discarded.

        Parameters
        ----------
        lats, lons : lists of float
            Parallel lists of coordinates (same length).

        Returns
        -------
        raster : np.ndarray, shape (n_rows, n_cols), dtype uint8
            Binary array: 1 where ≥1 point fell in that cell, 0 elsewhere.
        n_out_of_bounds : int
            Number of input points that fell outside grid bounds.
        """
        raster = np.zeros(self.shape, dtype=np.uint8)
        n_out = 0
        for lat, lon in zip(lats, lons):
            cell = self.latlon_to_cell(lat, lon)
            if cell is None:
                n_out += 1
            else:
                raster[cell.row, cell.col] = 1
        return raster, n_out

    def empty_raster(self) -> np.ndarray:
        """Return an all-zero raster (no-fire day)."""
        return np.zeros(self.shape, dtype=np.uint8)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """JSON-serialisable representation of this grid's definition."""
        return {
            "region_name": self.region_name,
            "bbox": list(self.bbox),
            "bbox_labels": ["west", "south", "east", "north"],
            "crs": self.crs,
            "cell_size_deg": self.cell_size,
            "origin_lat": self.origin_lat,
            "origin_lon": self.origin_lon,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "n_cells": self.n_cells,
            "approx_cell_size_km_lat": round(self.cell_size * 111.0, 3),
            "approx_cell_size_km_lon_at_south": round(
                self.cell_size * 111.0 * _cos_deg(self.bbox[1]), 3
            ),
            "row_convention": "row_0_is_southernmost",
        }


# ---------------------------------------------------------------------------
# Pre-built grids for all pilot regions
# ---------------------------------------------------------------------------

def make_region_grids() -> dict[str, RegionGrid]:
    """
    Build RegionGrid objects for all four pilot regions.

    These grids are the canonical geographic grids for Phase 3A/3B/3C.
    Do not construct grids inline — always import from here or call this
    function to guarantee consistency.
    """
    from app.services.dataset import REGIONS
    return {
        name: RegionGrid(region_name=name, bbox=cfg["bbox"])
        for name, cfg in REGIONS.items()
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _snap_down(value: float, cell_size: float) -> float:
    """Snap a coordinate value down to the nearest cell_size grid line."""
    return round(floor(round(value / cell_size, 8)) * cell_size, 10)


def _cos_deg(deg: float) -> float:
    """Cosine of an angle given in degrees."""
    from math import cos, radians
    return cos(radians(deg))
