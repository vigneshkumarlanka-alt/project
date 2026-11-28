"""
Deterministic 128×128 spatial patching for the Australian grid.

DESIGN
------
The Australian bbox (148.0→151.5°E, -36.5→-32.0°) yields a 450×350 grid
(450 rows, 350 cols) at 0.01° resolution.

Patch tiling:
  Row direction:  ceil(450 / 128) = 4 strips  (rows 0-127, 128-255, 256-383, 384-449+pad)
  Col direction:  ceil(350 / 128) = 3 strips  (cols 0-127, 128-255, 256-349+pad)
  Total patches:  4 × 3 = 12 spatial patches

Padding strategy:
  - Edge patches that don't fill a full 128×128 block are zero-padded.
  - Padded cells are tracked in a per-patch boolean mask (True=padded).
  - Padded cells ALWAYS have value 0 (cannot be fire-positive).
  - The padding mask is saved alongside the data arrays.
  - Padded cells are EXCLUDED from positive-pixel ratio calculations.

Determinism:
  - Patch layout is a pure function of grid dimensions and patch size.
  - No randomness is used anywhere.
  - Given the same grid and PATCH_SIZE=128, the same 12 patches are always produced.

Fire preservation:
  - All fire-positive cells from the original grid are captured in exactly
    one non-padded patch region. No fire-positive cell is in the padded zone.
  - This is guaranteed because padding only adds cells OUTSIDE the original grid.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from math import ceil
from typing import Iterator

import numpy as np

from app.services.dataset.international import PATCH_SIZE, CELL_SIZE_DEG
from app.services.dataset.grid import RegionGrid, _snap_down

logger = logging.getLogger("firesight.dataset.international.patches")


# ─────────────────────────────────────────────────────────────────────────────
# Patch metadata
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PatchDef:
    """
    Immutable definition of one 128×128 spatial patch.

    All coordinates are in the original full-grid space.
    Padded cells are those outside the original grid bounds.
    """
    patch_id:   str       # e.g. "AU_r0_c1"
    patch_row:  int       # 0-indexed patch row (row-strip index)
    patch_col:  int       # 0-indexed patch col (col-strip index)
    row_start:  int       # First row in the full grid (inclusive)
    row_end:    int       # Last row in the full grid (exclusive, ≤ grid.n_rows)
    col_start:  int       # First col in the full grid (inclusive)
    col_end:    int       # Last col in the full grid (exclusive, ≤ grid.n_cols)
    patch_size: int       # Always PATCH_SIZE (128)
    # Dimensions actually from the original grid (before padding)
    real_rows:  int       # row_end - row_start
    real_cols:  int       # col_end - col_start
    # Padding applied (may be 0)
    pad_rows:   int       # patch_size - real_rows (bottom padding in patch coords)
    pad_cols:   int       # patch_size - real_cols (right padding in patch coords)
    # Geographic corners of the REAL (non-padded) area
    lat_south:  float     # southern edge of row_start (same as origin_lat for r=0)
    lat_north:  float     # northern edge of row_end
    lon_west:   float     # western edge of col_start
    lon_east:   float     # eastern edge of col_end

    @property
    def is_padded(self) -> bool:
        return self.pad_rows > 0 or self.pad_cols > 0

    @property
    def n_real_cells(self) -> int:
        return self.real_rows * self.real_cols

    @property
    def n_padded_cells(self) -> int:
        return self.patch_size * self.patch_size - self.n_real_cells

    def to_dict(self) -> dict:
        return {
            "patch_id":       self.patch_id,
            "patch_row":      self.patch_row,
            "patch_col":      self.patch_col,
            "row_start":      self.row_start,
            "row_end":        self.row_end,
            "col_start":      self.col_start,
            "col_end":        self.col_end,
            "patch_size":     self.patch_size,
            "real_rows":      self.real_rows,
            "real_cols":      self.real_cols,
            "pad_rows":       self.pad_rows,
            "pad_cols":       self.pad_cols,
            "is_padded":      self.is_padded,
            "n_real_cells":   self.n_real_cells,
            "n_padded_cells": self.n_padded_cells,
            "lat_south":      round(self.lat_south, 6),
            "lat_north":      round(self.lat_north, 6),
            "lon_west":       round(self.lon_west, 6),
            "lon_east":       round(self.lon_east, 6),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Patch tiler
# ─────────────────────────────────────────────────────────────────────────────

def make_patches(grid: RegionGrid, patch_size: int = PATCH_SIZE) -> list[PatchDef]:
    """
    Generate the deterministic list of PatchDef objects for `grid`.

    Order: row-major (row strip 0 col strip 0, row strip 0 col strip 1, …).
    This order is fixed and must be used consistently in all downstream code.

    Parameters
    ----------
    grid       : RegionGrid (the Australian grid)
    patch_size : Number of cells per patch side (default 128)

    Returns
    -------
    List of PatchDef objects, length = ceil(n_rows/P) × ceil(n_cols/P).
    """
    H, W = grid.n_rows, grid.n_cols
    n_row_strips = ceil(H / patch_size)
    n_col_strips = ceil(W / patch_size)

    cs = grid.cell_size

    patches: list[PatchDef] = []
    for pr in range(n_row_strips):
        row_start = pr * patch_size
        row_end   = min(row_start + patch_size, H)
        real_rows = row_end - row_start
        pad_rows  = patch_size - real_rows

        # Geographic: row 0 = southernmost → lat increases with row index
        lat_south = grid.origin_lat + row_start * cs
        lat_north = grid.origin_lat + row_end   * cs

        for pc in range(n_col_strips):
            col_start = pc * patch_size
            col_end   = min(col_start + patch_size, W)
            real_cols = col_end - col_start
            pad_cols  = patch_size - real_cols

            lon_west = grid.origin_lon + col_start * cs
            lon_east = grid.origin_lon + col_end   * cs

            patches.append(PatchDef(
                patch_id  = f"AU_r{pr}_c{pc}",
                patch_row = pr,
                patch_col = pc,
                row_start = row_start,
                row_end   = row_end,
                col_start = col_start,
                col_end   = col_end,
                patch_size = patch_size,
                real_rows  = real_rows,
                real_cols  = real_cols,
                pad_rows   = pad_rows,
                pad_cols   = pad_cols,
                lat_south  = lat_south,
                lat_north  = lat_north,
                lon_west   = lon_west,
                lon_east   = lon_east,
            ))

    logger.info(
        "Patch layout: grid=%s patch_size=%d → %d row-strips × %d col-strips = %d patches",
        grid.shape, patch_size, n_row_strips, n_col_strips, len(patches),
    )
    return patches


def extract_patch(
    full_raster: np.ndarray,
    patch: PatchDef,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract one patch from a full (H, W) raster.

    Zero-padding is applied for edge patches. The returned padding_mask
    marks padded cells so they are never interpreted as real fire observations.

    Parameters
    ----------
    full_raster  : np.ndarray, shape (H, W), dtype uint8
    patch        : PatchDef defining the crop region

    Returns
    -------
    patch_data   : np.ndarray, shape (patch_size, patch_size), dtype uint8
                   Real cells from full_raster; padded cells = 0.
    padding_mask : np.ndarray, shape (patch_size, patch_size), dtype bool
                   True = padded cell (outside original grid).
    """
    P = patch.patch_size
    patch_data   = np.zeros((P, P), dtype=np.uint8)
    padding_mask = np.zeros((P, P), dtype=bool)

    # Copy real data
    patch_data[:patch.real_rows, :patch.real_cols] = (
        full_raster[patch.row_start:patch.row_end, patch.col_start:patch.col_end]
    )

    # Mark padded region
    if patch.pad_rows > 0:
        padding_mask[patch.real_rows:, :] = True
    if patch.pad_cols > 0:
        padding_mask[:, patch.real_cols:] = True

    # Verify padded cells are always 0 (safety check)
    assert not patch_data[padding_mask].any(), (
        f"Padded cells in {patch.patch_id} are non-zero — pipeline bug."
    )

    return patch_data, padding_mask


def extract_patch_sequence(
    daily_rasters: dict,    # date → (H, W) uint8
    patch: PatchDef,
    input_dates: list,
    target_date,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract X (L, P, P) and y (P, P) for one sequence and one patch.

    Also returns the padding mask (P, P) which is the same for all timesteps
    since it depends only on patch geometry, not fire data.

    Returns
    -------
    X            : (L, P, P) uint8
    y            : (P, P) uint8
    padding_mask : (P, P) bool
    """
    L = len(input_dates)
    P = patch.patch_size
    H_full = daily_rasters.get(input_dates[0], None)

    # Use any available raster to get a full-grid zero for missing days
    _zero_full = np.zeros(
        (patch.row_end - patch.row_start + patch.pad_rows,
         patch.col_end - patch.col_start + patch.pad_cols),
        dtype=np.uint8,
    )
    # Actually we need the full grid shape — use first available
    _full_zero = None
    for d in list(daily_rasters.keys())[:1]:
        _full_zero = np.zeros_like(daily_rasters[d])
    if _full_zero is None:
        _full_zero = np.zeros((P, P), dtype=np.uint8)

    X = np.zeros((L, P, P), dtype=np.uint8)
    for t, d in enumerate(input_dates):
        raster = daily_rasters.get(d, _full_zero)
        X[t], padding_mask = extract_patch(raster, patch)

    y_raster = daily_rasters.get(target_date, _full_zero)
    y, padding_mask = extract_patch(y_raster, patch)

    return X, y, padding_mask


# ─────────────────────────────────────────────────────────────────────────────
# Statistics helpers
# ─────────────────────────────────────────────────────────────────────────────

def patch_positive_ratio(
    patch_arrays: np.ndarray,   # (N, L, P, P) or (N, P, P)
    padding_mask: np.ndarray,   # (P, P) bool
) -> float:
    """
    Compute fraction of non-padded, non-zero cells across all arrays.
    Excludes padded cells from both numerator and denominator.
    """
    valid_mask = ~padding_mask   # (P, P) bool
    n_valid_per_frame = valid_mask.sum()
    if n_valid_per_frame == 0:
        return 0.0

    if patch_arrays.ndim == 4:
        # (N, L, P, P)
        N, L = patch_arrays.shape[:2]
        total_valid = N * L * n_valid_per_frame
        total_pos   = sum(
            patch_arrays[n, l][valid_mask].sum()
            for n in range(N) for l in range(L)
        )
    else:
        # (N, P, P)
        N = patch_arrays.shape[0]
        total_valid = N * n_valid_per_frame
        total_pos   = sum(patch_arrays[n][valid_mask].sum() for n in range(N))

    return float(total_pos) / float(total_valid) if total_valid > 0 else 0.0
