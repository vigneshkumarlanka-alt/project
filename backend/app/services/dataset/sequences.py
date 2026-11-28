"""
Sequence construction for FireSight AI — Phase 3A.

TERMINOLOGY DEFINITIONS
-----------------------
All terms below are canonical for the FireSight AI project.
Do not redefine them in downstream code without updating this docstring.

detection
    One parsed FIRMS satellite observation: a single pixel-level hotspot
    reported by VIIRS S-NPP Standard Processing. Fields: latitude (float),
    longitude (float), acq_date (date), confidence (str), frp (float|None).

event
    A spatiotemporal cluster of detections grouped by DBSCAN in Phase 2.
    One event represents one independent fire episode in a pilot region.
    Fields from Phase 2 JSON: event_id, start (date str), end (date str),
    duration_days (int), centroid_lat (float), centroid_lon (float),
    n_detections (int), is_single_detection (bool).

input timestep
    A binary raster grid (H × W, dtype uint8) for one calendar day.
    Value 1 in cell (row, col) means ≥1 FIRMS detection was rasterized
    into that cell on that day. Value 0 means no detection.
    (Phase 3A: rasters built from event centroids, not raw detections.)

prediction timestep  /  target
    The binary raster grid for the day AFTER the last input timestep.
    This is what the model predicts.
    IMPORTANT: This target is a satellite-observation-derived proxy, NOT
    a ground-truth fire perimeter. See limitations in __init__.py.

sequence
    A tuple (X, y) where:
      X : np.ndarray, shape (seq_len, H, W), dtype uint8 — L input timesteps.
      y : np.ndarray, shape (H, W), dtype uint8         — 1 target timestep.
    The sequence represents: observe fire on days [t-L+1 … t], predict t+1.

positive fire cell
    A grid cell with value 1 in a raster (≥1 detection mapped to it).

background cell / negative cell
    A grid cell with value 0 in a raster (0 detections on that day).

SEQUENCE CONSTRUCTION ALGORITHM
--------------------------------
For a region R with split S spanning year Y:
  - Calendar days: day_1 = date(Y, 1, 1) … day_N = date(Y, 12, 31)
  - For sequence length L:
      - Valid window start positions: day_1 to day_{N - L}  (inclusive)
        (need L input days AND 1 target day, all within year Y)
      - For each start position d_i:
          input_days  = [d_i, d_i+1, …, d_i+L-1]
          target_day  = d_i + L
      - Stride: configurable. Default stride=L for non-overlapping sequences.
        stride=1 produces all possible windows (sliding); stride=L produces
        the minimum independent set.
      - A sequence is "usable" if ≥1 input day has ≥1 positive cell.
      - A sequence is "positive_target" if the target raster has ≥1 fire cell.
      - ALL sequences (including all-zero inputs) are retained; the manifest
        records usable counts. Do not pre-filter — let experiments decide.

CENTROID APPROXIMATION (Phase 3A)
-----------------------------------
Daily rasters are constructed from Phase 2 event centroid positions.
For event E with centroid (lat_c, lon_c) spanning days [start, end]:
  - For each day d in [start, end]:
      raster[d][cell(lat_c, lon_c)] = 1
This means a multi-detection event covering multiple grid cells is
represented by ONE lit cell per day (at the centroid). Spatial extent
within events is lost. Documented as a known limitation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Iterator

import numpy as np

from app.services.dataset import SPLIT_YEARS
from app.services.dataset.grid import RegionGrid

logger = logging.getLogger("firesight.dataset.sequences")


# ---------------------------------------------------------------------------
# Daily raster builder
# ---------------------------------------------------------------------------

def build_daily_rasters(
    events: list[dict[str, Any]],
    grid: RegionGrid,
    year: int,
) -> dict[date, np.ndarray]:
    """
    Build one binary raster per calendar day in `year` for one region.

    Uses the Phase 3A centroid approximation: each event contributes 1 lit
    cell per day of its duration (at its centroid location).

    Parameters
    ----------
    events : list of event dicts from Phase 2 JSON.
    grid   : RegionGrid for this region.
    year   : Calendar year to build rasters for (e.g. 2021).

    Returns
    -------
    dict mapping date → np.ndarray of shape (H, W), dtype uint8.
    All 365/366 days in `year` are present (zeros for no-fire days).
    """
    # Initialise all days to zero
    start = date(year, 1, 1)
    end = date(year, 12, 31)
    rasters: dict[date, np.ndarray] = {}
    d = start
    while d <= end:
        rasters[d] = grid.empty_raster()
        d += timedelta(days=1)

    # Expand events into per-day centroid detections
    n_out_of_bounds = 0
    n_event_days = 0
    for ev in events:
        lat = ev.get("centroid_lat")
        lon = ev.get("centroid_lon")
        ev_start_str = ev.get("start") or ev.get("start_date")
        ev_end_str   = ev.get("end")   or ev.get("end_date")
        if lat is None or lon is None or ev_start_str is None or ev_end_str is None:
            continue
        try:
            lat = float(lat)
            lon = float(lon)
            ev_start = date.fromisoformat(str(ev_start_str))
            ev_end   = date.fromisoformat(str(ev_end_str))
        except (TypeError, ValueError):
            continue

        d = ev_start
        while d <= ev_end:
            if d in rasters:  # only days in this year
                cell = grid.latlon_to_cell(lat, lon)
                if cell is not None:
                    rasters[d][cell.row, cell.col] = 1
                else:
                    n_out_of_bounds += 1
                n_event_days += 1
            d += timedelta(days=1)

    n_fire_days = sum(1 for r in rasters.values() if r.any())
    logger.info(
        "Region %s | year %d: %d fire-days / 365, %d event-days placed, "
        "%d out-of-bounds discarded",
        grid.region_name, year, n_fire_days, n_event_days, n_out_of_bounds,
    )
    return rasters


# ---------------------------------------------------------------------------
# Sequence dataclass
# ---------------------------------------------------------------------------

@dataclass
class Sequence:
    """
    One spatiotemporal input–target sequence for a fire-spread model.

    Attributes
    ----------
    seq_id      : Unique string identifier within this region/split/seq_len.
    region      : Region name (e.g. "Nainital").
    split       : "train", "val", or "test".
    seq_len     : L — number of input timesteps.
    input_dates : list of L dates for the input rasters.
    target_date : The date being predicted (day after last input).
    X           : np.ndarray, shape (L, H, W), dtype uint8.
    y           : np.ndarray, shape (H, W), dtype uint8.
    has_missing_input_day : True if any input day had zero events in the
                            raster due to it being a genuinely no-fire day
                            (expected for monsoon/off-season days, not a
                            pipeline error).
    n_positive_input_cells : Total number of (day, cell) pairs where value=1
                              in X. 0 means all-zero input sequence.
    n_positive_target_cells : Number of positive cells in y.
    """
    seq_id: str
    region: str
    split: str
    seq_len: int
    input_dates: list[date]
    target_date: date
    X: np.ndarray          # (L, H, W) uint8
    y: np.ndarray          # (H, W) uint8
    has_missing_input_day: bool
    n_positive_input_cells: int
    n_positive_target_cells: int

    @property
    def is_usable(self) -> bool:
        """True if at least one input timestep has a positive fire cell."""
        return self.n_positive_input_cells > 0

    @property
    def has_positive_target(self) -> bool:
        """True if the target raster has ≥1 fire cell."""
        return self.n_positive_target_cells > 0


# ---------------------------------------------------------------------------
# Sequence builder
# ---------------------------------------------------------------------------

class SequenceBuilder:
    """
    Build sliding-window sequences from a set of daily rasters.

    Parameters
    ----------
    grid      : RegionGrid
    seq_len   : L — input sequence length (3 or 5).
    stride    : Step between consecutive window starts.
                stride=1  → all overlapping windows (maximum data).
                stride=L  → non-overlapping windows (minimum data, no overlap).
                Default: 1 (all windows, let experiments choose stride).
    year      : Calendar year of the split being built.
    split     : Split name ("train", "val", "test").
    """

    def __init__(
        self,
        grid: RegionGrid,
        seq_len: int,
        year: int,
        split: str,
        stride: int = 1,
    ):
        if seq_len < 1:
            raise ValueError(f"seq_len must be ≥1, got {seq_len}")
        if stride < 1:
            raise ValueError(f"stride must be ≥1, got {stride}")
        self.grid = grid
        self.seq_len = seq_len
        self.year = year
        self.split = split
        self.stride = stride

    def build(
        self,
        rasters: dict[date, np.ndarray],
    ) -> list[Sequence]:
        """
        Build all sequences for this (region, year, seq_len, stride).

        All L+1 days of a sequence (L input + 1 target) must lie within
        the calendar year to prevent temporal leakage.

        Parameters
        ----------
        rasters : dict mapping date → (H, W) uint8 ndarray.

        Returns
        -------
        List of Sequence objects (all windows, not filtered by fire activity).
        """
        region = self.grid.region_name
        H, W = self.grid.shape
        L = self.seq_len

        year_start = date(self.year, 1, 1)
        year_end   = date(self.year, 12, 31)

        # Last valid window start: need L input days + 1 target in year
        max_start = year_end - timedelta(days=L)  # start + L = target ≤ year_end

        sequences: list[Sequence] = []
        seq_counter = 0
        d = year_start
        while d <= max_start:
            input_dates = [d + timedelta(days=i) for i in range(L)]
            target_date = d + timedelta(days=L)

            # Stack input rasters
            X = np.stack(
                [rasters.get(dd, np.zeros((H, W), dtype=np.uint8)) for dd in input_dates],
                axis=0,
            )  # (L, H, W)
            y = rasters.get(target_date, np.zeros((H, W), dtype=np.uint8))  # (H, W)

            # Metadata
            has_missing = any(dd not in rasters for dd in input_dates + [target_date])
            n_pos_input = int(X.sum())
            n_pos_target = int(y.sum())

            seq_id = f"{region}_{self.split}_L{L}_{seq_counter:05d}"
            sequences.append(Sequence(
                seq_id=seq_id,
                region=region,
                split=self.split,
                seq_len=L,
                input_dates=input_dates,
                target_date=target_date,
                X=X,
                y=y,
                has_missing_input_day=has_missing,
                n_positive_input_cells=n_pos_input,
                n_positive_target_cells=n_pos_target,
            ))
            seq_counter += 1
            d += timedelta(days=self.stride)

        n_usable = sum(1 for s in sequences if s.is_usable)
        n_pos_target = sum(1 for s in sequences if s.has_positive_target)
        logger.info(
            "Region %s | %s | L=%d | stride=%d: %d sequences total, "
            "%d usable (≥1 fire input), %d have positive target",
            region, self.split, L, self.stride,
            len(sequences), n_usable, n_pos_target,
        )
        return sequences


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def sequences_to_arrays(
    sequences: list[Sequence],
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """
    Pack a list of Sequence objects into numpy arrays for saving.

    Returns
    -------
    X_all    : np.ndarray, shape (N, L, H, W), dtype uint8
    y_all    : np.ndarray, shape (N, H, W), dtype uint8
    metadata : list of dicts with per-sequence metadata (no arrays)
    """
    if not sequences:
        L = 0
        return np.empty((0,), dtype=np.uint8), np.empty((0,), dtype=np.uint8), []

    L = sequences[0].seq_len
    H, W = sequences[0].X.shape[1], sequences[0].X.shape[2]
    N = len(sequences)

    X_all = np.zeros((N, L, H, W), dtype=np.uint8)
    y_all = np.zeros((N, H, W), dtype=np.uint8)
    metadata: list[dict] = []

    for i, seq in enumerate(sequences):
        X_all[i] = seq.X
        y_all[i] = seq.y
        metadata.append({
            "seq_id": seq.seq_id,
            "region": seq.region,
            "split": seq.split,
            "seq_len": seq.seq_len,
            "input_dates": [str(d) for d in seq.input_dates],
            "target_date": str(seq.target_date),
            "is_usable": seq.is_usable,
            "has_positive_target": seq.has_positive_target,
            "n_positive_input_cells": seq.n_positive_input_cells,
            "n_positive_target_cells": seq.n_positive_target_cells,
            "has_missing_input_day": seq.has_missing_input_day,
        })

    return X_all, y_all, metadata


def build_sequence_summary(
    sequences: list[Sequence],
    region: str,
    split: str,
    seq_len: int,
    stride: int,
) -> dict:
    """Build a JSON-serialisable summary for the sequence manifest."""
    n_total = len(sequences)
    n_usable = sum(1 for s in sequences if s.is_usable)
    n_pos_target = sum(1 for s in sequences if s.has_positive_target)
    n_both = sum(1 for s in sequences if s.is_usable and s.has_positive_target)
    n_missing = sum(1 for s in sequences if s.has_missing_input_day)
    n_nonoverlapping = n_total // seq_len if seq_len > 0 else 0
    return {
        "region": region,
        "split": split,
        "seq_len": seq_len,
        "stride": stride,
        "n_total_sequences": n_total,
        "n_usable_sequences": n_usable,
        "n_nonusable_sequences": n_total - n_usable,
        "n_sequences_with_positive_target": n_pos_target,
        "n_sequences_usable_and_positive_target": n_both,
        "n_sequences_with_missing_input_day": n_missing,
        "n_nonoverlapping_approx": n_nonoverlapping,
        "note_missing_days": (
            "Missing-day rasters are all-zero (no fire detected). "
            "This is expected for monsoon/off-season days and is NOT a pipeline error."
        ),
    }
