"""
Tests for app/services/dataset/sequences.py

All tests use synthetic fixture data — no live API calls, no disk I/O.

Coverage:
  - build_daily_rasters: fire-day count, zero days, out-of-year events,
    centroid-out-of-bbox discarded
  - SequenceBuilder: correct sequence count, shapes, date ranges,
    no cross-year leakage, all-zero sequences present, positive-cell flags
  - sequences_to_arrays: shape correctness, dtype, metadata keys
  - build_sequence_summary: required keys, usable count matches sequences
  - Sequence: is_usable, has_positive_target properties
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from app.services.dataset.grid import RegionGrid
from app.services.dataset.sequences import (
    Sequence,
    SequenceBuilder,
    build_daily_rasters,
    build_sequence_summary,
    sequences_to_arrays,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SMALL_BBOX = (79.0, 29.0, 79.5, 29.5)  # 50×50 grid at 0.01°

@pytest.fixture
def small_grid():
    return RegionGrid("TestRegion", SMALL_BBOX)


def _make_event(start: str, end: str, lat: float, lon: float, eid: int = 0) -> dict:
    """Create a minimal event dict matching Phase 2 JSON structure."""
    s = date.fromisoformat(start)
    e = date.fromisoformat(end)
    dur = (e - s).days + 1
    return {
        "event_id": eid,
        "start": start,
        "end": end,
        "duration_days": dur,
        "centroid_lat": lat,
        "centroid_lon": lon,
        "n_detections": dur,
        "is_single_detection": dur == 1,
    }


# ---------------------------------------------------------------------------
# build_daily_rasters
# ---------------------------------------------------------------------------

class TestBuildDailyRasters:
    def test_returns_all_365_days(self, small_grid):
        rasters = build_daily_rasters([], small_grid, 2021)
        assert len(rasters) == 365

    def test_leap_year_returns_366_days(self, small_grid):
        # 2024 is a leap year but outside audit period; test still valid
        rasters = build_daily_rasters([], small_grid, 2024)
        assert len(rasters) == 366

    def test_no_events_all_zeros(self, small_grid):
        rasters = build_daily_rasters([], small_grid, 2021)
        for r in rasters.values():
            assert r.sum() == 0

    def test_event_lights_correct_days(self, small_grid):
        event = _make_event("2021-04-10", "2021-04-12", 29.25, 79.25)
        rasters = build_daily_rasters([event], small_grid, 2021)
        lit_days = [d for d, r in rasters.items() if r.any()]
        assert len(lit_days) == 3
        assert date(2021, 4, 10) in lit_days
        assert date(2021, 4, 11) in lit_days
        assert date(2021, 4, 12) in lit_days

    def test_event_in_wrong_year_not_placed(self, small_grid):
        # Event in 2022, rasters for 2021 → no lit days
        event = _make_event("2022-04-10", "2022-04-12", 29.25, 79.25)
        rasters = build_daily_rasters([event], small_grid, 2021)
        assert all(r.sum() == 0 for r in rasters.values())

    def test_centroid_outside_bbox_not_placed(self, small_grid):
        # Centroid outside the grid bounds
        event = _make_event("2021-04-10", "2021-04-10", 35.0, 95.0)  # far away
        rasters = build_daily_rasters([event], small_grid, 2021)
        assert all(r.sum() == 0 for r in rasters.values())

    def test_single_day_event_lights_one_day(self, small_grid):
        event = _make_event("2021-06-01", "2021-06-01", 29.25, 79.25)
        rasters = build_daily_rasters([event], small_grid, 2021)
        lit_days = [d for d, r in rasters.items() if r.any()]
        assert len(lit_days) == 1
        assert date(2021, 6, 1) in lit_days

    def test_raster_shape_matches_grid(self, small_grid):
        event = _make_event("2021-04-10", "2021-04-10", 29.25, 79.25)
        rasters = build_daily_rasters([event], small_grid, 2021)
        for r in rasters.values():
            assert r.shape == small_grid.shape

    def test_all_keys_are_dates(self, small_grid):
        rasters = build_daily_rasters([], small_grid, 2021)
        for k in rasters.keys():
            assert isinstance(k, date)


# ---------------------------------------------------------------------------
# SequenceBuilder
# ---------------------------------------------------------------------------

class TestSequenceBuilder:
    def _make_rasters(self, grid, year, fire_days=None):
        """Build minimal rasters with fire on specific days."""
        events = []
        if fire_days:
            for d in fire_days:
                events.append(_make_event(str(d), str(d), 29.25, 79.25))
        return build_daily_rasters(events, grid, year)

    def test_sequence_count_stride1_L3(self, small_grid):
        rasters = self._make_rasters(small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        # days 1..365, need L+1=4 days per seq, stride=1
        # last valid start: 365-3=362 (0-indexed: starts at Jan1, ends where target<=Dec31)
        # total = 365 - 3 = 362
        assert len(seqs) == 362

    def test_sequence_count_stride1_L5(self, small_grid):
        rasters = self._make_rasters(small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=5, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        # total = 365 - 5 = 360
        assert len(seqs) == 360

    def test_sequence_count_stride_L_nonoverlapping(self, small_grid):
        rasters = self._make_rasters(small_grid, 2021)
        L = 3
        builder = SequenceBuilder(small_grid, seq_len=L, year=2021, split="train", stride=L)
        seqs = builder.build(rasters)
        # approximately 362 // 3 = 120 (may be +/- 1)
        assert abs(len(seqs) - 120) <= 2

    def test_all_input_dates_within_year(self, small_grid):
        rasters = self._make_rasters(small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        year_start = date(2021, 1, 1)
        year_end = date(2021, 12, 31)
        for seq in seqs:
            for d in seq.input_dates + [seq.target_date]:
                assert year_start <= d <= year_end, \
                    f"Date {d} out of 2021 in seq {seq.seq_id}"

    def test_target_date_is_day_after_last_input(self, small_grid):
        rasters = self._make_rasters(small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        for seq in seqs:
            assert seq.target_date == seq.input_dates[-1] + timedelta(days=1)

    def test_x_shape_is_L_H_W(self, small_grid):
        rasters = self._make_rasters(small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        H, W = small_grid.shape
        for seq in seqs:
            assert seq.X.shape == (3, H, W)

    def test_y_shape_is_H_W(self, small_grid):
        rasters = self._make_rasters(small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        H, W = small_grid.shape
        for seq in seqs:
            assert seq.y.shape == (H, W)

    def test_dtype_is_uint8(self, small_grid):
        rasters = self._make_rasters(small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        for seq in seqs[:5]:
            assert seq.X.dtype == np.uint8
            assert seq.y.dtype == np.uint8

    def test_no_fire_sequences_all_zero_input(self, small_grid):
        """With no events, all sequences should have zero inputs."""
        rasters = self._make_rasters(small_grid, 2021, fire_days=[])
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        usable = [s for s in seqs if s.is_usable]
        assert len(usable) == 0

    def test_fire_sequence_detected_as_usable(self, small_grid):
        fire_days = [date(2021, 4, 10), date(2021, 4, 11), date(2021, 4, 12)]
        rasters = self._make_rasters(small_grid, 2021, fire_days=fire_days)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        usable = [s for s in seqs if s.is_usable]
        assert len(usable) > 0

    def test_seq_id_contains_region_and_split(self, small_grid):
        rasters = self._make_rasters(small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        for seq in seqs[:5]:
            assert "TestRegion" in seq.seq_id
            assert "train" in seq.seq_id

    def test_no_cross_year_leakage_in_sequences(self, small_grid):
        """No sequence should have dates from 2020 or 2022 when year=2021."""
        rasters = self._make_rasters(small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=5, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        for seq in seqs:
            all_dates = seq.input_dates + [seq.target_date]
            for d in all_dates:
                assert d.year == 2021, f"Cross-year date {d} in seq {seq.seq_id}"

    def test_invalid_seq_len_raises(self, small_grid):
        with pytest.raises(ValueError):
            SequenceBuilder(small_grid, seq_len=0, year=2021, split="train")

    def test_invalid_stride_raises(self, small_grid):
        with pytest.raises(ValueError):
            SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=0)


# ---------------------------------------------------------------------------
# Sequence properties
# ---------------------------------------------------------------------------

class TestSequenceProperties:
    def _make_sequence(self, x_vals, y_vals, L=3, H=5, W=5):
        X = np.array(x_vals, dtype=np.uint8).reshape(L, H, W)
        y = np.array(y_vals, dtype=np.uint8).reshape(H, W)
        base_date = date(2021, 4, 10)
        return Sequence(
            seq_id="test_seq",
            region="TestRegion",
            split="train",
            seq_len=L,
            input_dates=[base_date + timedelta(days=i) for i in range(L)],
            target_date=base_date + timedelta(days=L),
            X=X,
            y=y,
            has_missing_input_day=False,
            n_positive_input_cells=int(X.sum()),
            n_positive_target_cells=int(y.sum()),
        )

    def test_is_usable_true_when_has_fire_input(self):
        vals_x = [1] + [0] * (3 * 5 * 5 - 1)
        vals_y = [0] * (5 * 5)
        seq = self._make_sequence(vals_x, vals_y)
        assert seq.is_usable is True

    def test_is_usable_false_when_all_zero_input(self):
        vals_x = [0] * (3 * 5 * 5)
        vals_y = [1] + [0] * (5 * 5 - 1)
        seq = self._make_sequence(vals_x, vals_y)
        assert seq.is_usable is False

    def test_has_positive_target_true(self):
        vals_x = [0] * (3 * 5 * 5)
        vals_y = [1] + [0] * (5 * 5 - 1)
        seq = self._make_sequence(vals_x, vals_y)
        assert seq.has_positive_target is True

    def test_has_positive_target_false(self):
        vals_x = [1] + [0] * (3 * 5 * 5 - 1)
        vals_y = [0] * (5 * 5)
        seq = self._make_sequence(vals_x, vals_y)
        assert seq.has_positive_target is False


# ---------------------------------------------------------------------------
# sequences_to_arrays
# ---------------------------------------------------------------------------

class TestSequencesToArrays:
    def _build_seqs(self, small_grid, n=5):
        rasters = build_daily_rasters([], small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        return seqs[:n]

    def test_x_shape_is_N_L_H_W(self, small_grid):
        seqs = self._build_seqs(small_grid, 5)
        X, y, _ = sequences_to_arrays(seqs)
        H, W = small_grid.shape
        assert X.shape == (5, 3, H, W)

    def test_y_shape_is_N_H_W(self, small_grid):
        seqs = self._build_seqs(small_grid, 5)
        X, y, _ = sequences_to_arrays(seqs)
        H, W = small_grid.shape
        assert y.shape == (5, H, W)

    def test_metadata_length_matches_n(self, small_grid):
        seqs = self._build_seqs(small_grid, 5)
        _, _, meta = sequences_to_arrays(seqs)
        assert len(meta) == 5

    def test_metadata_has_required_keys(self, small_grid):
        seqs = self._build_seqs(small_grid, 2)
        _, _, meta = sequences_to_arrays(seqs)
        required = ["seq_id", "region", "split", "seq_len", "input_dates",
                    "target_date", "is_usable", "has_positive_target",
                    "n_positive_input_cells", "n_positive_target_cells"]
        for key in required:
            assert key in meta[0], f"Missing metadata key: {key}"

    def test_empty_input_returns_empty_arrays(self):
        X, y, meta = sequences_to_arrays([])
        assert len(meta) == 0


# ---------------------------------------------------------------------------
# build_sequence_summary
# ---------------------------------------------------------------------------

class TestBuildSequenceSummary:
    REQUIRED_KEYS = [
        "region", "split", "seq_len", "stride",
        "n_total_sequences", "n_usable_sequences", "n_nonusable_sequences",
        "n_sequences_with_positive_target", "n_sequences_usable_and_positive_target",
        "n_sequences_with_missing_input_day", "n_nonoverlapping_approx",
    ]

    def test_required_keys_present(self, small_grid):
        rasters = build_daily_rasters([], small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        summary = build_sequence_summary(seqs, "TestRegion", "train", 3, 1)
        for key in self.REQUIRED_KEYS:
            assert key in summary, f"Missing key: {key}"

    def test_n_usable_matches_is_usable_count(self, small_grid):
        event = _make_event("2021-04-10", "2021-04-14", 29.25, 79.25)
        rasters = build_daily_rasters([event], small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        summary = build_sequence_summary(seqs, "TestRegion", "train", 3, 1)
        expected_usable = sum(1 for s in seqs if s.is_usable)
        assert summary["n_usable_sequences"] == expected_usable

    def test_total_equals_usable_plus_nonusable(self, small_grid):
        rasters = build_daily_rasters([], small_grid, 2021)
        builder = SequenceBuilder(small_grid, seq_len=3, year=2021, split="train", stride=1)
        seqs = builder.build(rasters)
        summary = build_sequence_summary(seqs, "TestRegion", "train", 3, 1)
        assert summary["n_total_sequences"] == (
            summary["n_usable_sequences"] + summary["n_nonusable_sequences"]
        )
