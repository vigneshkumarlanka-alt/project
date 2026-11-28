"""
Tests for app/services/dataset/splits.py

All tests use synthetic fixture events — no live API calls, no disk I/O.

Coverage:
  - assign_event_split: correct year→split mapping for all three splits
  - assign_event_split: raises for out-of-range year
  - assign_all_splits: correct counts, split key attached to events
  - check_temporal_leakage: passes for in-range events, fails for cross-year
  - check_train_test_event_overlap: passes for year-separated splits,
    flags when same event_id appears in train and test
  - check_spatial_leakage: finds boundary-proximate near events
  - build_split_manifest: required keys present, counts consistent
"""
from __future__ import annotations

from datetime import date

import pytest

from app.services.dataset.splits import (
    TemporalLeakageIssue,
    SpatialLeakageCandidate,
    assign_event_split,
    assign_all_splits,
    build_split_manifest,
    check_spatial_leakage,
    check_temporal_leakage,
)
from app.services.dataset.quality import check_train_test_event_overlap


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _event(start: str, end: str, eid: int = 0, lat: float = 29.4, lon: float = 79.5) -> dict:
    """Minimal Phase-2-style event dict."""
    s = date.fromisoformat(start)
    e = date.fromisoformat(end)
    return {
        "event_id": eid,
        "start": start,
        "end": end,
        "duration_days": (e - s).days + 1,
        "centroid_lat": lat,
        "centroid_lon": lon,
        "n_detections": 1,
        "is_single_detection": True,
    }


# ---------------------------------------------------------------------------
# assign_event_split
# ---------------------------------------------------------------------------

class TestAssignEventSplit:
    def test_2021_maps_to_train(self):
        ev = _event("2021-04-10", "2021-04-10")
        assert assign_event_split(ev) == "train"

    def test_2022_maps_to_val(self):
        ev = _event("2022-03-15", "2022-03-15")
        assert assign_event_split(ev) == "val"

    def test_2023_maps_to_test(self):
        ev = _event("2023-11-01", "2023-11-01")
        assert assign_event_split(ev) == "test"

    def test_out_of_range_year_raises(self):
        ev = _event("2020-04-10", "2020-04-10")
        with pytest.raises(ValueError, match="not in audit period"):
            assign_event_split(ev)

    def test_future_year_raises(self):
        ev = _event("2025-04-10", "2025-04-10")
        with pytest.raises(ValueError):
            assign_event_split(ev)

    def test_missing_start_field_raises(self):
        ev = {"event_id": 0, "end": "2021-04-10"}
        with pytest.raises((ValueError, KeyError)):
            assign_event_split(ev)

    def test_jan_1_assigned_to_correct_year(self):
        ev = _event("2022-01-01", "2022-01-01")
        assert assign_event_split(ev) == "val"

    def test_dec_31_assigned_to_correct_year(self):
        ev = _event("2021-12-31", "2021-12-31")
        assert assign_event_split(ev) == "train"


# ---------------------------------------------------------------------------
# assign_all_splits
# ---------------------------------------------------------------------------

class TestAssignAllSplits:
    def _make_events_by_region(self):
        return {
            "Nainital": [
                _event("2021-04-10", "2021-04-10", eid=0),
                _event("2022-03-15", "2022-03-15", eid=1),
                _event("2023-05-20", "2023-05-20", eid=2),
            ],
            "Bijapur": [
                _event("2021-03-01", "2021-03-01", eid=10),
                _event("2021-03-05", "2021-03-05", eid=11),
            ],
        }

    def test_all_regions_present_in_result(self):
        events_by_region = self._make_events_by_region()
        result = assign_all_splits(events_by_region)
        assert set(result.keys()) == {"Nainital", "Bijapur"}

    def test_all_splits_present_per_region(self):
        events_by_region = self._make_events_by_region()
        result = assign_all_splits(events_by_region)
        for region in result:
            assert set(result[region].keys()) == {"train", "val", "test"}

    def test_correct_event_counts(self):
        events_by_region = self._make_events_by_region()
        result = assign_all_splits(events_by_region)
        assert len(result["Nainital"]["train"]) == 1
        assert len(result["Nainital"]["val"]) == 1
        assert len(result["Nainital"]["test"]) == 1
        assert len(result["Bijapur"]["train"]) == 2
        assert len(result["Bijapur"]["val"]) == 0
        assert len(result["Bijapur"]["test"]) == 0

    def test_split_key_attached_to_events(self):
        events_by_region = self._make_events_by_region()
        result = assign_all_splits(events_by_region)
        for region, splits in result.items():
            for split_name, events in splits.items():
                for ev in events:
                    assert ev.get("split") == split_name


# ---------------------------------------------------------------------------
# check_temporal_leakage
# ---------------------------------------------------------------------------

class TestCheckTemporalLeakage:
    def test_no_leakage_for_clean_splits(self):
        events_by_region = {
            "Nainital": [
                _event("2021-04-10", "2021-04-15", eid=0),
                _event("2022-03-15", "2022-03-20", eid=1),
                _event("2023-05-20", "2023-05-25", eid=2),
            ]
        }
        split_assignments = assign_all_splits(events_by_region)
        issues = check_temporal_leakage(split_assignments)
        assert len(issues) == 0

    def test_cross_year_event_detected(self):
        """An event whose START date is in the wrong split year triggers a critical issue."""
        # Manually inject an event whose start_date doesn't match split year
        leaky_split = {
            "Nainital": {
                "train": [_event("2022-04-01", "2022-04-05", eid=99)],  # start in 2022 → wrong for train (2021)
                "val": [],
                "test": [],
            }
        }
        issues = check_temporal_leakage(leaky_split)
        # start_year=2022 != split_year=2021 → critical issue
        assert len(issues) >= 1

    def test_end_date_overflow_is_safe_not_critical(self):
        """Event starting in 2021 but ending in 2022 → safe boundary overflow, NOT critical."""
        # This is the real Bijapur case: event starts 2021-12-28 (TRAIN), ends 2022-01-01
        safe_overflow_split = {
            "Bijapur": {
                "train": [_event("2021-12-28", "2022-01-01", eid=896)],
                "val": [],
                "test": [],
            }
        }
        issues = check_temporal_leakage(safe_overflow_split)
        # Should return 0 critical issues — overflow days truncated by raster builder
        assert len(issues) == 0

    def test_issue_has_required_fields(self):
        leaky_split = {
            "Nainital": {
                "train": [_event("2021-12-28", "2022-01-05", eid=99)],
                "val": [],
                "test": [],
            }
        }
        issues = check_temporal_leakage(leaky_split)
        if issues:
            assert hasattr(issues[0], "region")
            assert hasattr(issues[0], "event_id")
            assert hasattr(issues[0], "issue")


# ---------------------------------------------------------------------------
# check_train_test_event_overlap
# ---------------------------------------------------------------------------

class TestCheckTrainTestEventOverlap:
    def test_no_overlap_for_year_based_splits(self):
        events_by_region = {
            "Nainital": [
                _event("2021-04-10", "2021-04-10", eid=0),
                _event("2023-04-10", "2023-04-10", eid=1),
            ]
        }
        split_assignments = assign_all_splits(events_by_region)
        violations = check_train_test_event_overlap(split_assignments)
        assert len(violations) == 0

    def test_overlap_detected_when_same_id_in_both(self):
        """Manually inject the same event_id into both train and test."""
        split_assignments = {
            "Nainital": {
                "train": [_event("2021-04-10", "2021-04-10", eid=42)],
                "val":   [],
                "test":  [_event("2023-04-10", "2023-04-10", eid=42)],  # same ID
            }
        }
        violations = check_train_test_event_overlap(split_assignments)
        assert len(violations) >= 1
        assert "42" in violations[0]

    def test_different_ids_no_overlap(self):
        split_assignments = {
            "Nainital": {
                "train": [_event("2021-04-10", "2021-04-10", eid=0)],
                "val":   [_event("2022-04-10", "2022-04-10", eid=1)],
                "test":  [_event("2023-04-10", "2023-04-10", eid=2)],
            }
        }
        violations = check_train_test_event_overlap(split_assignments)
        assert len(violations) == 0


# ---------------------------------------------------------------------------
# check_spatial_leakage
# ---------------------------------------------------------------------------

class TestCheckSpatialLeakage:
    def test_no_candidates_when_far_apart(self):
        """Events far from year boundary → no spatial leakage candidates."""
        events_by_region = {
            "Nainital": [
                _event("2021-04-10", "2021-04-10", eid=0, lat=29.4, lon=79.5),
                _event("2022-04-10", "2022-04-10", eid=1, lat=29.4, lon=79.5),
            ]
        }
        split_assignments = assign_all_splits(events_by_region)
        candidates = check_spatial_leakage(split_assignments, eps_km=5.0, boundary_window_days=5)
        assert len(candidates) == 0  # Both events are far from Jan 1 boundary

    def test_boundary_proximate_nearby_events_flagged(self):
        """Events near year boundary AND near each other → flagged."""
        events_by_region = {
            "Nainital": [
                # End of 2021 train period, near Jan 1 boundary
                _event("2021-12-28", "2021-12-29", eid=0, lat=29.40, lon=79.50),
                # Start of 2022 val period, same location
                _event("2022-01-02", "2022-01-03", eid=1, lat=29.40, lon=79.50),
            ]
        }
        split_assignments = assign_all_splits(events_by_region)
        candidates = check_spatial_leakage(split_assignments, eps_km=5.0, boundary_window_days=5)
        assert len(candidates) >= 1

    def test_candidate_has_required_fields(self):
        events_by_region = {
            "Nainital": [
                _event("2021-12-28", "2021-12-29", eid=0, lat=29.40, lon=79.50),
                _event("2022-01-02", "2022-01-03", eid=1, lat=29.40, lon=79.50),
            ]
        }
        split_assignments = assign_all_splits(events_by_region)
        candidates = check_spatial_leakage(split_assignments, eps_km=5.0, boundary_window_days=5)
        if candidates:
            c = candidates[0]
            assert hasattr(c, "region")
            assert hasattr(c, "centroid_distance_km")
            assert hasattr(c, "boundary_gap_days")
            assert c.centroid_distance_km < 5.0


# ---------------------------------------------------------------------------
# build_split_manifest
# ---------------------------------------------------------------------------

class TestBuildSplitManifest:
    REQUIRED_KEYS = [
        "split_strategy", "train_year", "val_year", "test_year",
        "temporal_leakage_issues", "spatial_leakage_candidates", "regions",
    ]

    def test_required_keys_present(self):
        events_by_region = {
            "Nainital": [_event("2021-04-10", "2021-04-10", eid=0)]
        }
        split_assignments = assign_all_splits(events_by_region)
        manifest = build_split_manifest(split_assignments, [], [])
        for key in self.REQUIRED_KEYS:
            assert key in manifest, f"Missing key: {key}"

    def test_strategy_is_year_based(self):
        events_by_region = {"Nainital": [_event("2021-04-10", "2021-04-10", eid=0)]}
        split_assignments = assign_all_splits(events_by_region)
        manifest = build_split_manifest(split_assignments, [], [])
        assert "year" in manifest["split_strategy"]

    def test_zero_issues_when_no_leakage(self):
        events_by_region = {"Nainital": [_event("2021-04-10", "2021-04-10", eid=0)]}
        split_assignments = assign_all_splits(events_by_region)
        manifest = build_split_manifest(split_assignments, [], [])
        assert manifest["temporal_leakage_issues"] == 0
        assert manifest["spatial_leakage_candidates"] == 0
