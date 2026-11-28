"""
Tests for app/services/dataset/quality.py

All tests use synthetic fixture data — no live API calls, no disk I/O.

Coverage:
  - validate_events: all 11 per-region checks (missing lat, invalid lat/lon,
    outside bbox, zero-zero, bad date, end<start, bad duration,
    bad n_detections, duplicate event_id, duplicate centroid signature)
  - check_cross_region_duplicates: detects Nainital/Almora-style overlaps,
    no false positives for distinct events
  - check_train_test_event_overlap: passes for distinct IDs
  - QualityReport: record_issues, to_dict, passed flag
"""
from __future__ import annotations

import pytest

from app.services.dataset.quality import (
    QualityIssue,
    QualityReport,
    check_cross_region_duplicates,
    check_train_test_event_overlap,
    validate_events,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

NAINITAL_BBOX = (78.9, 29.1, 80.0, 29.7)
BIJAPUR_BBOX  = (80.5, 17.5, 81.3, 18.8)


def _valid_event(
    eid: int = 0,
    lat: float = 29.40,
    lon: float = 79.50,
    start: str = "2021-04-10",
    end:   str = "2021-04-10",
) -> dict:
    return {
        "event_id": eid,
        "centroid_lat": lat,
        "centroid_lon": lon,
        "start": start,
        "end": end,
        "duration_days": 1,
        "n_detections": 1,
        "is_single_detection": True,
    }


# ---------------------------------------------------------------------------
# validate_events — clean data
# ---------------------------------------------------------------------------

class TestValidateEventsClean:
    def test_valid_event_no_issues(self):
        events = [_valid_event()]
        issues = validate_events("Nainital", events, NAINITAL_BBOX)
        assert len(issues) == 0

    def test_multiple_valid_events_no_issues(self):
        events = [_valid_event(eid=i, lat=29.40, lon=79.50 + i * 0.01) for i in range(5)]
        issues = validate_events("Nainital", events, NAINITAL_BBOX)
        assert len(issues) == 0


# ---------------------------------------------------------------------------
# validate_events — coordinate checks
# ---------------------------------------------------------------------------

class TestValidateEventsCoordinates:
    def test_missing_centroid_lat_flagged(self):
        ev = _valid_event()
        del ev["centroid_lat"]
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "missing_centroid_lat" in checks

    def test_missing_centroid_lon_flagged(self):
        ev = _valid_event()
        del ev["centroid_lon"]
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "missing_centroid_lon" in checks

    def test_invalid_latitude_too_large(self):
        ev = _valid_event(lat=91.0)
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "invalid_latitude" in checks or "centroid_outside_bbox" in checks

    def test_invalid_latitude_negative_extreme(self):
        ev = _valid_event(lat=-91.0)
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "invalid_latitude" in checks

    def test_invalid_longitude_too_large(self):
        ev = _valid_event(lon=181.0)
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "invalid_longitude" in checks

    def test_centroid_outside_bbox_flagged(self):
        # Put event in Bijapur but validate against Nainital bbox
        ev = _valid_event(lat=18.0, lon=80.9)
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "centroid_outside_bbox" in checks

    def test_zero_zero_coordinates_flagged(self):
        ev = _valid_event(lat=0.0, lon=0.0)
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "zero_zero_coordinates" in checks


# ---------------------------------------------------------------------------
# validate_events — date checks
# ---------------------------------------------------------------------------

class TestValidateEventsDates:
    def test_missing_start_date_flagged(self):
        ev = _valid_event()
        del ev["start"]
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "missing_start_date" in checks

    def test_missing_end_date_flagged(self):
        ev = _valid_event()
        del ev["end"]
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "missing_end_date" in checks

    def test_invalid_date_format_flagged(self):
        ev = _valid_event(start="not-a-date")
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "invalid_date_format" in checks

    def test_end_before_start_flagged(self):
        ev = _valid_event(start="2021-04-15", end="2021-04-10")
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "end_before_start" in checks


# ---------------------------------------------------------------------------
# validate_events — structural checks
# ---------------------------------------------------------------------------

class TestValidateEventsStructural:
    def test_invalid_duration_flagged(self):
        ev = _valid_event()
        ev["duration_days"] = 0
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "invalid_duration" in checks

    def test_invalid_n_detections_flagged(self):
        ev = _valid_event()
        ev["n_detections"] = 0
        issues = validate_events("Nainital", [ev], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "invalid_n_detections" in checks

    def test_duplicate_event_id_flagged(self):
        events = [_valid_event(eid=5), _valid_event(eid=5, lon=79.51)]
        issues = validate_events("Nainital", events, NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "duplicate_event_id" in checks

    def test_duplicate_centroid_signature_flagged(self):
        # Exact same centroid + dates → duplicate signature
        ev1 = _valid_event(eid=0, lat=29.40, lon=79.50, start="2021-04-10", end="2021-04-10")
        ev2 = _valid_event(eid=1, lat=29.40, lon=79.50, start="2021-04-10", end="2021-04-10")
        issues = validate_events("Nainital", [ev1, ev2], NAINITAL_BBOX)
        checks = [i.check_name for i in issues]
        assert "duplicate_centroid_signature" in checks


# ---------------------------------------------------------------------------
# check_cross_region_duplicates
# ---------------------------------------------------------------------------

class TestCheckCrossRegionDuplicates:
    def test_no_duplicates_for_distinct_regions(self):
        events_by_region = {
            "Nainital": [_valid_event(eid=0, lat=29.40, lon=79.50)],
            "Bijapur":  [_valid_event(eid=0, lat=18.00, lon=80.90,
                                      start="2021-03-10", end="2021-03-10")],
        }
        dups = check_cross_region_duplicates(events_by_region)
        assert len(dups) == 0

    def test_detects_same_centroid_across_regions(self):
        """Simulate the Nainital/Almora overlap where same detection appears twice."""
        shared_lat, shared_lon = 29.50, 79.50
        events_by_region = {
            "Nainital": [_valid_event(eid=0, lat=shared_lat, lon=shared_lon,
                                       start="2021-04-10", end="2021-04-10")],
            "Almora":   [_valid_event(eid=0, lat=shared_lat, lon=shared_lon,
                                       start="2021-04-10", end="2021-04-10")],
        }
        dups = check_cross_region_duplicates(events_by_region)
        assert len(dups) >= 1

    def test_duplicate_has_required_fields(self):
        shared_lat, shared_lon = 29.50, 79.50
        events_by_region = {
            "Nainital": [_valid_event(eid=0, lat=shared_lat, lon=shared_lon)],
            "Almora":   [_valid_event(eid=0, lat=shared_lat, lon=shared_lon)],
        }
        dups = check_cross_region_duplicates(events_by_region)
        if dups:
            d = dups[0]
            assert hasattr(d, "region_a")
            assert hasattr(d, "region_b")
            assert hasattr(d, "centroid_lat")

    def test_slightly_different_centroid_not_flagged(self):
        """Events with distinct centroids (>tol apart) should NOT be flagged."""
        events_by_region = {
            "Nainital": [_valid_event(eid=0, lat=29.4000, lon=79.5000)],
            "Almora":   [_valid_event(eid=0, lat=29.4050, lon=79.5050)],  # 5 km away
        }
        dups = check_cross_region_duplicates(events_by_region, lat_tol=0.0001, lon_tol=0.0001)
        assert len(dups) == 0


# ---------------------------------------------------------------------------
# check_train_test_event_overlap
# ---------------------------------------------------------------------------

class TestCheckTrainTestOverlapQuality:
    def test_no_violation_distinct_ids(self):
        split_assignments = {
            "Nainital": {
                "train": [_valid_event(eid=0)],
                "val":   [_valid_event(eid=1, start="2022-04-10", end="2022-04-10")],
                "test":  [_valid_event(eid=2, start="2023-04-10", end="2023-04-10")],
            }
        }
        violations = check_train_test_event_overlap(split_assignments)
        assert len(violations) == 0

    def test_violation_detected_same_id(self):
        split_assignments = {
            "Nainital": {
                "train": [_valid_event(eid=99)],
                "val":   [],
                "test":  [_valid_event(eid=99)],  # same ID → violation
            }
        }
        violations = check_train_test_event_overlap(split_assignments)
        assert len(violations) >= 1


# ---------------------------------------------------------------------------
# QualityReport
# ---------------------------------------------------------------------------

class TestQualityReport:
    def test_initial_state_passed(self):
        report = QualityReport(
            version="v1",
            regions_checked=["Nainital"],
            total_events_checked=10,
        )
        assert report.passed is True
        assert len(report.all_issues) == 0

    def test_record_issues_sets_passed_false(self):
        report = QualityReport(
            version="v1",
            regions_checked=["Nainital"],
            total_events_checked=10,
        )
        issue = QualityIssue(
            check_name="test_check",
            region="Nainital",
            event_id=0,
            field="centroid_lat",
            value=None,
            description="test",
        )
        report.record_issues([issue])
        assert report.passed is False
        assert len(report.all_issues) == 1

    def test_to_dict_has_required_keys(self):
        report = QualityReport(
            version="v1",
            regions_checked=["Nainital"],
            total_events_checked=10,
        )
        d = report.to_dict()
        for key in ["version", "regions_checked", "total_events_checked",
                    "overall_passed", "n_issues_total", "n_issues_by_check"]:
            assert key in d, f"Missing key: {key}"

    def test_n_issues_by_check_accumulated(self):
        report = QualityReport(
            version="v1",
            regions_checked=["Nainital"],
            total_events_checked=10,
        )
        for i in range(3):
            report.record_issues([QualityIssue(
                check_name="missing_centroid_lat",
                region="Nainital",
                event_id=i,
                field="centroid_lat",
                value=None,
                description="test",
            )])
        assert report.n_issues_by_check.get("missing_centroid_lat") == 3

    def test_no_issues_overall_passed_true(self):
        report = QualityReport(
            version="v1",
            regions_checked=["Nainital"],
            total_events_checked=5,
        )
        report.record_issues([])  # empty list
        assert report.passed is True
