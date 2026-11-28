"""
Data-quality validation suite for FireSight AI — Phase 3A.

CHECKS PERFORMED
----------------
Per-region event-level checks (from Phase 2 event JSON):
  1. Missing centroid_lat / centroid_lon
  2. Invalid latitude  (outside [-90, 90])
  3. Invalid longitude (outside [-180, 180])
  4. Coordinates outside the region's own bounding box
  5. Impossible coordinates (lat=0.0 AND lon=0.0) — unlikely for India
  6. Missing or invalid start_date / end_date strings
  7. end_date < start_date (impossible event duration)
  8. Negative or zero duration_days
  9. Missing n_detections or n_detections < 1
 10. Duplicate events: same (event_id) within a region
 11. Duplicate centroids: same (centroid_lat, centroid_lon, start, end)

Cross-region checks:
 12. Cross-region centroid duplicates: events from different regions whose
     centroids are identical (same lat, lon, start, end). Flags the
     Nainital/Almora overlap zone — not an error, but must be documented.

Split-level sequence checks (run after split assignment):
 13. Train/test event overlap: same event_id in both train and test splits
     (should be impossible with year-based splits, but verified).
 14. Missing input timesteps: sequences where one or more input days fall
     outside [split_start, split_end]. Flagged but not excluded.

NOTE: This module validates data STRUCTURE and CONSISTENCY.
It does NOT validate that the fire detections are meteorologically
plausible — that is outside scope for Phase 3A.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from app.services.dataset import REGIONS

logger = logging.getLogger("firesight.dataset.quality")

# Coordinate bounds
LAT_MIN, LAT_MAX = -90.0, 90.0
LON_MIN, LON_MAX = -180.0, 180.0

# Approximate India bounding box (broad sanity check)
INDIA_LAT_MIN, INDIA_LAT_MAX = 6.0, 38.0
INDIA_LON_MIN, INDIA_LON_MAX = 67.0, 98.0


# ---------------------------------------------------------------------------
# Issue dataclass
# ---------------------------------------------------------------------------

@dataclass
class QualityIssue:
    check_name: str
    region: str
    event_id: Any
    field: str
    value: Any
    description: str

    def to_dict(self) -> dict:
        return {
            "check": self.check_name,
            "region": self.region,
            "event_id": str(self.event_id),
            "field": self.field,
            "value": str(self.value),
            "description": self.description,
        }


# ---------------------------------------------------------------------------
# Per-region event validation
# ---------------------------------------------------------------------------

def validate_events(
    region_name: str,
    events: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
) -> list[QualityIssue]:
    """
    Run all per-region event-level checks.

    Parameters
    ----------
    region_name : str
    events      : list of event dicts from Phase 2 audit JSON.
    bbox        : (west, south, east, north) for this region.

    Returns
    -------
    List of QualityIssue objects (empty if all checks pass).
    """
    issues: list[QualityIssue] = []
    west, south, east, north = bbox

    seen_event_ids: set = set()
    seen_signatures: set = set()  # (lat, lon, start, end)

    for ev in events:
        eid = ev.get("event_id", "MISSING")

        # ------------------------------------------------------------------
        # Check 10: duplicate event_id within region
        # ------------------------------------------------------------------
        if eid in seen_event_ids:
            issues.append(QualityIssue(
                "duplicate_event_id", region_name, eid,
                "event_id", eid,
                f"event_id {eid} appears more than once in region {region_name}",
            ))
        seen_event_ids.add(eid)

        # ------------------------------------------------------------------
        # Checks 1–3: missing / invalid coordinates
        # ------------------------------------------------------------------
        lat = ev.get("centroid_lat")
        lon = ev.get("centroid_lon")

        if lat is None:
            issues.append(QualityIssue(
                "missing_centroid_lat", region_name, eid,
                "centroid_lat", None, "centroid_lat is missing",
            ))
            lat = float("nan")
        if lon is None:
            issues.append(QualityIssue(
                "missing_centroid_lon", region_name, eid,
                "centroid_lon", None, "centroid_lon is missing",
            ))
            lon = float("nan")

        try:
            lat = float(lat)
            lon = float(lon)
        except (TypeError, ValueError):
            issues.append(QualityIssue(
                "non_numeric_coordinates", region_name, eid,
                "centroid_lat/lon", f"{lat},{lon}", "coordinates not numeric",
            ))
            continue

        if not (LAT_MIN <= lat <= LAT_MAX):
            issues.append(QualityIssue(
                "invalid_latitude", region_name, eid,
                "centroid_lat", lat, f"latitude {lat} outside [-90, 90]",
            ))
        if not (LON_MIN <= lon <= LON_MAX):
            issues.append(QualityIssue(
                "invalid_longitude", region_name, eid,
                "centroid_lon", lon, f"longitude {lon} outside [-180, 180]",
            ))

        # ------------------------------------------------------------------
        # Check 4: coordinates within region bbox
        # ------------------------------------------------------------------
        if not (south <= lat <= north and west <= lon <= east):
            issues.append(QualityIssue(
                "centroid_outside_bbox", region_name, eid,
                "centroid_lat/lon", f"{lat},{lon}",
                f"centroid ({lat}, {lon}) outside bbox {bbox} for {region_name}",
            ))

        # ------------------------------------------------------------------
        # Check 5: impossible (0, 0) coordinates
        # ------------------------------------------------------------------
        if lat == 0.0 and lon == 0.0:
            issues.append(QualityIssue(
                "zero_zero_coordinates", region_name, eid,
                "centroid_lat/lon", "0.0,0.0",
                "Centroid is (0,0) — likely a parsing error",
            ))

        # ------------------------------------------------------------------
        # Checks 6–8: date validity
        # ------------------------------------------------------------------
        start_str = ev.get("start") or ev.get("start_date")
        end_str = ev.get("end") or ev.get("end_date")

        if start_str is None:
            issues.append(QualityIssue(
                "missing_start_date", region_name, eid,
                "start", None, "start date is missing",
            ))
            continue
        if end_str is None:
            issues.append(QualityIssue(
                "missing_end_date", region_name, eid,
                "end", None, "end date is missing",
            ))
            continue

        try:
            start_dt = date.fromisoformat(str(start_str))
            end_dt = date.fromisoformat(str(end_str))
        except ValueError as exc:
            issues.append(QualityIssue(
                "invalid_date_format", region_name, eid,
                "start/end", f"{start_str},{end_str}", str(exc),
            ))
            continue

        if end_dt < start_dt:
            issues.append(QualityIssue(
                "end_before_start", region_name, eid,
                "end", str(end_str), f"end {end_str} < start {start_str}",
            ))

        # ------------------------------------------------------------------
        # Check 8: negative or zero duration
        # ------------------------------------------------------------------
        dur = ev.get("duration_days")
        if dur is not None and int(dur) < 1:
            issues.append(QualityIssue(
                "invalid_duration", region_name, eid,
                "duration_days", dur, f"duration_days={dur} < 1",
            ))

        # ------------------------------------------------------------------
        # Check 9: n_detections
        # ------------------------------------------------------------------
        n_det = ev.get("n_detections")
        if n_det is None or int(n_det) < 1:
            issues.append(QualityIssue(
                "invalid_n_detections", region_name, eid,
                "n_detections", n_det, f"n_detections={n_det} < 1",
            ))

        # ------------------------------------------------------------------
        # Check 11: duplicate centroid signatures
        # ------------------------------------------------------------------
        sig = (round(lat, 4), round(lon, 4), str(start_str), str(end_str))
        if sig in seen_signatures:
            issues.append(QualityIssue(
                "duplicate_centroid_signature", region_name, eid,
                "centroid+dates", str(sig),
                "Another event has the same centroid lat/lon and date range",
            ))
        seen_signatures.add(sig)

    return issues


# ---------------------------------------------------------------------------
# Cross-region duplicate check
# ---------------------------------------------------------------------------

@dataclass
class CrossRegionDuplicate:
    region_a: str
    event_a_id: Any
    region_b: str
    event_b_id: Any
    centroid_lat: float
    centroid_lon: float
    start_date: str
    end_date: str


def check_cross_region_duplicates(
    events_by_region: dict[str, list[dict[str, Any]]],
    lat_tol: float = 0.0001,
    lon_tol: float = 0.0001,
) -> list[CrossRegionDuplicate]:
    """
    Flag events from different regions with identical (or near-identical)
    centroids and date ranges.

    This is expected for the Nainital/Almora geographic overlap zone.
    These are NOT data errors — they reflect the same underlying FIRMS
    detection appearing in both regions' bbox fetches. They must be
    documented in the quality report and handled explicitly in experiments
    that combine regions.

    Parameters
    ----------
    lat_tol, lon_tol : float
        Tolerance for centroid comparison (default 0.0001° ≈ 11 m).
    """
    # Build a lookup: (rounded_lat, rounded_lon, start, end) → [(region, event_id)]
    sig_map: dict[tuple, list[tuple[str, Any]]] = {}
    for region, events in events_by_region.items():
        for ev in events:
            lat = ev.get("centroid_lat")
            lon = ev.get("centroid_lon")
            start = ev.get("start") or ev.get("start_date")
            end = ev.get("end") or ev.get("end_date")
            if lat is None or lon is None or start is None or end is None:
                continue
            sig = (
                round(float(lat) / lat_tol) * lat_tol,
                round(float(lon) / lon_tol) * lon_tol,
                str(start),
                str(end),
            )
            sig_map.setdefault(sig, []).append((region, ev.get("event_id", "?")))

    duplicates: list[CrossRegionDuplicate] = []
    for sig, occurrences in sig_map.items():
        if len(occurrences) > 1:
            # Check they come from different regions
            regions_present = set(r for r, _ in occurrences)
            if len(regions_present) > 1:
                # Report each pair once
                for i in range(len(occurrences)):
                    for j in range(i + 1, len(occurrences)):
                        ra, eia = occurrences[i]
                        rb, eib = occurrences[j]
                        if ra != rb:
                            duplicates.append(CrossRegionDuplicate(
                                region_a=ra, event_a_id=eia,
                                region_b=rb, event_b_id=eib,
                                centroid_lat=sig[0], centroid_lon=sig[1],
                                start_date=sig[2], end_date=sig[3],
                            ))

    logger.info(
        "Cross-region duplicate check: %d duplicate centroid pairs found", len(duplicates)
    )
    return duplicates


# ---------------------------------------------------------------------------
# Train/test overlap check
# ---------------------------------------------------------------------------

def check_train_test_event_overlap(
    split_assignments: dict[str, dict[str, list[dict[str, Any]]]],
) -> list[str]:
    """
    Verify no event_id appears in both 'train' and 'test' splits
    for the same region.

    With year-based splits this should always pass, but we verify anyway.

    Returns list of violation strings (empty = passed).
    """
    violations: list[str] = []
    for region, splits in split_assignments.items():
        train_ids = {ev.get("event_id") for ev in splits.get("train", [])}
        test_ids = {ev.get("event_id") for ev in splits.get("test", [])}
        overlap = train_ids & test_ids
        if overlap:
            for eid in sorted(overlap):
                violations.append(
                    f"Region {region}: event_id {eid} appears in both TRAIN and TEST"
                )
    if violations:
        logger.error("TRAIN/TEST EVENT OVERLAP DETECTED: %d violations", len(violations))
    else:
        logger.info("Train/test event overlap check: PASSED")
    return violations


# ---------------------------------------------------------------------------
# Sequence timestep completeness check
# ---------------------------------------------------------------------------

def check_sequence_timestep_coverage(
    seq_dates: list[list[date]],
    split_start: date,
    split_end: date,
    split_name: str,
    region: str,
) -> int:
    """
    Count sequences where any input or target date falls outside [split_start, split_end].

    These sequences have "missing" timesteps relative to the split definition.
    They are flagged but NOT excluded — the builder fills missing days with
    all-zero rasters (no-fire day).

    Returns the count of such sequences.
    """
    n_missing = 0
    for dates in seq_dates:
        if any(d < split_start or d > split_end for d in dates):
            n_missing += 1
    if n_missing:
        logger.warning(
            "Region %s | %s: %d sequences have dates outside split bounds [%s, %s]",
            region, split_name, n_missing, split_start, split_end,
        )
    return n_missing


# ---------------------------------------------------------------------------
# Full quality report
# ---------------------------------------------------------------------------

@dataclass
class QualityReport:
    version: str
    regions_checked: list[str]
    total_events_checked: int
    n_issues_by_check: dict[str, int] = field(default_factory=dict)
    all_issues: list[QualityIssue] = field(default_factory=list)
    cross_region_duplicates: list[CrossRegionDuplicate] = field(default_factory=list)
    train_test_overlap_violations: list[str] = field(default_factory=list)
    passed: bool = True

    def record_issues(self, issues: list[QualityIssue]) -> None:
        for iss in issues:
            self.all_issues.append(iss)
            self.n_issues_by_check[iss.check_name] = (
                self.n_issues_by_check.get(iss.check_name, 0) + 1
            )
        if issues:
            self.passed = False

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "regions_checked": self.regions_checked,
            "total_events_checked": self.total_events_checked,
            "overall_passed": self.passed,
            "n_issues_total": len(self.all_issues),
            "n_issues_by_check": self.n_issues_by_check,
            "n_cross_region_duplicates": len(self.cross_region_duplicates),
            "cross_region_duplicate_pairs": [
                {
                    "region_a": d.region_a, "event_a_id": str(d.event_a_id),
                    "region_b": d.region_b, "event_b_id": str(d.event_b_id),
                    "centroid_lat": d.centroid_lat, "centroid_lon": d.centroid_lon,
                    "start": d.start_date, "end": d.end_date,
                }
                for d in self.cross_region_duplicates[:20]
            ],
            "train_test_overlap_violations": self.train_test_overlap_violations,
            "issues_sample": [i.to_dict() for i in self.all_issues[:20]],
        }
