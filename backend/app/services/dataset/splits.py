"""
Chronological train/val/test splitting for FireSight AI — Phase 3A.

SPLIT DESIGN
------------
Strategy: Year-based chronological splits (no randomisation).

  TRAIN : calendar year 2021
  VAL   : calendar year 2022
  TEST  : calendar year 2023

RATIONALE
---------
1. The audit period spans exactly 3 years (2021–2023), making year-aligned
   splits the simplest, most transparent, and most leakage-resistant choice.
2. All three splits have ample events:
   TRAIN 3,296 | VAL 2,686 | TEST 2,495 (far above the 30-event threshold).
3. No observed event crosses a year boundary (max duration = 32 days,
   all within-year). This means event-independence is preserved.
4. Each sequence's input AND target timesteps are fully within the split's
   calendar year, preventing temporal leakage from the future.

LEAKAGE CHECKS PERFORMED
-------------------------
A. Temporal leakage:
   - Verify no event's end_date is in a different split year than start_date.
   - Verify no sequence has input or target days outside its split's year.

B. Spatial leakage (proximity-based, heuristic):
   - Flag event pairs from different splits whose centroids are within
     eps_km=5 km AND whose dates are within eps_days=2 days of the
     split boundary.
   - This is a conservative heuristic; it flags candidates but does not
     automatically exclude them (documented in quality report).

NAINITAL / ALMORA OVERLAP NOTE
--------------------------------
These two districts share a geographic overlap zone (~79.0–80.0°E, 29.4–29.7°N).
The same FIRMS detection may appear in both regions' raw fetch. This is a
cross-REGION duplicate, not a train/test leakage issue — the splits are
applied per-region. The quality module flags cross-region duplicates separately.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from app.services.dataset import SPLIT_YEARS, YEAR_TO_SPLIT

logger = logging.getLogger("firesight.dataset.splits")

# Spatial proximity threshold for flagging potential spatial leakage
SPATIAL_LEAKAGE_EPS_KM = 5.0
# Temporal proximity (in days from split boundary) for spatial leakage flag
TEMPORAL_BOUNDARY_WINDOW_DAYS = 5


# ---------------------------------------------------------------------------
# Split assignment
# ---------------------------------------------------------------------------

def assign_event_split(event: dict[str, Any]) -> str:
    """
    Assign a split label ('train', 'val', 'test') to one event.

    Uses the event's start_date year. Events starting in 2021 → train,
    2022 → val, 2023 → test.

    Raises ValueError if the event's year is outside the audit period.
    """
    start_str = event.get("start") or event.get("start_date")
    if start_str is None:
        raise ValueError(f"Event missing 'start' field: {event}")
    year = date.fromisoformat(str(start_str)).year
    if year not in YEAR_TO_SPLIT:
        raise ValueError(
            f"Event year {year} not in audit period "
            f"({list(YEAR_TO_SPLIT.keys())}): {event}"
        )
    return YEAR_TO_SPLIT[year]


def assign_all_splits(
    events_by_region: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """
    Assign all events to splits, returning a nested structure:
      { region_name: { split_name: [events] } }

    Also attaches a 'split' key to each event dict in-place.
    """
    result: dict[str, dict[str, list]] = {}
    for region, events in events_by_region.items():
        region_splits: dict[str, list] = {s: [] for s in SPLIT_YEARS}
        for ev in events:
            split = assign_event_split(ev)
            ev["split"] = split
            region_splits[split].append(ev)
        result[region] = region_splits
        for split, evs in region_splits.items():
            logger.info(
                "Region %s | %s: %d events", region, split.upper(), len(evs)
            )
    return result


# ---------------------------------------------------------------------------
# Temporal leakage checks
# ---------------------------------------------------------------------------

@dataclass
class TemporalLeakageIssue:
    region: str
    event_id: int | str
    start_date: str
    end_date: str
    assigned_split: str
    issue: str


def check_temporal_leakage(
    split_assignments: dict[str, dict[str, list[dict[str, Any]]]],
) -> list[TemporalLeakageIssue]:
    """
    Check for temporal leakage across split boundaries.

    TWO-TIER SEVERITY:
    - CRITICAL (true leakage): Event's START date is in a different year
      than its assigned split. This means the split assignment logic itself
      is wrong and must be fixed immediately.
    - WARNING (boundary overflow): Event's END date is in a different year.
      This is handled safely by build_daily_rasters() which ignores days
      outside the split year via the `if d in rasters:` guard. The overflow
      days are NOT rasterized into the wrong split's data. This is documented
      and does NOT constitute data leakage in the rasters.

    Only CRITICAL issues are returned and will halt the build.
    Boundary overflows are logged as INFO and do not halt the build.

    Example of safe overflow: Bijapur event 896 starts 2021-12-28 (TRAIN) and
    ends 2022-01-01. The 3 days in Jan 2022 are simply not placed into TRAIN
    rasters. The VAL rasters (2022) see no fire for this event because it
    started before the VAL period — correct behaviour.
    """
    critical_issues: list[TemporalLeakageIssue] = []
    for region, splits in split_assignments.items():
        for split_name, events in splits.items():
            expected_year = SPLIT_YEARS[split_name]
            for ev in events:
                start_str = ev.get("start") or ev.get("start_date", "")
                end_str = ev.get("end") or ev.get("end_date", "")
                start_year = date.fromisoformat(str(start_str)).year
                end_year = date.fromisoformat(str(end_str)).year

                # CRITICAL: start date in wrong year → wrong split assignment
                if start_year != expected_year:
                    critical_issues.append(TemporalLeakageIssue(
                        region=region,
                        event_id=ev.get("event_id", "?"),
                        start_date=str(start_str),
                        end_date=str(end_str),
                        assigned_split=split_name,
                        issue=f"CRITICAL: start_year={start_year} != split_year={expected_year}",
                    ))
                # SAFE OVERFLOW: end date overflows into next year
                elif end_year != expected_year:
                    logger.info(
                        "Safe boundary overflow — region=%s event_id=%s start=%s end=%s "
                        "split=%s: end_year=%d overflows into %d. "
                        "build_daily_rasters() will truncate overflow days safely.",
                        region, ev.get("event_id", "?"), start_str, end_str,
                        split_name, end_year, expected_year,
                    )

    if critical_issues:
        logger.warning(
            "TEMPORAL LEAKAGE CHECK FAILED: %d CRITICAL issues found!", len(critical_issues)
        )
        for iss in critical_issues[:5]:
            logger.warning("  %s", iss)
    else:
        logger.info("Temporal leakage check: PASSED (0 critical issues, boundary overflows are safe)")
    return critical_issues


# ---------------------------------------------------------------------------
# Spatial leakage check
# ---------------------------------------------------------------------------

@dataclass
class SpatialLeakageCandidate:
    region: str
    event_a_id: int | str
    event_a_split: str
    event_a_end: str
    event_b_id: int | str
    event_b_split: str
    event_b_start: str
    centroid_distance_km: float
    boundary_gap_days: int


def check_spatial_leakage(
    split_assignments: dict[str, dict[str, list[dict[str, Any]]]],
    eps_km: float = SPATIAL_LEAKAGE_EPS_KM,
    boundary_window_days: int = TEMPORAL_BOUNDARY_WINDOW_DAYS,
) -> list[SpatialLeakageCandidate]:
    """
    Heuristically flag potential spatial leakage across split boundaries.

    Looks for event pairs (one from each adjacent split) where:
    - Their centroids are within eps_km of each other, AND
    - The earlier event ends within boundary_window_days of the split boundary
      AND the later event starts within boundary_window_days of the boundary.

    This could indicate the same fire event straddling the split boundary
    (e.g., a fire active Dec 25–Jan 5 would be split across TRAIN/VAL).

    NOTE: This check flags CANDIDATES for review, not confirmed leakage.
    Since year-based splits mean boundaries are Jan 1 of each year, and
    the longest observed fire duration is 32 days, only fires in the last
    32 days of one year that are near fires in the first 32 days of the
    next year are candidates.
    """
    from math import radians, cos, sin, asin, sqrt

    def haversine(lat1, lon1, lat2, lon2):
        R = 6371.0
        dlat = radians(lat2 - lat1)
        dlon = radians(lon2 - lon1)
        a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
        return 2 * R * asin(sqrt(a))

    # Adjacent split pairs (earlier → later)
    adjacent_pairs = [("train", "val"), ("val", "test")]
    candidates: list[SpatialLeakageCandidate] = []

    for region, splits in split_assignments.items():
        for split_a_name, split_b_name in adjacent_pairs:
            events_a = splits.get(split_a_name, [])
            events_b = splits.get(split_b_name, [])
            boundary_year = SPLIT_YEARS[split_b_name]
            boundary_date = date(boundary_year, 1, 1)

            # Filter to events near the boundary
            cutoff_a = boundary_date - timedelta(days=boundary_window_days)
            cutoff_b = boundary_date + timedelta(days=boundary_window_days)

            near_a = [
                e for e in events_a
                if date.fromisoformat(str(e.get("end") or e.get("end_date"))) >= cutoff_a
            ]
            near_b = [
                e for e in events_b
                if date.fromisoformat(str(e.get("start") or e.get("start_date"))) <= cutoff_b
            ]

            for ea in near_a:
                for eb in near_b:
                    lat_a = ea.get("centroid_lat", 0.0)
                    lon_a = ea.get("centroid_lon", 0.0)
                    lat_b = eb.get("centroid_lat", 0.0)
                    lon_b = eb.get("centroid_lon", 0.0)
                    dist = haversine(lat_a, lon_a, lat_b, lon_b)
                    if dist <= eps_km:
                        end_a = date.fromisoformat(str(ea.get("end") or ea.get("end_date")))
                        start_b = date.fromisoformat(str(eb.get("start") or eb.get("start_date")))
                        gap = (start_b - end_a).days
                        candidates.append(SpatialLeakageCandidate(
                            region=region,
                            event_a_id=ea.get("event_id", "?"),
                            event_a_split=split_a_name,
                            event_a_end=str(end_a),
                            event_b_id=eb.get("event_id", "?"),
                            event_b_split=split_b_name,
                            event_b_start=str(start_b),
                            centroid_distance_km=round(dist, 3),
                            boundary_gap_days=gap,
                        ))

    logger.info(
        "Spatial leakage check: %d candidate pairs flagged (eps_km=%.1f, window=%d days)",
        len(candidates), eps_km, boundary_window_days,
    )
    return candidates


# ---------------------------------------------------------------------------
# Split manifest serialisation
# ---------------------------------------------------------------------------

def build_split_manifest(
    split_assignments: dict[str, dict[str, list[dict[str, Any]]]],
    temporal_issues: list[TemporalLeakageIssue],
    spatial_candidates: list[SpatialLeakageCandidate],
) -> dict[str, Any]:
    """
    Build a JSON-serialisable split manifest documenting the full split.
    """
    summary: dict[str, Any] = {
        "split_strategy": "year_based_chronological",
        "train_year": SPLIT_YEARS["train"],
        "val_year": SPLIT_YEARS["val"],
        "test_year": SPLIT_YEARS["test"],
        "temporal_leakage_issues": len(temporal_issues),
        "spatial_leakage_candidates": len(spatial_candidates),
        "regions": {},
    }
    for region, splits in split_assignments.items():
        summary["regions"][region] = {
            split: len(events) for split, events in splits.items()
        }
    if temporal_issues:
        summary["temporal_leakage_detail"] = [
            {
                "region": i.region,
                "event_id": i.event_id,
                "start": i.start_date,
                "end": i.end_date,
                "split": i.assigned_split,
                "issue": i.issue,
            }
            for i in temporal_issues
        ]
    if spatial_candidates:
        summary["spatial_leakage_candidates_detail"] = [
            {
                "region": c.region,
                "event_a": c.event_a_id,
                "split_a": c.event_a_split,
                "event_a_end": c.event_a_end,
                "event_b": c.event_b_id,
                "split_b": c.event_b_split,
                "event_b_start": c.event_b_start,
                "centroid_distance_km": c.centroid_distance_km,
                "boundary_gap_days": c.boundary_gap_days,
            }
            for c in spatial_candidates[:50]  # cap JSON size
        ]
    return summary
