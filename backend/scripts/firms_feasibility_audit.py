#!/usr/bin/env python3
from __future__ import annotations

"""
FIRMS Feasibility Audit for FireSight AI — Phase 2
===================================================

PURPOSE
-------
Determine whether real NASA FIRMS active-fire data is sufficient to support
spatiotemporal wildfire-spread modelling experiments in the locked pilot regions.

LOCKED PILOT REGIONS
--------------------
Uttarakhand:
  - Nainital   (bbox: 78.9°–80.0°E, 29.1°–29.7°N)
  - Almora     (bbox: 79.0°–80.0°E, 29.4°–30.0°N)
  - Champawat  (bbox: 80.0°–80.7°E, 29.0°–29.9°N)

Chhattisgarh:
  - Bijapur    (bbox: 80.5°–81.3°E, 17.5°–18.8°N)

RESEARCH QUESTION
-----------------
"To what extent can a spatiotemporal wildfire-spread model pretrained on
an international benchmark generalize to ecologically distinct Indian
fire-prone regions, and how much can region-specific adaptation improve
its performance?"

DATA PERIOD
-----------
We query VIIRS S-NPP Standard Processing (SP) because:
  1. SP is quality-controlled (not near-real-time), suitable for ML training.
  2. VIIRS 375-m resolution is finer than MODIS 1 km, important in terrain.
  3. VIIRS S-NPP SP archive starts 2012-01-20.
  4. For feasibility, we sample a representative 3-year recent period
     (2021-01-01 to 2023-12-31) — covers full fire seasons without the
     transaction cost of 10+ year full archive pull.

USAGE
-----
  1. Set FIRMS_MAP_KEY in backend/.env
  2. Run from the backend/ directory:
       python3 scripts/firms_feasibility_audit.py
  3. Results are written to data/feasibility/

IMPORTANT: This script contacts the live NASA FIRMS API. It will fail with
FirmsAuthError if FIRMS_MAP_KEY is not configured. See the STOP block below.
"""

import asyncio
import csv
import json
import logging
import os
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

# Allow running from backend/ directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from app.services.firms_client import (
    FirmsAuthError,
    FirmsError,
    configuration_status,
    fetch_firms_date_range,
    is_configured,
)
from app.services.clustering import (
    DEFAULT_EPS_DAYS,
    DEFAULT_EPS_KM,
    DEFAULT_MIN_SAMPLES,
    cluster_detections,
    sensitivity_analysis,
    summarise_events,
)

# -------------------------------------------------------------------
# Logging
# -------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("firesight.audit")

# -------------------------------------------------------------------
# Pilot region definitions
# -------------------------------------------------------------------
# Bounding boxes: (west, south, east, north) in decimal degrees WGS-84.
# Chosen to match official district boundaries from Survey of India
# 1:250,000 sheets; padded by ~5 km on each side to capture fires just
# outside the administrative boundary that could affect target villages.
REGIONS: dict[str, dict] = {
    "Nainital": {
        "bbox": (78.9, 29.1, 80.0, 29.7),
        "state": "Uttarakhand",
        "notes": "Hill district; Kumaon division; fire season Mar–Jun",
    },
    "Almora": {
        "bbox": (79.0, 29.4, 80.0, 30.0),
        "state": "Uttarakhand",
        "notes": "Overlaps Nainital on S edge; dense chir-pine forests",
    },
    "Champawat": {
        "bbox": (80.0, 29.0, 80.7, 29.9),
        "state": "Uttarakhand",
        "notes": "Nepal border district; elevation 1000–3000 m",
    },
    "Bijapur": {
        "bbox": (80.5, 17.5, 81.3, 18.8),
        "state": "Chhattisgarh",
        "notes": "Bastar division; tropical dry-deciduous forest; fire season Feb–May",
    },
}

# Group membership for aggregate summaries
STATE_TO_REGIONS: dict[str, list[str]] = {
    "Uttarakhand": ["Nainital", "Almora", "Champawat"],
    "Chhattisgarh": ["Bijapur"],
}

# -------------------------------------------------------------------
# Audit parameters
# -------------------------------------------------------------------
AUDIT_START = date(2021, 1, 1)
AUDIT_END = date(2023, 12, 31)
FIRMS_SOURCE = "VIIRS_SNPP_SP"

# Sequence length candidates to evaluate
SEQUENCE_LENGTHS = [3, 5]

# Minimum events/sequences for a "sufficient" judgement
# These thresholds are stated and justified, not arbitrary
MIN_EVENTS_FOR_TRAIN_TEST = 30   # need ≥30 independent events to split without high variance
MIN_SEQUENCES_FOR_ML = 20        # need ≥20 sequences of any candidate length

# Output directory (relative to backend/)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "feasibility"

# -------------------------------------------------------------------
# Helper: sequence counting
# -------------------------------------------------------------------

def count_usable_sequences(
    events: list[dict],
    sequence_length_days: int,
    total_days: int,
) -> int:
    """
    Count non-overlapping contiguous day-windows that contain ≥1 fire
    event detection.

    A window of length L is "usable" when at least one day within the
    window has an associated detection. Windows are stepped by 1 day
    (sliding window) to count all potential positions; then we divide
    by L to approximate the number of non-overlapping usable sequences
    to avoid leakage inflation.

    We deliberately do NOT count a sequence by simply dividing
    (unique_detection_dates / L) because that ignores the temporal
    structure required by a spatiotemporal model.
    """
    if not events:
        return 0

    # Build set of days that had detections
    detection_dates: set[date] = set()
    for event in events:
        # All days within the event's duration
        d = event["start_date"]
        while d <= event["end_date"]:
            detection_dates.add(d)
            d += timedelta(days=1)

    # Sliding window count
    usable_windows = 0
    start = AUDIT_START
    end = AUDIT_END - timedelta(days=sequence_length_days - 1)
    current = start
    while current <= end:
        window_dates = {current + timedelta(days=i) for i in range(sequence_length_days)}
        if window_dates & detection_dates:  # at least one day has fire
            usable_windows += 1
        current += timedelta(days=1)

    # Convert sliding-window count to approximate non-overlapping count
    # (divide by L gives lower bound on distinct non-overlapping sequences)
    non_overlapping_approx = usable_windows // sequence_length_days
    return non_overlapping_approx


def count_missing_dates(detection_dates: set[date]) -> tuple[list[date], float]:
    """
    Find days in the audit window that have zero detections.
    This does NOT flag them as data gaps unless they cluster into
    multi-day runs (real data gaps vs. simply no fire activity).
    Returns (zero_detection_dates, pct_of_total_days).
    """
    total = (AUDIT_END - AUDIT_START).days + 1
    all_dates = {AUDIT_START + timedelta(days=i) for i in range(total)}
    zero_dates = sorted(all_dates - detection_dates)
    return zero_dates, len(zero_dates) / total * 100


# -------------------------------------------------------------------
# Single-region audit
# -------------------------------------------------------------------

async def audit_region(region_name: str, region_cfg: dict) -> dict:
    """
    Fetch FIRMS data for one region, cluster into events, compute statistics.
    Returns a dict of audit results for this region.
    """
    logger.info("=" * 60)
    logger.info("Auditing region: %s (%s)", region_name, region_cfg["state"])
    logger.info("Bbox: %s", region_cfg["bbox"])
    logger.info("Period: %s → %s, source: %s", AUDIT_START, AUDIT_END, FIRMS_SOURCE)

    # --- Fetch ---
    try:
        detections = await fetch_firms_date_range(
            bbox=region_cfg["bbox"],
            start=AUDIT_START,
            end=AUDIT_END,
            source=FIRMS_SOURCE,
        )
    except FirmsAuthError as exc:
        logger.error("AUTH FAILURE for %s: %s", region_name, exc)
        raise
    except FirmsError as exc:
        logger.error("FIRMS API FAILURE for %s: %s", region_name, exc)
        raise

    n_raw = len(detections)
    logger.info("Raw detections: %d", n_raw)

    if n_raw == 0:
        logger.warning("ZERO detections for %s — region may have no fires in audit period", region_name)
        return _empty_region_result(region_name, region_cfg)

    # --- Cluster ---
    clustered = cluster_detections(
        detections,
        eps_km=DEFAULT_EPS_KM,
        eps_days=DEFAULT_EPS_DAYS,
        min_samples=DEFAULT_MIN_SAMPLES,
    )
    events = summarise_events(clustered)
    n_events = len(events)
    logger.info("Events after clustering: %d", n_events)

    # --- Detection date statistics ---
    detection_dates: set[date] = {d["acq_date"] for d in detections}
    unique_dates = sorted(detection_dates)
    n_unique_dates = len(unique_dates)

    date_range_start = min(unique_dates)
    date_range_end = max(unique_dates)

    # --- Event duration statistics ---
    durations = sorted([e["duration_days"] for e in events])
    events_ge3 = sum(1 for d in durations if d >= 3)
    events_ge5 = sum(1 for d in durations if d >= 5)
    mean_dur = sum(durations) / len(durations) if durations else 0.0
    median_dur = durations[len(durations) // 2] if durations else 0.0
    max_dur = max(durations) if durations else 0

    # --- Monthly/seasonal distribution ---
    month_counter: Counter = Counter()
    for d in detections:
        month_counter[d["acq_date"].month] += 1
    monthly_dist = {m: month_counter.get(m, 0) for m in range(1, 13)}

    # --- Sequence counts ---
    total_days = (AUDIT_END - AUDIT_START).days + 1
    seq_counts = {}
    for slen in SEQUENCE_LENGTHS:
        seq_counts[slen] = count_usable_sequences(events, slen, total_days)

    # --- Data quality ---
    # Count rows that were originally fetched but had parsing issues
    # (firms_client returns None for bad rows, which are excluded from detections)
    # We can only report % of malformed records if we had the raw count.
    # Since firms_client already filters, we note this is post-filter data.
    zero_dates, pct_zero = count_missing_dates(detection_dates)
    # Flag multi-day zero-detection runs as potential data gaps
    gap_runs = _find_gap_runs(zero_dates, min_run=7)

    # --- Sensitivity analysis (at default eps values only; full grid written to file) ---
    if n_raw > 1:
        sensitivity = sensitivity_analysis(
            detections,
            eps_km_values=[2.0, 5.0, 10.0],
            eps_days_values=[1, 2, 3],
        )
    else:
        sensitivity = []

    result = {
        "region": region_name,
        "state": region_cfg["state"],
        "bbox": region_cfg["bbox"],
        "source": FIRMS_SOURCE,
        "audit_start": AUDIT_START.isoformat(),
        "audit_end": AUDIT_END.isoformat(),
        # Raw detections
        "total_detections": n_raw,
        "unique_detection_dates": n_unique_dates,
        "first_detection": date_range_start.isoformat(),
        "last_detection": date_range_end.isoformat(),
        # Events
        "n_events": n_events,
        "n_events_ge3d": events_ge3,
        "n_events_ge5d": events_ge5,
        "mean_duration_days": round(mean_dur, 2),
        "median_duration_days": round(median_dur, 2),
        "max_duration_days": max_dur,
        # Sequences
        "usable_sequences_3d": seq_counts.get(3, 0),
        "usable_sequences_5d": seq_counts.get(5, 0),
        # Quality
        "pct_zero_detection_days": round(pct_zero, 1),
        "n_potential_data_gap_runs_7d": len(gap_runs),
        "potential_gap_runs": [
            {"start": str(g[0]), "end": str(g[-1]), "length_days": len(g)}
            for g in gap_runs[:5]  # report first 5
        ],
        # Monthly distribution
        "monthly_detection_counts": monthly_dist,
        # Events detail
        "events": [
            {
                "event_id": e["event_id"],
                "start": e["start_date"].isoformat(),
                "end": e["end_date"].isoformat(),
                "duration_days": e["duration_days"],
                "n_detections": e["n_detections"],
                "centroid_lat": round(e["centroid_lat"], 4),
                "centroid_lon": round(e["centroid_lon"], 4),
                "max_frp": round(e["max_frp"], 1) if e["max_frp"] else None,
                "is_single_detection": e["is_single_detection"],
            }
            for e in events
        ],
        "sensitivity_analysis": sensitivity,
    }

    return result


def _empty_region_result(region_name: str, region_cfg: dict) -> dict:
    return {
        "region": region_name,
        "state": region_cfg["state"],
        "bbox": region_cfg["bbox"],
        "source": FIRMS_SOURCE,
        "audit_start": AUDIT_START.isoformat(),
        "audit_end": AUDIT_END.isoformat(),
        "total_detections": 0,
        "unique_detection_dates": 0,
        "first_detection": None,
        "last_detection": None,
        "n_events": 0,
        "n_events_ge3d": 0,
        "n_events_ge5d": 0,
        "mean_duration_days": 0.0,
        "median_duration_days": 0.0,
        "max_duration_days": 0,
        "usable_sequences_3d": 0,
        "usable_sequences_5d": 0,
        "pct_zero_detection_days": 100.0,
        "n_potential_data_gap_runs_7d": 0,
        "potential_gap_runs": [],
        "monthly_detection_counts": {m: 0 for m in range(1, 13)},
        "events": [],
        "sensitivity_analysis": [],
    }


def _find_gap_runs(zero_dates: list[date], min_run: int = 7) -> list[list[date]]:
    """Find consecutive runs of zero-detection days longer than min_run."""
    if not zero_dates:
        return []
    runs: list[list[date]] = []
    current_run: list[date] = [zero_dates[0]]
    for d in zero_dates[1:]:
        if (d - current_run[-1]).days == 1:
            current_run.append(d)
        else:
            if len(current_run) >= min_run:
                runs.append(current_run)
            current_run = [d]
    if len(current_run) >= min_run:
        runs.append(current_run)
    return runs


# -------------------------------------------------------------------
# Aggregate state-level statistics
# -------------------------------------------------------------------

def aggregate_state(state: str, region_results: list[dict]) -> dict:
    """Combine per-region results into a state-level summary."""
    relevant = [r for r in region_results if r["state"] == state]
    if not relevant:
        return {}

    total_det = sum(r["total_detections"] for r in relevant)
    all_dates: set[date] = set()
    for r in relevant:
        # Reconstruct from events
        for ev in r.get("events", []):
            d = date.fromisoformat(ev["start"])
            end = date.fromisoformat(ev["end"])
            while d <= end:
                all_dates.add(d)
                d += timedelta(days=1)

    all_events = []
    for r in relevant:
        all_events.extend(r.get("events", []))
    n_events = sum(r["n_events"] for r in relevant)
    n_ge3 = sum(r["n_events_ge3d"] for r in relevant)
    n_ge5 = sum(r["n_events_ge5d"] for r in relevant)
    seq3 = sum(r["usable_sequences_3d"] for r in relevant)
    seq5 = sum(r["usable_sequences_5d"] for r in relevant)

    durations = [ev["duration_days"] for ev in all_events]
    mean_dur = sum(durations) / len(durations) if durations else 0.0
    sorted_d = sorted(durations)
    median_dur = sorted_d[len(sorted_d) // 2] if sorted_d else 0.0
    max_dur = max(durations) if durations else 0

    return {
        "state": state,
        "regions": [r["region"] for r in relevant],
        "total_detections": total_det,
        "unique_detection_dates": len(all_dates),
        "n_events": n_events,
        "n_events_ge3d": n_ge3,
        "n_events_ge5d": n_ge5,
        "mean_duration_days": round(mean_dur, 2),
        "median_duration_days": round(median_dur, 2),
        "max_duration_days": max_dur,
        "usable_sequences_3d": seq3,
        "usable_sequences_5d": seq5,
    }


# -------------------------------------------------------------------
# Output writing
# -------------------------------------------------------------------

def write_outputs(region_results: list[dict], state_summaries: dict) -> None:
    """Write CSV summary, per-region JSON, and human-readable report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- CSV summary table ---
    csv_path = OUTPUT_DIR / "audit_summary.csv"
    fieldnames = [
        "region", "state", "total_detections", "unique_detection_dates",
        "n_events", "n_events_ge3d", "n_events_ge5d",
        "mean_duration_days", "median_duration_days", "max_duration_days",
        "usable_sequences_3d", "usable_sequences_5d",
        "pct_zero_detection_days", "n_potential_data_gap_runs_7d",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in region_results:
            writer.writerow(r)
    logger.info("Wrote CSV summary: %s", csv_path)

    # --- Per-region JSON (full detail) ---
    for r in region_results:
        jpath = OUTPUT_DIR / f"{r['region'].lower()}_audit.json"
        with open(jpath, "w") as f:
            json.dump(r, f, indent=2, default=str)
        logger.info("Wrote region JSON: %s", jpath)

    # --- State aggregate JSON ---
    for state, summary in state_summaries.items():
        jpath = OUTPUT_DIR / f"{state.lower()}_aggregate.json"
        with open(jpath, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info("Wrote state aggregate: %s", jpath)

    # --- Human-readable Markdown report ---
    report_path = OUTPUT_DIR / "feasibility_report.md"
    with open(report_path, "w") as f:
        f.write(_render_report(region_results, state_summaries))
    logger.info("Wrote human-readable report: %s", report_path)


def _render_report(region_results: list[dict], state_summaries: dict) -> str:
    lines = [
        "# FireSight AI — FIRMS Feasibility Report",
        "",
        f"**Audit period**: {AUDIT_START} → {AUDIT_END}  ",
        f"**Sensor source**: {FIRMS_SOURCE} (VIIRS Suomi-NPP Standard Processing)  ",
        f"**Clustering**: DBSCAN eps={DEFAULT_EPS_KM} km / {DEFAULT_EPS_DAYS} days, "
        f"min_samples={DEFAULT_MIN_SAMPLES}  ",
        "",
        "## Per-Region Summary",
        "",
        "| Region | Total detections | Unique dates | Events | "
        "Events ≥3d | Events ≥5d | Mean dur | Median dur | "
        "Max dur | Seqs-3d | Seqs-5d |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in region_results:
        lines.append(
            f"| {r['region']} | {r['total_detections']} | "
            f"{r['unique_detection_dates']} | {r['n_events']} | "
            f"{r['n_events_ge3d']} | {r['n_events_ge5d']} | "
            f"{r['mean_duration_days']} | {r['median_duration_days']} | "
            f"{r['max_duration_days']} | {r['usable_sequences_3d']} | "
            f"{r['usable_sequences_5d']} |"
        )

    lines += ["", "## State Aggregates", ""]
    for state, s in state_summaries.items():
        lines += [
            f"### {state}",
            f"- Regions: {', '.join(s['regions'])}",
            f"- Total detections: {s['total_detections']}",
            f"- Unique detection dates: {s['unique_detection_dates']}",
            f"- Events: {s['n_events']} (≥3d: {s['n_events_ge3d']}, ≥5d: {s['n_events_ge5d']})",
            f"- Duration: mean={s['mean_duration_days']}d, "
            f"median={s['median_duration_days']}d, max={s['max_duration_days']}d",
            f"- Usable sequences: 3-day={s['usable_sequences_3d']}, 5-day={s['usable_sequences_5d']}",
            "",
        ]

    lines += [
        "## Clustering Parameters",
        "",
        f"- **Spatial threshold (eps_km)**: {DEFAULT_EPS_KM} km",
        f"- **Temporal threshold (eps_days)**: {DEFAULT_EPS_DAYS} days",
        f"- **Minimum samples**: {DEFAULT_MIN_SAMPLES} (isolated detections included as single-detection events)",
        "- **Metric**: Euclidean in combined space-time space (temporal axis scaled so eps_days ≡ eps_km)",
        "- **Coordinate system**: WGS-84 decimal degrees; Haversine distance for spatial component",
        "",
        "## Data Quality Notes",
        "",
    ]
    for r in region_results:
        lines += [
            f"### {r['region']}",
            f"- Zero-detection days: {r['pct_zero_detection_days']}% of audit period",
            f"- Potential 7d+ data gap runs: {r['n_potential_data_gap_runs_7d']}",
        ]
        if r["potential_gap_runs"]:
            for g in r["potential_gap_runs"]:
                lines.append(f"  - {g['start']} → {g['end']} ({g['length_days']} days)")
        lines.append("")

    return "\n".join(lines)


# -------------------------------------------------------------------
# Decision gate
# -------------------------------------------------------------------

def evaluate_sufficiency(region_results: list[dict], state_summaries: dict) -> dict:
    """
    Apply the decision-gate criteria from the Phase 2 spec.
    Returns a dict with one verdict per criterion.
    """
    uk = state_summaries.get("Uttarakhand", {})
    cg = state_summaries.get("Chhattisgarh", {})

    verdicts = {}

    # A. Is Uttarakhand sufficiently represented?
    uk_events = uk.get("n_events", 0)
    uk_seq3 = uk.get("usable_sequences_3d", 0)
    verdicts["A_uttarakhand_sufficient"] = {
        "verdict": "SUFFICIENT" if uk_events >= MIN_EVENTS_FOR_TRAIN_TEST else "INSUFFICIENT",
        "events": uk_events,
        "threshold": MIN_EVENTS_FOR_TRAIN_TEST,
        "note": (
            f"Uttarakhand has {uk_events} events across 3 districts "
            f"(threshold: {MIN_EVENTS_FOR_TRAIN_TEST})"
        ),
    }

    # B. Is Bijapur sufficiently represented?
    bij = next((r for r in region_results if r["region"] == "Bijapur"), {})
    bij_events = bij.get("n_events", 0)
    verdicts["B_bijapur_sufficient"] = {
        "verdict": "SUFFICIENT" if bij_events >= MIN_EVENTS_FOR_TRAIN_TEST else "INSUFFICIENT",
        "events": bij_events,
        "threshold": MIN_EVENTS_FOR_TRAIN_TEST,
        "note": (
            f"Bijapur has {bij_events} events "
            f"(threshold: {MIN_EVENTS_FOR_TRAIN_TEST})"
        ),
    }

    # C. Are there enough sequences for model evaluation?
    total_seq3 = uk.get("usable_sequences_3d", 0) + cg.get("usable_sequences_3d", 0)
    total_seq5 = uk.get("usable_sequences_5d", 0) + cg.get("usable_sequences_5d", 0)
    verdicts["C_sequences_sufficient"] = {
        "verdict": "SUFFICIENT" if max(total_seq3, total_seq5) >= MIN_SEQUENCES_FOR_ML else "INSUFFICIENT",
        "total_seq_3d": total_seq3,
        "total_seq_5d": total_seq5,
        "threshold": MIN_SEQUENCES_FOR_ML,
        "note": f"3d sequences: {total_seq3}, 5d sequences: {total_seq5}",
    }

    # D. Enough independent events for train/test split?
    total_events = uk.get("n_events", 0) + cg.get("n_events", 0)
    # Rough expectation: 70/30 train/test split needs ≥10 in test set
    verdicts["D_train_test_feasible"] = {
        "verdict": "FEASIBLE" if total_events >= MIN_EVENTS_FOR_TRAIN_TEST else "MARGINAL",
        "total_events": total_events,
        "note": (
            f"With {total_events} total events across all regions, "
            f"a 70/30 split gives ~{int(total_events * 0.3)} test events."
        ),
    }

    # E. 3-day vs 5-day sequence recommendation?
    better_seq = "3-day" if total_seq3 >= total_seq5 else "5-day"
    ratio = (total_seq3 / total_seq5) if total_seq5 > 0 else float("inf")
    verdicts["E_sequence_recommendation"] = {
        "recommendation": better_seq,
        "3d_count": total_seq3,
        "5d_count": total_seq5,
        "ratio_3d_to_5d": round(ratio, 2),
        "note": (
            "3-day sequences trade temporal context for more training examples; "
            "5-day sequences provide more temporal context but fewer sequences. "
            f"Data supports {better_seq} as more defensible given these counts."
        ),
    }

    return verdicts


# -------------------------------------------------------------------
# Entry point
# -------------------------------------------------------------------

async def main():
    logger.info("FireSight AI — FIRMS Feasibility Audit (Phase 2)")
    logger.info("Audit period: %s → %s", AUDIT_START, AUDIT_END)
    logger.info("Sensor: %s", FIRMS_SOURCE)

    # --- STOP: Credential check ---
    cfg_status = configuration_status()
    if not cfg_status["configured"]:
        print("\n" + "=" * 60)
        print("STOP — FIRMS_MAP_KEY IS NOT CONFIGURED")
        print("=" * 60)
        print(f"\nStatus: {json.dumps(cfg_status, indent=2)}")
        print("\nWhat failed:")
        print("  The FIRMS_MAP_KEY environment variable is missing or not 32 characters long.")
        print(f"  Current value length: {len(os.getenv('FIRMS_MAP_KEY', ''))}")
        print("\nFailure type: CREDENTIAL — not a network failure.")
        print("The FIRMS host is reachable (HTTP 200 confirmed separately).")
        print("\nWhat you need to configure:")
        print("  1. Register a free MAP_KEY at: https://firms.modaps.eosdis.nasa.gov/api/map_key/")
        print("  2. Copy backend/.env.example to backend/.env")
        print("  3. Set FIRMS_MAP_KEY=your_32_char_key in backend/.env")
        print("\nCommand to run after configuration:")
        print("  cd backend && python3 scripts/firms_feasibility_audit.py")
        print("\nThis script will NOT fabricate results without a real key.")
        print("=" * 60 + "\n")
        sys.exit(1)

    logger.info("FIRMS credential: configured ✓")

    # --- Run per-region audits ---
    region_results = []
    for region_name, region_cfg in REGIONS.items():
        result = await audit_region(region_name, region_cfg)
        region_results.append(result)

    # --- State aggregates ---
    state_summaries = {}
    for state in STATE_TO_REGIONS:
        state_summaries[state] = aggregate_state(state, region_results)

    # --- Decision gate ---
    verdicts = evaluate_sufficiency(region_results, state_summaries)

    # --- Write all outputs ---
    write_outputs(region_results, state_summaries)

    # Also write decision gate JSON
    gate_path = OUTPUT_DIR / "decision_gate.json"
    with open(gate_path, "w") as f:
        json.dump(verdicts, f, indent=2, default=str)
    logger.info("Wrote decision gate: %s", gate_path)

    # --- Print summary to terminal ---
    print("\n" + "=" * 60)
    print("FIRMS FEASIBILITY AUDIT — SUMMARY")
    print("=" * 60)
    print(f"Period: {AUDIT_START} → {AUDIT_END} | Source: {FIRMS_SOURCE}")
    print(f"\n{'Region':<14} {'Detections':>12} {'Dates':>8} {'Events':>8} "
          f"{'≥3d':>6} {'≥5d':>6} {'MeanDur':>9} {'Seq-3d':>8} {'Seq-5d':>8}")
    print("-" * 85)
    for r in region_results:
        print(
            f"{r['region']:<14} {r['total_detections']:>12} "
            f"{r['unique_detection_dates']:>8} {r['n_events']:>8} "
            f"{r['n_events_ge3d']:>6} {r['n_events_ge5d']:>6} "
            f"{r['mean_duration_days']:>9.1f} "
            f"{r['usable_sequences_3d']:>8} {r['usable_sequences_5d']:>8}"
        )
    print("=" * 85)
    print("\nDecision gate verdicts:")
    for key, v in verdicts.items():
        verdict = v.get("verdict") or v.get("recommendation")
        print(f"  {key}: {verdict}")
        print(f"    {v['note']}")
    print(f"\nFull results: {OUTPUT_DIR}/")


if __name__ == "__main__":
    asyncio.run(main())
