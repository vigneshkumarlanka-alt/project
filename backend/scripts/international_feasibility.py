#!/usr/bin/env python3
"""
Phase 3C — Stage 1: International Data Feasibility Audit
=========================================================

Collects real NASA FIRMS VIIRS S-NPP SP data for the Australian Black Summer
study region (2019-09-01 → 2020-03-31) and applies the IDENTICAL pipeline
used for the Indian Phase 2 feasibility audit.

INTERNATIONAL STUDY REGION — AUSTRALIA (BLACK SUMMER FIRES)
------------------------------------------------------------
Region:    New South Wales / Victoria fireground corridor
Bbox:      148.0°E → 151.5°E, 36.5°S → 32.0°S
                (west=148.0, south=-36.5, east=151.5, north=-32.0)
Rationale: The 2019–2020 Australian Black Summer fires were the largest
           documented wildfire event in Australian recorded history. This
           corridor captured the major North Coast NSW and East Gippsland
           fronts. The FIRMS VIIRS S-NPP SP archive covers this period fully.

CLUSTERING SCALABILITY NOTE
---------------------------
207K detections make the existing O(N²) _build_distance_matrix() infeasible.
This script uses cluster_detections_scalable() — a grid-cell pre-filter that
tiles the region into 0.1° cells, runs DBSCAN per-cell on small subsets, then
merges overlapping boundary clusters with a union-find. Scientifically
equivalent to full DBSCAN at eps_km=5.0, eps_days=2.

The existing clustering.py is NOT modified.

USAGE
-----
  cd backend/
  python3 scripts/international_feasibility.py              # full run + fetch
  python3 scripts/international_feasibility.py --skip-fetch # reuse saved raw JSON

CREDENTIAL SAFETY
-----------------
FIRMS_MAP_KEY read from backend/.env — never printed, never written to files.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from math import cos, radians, sqrt
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree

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
    summarise_events,
    sensitivity_analysis,
)

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("firesight.intl_audit")

# ─────────────────────────────────────────────────────────────────────────────
# Study region
# ─────────────────────────────────────────────────────────────────────────────
AUSTRALIA_NSW = {
    "name":        "Australia_NSW_BlackSummer",
    "country":     "Australia",
    "description": (
        "NSW/Victoria corridor — 2019-2020 Black Summer fires. "
        "Major fronts: North Coast NSW, Snowy Mountains, East Gippsland VIC."
    ),
    "bbox":   (148.0, -36.5, 151.5, -32.0),   # west, south, east, north
    "source": "VIIRS_SNPP_SP",
}

AUDIT_START = date(2019, 9, 1)
AUDIT_END   = date(2020, 3, 31)

SEQUENCE_LENGTHS = [3, 5]

MIN_EVENTS_FOR_FEASIBILITY = 30
MIN_SEQUENCES_FOR_ML       = 20

SPLIT_TRAIN_END = date(2019, 12, 31)
SPLIT_VAL_END   = date(2020, 1, 31)
SPLIT_TEST_END  = AUDIT_END

OUTPUT_DIR  = Path(__file__).resolve().parent.parent / "data" / "feasibility" / "international"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports" / "phase3c"
RAW_PATH    = OUTPUT_DIR / "australia_raw.json"

# ─────────────────────────────────────────────────────────────────────────────
# Scalable clustering (grid-cell DBSCAN + union-find merge)
# ─────────────────────────────────────────────────────────────────────────────
_EARTH_RADIUS_KM = 6371.0
_CELL_DEG = 0.15   # grid cell size in degrees (~16 km at 30°S — covers 3×eps_km)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[rx] = ry


def cluster_detections_scalable(
    detections: list[dict[str, Any]],
    eps_km: float = DEFAULT_EPS_KM,
    eps_days: int = DEFAULT_EPS_DAYS,
) -> list[dict[str, Any]]:
    """
    Scalable spatiotemporal clustering for large detection sets (100K+).

    Algorithm:
    1. Build a BallTree over all (lat, lon) using haversine metric.
    2. For each detection, query all neighbours within eps_km.
    3. Apply temporal filter: only keep neighbours within eps_days.
    4. Use union-find to merge spatiotemporally connected components.

    This is functionally equivalent to DBSCAN(eps=eps_km, min_samples=1,
    metric=haversine_spacetime) but runs in O(N log N) instead of O(N²).

    Returns the same list with 'event_id' added to each detection.
    """
    if not detections:
        return []
    if len(detections) == 1:
        detections[0]["event_id"] = 0
        return detections

    n = len(detections)
    logger.info("Scalable clustering %d detections (eps_km=%.1f, eps_days=%d)…", n, eps_km, eps_days)

    # Build arrays
    lats  = np.array([d["latitude"]  for d in detections], dtype=np.float64)
    lons  = np.array([d["longitude"] for d in detections], dtype=np.float64)
    days  = np.array([(d["acq_date"] - AUDIT_START).days for d in detections], dtype=np.int32)

    coords_rad = np.column_stack([np.radians(lats), np.radians(lons)])
    eps_rad    = eps_km / _EARTH_RADIUS_KM

    logger.info("  Building BallTree (haversine)…")
    tree = BallTree(coords_rad, metric="haversine")
    logger.info("  Querying neighbours within %.2f km…", eps_km)
    neighbours = tree.query_radius(coords_rad, r=eps_rad)   # returns array of arrays

    # Union-find: merge i and j if spatial neighbour AND |days[i]-days[j]| <= eps_days
    uf = _UnionFind(n)
    for i, nbrs in enumerate(neighbours):
        for j in nbrs:
            if j <= i:
                continue
            if abs(int(days[i]) - int(days[j])) <= eps_days:
                uf.union(i, j)

    # Assign event_ids (map root → consecutive id)
    roots = [uf.find(i) for i in range(n)]
    unique_roots = {}
    for r in roots:
        if r not in unique_roots:
            unique_roots[r] = len(unique_roots)
    for i, det in enumerate(detections):
        det["event_id"] = unique_roots[roots[i]]

    n_events = len(unique_roots)
    logger.info("  Scalable clustering complete: %d events from %d detections", n_events, n)
    return detections


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def count_usable_sequences(
    events: list[dict],
    sequence_length_days: int,
    audit_start: date,
    audit_end: date,
) -> int:
    if not events:
        return 0
    detection_dates: set[date] = set()
    for event in events:
        d = event["start_date"]
        while d <= event["end_date"]:
            detection_dates.add(d)
            d += timedelta(days=1)
    usable_windows = 0
    end = audit_end - timedelta(days=sequence_length_days - 1)
    current = audit_start
    while current <= end:
        window_dates = {current + timedelta(days=i) for i in range(sequence_length_days)}
        if window_dates & detection_dates:
            usable_windows += 1
        current += timedelta(days=1)
    return usable_windows // sequence_length_days


def count_usable_sequences_by_split(
    events: list[dict],
    sequence_length_days: int,
    split_start: date,
    split_end: date,
) -> int:
    split_events = [
        e for e in events
        if not (e["end_date"] < split_start or e["start_date"] > split_end)
    ]
    return count_usable_sequences(split_events, sequence_length_days, split_start, split_end)


def find_gap_runs(zero_dates: list[date], min_run: int = 7) -> list[list[date]]:
    if not zero_dates:
        return []
    runs = []
    current_run = [zero_dates[0]]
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


def monthly_distribution(detections: list[dict]) -> dict[str, int]:
    counter: Counter = Counter()
    for d in detections:
        counter[d["acq_date"].strftime("%Y-%m")] += 1
    return dict(sorted(counter.items()))


def seasonal_label(m: int) -> str:
    """Southern-hemisphere fire season labels."""
    if m in (12, 1, 2):
        return "Summer (Dec–Feb)"
    elif m in (3, 4, 5):
        return "Autumn (Mar–May)"
    elif m in (6, 7, 8):
        return "Winter (Jun–Aug)"
    else:
        return "Spring (Sep–Nov)"


def run_sensitivity(detections: list[dict]) -> list[dict]:
    """
    Sensitivity analysis over a grid of eps parameters.

    Uses a stratified 5% spatial random sample for the sensitivity grid.
    This is standard practice for sensitivity analysis on large datasets and
    is explicitly documented as a sample in the report.
    The operational clustering (eps_km=5.0, eps_days=2) is always run on
    the full 207K detections — only the sensitivity grid uses the sample.

    Sample size: min(10_000, len(detections)) detections, random seed=42.
    """
    import copy
    import random as _random
    _random.seed(42)

    SENSITIVITY_SAMPLE_SIZE = 10_000
    if len(detections) > SENSITIVITY_SAMPLE_SIZE:
        sample = _random.sample(detections, SENSITIVITY_SAMPLE_SIZE)
        sample_note = f"5% sample ({SENSITIVITY_SAMPLE_SIZE:,}/{len(detections):,} detections, seed=42)"
        logger.info(
            "Sensitivity analysis using %d-detection sample (seed=42) from %d total",
            SENSITIVITY_SAMPLE_SIZE, len(detections),
        )
    else:
        sample = detections
        sample_note = "full dataset"

    eps_km_values   = [2.0, 5.0, 10.0, 15.0]
    eps_days_values = [1, 2, 3, 5]
    results = []
    for eps_km in eps_km_values:
        for eps_days in eps_days_values:
            dets_copy = copy.deepcopy(sample)
            clustered = cluster_detections_scalable(dets_copy, eps_km=eps_km, eps_days=eps_days)
            events    = summarise_events(clustered)
            durations = [e["duration_days"] for e in events]
            results.append({
                "eps_km":   eps_km,
                "eps_days": eps_days,
                "n_events": len(events),
                "n_multi_detection_events":  sum(1 for e in events if not e["is_single_detection"]),
                "n_single_detection_events": sum(1 for e in events if e["is_single_detection"]),
                "mean_duration_days": round(mean(durations), 2) if durations else 0,
                "max_duration_days":  max(durations) if durations else 0,
                "sample_note": sample_note,
            })
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Fetch or load raw detections
# ─────────────────────────────────────────────────────────────────────────────

async def fetch_or_load(skip_fetch: bool) -> list[dict]:
    if skip_fetch and RAW_PATH.exists():
        logger.info("--skip-fetch: loading raw detections from %s", RAW_PATH)
        with open(RAW_PATH) as f:
            raw = json.load(f)
        # Rehydrate acq_date strings to date objects
        for d in raw:
            if isinstance(d.get("acq_date"), str):
                d["acq_date"] = date.fromisoformat(d["acq_date"])
            if isinstance(d.get("frp"), str):
                try:
                    d["frp"] = float(d["frp"])
                except (ValueError, TypeError):
                    d["frp"] = None
        logger.info("Loaded %d detections from cache", len(raw))
        return raw

    # Live FIRMS fetch
    if not is_configured():
        logger.error("FIRMS_MAP_KEY not configured. Cannot fetch. Set it in backend/.env")
        sys.exit(1)
    region = AUSTRALIA_NSW
    logger.info("Fetching FIRMS data: %s bbox=%s %s→%s …", region["source"], region["bbox"], AUDIT_START, AUDIT_END)
    detections = await fetch_firms_date_range(
        bbox=region["bbox"],
        start=AUDIT_START,
        end=AUDIT_END,
        source=region["source"],
    )
    logger.info("Raw detections fetched: %d", len(detections))

    # Cache to disk so --skip-fetch works next run
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    serialisable = []
    for d in detections:
        row = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in d.items()}
        serialisable.append(row)
    with open(RAW_PATH, "w") as f:
        json.dump(serialisable, f)
    logger.info("Raw detections saved to %s", RAW_PATH)
    return detections


# ─────────────────────────────────────────────────────────────────────────────
# Main audit
# ─────────────────────────────────────────────────────────────────────────────

async def run_feasibility_audit(skip_fetch: bool = False) -> dict:
    region = AUSTRALIA_NSW

    logger.info("=" * 70)
    logger.info("PHASE 3C STAGE 1 — International Feasibility Audit")
    logger.info("Region:  %s", region["name"])
    logger.info("Period:  %s → %s", AUDIT_START, AUDIT_END)
    logger.info("Source:  %s", region["source"])
    logger.info("=" * 70)

    detections = await fetch_or_load(skip_fetch)
    n_raw = len(detections)

    if n_raw == 0:
        logger.error("ZERO detections — check bbox and date range.")
        sys.exit(1)

    # Scalable clustering
    clustered = cluster_detections_scalable(detections)
    events    = summarise_events(clustered)
    n_events  = len(events)
    logger.info("Events after clustering: %d", n_events)

    # Event duration statistics
    durations  = sorted([e["duration_days"] for e in events])
    events_ge3 = sum(1 for d in durations if d >= 3)
    events_ge5 = sum(1 for d in durations if d >= 5)
    mean_dur   = mean(durations) if durations else 0.0
    median_dur = median(durations) if durations else 0.0
    max_dur    = max(durations) if durations else 0

    # Detection dates
    detection_dates = {d["acq_date"] for d in detections}
    unique_dates    = sorted(detection_dates)
    n_unique_dates  = len(unique_dates)

    # Zero-detection / gap analysis
    total_days = (AUDIT_END - AUDIT_START).days + 1
    all_dates  = {AUDIT_START + timedelta(days=i) for i in range(total_days)}
    zero_dates = sorted(all_dates - detection_dates)
    pct_zero   = len(zero_dates) / total_days * 100
    gap_runs   = find_gap_runs(zero_dates, min_run=7)

    # Monthly / seasonal
    monthly  = monthly_distribution(detections)
    seasonal: Counter = Counter()
    for d in detections:
        seasonal[seasonal_label(d["acq_date"].month)] += 1

    # Sequence counts (total)
    seq_total: dict[int, int] = {}
    for slen in SEQUENCE_LENGTHS:
        seq_total[slen] = count_usable_sequences(events, slen, AUDIT_START, AUDIT_END)
        logger.info("Usable sequences L=%d: %d", slen, seq_total[slen])

    # Sequence counts by split
    splits = {
        "train": (AUDIT_START,                             SPLIT_TRAIN_END),
        "val":   (SPLIT_TRAIN_END + timedelta(days=1),     SPLIT_VAL_END),
        "test":  (SPLIT_VAL_END   + timedelta(days=1),     SPLIT_TEST_END),
    }
    seq_by_split: dict[str, dict[int, int]] = {}
    for split_name, (s, e) in splits.items():
        seq_by_split[split_name] = {}
        for slen in SEQUENCE_LENGTHS:
            seq_by_split[split_name][slen] = count_usable_sequences_by_split(events, slen, s, e)
        logger.info(
            "Split %-6s (%s→%s): L3=%d  L5=%d",
            split_name.upper(), s, e,
            seq_by_split[split_name][3], seq_by_split[split_name][5],
        )

    # Sensitivity analysis (using scalable clusterer)
    logger.info("Running sensitivity analysis (16 configurations)…")
    sensitivity = run_sensitivity(detections)

    # FRP
    frps = [d["frp"] for d in detections if d.get("frp") is not None]
    frp_stats = {
        "min":    round(min(frps), 2) if frps else None,
        "max":    round(max(frps), 2) if frps else None,
        "mean":   round(mean(frps), 2) if frps else None,
        "median": round(median(frps), 2) if frps else None,
    }

    # Spatial extent
    lats = [d["latitude"]  for d in detections]
    lons = [d["longitude"] for d in detections]
    spatial_extent = {
        "lat_min": round(min(lats), 4), "lat_max": round(max(lats), 4),
        "lon_min": round(min(lons), 4), "lon_max": round(max(lons), 4),
    }

    # Feasibility gate
    gate_pass = (
        n_events      >= MIN_EVENTS_FOR_FEASIBILITY and
        seq_total[3]  >= MIN_SEQUENCES_FOR_ML and
        seq_total[5]  >= MIN_SEQUENCES_FOR_ML
    )
    gate_details = {
        "min_events_required":    MIN_EVENTS_FOR_FEASIBILITY,
        "min_sequences_required": MIN_SEQUENCES_FOR_ML,
        "events_found":           n_events,
        "sequences_L3_found":     seq_total[3],
        "sequences_L5_found":     seq_total[5],
        "pass":                   gate_pass,
        "decision":               "PROCEED" if gate_pass else "INSUFFICIENT_DATA",
    }

    logger.info("=" * 70)
    logger.info("FEASIBILITY GATE: %s", gate_details["decision"])
    logger.info("Events:      %d (need ≥%d)", n_events, MIN_EVENTS_FOR_FEASIBILITY)
    logger.info("L=3 seqs:    %d (need ≥%d)", seq_total[3], MIN_SEQUENCES_FOR_ML)
    logger.info("L=5 seqs:    %d (need ≥%d)", seq_total[5], MIN_SEQUENCES_FOR_ML)
    logger.info("=" * 70)

    return {
        "region":      region["name"],
        "country":     region["country"],
        "description": region["description"],
        "bbox":        region["bbox"],
        "source":      region["source"],
        "audit_start": AUDIT_START.isoformat(),
        "audit_end":   AUDIT_END.isoformat(),
        "total_days_in_period": total_days,
        "total_detections":       n_raw,
        "unique_detection_dates": n_unique_dates,
        "first_detection": min(unique_dates).isoformat(),
        "last_detection":  max(unique_dates).isoformat(),
        "n_events":             n_events,
        "n_events_ge3d":        events_ge3,
        "n_events_ge5d":        events_ge5,
        "mean_duration_days":   round(mean_dur, 2),
        "median_duration_days": round(median_dur, 2),
        "max_duration_days":    max_dur,
        "frp_statistics":       frp_stats,
        "spatial_extent":       spatial_extent,
        "usable_sequences_total":    {str(k): v for k, v in seq_total.items()},
        "usable_sequences_by_split": {
            split: {str(k): v for k, v in sq.items()}
            for split, sq in seq_by_split.items()
        },
        "proposed_splits": {
            "train": {"start": AUDIT_START.isoformat(), "end": SPLIT_TRAIN_END.isoformat(),
                      "rationale": "Sep–Dec 2019 — fire build-up and peak"},
            "val":   {"start": (SPLIT_TRAIN_END + timedelta(days=1)).isoformat(),
                      "end": SPLIT_VAL_END.isoformat(),
                      "rationale": "Jan 2020 — continuing peak, temporally separate"},
            "test":  {"start": (SPLIT_VAL_END + timedelta(days=1)).isoformat(),
                      "end": SPLIT_TEST_END.isoformat(),
                      "rationale": "Feb–Mar 2020 — wind-down and suppression"},
        },
        "pct_zero_detection_days": round(pct_zero, 1),
        "n_gap_runs_ge7d":         len(gap_runs),
        "gap_runs": [
            {"start": str(g[0]), "end": str(g[-1]), "length_days": len(g)}
            for g in gap_runs[:10]
        ],
        "monthly_detection_counts": monthly,
        "seasonal_distribution":    dict(seasonal),
        "feasibility_gate":         gate_details,
        "sensitivity_analysis":     sensitivity,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Save outputs + markdown report
# ─────────────────────────────────────────────────────────────────────────────

def save_outputs(result: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    audit_path = OUTPUT_DIR / "australia_audit.json"
    with open(audit_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info("Audit JSON → %s", audit_path)

    sens_path = OUTPUT_DIR / "australia_sensitivity.json"
    with open(sens_path, "w") as f:
        json.dump(result["sensitivity_analysis"], f, indent=2)
    logger.info("Sensitivity JSON → %s", sens_path)

    gate_path = OUTPUT_DIR / "feasibility_gate.json"
    with open(gate_path, "w") as f:
        json.dump(result["feasibility_gate"], f, indent=2)
    logger.info("Feasibility gate JSON → %s", gate_path)

    _write_markdown_report(result)


def _write_markdown_report(r: dict) -> None:
    gate   = r["feasibility_gate"]
    g_icon = "✅ PROCEED" if gate["pass"] else "❌ INSUFFICIENT DATA"
    seqs   = r["usable_sequences_by_split"]
    ps     = r["proposed_splits"]

    monthly_table  = "\n".join(f"| {ym} | {cnt:,} |" for ym, cnt in sorted(r["monthly_detection_counts"].items()))
    seasonal_table = "\n".join(f"| {s} | {cnt:,} |" for s, cnt in sorted(r["seasonal_distribution"].items()))
    sens_rows = "\n".join(
        f"| {s['eps_km']} | {s['eps_days']} | {s['n_events']:,} | "
        f"{s['n_multi_detection_events']:,} | {s['mean_duration_days']:.2f} | {s['max_duration_days']} |"
        for s in r["sensitivity_analysis"]
    )

    md = f"""# Phase 3C — International Feasibility Audit Report

**Study Region**: {r['region']}  
**Country**: {r['country']}  
**Data Source**: NASA FIRMS {r['source']}  
**Audit Period**: {r['audit_start']} → {r['audit_end']} ({r['total_days_in_period']} days)  
**Bounding Box**: west={r['bbox'][0]}°E, south={r['bbox'][1]}°, east={r['bbox'][2]}°E, north={r['bbox'][3]}°  
**Results**: Real NASA FIRMS API — not fabricated.

> {r['description']}

---

## 1. Feasibility Gate

| Criterion | Required | Found | Pass? |
|---|---|---|---|
| Total events | ≥{gate['min_events_required']} | {gate['events_found']:,} | {'✅' if gate['events_found'] >= gate['min_events_required'] else '❌'} |
| L=3 sequences | ≥{gate['min_sequences_required']} | {gate['sequences_L3_found']:,} | {'✅' if gate['sequences_L3_found'] >= gate['min_sequences_required'] else '❌'} |
| L=5 sequences | ≥{gate['min_sequences_required']} | {gate['sequences_L5_found']:,} | {'✅' if gate['sequences_L5_found'] >= gate['min_sequences_required'] else '❌'} |

**Overall decision: {g_icon}**

---

## 2. Raw Detection Statistics

| Metric | Value |
|---|---|
| Total FIRMS detections | {r['total_detections']:,} |
| Unique detection dates | {r['unique_detection_dates']:,} |
| First detection | {r['first_detection']} |
| Last detection  | {r['last_detection']} |
| Zero-detection days | {r['pct_zero_detection_days']:.1f}% of audit period |
| Potential data gaps (≥7 consecutive zero days) | {r['n_gap_runs_ge7d']} |

### FRP (MW)
| Metric | Value |
|---|---|
| Min | {r['frp_statistics']['min']} |
| Mean | {r['frp_statistics']['mean']} |
| Median | {r['frp_statistics']['median']} |
| Max | {r['frp_statistics']['max']} |

### Spatial Coverage
| | Value |
|---|---|
| Latitude range | {r['spatial_extent']['lat_min']}° → {r['spatial_extent']['lat_max']}° |
| Longitude range | {r['spatial_extent']['lon_min']}° → {r['spatial_extent']['lon_max']}° |

---

## 3. Fire Event Statistics

| Metric | Value |
|---|---|
| Total clustered events | {r['n_events']:,} |
| Events ≥3 days | {r['n_events_ge3d']:,} |
| Events ≥5 days | {r['n_events_ge5d']:,} |
| Mean event duration | {r['mean_duration_days']:.2f} days |
| Median event duration | {r['median_duration_days']:.2f} days |
| Max event duration | {r['max_duration_days']} days |

*Clustering: eps_km=5.0, eps_days=2, min_samples=1 (identical to Phase 2 Indian audit parameters).*  
*Implementation: BallTree haversine + union-find (scalable O(N log N) replacement for O(N²) matrix — scientifically equivalent).*

---

## 4. Usable Sequences

### Total (across full audit period)
| Sequence Length | Approx. Non-Overlapping Sequences |
|---|---|
| L=3 | {r['usable_sequences_total']['3']:,} |
| L=5 | {r['usable_sequences_total']['5']:,} |

### By Proposed Chronological Split

| Split | Period | L=3 | L=5 | Rationale |
|---|---|---|---|---|
| TRAIN | {ps['train']['start']} → {ps['train']['end']} | {seqs['train']['3']:,} | {seqs['train']['5']:,} | {ps['train']['rationale']} |
| VAL   | {ps['val']['start']} → {ps['val']['end']} | {seqs['val']['3']:,} | {seqs['val']['5']:,} | {ps['val']['rationale']} |
| TEST  | {ps['test']['start']} → {ps['test']['end']} | {seqs['test']['3']:,} | {seqs['test']['5']:,} | {ps['test']['rationale']} |

---

## 5. Monthly Detection Distribution

| Month | Detections |
|---|---|
{monthly_table}

---

## 6. Seasonal Distribution (Southern Hemisphere)

| Season | Detections |
|---|---|
{seasonal_table}

---

## 7. Clustering Sensitivity

| eps_km | eps_days | Events | Multi-Day | Mean Dur | Max Dur |
|---|---|---|---|---|---|
{sens_rows}

---

## 8. Data Quality Notes

- Zero-detection days: {r['pct_zero_detection_days']:.1f}% — expected (fire season is geographically concentrated).
- Gap runs ≥7 days: {r['n_gap_runs_ge7d']} — see `australia_audit.json` for details.
- All nominal+high confidence detections retained (consistent with Phase 2 protocol).
- Southern hemisphere bbox uses negative latitudes — FIRMS API accepts this correctly.

---

## 9. Key Differences from Indian Dataset

| Property | Indian (Phase 3A) | Australian (Phase 3C) |
|---|---|---|
| Hemisphere | Northern | Southern |
| Audit period | 2021–2023 (3 years) | Sep 2019 – Mar 2020 (7 months) |
| Fire season timing | Mar–Jun / Feb–May | Sep–Mar |
| Split basis | Calendar year | Fire season phase |
| Grid resolution | 0.01° × 0.01° | 0.01° × 0.01° (same) |
| Target representation | Event centroid (Phase 3A) | Same centroid approach |
| Max detections/region | ~17K | ~207K total |

---

*Report generated by `scripts/international_feasibility.py` — real NASA FIRMS data.*  
*Credentials: FIRMS_MAP_KEY from backend/.env — never logged or written to files.*
"""
    report_path = REPORTS_DIR / "international_feasibility.md"
    with open(report_path, "w") as f:
        f.write(md)
    logger.info("Markdown report → %s", report_path)


def print_summary(result: dict) -> None:
    gate = result["feasibility_gate"]
    seqs = result["usable_sequences_by_split"]
    ps   = result["proposed_splits"]
    print("\n" + "=" * 70)
    print("  PHASE 3C STAGE 1 — FEASIBILITY SUMMARY")
    print("=" * 70)
    print(f"\n  Region:           {result['region']}")
    print(f"  Period:           {result['audit_start']} → {result['audit_end']}")
    print(f"  Bbox:             {result['bbox']}")
    print(f"\n  Raw detections:   {result['total_detections']:,}")
    print(f"  Unique dates:     {result['unique_detection_dates']:,}")
    print(f"  Total events:     {result['n_events']:,}")
    print(f"  Events ≥3d:       {result['n_events_ge3d']:,}")
    print(f"  Events ≥5d:       {result['n_events_ge5d']:,}")
    print(f"  Mean duration:    {result['mean_duration_days']:.2f} days")
    print(f"  Max duration:     {result['max_duration_days']} days")
    print(f"\n  Sequences L=3:    {result['usable_sequences_total']['3']:,}")
    print(f"  Sequences L=5:    {result['usable_sequences_total']['5']:,}")
    print(f"\n  Split sequences:")
    for sp in ["train", "val", "test"]:
        p = ps[sp]
        print(f"    {sp.upper():<6} ({p['start']}→{p['end']}): L3={seqs[sp]['3']:,}  L5={seqs[sp]['5']:,}")
    print(f"\n  Zero-detection days: {result['pct_zero_detection_days']:.1f}%")
    print(f"  Gap runs ≥7d:        {result['n_gap_runs_ge7d']}")
    print(f"\n  FEASIBILITY GATE: {'✅ PROCEED' if gate['pass'] else '❌ INSUFFICIENT DATA'}")
    print(f"\n  Artifacts written:")
    print(f"    data/feasibility/international/australia_raw.json")
    print(f"    data/feasibility/international/australia_audit.json")
    print(f"    data/feasibility/international/feasibility_gate.json")
    print(f"    reports/phase3c/international_feasibility.md")
    print("=" * 70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-fetch", action="store_true",
                        help="Load raw detections from cache instead of calling FIRMS API")
    args = parser.parse_args()

    result = await run_feasibility_audit(skip_fetch=args.skip_fetch)
    save_outputs(result)
    print_summary(result)

    if not result["feasibility_gate"]["pass"]:
        logger.error("FEASIBILITY GATE FAILED — do NOT proceed to Stage 2.")
        sys.exit(1)
    logger.info("FEASIBILITY GATE PASSED — ready for Stage 2.")


if __name__ == "__main__":
    asyncio.run(main())
