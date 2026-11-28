from __future__ import annotations

"""
Spatiotemporal clustering of FIRMS fire detections into fire events.

APPROACH — DBSCAN with a combined space-time metric
====================================================
Raw satellite detections are individual pixel-level hotspots. Multiple
detections on the same or adjacent days within a few kilometres of each
other typically represent the SAME fire event. We use DBSCAN (Density-Based
Spatial Clustering) with a composite distance metric that treats spatial
and temporal separation on comparable scales.

PARAMETER RATIONALE
===================

Spatial distance threshold (eps_km): 5 km
- VIIRS I-band pixel size ≈ 375 m at nadir.
- A single fire perimeter can span several pixels across multiple overpasses.
- 5 km is conservative enough to separate genuinely distinct fire locations
  in the Himalayan/Deccan terrain, yet large enough to link same-fire pixels
  across orbital swath shifts.
- Literature precedent: Andela et al. (2019) use 5 km for African fire-event
  aggregation; Giglio et al. (2013) MODIS Fire Atlas uses similar thresholds.

Temporal threshold (eps_days): 2 days
- FIRMS NRT has ~12-hour revisit (two satellites). SP archive is daily.
- Allowing a 2-day gap captures the realistic scenario where a fire is
  obscured by cloud or smoke on one overpass but continues burning.
- Setting eps_days > 2 risks merging genuinely distinct seasonal fires in
  regions with dense spring-fire seasons (Uttarakhand March–June).

Combined metric: Euclidean in (spatial_km, spatial_km, temporal_km_equiv)
- Temporal axis is scaled: 1 day ≡ eps_km / eps_days km equivalent
  (so eps_days maps to the same "radius" as eps_km in the combined space).
- This makes eps the same scalar across all dimensions.

Minimum samples (min_samples): 1
- We include isolated detections as their own single-detection "events".
  With min_samples=1, DBSCAN never creates noise points (-1 label).
  Rationale: in data-scarce Indian pilot regions, discarding isolated
  detections would artificially inflate apparent data gaps. We track
  single-detection events separately in the audit statistics.

COORDINATE SYSTEM
=================
We work in WGS-84 decimal degrees and convert to kilometres using the
Haversine approximation for the distance matrix fed to DBSCAN. This is
accurate to <0.5% at the scales involved (< 50 km separations in
mid-latitude India).
"""

import logging
from datetime import date
from math import radians, cos, sin, asin, sqrt
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN

logger = logging.getLogger("firesight.clustering")

# -------------------------------------------------------------------
# Default clustering parameters (documented in module docstring above)
# -------------------------------------------------------------------
DEFAULT_EPS_KM = 5.0
DEFAULT_EPS_DAYS = 2
DEFAULT_MIN_SAMPLES = 1  # include isolated detections


# -------------------------------------------------------------------
# Haversine distance
# -------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two WGS-84 points."""
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * R * asin(sqrt(a))


# -------------------------------------------------------------------
# Precompute pairwise distance matrix (space + time combined)
# -------------------------------------------------------------------

def _build_distance_matrix(
    detections: list[dict[str, Any]],
    eps_km: float,
    eps_days: int,
) -> np.ndarray:
    """
    Build an N×N pairwise distance matrix combining spatial and temporal
    distances on a shared scale.

    The temporal axis is scaled so that eps_days maps to eps_km
    (i.e., time_scale = eps_km / eps_days).  A combined distance of > eps_km
    therefore means the pair is separated by more than eps_km spatially,
    OR by more than eps_days temporally, OR both.
    """
    n = len(detections)
    dist = np.zeros((n, n), dtype=np.float32)
    time_scale = eps_km / eps_days  # km-equivalent per day

    for i in range(n):
        for j in range(i + 1, n):
            d_i = detections[i]
            d_j = detections[j]
            spatial = haversine_km(
                d_i["latitude"], d_i["longitude"],
                d_j["latitude"], d_j["longitude"],
            )
            # acq_date is already a date object (from firms_client parsing)
            temporal_days = abs((d_i["acq_date"] - d_j["acq_date"]).days)
            temporal_km_equiv = temporal_days * time_scale
            combined = sqrt(spatial ** 2 + temporal_km_equiv ** 2)
            dist[i, j] = combined
            dist[j, i] = combined

    return dist


# -------------------------------------------------------------------
# Main clustering entry point
# -------------------------------------------------------------------

def cluster_detections(
    detections: list[dict[str, Any]],
    eps_km: float = DEFAULT_EPS_KM,
    eps_days: int = DEFAULT_EPS_DAYS,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> list[dict[str, Any]]:
    """
    Assign spatiotemporal cluster labels to a list of FIRMS detections.

    Each detection dict is returned with an added 'event_id' key (int ≥ 0).
    With min_samples=1, all detections receive a non-negative event_id
    (no noise points).

    Args:
        detections:   List of parsed FIRMS detection dicts (must have
                      'latitude', 'longitude', 'acq_date' keys).
        eps_km:       Cluster radius in km (spatial) / time-equivalent km.
        eps_days:     Temporal gap threshold in days.
        min_samples:  Minimum detections to form a core point.

    Returns:
        Same list with 'event_id' added in-place (also returned for chaining).
    """
    if not detections:
        logger.info("cluster_detections: empty input, returning empty list")
        return []

    if len(detections) == 1:
        detections[0]["event_id"] = 0
        return detections

    logger.info(
        "Clustering %d detections (eps_km=%.1f, eps_days=%d, min_samples=%d)",
        len(detections), eps_km, eps_days, min_samples,
    )

    dist_matrix = _build_distance_matrix(detections, eps_km, eps_days)

    db = DBSCAN(eps=eps_km, min_samples=min_samples, metric="precomputed")
    labels = db.fit_predict(dist_matrix)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    logger.info(
        "DBSCAN result: %d clusters, %d noise points",
        n_clusters, n_noise,
    )

    for det, label in zip(detections, labels):
        det["event_id"] = int(label)

    return detections


# -------------------------------------------------------------------
# Event summary statistics
# -------------------------------------------------------------------

def summarise_events(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Aggregate clustered detections into per-event summary dicts.

    Each summary contains:
      event_id, n_detections, start_date, end_date, duration_days,
      centroid_lat, centroid_lon, max_frp, mean_confidence_numeric,
      is_single_detection (bool)
    """
    if not detections:
        return []

    # Group by event_id
    groups: dict[int, list[dict[str, Any]]] = {}
    for det in detections:
        eid = det["event_id"]
        groups.setdefault(eid, []).append(det)

    summaries = []
    for eid, group in sorted(groups.items()):
        dates = [d["acq_date"] for d in group]
        lats = [d["latitude"] for d in group]
        lons = [d["longitude"] for d in group]
        frps = [d["frp"] for d in group if d.get("frp") is not None]

        start = min(dates)
        end = max(dates)
        duration = (end - start).days + 1  # inclusive

        summaries.append({
            "event_id": eid,
            "n_detections": len(group),
            "start_date": start,
            "end_date": end,
            "duration_days": duration,
            "centroid_lat": sum(lats) / len(lats),
            "centroid_lon": sum(lons) / len(lons),
            "max_frp": max(frps) if frps else None,
            "mean_frp": sum(frps) / len(frps) if frps else None,
            "is_single_detection": len(group) == 1,
        })

    return summaries


# -------------------------------------------------------------------
# Sensitivity analysis helper
# -------------------------------------------------------------------

def sensitivity_analysis(
    detections: list[dict[str, Any]],
    eps_km_values: list[float] | None = None,
    eps_days_values: list[int] | None = None,
) -> list[dict[str, Any]]:
    """
    Run clustering for a grid of eps parameters and return a summary table.

    Used by the audit to justify the chosen parameter values.
    """
    if eps_km_values is None:
        eps_km_values = [2.0, 5.0, 10.0, 15.0]
    if eps_days_values is None:
        eps_days_values = [1, 2, 3, 5]

    results = []
    for eps_km in eps_km_values:
        for eps_days in eps_days_values:
            # Deep copy to avoid mutating original dicts
            import copy
            dets_copy = copy.deepcopy(detections)
            clustered = cluster_detections(
                dets_copy, eps_km=eps_km, eps_days=eps_days, min_samples=1
            )
            events = summarise_events(clustered)
            n_events = len(events)
            n_multi = sum(1 for e in events if not e["is_single_detection"])
            durations = [e["duration_days"] for e in events]
            results.append({
                "eps_km": eps_km,
                "eps_days": eps_days,
                "n_events": n_events,
                "n_multi_detection_events": n_multi,
                "n_single_detection_events": n_events - n_multi,
                "mean_duration_days": round(sum(durations) / len(durations), 2) if durations else 0,
                "max_duration_days": max(durations) if durations else 0,
            })
    return results
