from __future__ import annotations

"""
Scheduled data refresh for FireSight AI.

Every REFRESH_INTERVAL_MINUTES the refresh_tick() function:
  1. Fetches fire detections from NASA FIRMS (or demo data)
  2. Applies the three-stage geographic + forest GIS spatial filter:
       India boundary → North India region → Forest polygon point-in-polygon
  3. Tracks pipeline statistics (raw/india/north_india/forest/non_forest counts)
  4. Applies DBSCAN spatiotemporal clustering to group nearby detections
  5. Reverse-geocodes each fire's coordinates → village / district / state
  6. Fetches current weather per unique grid cell (at EXACT fire coordinates)
  7. Deduplicates records
  8. Writes enriched records to the live_store
  9. Updates data freshness timestamps
  10. Generates alerts for genuinely new fires

CRITICAL FOREST FILTER RULE
=============================
If the forest GIS filter (forest_filter.py) fails to load:
  - Return ZERO fires (no fallback to unfiltered data)
  - Set health.firms = "error"
  - Log the failure

This ensures FIRMS agricultural/industrial detections NEVER appear as
forest fire hotspots because the forest dataset had an error.

Architecture note: this runs in a BackgroundScheduler (non-async thread).
Async functions (geocoding, weather) are run via asyncio.run() which creates
a new event loop per tick — this is intentional to avoid coupling the
scheduler to the FastAPI event loop.
"""

import asyncio
import logging
import os
from datetime import datetime, timezone

from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv

from app.services import external_apis
from app.services.external_apis import FirmsUnavailableError
from app.data import live_store as _live_store_module

load_dotenv()

logger = logging.getLogger("firesight.scheduler")

# Singleton store reference
store = _live_store_module.store

# Configurable via .env
REFRESH_INTERVAL_MINUTES = int(os.getenv("REFRESH_INTERVAL_MINUTES", "15"))
MONITORING_REGION = os.getenv("MONITORING_REGION", "NORTH_INDIA")
FOREST_FILTER_ENABLED = os.getenv("FOREST_FILTER_ENABLED", "true").strip().lower() != "false"

# Bounding box: west, south, east, north (configurable via .env)
# Default to North India — covers J&K, HP, Uttarakhand, Punjab, Haryana, UP, Rajasthan
BBOX = (
    float(os.getenv("BBOX_WEST",  "72.0")),
    float(os.getenv("BBOX_SOUTH", "23.5")),
    float(os.getenv("BBOX_EAST",  "82.0")),
    float(os.getenv("BBOX_NORTH", "37.0")),
)
DAYS = 2  # Fetch last 2 days to catch recent fires


def refresh_tick() -> None:
    """
    Single refresh cycle: fetch → forest_filter → cluster → enrich → store.

    Runs in a background thread (not in the FastAPI async event loop).
    All async work is handled via asyncio.run().
    """
    logger.info("Refresh tick starting… (monitoring_region=%s, forest_filter=%s)",
                MONITORING_REGION, "ENABLED" if FOREST_FILTER_ENABLED else "DISABLED")
    try:
        asyncio.run(_async_refresh())
    except Exception as exc:
        logger.error("Refresh tick failed with unhandled exception: %s", exc, exc_info=True)
        store.set_health("firms", "error")


async def _async_refresh() -> None:
    """The async implementation of the refresh cycle."""

    # ── Step 0: Check forest filter health ──────────────────────────────────
    from app.services import forest_filter as _ff

    forest_health = _ff.get_health()
    store.set_health("forest_filter", forest_health)

    if FOREST_FILTER_ENABLED and not _ff.FOREST_FILTER_AVAILABLE:
        logger.error(
            "[FOREST] Forest filter is ENABLED but UNAVAILABLE (%s). "
            "Aborting refresh — will not bypass forest filter.",
            forest_health
        )
        store.set_health("firms", "error")
        return

    # ── Step 1: Fetch fire detections ────────────────────────────────────────
    mode_label = external_apis.status()["mode"]
    logger.info("[FIRMS] Fetch started (mode=%s, bbox=%s)…", mode_label, BBOX)

    try:
        raw_fires = await external_apis.fetch_active_fires(BBOX, days=DAYS)
    except FirmsUnavailableError as exc:
        logger.error("[FIRMS] Unavailable: %s", exc)
        store.set_health("firms", "error")
        store.set_firms_offline()  # Mark freshness as OFFLINE — no update timestamp
        # Do NOT fall back to demo data. Leave existing store as-is.
        return
    except Exception as exc:
        logger.error("[FIRMS] Unexpected refresh error: %s", exc)
        store.set_health("firms", "error")
        store.set_firms_offline()  # Mark freshness as OFFLINE
        return

    if not raw_fires:
        logger.info("[FIRMS] No fire detections returned — FIRMS connected but 0 detections in bbox")
        # FIRMS API responded successfully — record the update time, store empty list
        store.set_fires_no_detections(mode=external_apis.status()["mode"])
        store.set_pipeline_stats({
            "raw_firms_count": 0,
            "india_valid_count": 0,
            "north_india_count": 0,
            "forest_count": 0,
            "non_forest_count": 0,
            "grouped_hotspot_count": 0,
            "forest_filter_active": FOREST_FILTER_ENABLED and _ff.FOREST_FILTER_AVAILABLE,
        })
        return

    mode = external_apis.status()["mode"]
    is_demo = raw_fires[0].get("source_mode") == "demo"

    logger.info(
        "[FIRMS] Records received: %d (mode=%s)",
        len(raw_fires), "demo" if is_demo else "live",
    )

    # ── Step 2: Apply Forest GIS spatial filter (LIVE mode only) ────────────
    # Demo mode: bypass forest filter (demo data is already curated)
    if is_demo:
        forest_fires = raw_fires
        pipeline_stats = {
            "raw_firms_count":       len(raw_fires),
            "india_valid_count":     len(raw_fires),
            "north_india_count":     len(raw_fires),
            "forest_count":          len(raw_fires),
            "non_forest_count":      0,
            "forest_filter_active":  False,
        }
    elif FOREST_FILTER_ENABLED:
        logger.info("[FOREST] Applying forest GIS spatial filter to %d detections…", len(raw_fires))
        forest_fires, pipeline_stats = _ff.filter_fires(
            raw_fires,
            require_north_india=True,
        )
        logger.info(
            "[FOREST] Filter pipeline: raw=%d india=%d north_india=%d forest=%d non_forest=%d",
            pipeline_stats["raw_firms_count"],
            pipeline_stats["india_valid_count"],
            pipeline_stats["north_india_count"],
            pipeline_stats["forest_count"],
            pipeline_stats["non_forest_count"],
        )
    else:
        # Forest filter disabled (not recommended)
        logger.warning("[FOREST] Forest filter DISABLED — all FIRMS detections will appear")
        forest_fires = raw_fires
        pipeline_stats = {
            "raw_firms_count":       len(raw_fires),
            "india_valid_count":     len(raw_fires),
            "north_india_count":     len(raw_fires),
            "forest_count":          len(raw_fires),
            "non_forest_count":      0,
            "forest_filter_active":  False,
        }

    if not forest_fires and not is_demo:
        logger.info(
            "[FOREST] Zero forest-qualified detections after filtering %d raw records. "
            "Storing empty list.",
            len(raw_fires)
        )
        store.set_fires([], mode="live")
        store.set_pipeline_stats(pipeline_stats)
        return

    # ── Step 3: Within-fetch deduplication ──────────────────────────────────
    seen: set[str] = set()
    unique_fires: list[dict] = []
    for f in forest_fires:
        fid = f.get("id")
        if fid and fid not in seen:
            seen.add(fid)
            unique_fires.append(f)
        elif not fid:
            unique_fires.append(f)

    logger.info(
        "[FIRMS] Unique forest-qualified records: %d (after dedup from %d forest records)",
        len(unique_fires), len(forest_fires),
    )

    # ── Step 4: DBSCAN spatiotemporal clustering ─────────────────────────────
    # Groups nearby detections into fire events (hotspots).
    # Raw detection count ≠ number of fires — clustering separates them.
    grouped_hotspot_count = len(unique_fires)  # default: each detection is its own hotspot
    if not is_demo and len(unique_fires) > 1:
        try:
            from app.services.clustering import cluster_detections, summarise_events
            from datetime import date

            # Prepare clustering input (needs lat/longitude/acq_date)
            clustering_input = []
            for f in unique_fires:
                detected_at = f.get("detected_at")
                try:
                    acq_dt = datetime.fromisoformat(detected_at.replace("Z", "+00:00")) if detected_at else None
                    acq_date = acq_dt.date() if acq_dt else date.today()
                except Exception:
                    acq_date = date.today()

                clustering_input.append({
                    **f,
                    "latitude":  f["lat"],
                    "longitude": f["lng"],
                    "acq_date":  acq_date,
                })

            clustered = cluster_detections(clustering_input, eps_km=5.0, eps_days=2)
            event_summaries = summarise_events(clustered)
            grouped_hotspot_count = len(event_summaries)

            # Write event_id back to unique_fires for reference
            for orig, cl in zip(unique_fires, clustered):
                orig["event_id"] = cl.get("event_id")

            logger.info(
                "[CLUSTER] %d satellite detections → %d grouped fire hotspots",
                len(unique_fires), grouped_hotspot_count
            )
        except Exception as exc:
            logger.warning("[CLUSTER] Clustering failed (non-fatal): %s", exc)
            grouped_hotspot_count = len(unique_fires)

    # Update pipeline stats with clustering result
    pipeline_stats["grouped_hotspot_count"] = grouped_hotspot_count
    store.set_pipeline_stats(pipeline_stats)

    # ── Step 5: Commit forest-qualified fires to store immediately ───────────
    # This makes map markers appear before geocoding/weather (which are slow).
    for fire in unique_fires:
        fire.setdefault("village", None)
        fire.setdefault("mandal", None)
        fire.setdefault("district", None)
        fire.setdefault("state", None)

    # Snapshot existing fire IDs BEFORE merge — for alert generation
    existing_fire_ids_before_merge: set[str] = {
        f.get("id") for f in store.get_fires() if f.get("id")
    }

    if is_demo:
        store.set_fires(unique_fires, mode="demo")
    else:
        merge_result = store.merge_fires(unique_fires, mode="live")
        logger.info(
            "[FIRMS] Merged into store: added=%d updated=%d total=%d",
            merge_result["added"], merge_result["updated"], merge_result["total"],
        )

    # ── Step 6: Compute latest detection timestamp ───────────────────────────
    if not is_demo:
        latest_iso: str | None = None
        for f in unique_fires:
            dt_str = f.get("detected_at")
            if dt_str:
                if latest_iso is None or dt_str > latest_iso:
                    latest_iso = dt_str
        store.set_latest_detection_iso(latest_iso)
        if latest_iso:
            logger.info("[FIRMS] Latest detection timestamp: %s", latest_iso)

    # ── Step 7: Reverse-geocode top fires by FRP ─────────────────────────────
    MAX_GEOCODE = 40
    if not is_demo:
        try:
            from app.services.geocoding import reverse_geocode, geocoding_health
            fires_to_geocode = sorted(
                unique_fires,
                key=lambda f: float(f.get("frp") or 0),
                reverse=True
            )[:MAX_GEOCODE]
            resolved = 0
            for fire in fires_to_geocode:
                geo = await reverse_geocode(fire["lat"], fire["lng"])
                fire.update({
                    "village":    geo.get("village"),
                    "mandal":     geo.get("mandal"),
                    "district":   geo.get("district"),
                    "state":      geo.get("state"),
                    "geo_source": geo.get("source"),
                })
                if geo.get("village") and geo["village"] != "unavailable":
                    resolved += 1
            # Merge again with geocoded data
            store.merge_fires(unique_fires, mode="live")
            store.set_health("geocoding", geocoding_health())
            logger.info(
                "[VILLAGE] Resolved: %d/%d fires geocoded (top %d by FRP)",
                resolved, len(fires_to_geocode), MAX_GEOCODE,
            )
        except Exception as exc:
            logger.warning("[VILLAGE] Geocoding failed (non-fatal): %s", exc)
            store.set_health("geocoding", "error")
    else:
        for fire in unique_fires:
            fire.setdefault("village", None)
            fire.setdefault("district", None)
            fire.setdefault("state", None)

    # ── Step 8: Fetch weather at EXACT fire coordinates ──────────────────────
    # Weather is fetched at the precise FIRMS lat/lng — NOT district or state center.
    if not is_demo and external_apis.OPENWEATHER_API_KEY:
        weather_fetched = 0
        processed_grids: set[str] = set()

        for fire in unique_fires:
            grid_key = f"{round(fire['lat'], 1)},{round(fire['lng'], 1)}"

            # Check live_store weather cache first
            cached_wx = store.get_cached_weather(fire["lat"], fire["lng"])
            if cached_wx:
                fire["weather"] = cached_wx
                continue

            if grid_key in processed_grids:
                continue  # Already fetched this cell this cycle

            try:
                wx = await external_apis.fetch_weather(fire["lat"], fire["lng"])
                store.cache_weather(fire["lat"], fire["lng"], wx)
                fire["weather"] = wx
                processed_grids.add(grid_key)
                weather_fetched += 1
            except external_apis.WeatherUnavailableError as exc:
                logger.debug("[WEATHER] Unavailable for %s: %s", grid_key, exc)
                fire["weather"] = None
                store.set_health("weather", "error")
            except Exception as exc:
                logger.warning("[WEATHER] Fetch error for %s: %s", grid_key, exc)
                fire["weather"] = None

        logger.info(
            "[WEATHER] Updated: %d grid cells; %d fires have weather data",
            weather_fetched,
            sum(1 for f in unique_fires if f.get("weather")),
        )
    else:
        for fire in unique_fires:
            fire.setdefault("weather", None)
        if not external_apis.OPENWEATHER_API_KEY and not is_demo:
            logger.info(
                "Weather skipped — OPENWEATHER_API_KEY not configured. "
                "Add it to backend/.env to enable weather data."
            )
            store.set_health("weather", "not_configured")

    # ── Step 9: Detect new fires and generate alerts ─────────────────────────
    if not is_demo:
        _generate_new_fire_alerts(unique_fires, existing_fire_ids_before_merge)

    # ── Step 10: Final merge with all enriched data ──────────────────────────
    if is_demo:
        store.set_fires(unique_fires, mode="demo")
    else:
        final_result = store.merge_fires(unique_fires, mode="live")
        logger.info(
            "[DASHBOARD] Live dataset updated — %d forest fire records in store "
            "(mode=%s, freshness=%s) [added=%d updated=%d] | "
            "Pipeline: raw=%d india=%d north_india=%d forest=%d non_forest=%d hotspots=%d",
            final_result["total"],
            store.mode(),
            store.freshness_status(),
            final_result["added"],
            final_result["updated"],
            pipeline_stats.get("raw_firms_count", 0),
            pipeline_stats.get("india_valid_count", 0),
            pipeline_stats.get("north_india_count", 0),
            pipeline_stats.get("forest_count", 0),
            pipeline_stats.get("non_forest_count", 0),
            grouped_hotspot_count,
        )


def _generate_new_fire_alerts(
    fires: list[dict],
    previous_ids: set[str],
) -> None:
    """
    Compare incoming fires against a snapshot of fire IDs from BEFORE the merge.
    Generates alerts only for genuinely new fires.
    Only called in live mode to avoid alerts from demo data.
    """
    for fire in fires:
        fid = fire.get("id")
        if fid and fid not in previous_ids:
            store.add_alert({
                "fire_id":    fid,
                "village":    fire.get("village"),
                "district":   fire.get("district"),
                "confidence": fire.get("confidence"),
                "lat":        fire.get("lat"),
                "lng":        fire.get("lng"),
                "detected_at": fire.get("detected_at"),
                "age_minutes": fire.get("data_age_minutes"),
                "frp":        fire.get("frp"),
            })
            logger.info(
                "[ALERT] New forest fire detected: id=%s forest_region=%s lat=%.4f lng=%.4f",
                fid,
                fire.get("forest_region") or "unknown",
                fire.get("lat", 0),
                fire.get("lng", 0),
            )


# ── Scheduler lifecycle ───────────────────────────────────────────────────────

_scheduler: BackgroundScheduler | None = None


def start_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        return  # Already running — avoid double-start on hot-reload

    _scheduler = BackgroundScheduler()
    _scheduler.add_job(
        refresh_tick,
        "interval",
        minutes=REFRESH_INTERVAL_MINUTES,
        next_run_time=datetime.now(),  # Run immediately on startup
    )
    _scheduler.start()
    logger.info(
        "Scheduler started — refresh every %d min (mode=%s, monitoring=%s, bbox=%s, forest_filter=%s).",
        REFRESH_INTERVAL_MINUTES,
        external_apis.status()["mode"],
        MONITORING_REGION,
        BBOX,
        "ENABLED" if FOREST_FILTER_ENABLED else "DISABLED",
    )


def stop_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None


def trigger_refresh_sync() -> None:
    """Manually trigger a refresh tick (for /api/refresh endpoint)."""
    import threading
    t = threading.Thread(target=refresh_tick, daemon=True)
    t.start()
    logger.info("Manual refresh triggered via /api/refresh")
