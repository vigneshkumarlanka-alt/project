from __future__ import annotations

"""
Thread-safe in-memory live data store for FireSight AI.

This replaces the static `sample_store.py` as the source of truth for the
live dashboard once the scheduler starts enriching fire records.

Design principles:
- Thread-safe (APScheduler writes from a background thread; FastAPI reads
  from async request handlers via threadpool)
- Honest data freshness — freshness_status is computed from real timestamps,
  never hardcoded
- Graceful degradation — empty store returns safe defaults, never crashes
"""

import threading
import time
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
import os

load_dotenv()

# ── Freshness thresholds (minutes) ────────────────────────────────────────────
_LIVE_THRESHOLD      = float(os.getenv("FIRE_DATA_MAX_AGE_MINUTES", "30"))
_STALE_THRESHOLD     = float(os.getenv("STALE_THRESHOLD_MINUTES",   "60"))

# Freshness status labels
STATUS_LIVE    = "LIVE"
STATUS_DELAYED = "DELAYED"
STATUS_STALE   = "STALE"
STATUS_OFFLINE = "OFFLINE"
STATUS_DEMO    = "DEMO"


class LiveStore:
    """Central in-memory store for enriched fire data."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

        # Enriched fire records: list of dicts matching EnrichedFire schema
        self._fires: list[dict[str, Any]] = []

        # Weather cache: keyed by grid cell "(lat_grid, lng_grid)"
        # Each entry: {weather_dict, cached_at (unix timestamp)}
        self._weather_cache: dict[str, dict[str, Any]] = {}

        # AQI cache: keyed by same 0.1° grid as weather
        # Each entry: {aqi_dict, _cached_at (unix timestamp)}
        self._aqi_cache: dict[str, dict[str, Any]] = {}

        # Route cache: keyed by "fire_id::shelter_id"
        # Each entry: {route_dict, cached_at (unix timestamp)}
        _ROUTE_CACHE_TTL_SECONDS = 3600  # 60 minutes
        self._route_cache: dict[str, dict[str, Any]] = {}

        # Timestamps (UTC unix epoch, or None if never updated)
        self._last_firms_update:   float | None = None   # last successful FIRMS fetch
        self._last_weather_update: float | None = None   # last successful weather fetch
        self._last_full_refresh:   float | None = None   # last complete refresh cycle

        # System health per component
        self._health: dict[str, str] = {
            "firms":         "unknown",
            "weather":       "unknown",    # updated at first weather fetch attempt
            "geocoding":     "unknown",    # updated after first geocode attempt
            "map":           "ok",         # map tiles are client-side; always ok
            "forest_filter": "unknown",   # updated after forest filter loads
            "routing":       "unknown",   # updated after each OSRM route attempt
        }

        # New fire alerts (cleared after 5 minutes)
        self._alerts: list[dict[str, Any]] = []

        # Data mode (populated by scheduler)
        self._mode = "demo"  # "live" | "demo"

        # Pipeline statistics (populated by scheduler after each refresh)
        self._pipeline_stats: dict[str, Any] = {
            "raw_firms_count":          None,
            "india_valid_count":        None,
            "north_india_count":        None,
            "forest_count":             None,
            "non_forest_count":         None,
            "grouped_hotspot_count":    None,
            "forest_filter_active":     False,
            "latest_detection_iso":     None,
        }

    # ── Fires ────────────────────────────────────────────────────────────────

    def set_fires(self, fires: list[dict[str, Any]], mode: str = "live") -> None:
        with self._lock:
            self._fires = fires
            self._last_firms_update = time.time()
            self._last_full_refresh = time.time()
            self._mode = mode
            self._health["firms"] = "ok"

    def set_fires_no_detections(self, mode: str = "live") -> None:
        """
        Record a successful FIRMS API response that returned zero detections.

        This is different from a FIRMS failure:
        - FIRMS was reachable and responded
        - The bbox/date range just had no thermal anomalies
        - Freshness = LIVE (data is current, just no fires today)
        - fire_count = 0 (honest: NASA FIRMS sees no fires in region right now)
        """
        with self._lock:
            self._fires = []
            self._last_firms_update = time.time()
            self._last_full_refresh = time.time()
            self._mode = mode
            self._health["firms"] = "ok"

    def set_firms_offline(self) -> None:
        """
        Record that FIRMS API is unreachable (DNS failure, network error, auth error).

        CRITICAL: Does NOT update _last_firms_update.
        This means freshness_status() will return:
          - OFFLINE   if FIRMS has never successfully responded
          - DELAYED/STALE  if it was working before but is now failing
        This prevents a broken FIRMS connection from showing as LIVE.
        """
        with self._lock:
            # Do NOT touch _last_firms_update — preserves honest freshness
            self._health["firms"] = "error"
            # Only update mode if we haven't had a successful live run
            if self._last_firms_update is None:
                self._mode = "live"  # live mode, just offline

    def merge_fires(self, new_fires: list[dict[str, Any]], mode: str = "live") -> dict[str, int]:
        """
        Merge incoming fires into the store by stable ID.

        For each incoming fire:
          - If the ID already exists in the store → UPDATE (preserve enrichment already done)
          - If the ID is new → ADD

        Returns a dict with counts: {"added": int, "updated": int, "total": int}

        This is the preferred method for the scheduler — it prevents duplicate records
        across refresh ticks and preserves geocoding / weather data added in earlier steps.
        """
        with self._lock:
            existing: dict[str, dict[str, Any]] = {
                f["id"]: f for f in self._fires if f.get("id")
            }
            added = updated = 0
            for fire in new_fires:
                fid = fire.get("id")
                if not fid:
                    continue
                if fid in existing:
                    # UPDATE — incoming data overwrites, but KEEP enriched fields that
                    # may not be present in the new raw record (geocoding, weather).
                    old = existing[fid]
                    merged = {**fire}
                    # Preserve geocoding fields if already resolved
                    for geo_field in ("village", "mandal", "district", "state", "geo_source"):
                        if old.get(geo_field) and old[geo_field] not in (None, "unavailable"):
                            merged.setdefault(geo_field, old[geo_field])
                    # Preserve weather if already fetched
                    if old.get("weather") and not merged.get("weather"):
                        merged["weather"] = old["weather"]
                    existing[fid] = merged
                    updated += 1
                else:
                    existing[fid] = fire
                    added += 1

            self._fires = list(existing.values())
            self._last_firms_update = time.time()
            self._last_full_refresh = time.time()
            self._mode = mode
            self._health["firms"] = "ok"

        return {"added": added, "updated": updated, "total": len(self._fires)}

    def get_fires(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._fires)

    def get_fire_by_id(self, fire_id: str) -> dict[str, Any] | None:
        with self._lock:
            for f in self._fires:
                if f.get("id") == fire_id:
                    return dict(f)
        return None

    def update_fire_field(self, fire_id: str, fields: dict[str, Any]) -> None:
        """
        Update specific fields on a fire record by ID.

        Used by the /intelligence endpoint to write back on-demand geocoding
        results so subsequent requests serve from the in-memory cache without
        re-calling Nominatim.

        Thread-safe; no-op if fire_id is not found.
        """
        with self._lock:
            for f in self._fires:
                if f.get("id") == fire_id:
                    f.update(fields)
                    break



    def _weather_grid_key(self, lat: float, lng: float) -> str:
        """Round to 0.1° grid (≈11 km) for weather grouping."""
        return f"{round(lat, 1)},{round(lng, 1)}"

    def cache_weather(self, lat: float, lng: float, weather: dict[str, Any]) -> None:
        key = self._weather_grid_key(lat, lng)
        with self._lock:
            self._weather_cache[key] = {
                **weather,
                "_cached_at": time.time(),
            }
            self._last_weather_update = time.time()
            self._health["weather"] = "ok"

    def get_cached_weather(self, lat: float, lng: float) -> dict[str, Any] | None:
        key = self._weather_grid_key(lat, lng)
        ttl = 1800  # 30 minutes
        with self._lock:
            entry = self._weather_cache.get(key)
            if entry and (time.time() - entry.get("_cached_at", 0)) < ttl:
                # Strip internal fields
                return {k: v for k, v in entry.items() if not k.startswith("_")}
        return None

    # ── AQI cache (OpenWeather Air Pollution API) ─────────────────────────────

    _AQI_CACHE_TTL = 3600  # 60 minutes — AQI doesn't change rapidly

    def cache_aqi(self, lat: float, lng: float, aqi_data: dict[str, Any]) -> None:
        """Cache AQI data for a location (0.1° grid, 60-min TTL)."""
        key = self._weather_grid_key(lat, lng)  # reuse same grid key
        with self._lock:
            self._aqi_cache[key] = {
                **aqi_data,
                "_cached_at": time.time(),
            }

    def get_cached_aqi(self, lat: float, lng: float) -> dict[str, Any] | None:
        """Return cached AQI data if fresh, else None."""
        key = self._weather_grid_key(lat, lng)
        with self._lock:
            entry = self._aqi_cache.get(key)
            if entry and (time.time() - entry.get("_cached_at", 0)) < self._AQI_CACHE_TTL:
                return {k: v for k, v in entry.items() if not k.startswith("_")}
        return None

    # ── Route cache ───────────────────────────────────────────────────────────

    _ROUTE_CACHE_TTL = 3600  # seconds

    def cache_route(self, fire_id: str, shelter_id: str, route: dict[str, Any]) -> None:
        key = f"{fire_id}::{shelter_id}"
        with self._lock:
            self._route_cache[key] = {"route": route, "_cached_at": time.time()}

    def get_cached_route(self, fire_id: str, shelter_id: str) -> dict[str, Any] | None:
        key = f"{fire_id}::{shelter_id}"
        with self._lock:
            entry = self._route_cache.get(key)
            if entry and (time.time() - entry.get("_cached_at", 0)) < self._ROUTE_CACHE_TTL:
                return entry["route"]
        return None

    def clear_route_cache_for_fire(self, fire_id: str) -> None:
        """Evict all cached routes for a given fire (e.g. when fire coords change)."""
        prefix = f"{fire_id}::"
        with self._lock:
            self._route_cache = {k: v for k, v in self._route_cache.items() if not k.startswith(prefix)}

    # ── Alerts ────────────────────────────────────────────────────────────────

    def add_alert(self, alert: dict[str, Any]) -> None:
        with self._lock:
            alert["_created_at"] = time.time()
            self._alerts.append(alert)
            # Keep max 50 alerts
            self._alerts = self._alerts[-50:]

    def get_alerts(self, since_unix: float | None = None) -> list[dict[str, Any]]:
        cutoff = since_unix or (time.time() - 300)  # last 5 min by default
        with self._lock:
            return [
                {k: v for k, v in a.items() if not k.startswith("_")}
                for a in self._alerts
                if a.get("_created_at", 0) >= cutoff
            ]

    # ── Health ────────────────────────────────────────────────────────────────

    def set_health(self, component: str, status: str) -> None:
        with self._lock:
            self._health[component] = status

    def get_health(self) -> dict[str, str]:
        with self._lock:
            return dict(self._health)

    # ── Freshness ─────────────────────────────────────────────────────────────

    def freshness_status(self) -> str:
        """Return honest data freshness label based on last update time."""
        if self._mode == "demo":
            return STATUS_DEMO

        with self._lock:
            if self._last_firms_update is None:
                return STATUS_OFFLINE

            age_minutes = (time.time() - self._last_firms_update) / 60

            if age_minutes <= _LIVE_THRESHOLD:
                return STATUS_LIVE
            elif age_minutes <= _STALE_THRESHOLD:
                return STATUS_DELAYED
            else:
                return STATUS_STALE

    def age_minutes(self) -> float | None:
        """Minutes since last successful FIRMS update, or None if never."""
        with self._lock:
            if self._last_firms_update is None:
                return None
            return (time.time() - self._last_firms_update) / 60

    def last_updated_iso(self) -> str | None:
        """ISO-8601 UTC timestamp of last FIRMS update, or None."""
        with self._lock:
            if self._last_firms_update is None:
                return None
            return datetime.fromtimestamp(
                self._last_firms_update, tz=timezone.utc
            ).isoformat()

    def mode(self) -> str:
        with self._lock:
            return self._mode

    # ── Village aggregation (derived) ─────────────────────────────────────────

    def fire_village_summary(self) -> list[dict[str, Any]]:
        """Aggregate fire records by village for the Live Monitoring list."""
        with self._lock:
            fires = list(self._fires)

        from collections import defaultdict
        groups: dict[str, list] = defaultdict(list)

        for f in fires:
            raw_village = f.get("village")
            # Normalize: treat None, empty, or Nominatim failure strings identically
            if not raw_village or raw_village.lower() in ("unavailable", "unknown", "unknown locality"):
                village = "Locality unavailable"
            else:
                village = raw_village
            groups[village].append(f)

        summaries = []
        for village, group_fires in groups.items():
            # Latest detection by data_age_minutes (smaller = more recent)
            sorted_fires = sorted(
                group_fires,
                key=lambda x: x.get("data_age_minutes") or float("inf"),
            )
            latest = sorted_fires[0]
            summaries.append({
                "village":       village,
                "mandal":        latest.get("mandal") or "",
                "district":      latest.get("district") or "",
                "state":         latest.get("state") or "",
                "fire_count":    len(group_fires),
                "latest_age_minutes": latest.get("data_age_minutes"),
                "latest_detected_at": latest.get("detected_at"),
                "confidence":    latest.get("confidence") or "nominal",
                "lat":           latest.get("lat"),
                "lng":           latest.get("lng"),
            })

        # Sort by fire count desc, then by age asc
        summaries.sort(
            key=lambda s: (-s["fire_count"], s.get("latest_age_minutes") or 9999)
        )
        return summaries


    # ── Pipeline stats ────────────────────────────────────────────────────────

    def set_pipeline_stats(self, stats: dict[str, Any]) -> None:
        """Update pipeline statistics after a refresh cycle."""
        with self._lock:
            self._pipeline_stats.update(stats)

    def get_pipeline_stats(self) -> dict[str, Any]:
        """Return a copy of the current pipeline statistics."""
        with self._lock:
            return dict(self._pipeline_stats)

    def set_latest_detection_iso(self, iso: str | None) -> None:
        with self._lock:
            self._pipeline_stats["latest_detection_iso"] = iso


# ── Singleton instance ────────────────────────────────────────────────────────

store = LiveStore()
