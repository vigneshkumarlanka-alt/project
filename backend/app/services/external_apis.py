from __future__ import annotations

"""External data-source boundary for FireSight AI.

This module is the ONLY place where real FIRMS/weather data is introduced.
Routers and Pydantic schemas never import from firms_client.py or call
external APIs directly — they call functions here.

Environment variables
---------------------
FIRMS_MAP_KEY       — 32-char key from https://firms.modaps.eosdis.nasa.gov/api/map_key/
USE_MOCK_DATA       — "true"  → DEMO MODE (safe default, no API key needed)
                      "false" → LIVE MODE (requires FIRMS_MAP_KEY)
OPENWEATHER_API_KEY — from https://openweathermap.org/api (free tier)
"""

import asyncio
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("firesight.external_apis")

# ── Configuration ─────────────────────────────────────────────────────────────

FIRMS_MAP_KEY       = os.getenv("FIRMS_MAP_KEY", "").strip()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "").strip()

_use_mock_raw = os.getenv("USE_MOCK_DATA", "true").strip().lower()
USE_MOCK_DATA: bool = _use_mock_raw != "false"

REAL_INGESTION_IMPLEMENTED = True

# Map NASA FIRMS confidence strings → our Pydantic Literal
_CONFIDENCE_MAP: dict[str, str] = {
    "high": "high", "h": "high",
    "nominal": "nominal", "n": "nominal",
    "low": "low", "l": "low",
}

# OpenWeather base URLs
OW_BASE     = "https://api.openweathermap.org/data/2.5/weather"
OW_AQI_BASE = "http://api.openweathermap.org/data/2.5/air_pollution"
OW_TIMEOUT  = 10.0

# AQI scale labels (OpenWeather AQI index 1–5)
_AQI_LABELS = {
    1: "Good",
    2: "Fair",
    3: "Moderate",
    4: "Poor",
    5: "Very Poor",
}

# ── Mode helpers ──────────────────────────────────────────────────────────────

def _effective_mock_mode() -> bool:
    """True only when USE_MOCK_DATA=true (DEMO mode).

    In LIVE mode (USE_MOCK_DATA=false) this always returns False,
    even if the FIRMS key is invalid. The caller will get a real
    FirmsAuthError and must handle it — never silently serve demo data.
    """
    return USE_MOCK_DATA


def is_configured() -> bool:
    """True only when live ingestion is both implemented and configured."""
    return REAL_INGESTION_IMPLEMENTED and bool(FIRMS_MAP_KEY) and not USE_MOCK_DATA


def status() -> dict[str, Any]:
    """Expose an honest, machine-readable ingestion status for health checks."""
    return {
        "mode":                       "live" if is_configured() else "demo",
        "firms_key_configured":       bool(FIRMS_MAP_KEY) and len(FIRMS_MAP_KEY) == 32,
        "openweather_key_configured": bool(OPENWEATHER_API_KEY),
        "use_mock_data":              USE_MOCK_DATA,
        "real_ingestion_implemented": REAL_INGESTION_IMPLEMENTED,
    }


# ── FIRMS — Active Fire Fetch ─────────────────────────────────────────────────

# ── Custom exceptions (declared early so fetch_active_fires can raise them) ──

class FirmsUnavailableError(Exception):
    """FIRMS data is unavailable — do NOT substitute demo data."""


class WeatherUnavailableError(Exception):
    """Weather could not be fetched (key missing, rate limit, network error)."""


async def fetch_active_fires(
    bbox: tuple[float, float, float, float],
    days: int = 1,
) -> list[dict[str, Any]]:
    """
    Return active-fire records for *bbox* covering the last *days* days.

    In DEMO mode (USE_MOCK_DATA=true): returns sample_store data labeled mode="demo".

    In LIVE mode (USE_MOCK_DATA=false): contacts NASA FIRMS and returns real records.
    Tries NRT sources first (update within hours), then SP archives.
    On complete FIRMS failure raises FirmsUnavailableError — NEVER substitutes
    demo data. The scheduler catches this, sets health=error, and the frontend
    shows "Live fire data unavailable."

    Returns:
        List of dicts with fields: id, lat, lng, confidence, detectedHoursAgo,
        frp, satellite, sensor, detected_at, source_mode.
    """
    if _effective_mock_mode():
        logger.debug("[FIRMS] DEMO mode — returning sample_store data")
        from app.data import sample_store
        return [{**f, "source_mode": "demo"} for f in sample_store.ACTIVE_FIRES]

    # ── Live mode ────────────────────────────────────────────────────────────
    if not FIRMS_MAP_KEY or len(FIRMS_MAP_KEY) != 32:
        raise FirmsUnavailableError(
            "FIRMS_MAP_KEY is missing or has incorrect length. "
            "Add a valid 32-character key to backend/.env"
        )

    logger.info("FIRMS API: CONFIGURED")
    logger.info("Weather API: CONFIGURED" if OPENWEATHER_API_KEY else "Weather API: NOT CONFIGURED")

    from app.services import firms_client

    # NRT sources update within a few hours — 2 days is plenty to catch recent fires.
    # SP sources take 1-3 days to process — 3 days minimum for those.
    # Keeping this small (2) dramatically reduces the initial startup fetch time.
    search_days = max(days, 2)
    today = date.today()
    start = today - timedelta(days=max(search_days - 1, 0))

    logger.info("[FIRMS] Fetch started — bbox=%s start=%s end=%s", bbox, start, today)

    raw_rows: list[dict] = []

    # Try NRT sources first (most recent data), then fall back to SP archive
    nrt_sources = ["VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "MODIS_NRT"]
    sp_sources  = ["VIIRS_SNPP_SP", "MODIS_SP"]

    # Track which source actually returned data (for source_product field)
    _source_used: list[str] = []

    try:
        # Attempt NRT first (data within a few hours)
        for source in nrt_sources:
            try:
                rows = await firms_client.fetch_firms_date_range(
                    bbox=bbox,
                    start=start,
                    end=today,
                    source=source,
                    min_confidence="nominal",
                )
                if rows:
                    logger.info(
                        "[FIRMS] NRT source %s returned %d rows", source, len(rows)
                    )
                    raw_rows.extend(rows)
                    _source_used.append(source)
                    break  # Got data — no need to try other NRT sources
            except firms_client.FirmsError:
                # FirmsRateLimitError, FirmsAuthError, FirmsApiError — all are fatal.
                # Re-raise so the outer handler converts them to FirmsUnavailableError.
                raise
            except Exception as src_exc:
                # Non-FIRMS errors (network glitch, timeout on one source) —
                # safe to try the next source.
                logger.warning("[FIRMS] Source %s failed: %s — trying next", source, src_exc)

        # If NRT gave nothing, try SP archive
        if not raw_rows:
            logger.info("[FIRMS] NRT sources returned 0 rows — trying SP archive")
            for source in sp_sources:
                try:
                    rows = await firms_client.fetch_firms_date_range(
                        bbox=bbox,
                        start=start,
                        end=today,
                        source=source,
                        min_confidence="nominal",
                    )
                    if rows:
                        logger.info(
                            "[FIRMS] SP source %s returned %d rows", source, len(rows)
                        )
                        raw_rows.extend(rows)
                        _source_used.append(source)
                        break
                except firms_client.FirmsError:
                    # Fatal FIRMS errors — re-raise to outer handler.
                    raise
                except Exception as src_exc:
                    logger.warning("[FIRMS] Source %s failed: %s — trying next", source, src_exc)

    except firms_client.FirmsRateLimitError as exc:
        logger.warning("[FIRMS] Rate limit hit: %s", exc)
        raise FirmsUnavailableError(f"FIRMS rate limit exceeded: {exc}") from exc
    except firms_client.FirmsError as exc:
        logger.error("[FIRMS] API error: %s", exc)
        raise FirmsUnavailableError(f"FIRMS API error: {exc}") from exc
    except Exception as exc:
        logger.error("[FIRMS] Unexpected error: %s", exc)
        raise FirmsUnavailableError(f"FIRMS fetch failed: {exc}") from exc

    now_utc = datetime.now(timezone.utc)
    fires: list[dict[str, Any]] = []

    for i, row in enumerate(raw_rows):
        lat = float(row["latitude"])
        lng = float(row["longitude"])
        acq_date: date = row["acq_date"]

        # Parse acquisition time (e.g. '1230' → hour=12, minute=30)
        acq_time_str = str(row.get("acq_time", "0000")).zfill(4)
        try:
            hour   = int(acq_time_str[:2])
            minute = int(acq_time_str[2:])
        except ValueError:
            hour, minute = 0, 0

        acq_dt = datetime(
            acq_date.year, acq_date.month, acq_date.day,
            hour, minute, tzinfo=timezone.utc,
        )
        detected_hours_ago  = round((now_utc - acq_dt).total_seconds() / 3600, 1)
        data_age_minutes    = round((now_utc - acq_dt).total_seconds() / 60, 1)

        raw_conf   = str(row.get("confidence", "nominal")).lower().strip()
        mapped_conf = _CONFIDENCE_MAP.get(raw_conf, "nominal")

        # Satellite / sensor
        # source_product is the raw FIRMS product key (e.g. "VIIRS_SNPP_NRT").
        # It is stored so the frontend can display the actual processing mode
        # instead of hardcoding "NASA FIRMS · Near Real-Time".
        source_product = row.get("source", "") or (_source_used[0] if _source_used else "")
        satellite = _infer_satellite(source_product, row)
        sensor    = _infer_sensor(source_product)

        # Stable ID: uses coordinate (3dp) + date + time — NOT positional index.
        # This ensures the same FIRMS detection has the same ID across repeated fetches,
        # which is critical for deduplication and hotspot-progression tracking.
        stable_id = (
            f"firms_{acq_date.isoformat()}_{acq_time_str}"
            f"_{round(lat, 3)}_{round(lng, 3)}"
        ).replace(".", "p")

        fires.append({
            "id":               stable_id,
            "lat":              lat,
            "lng":              lng,
            "confidence":       mapped_conf,
            "detectedHoursAgo": detected_hours_ago,
            "data_age_minutes": data_age_minutes,
            "frp":              row.get("frp"),           # already float or None
            "satellite":        satellite,
            "sensor":           sensor,
            "source_product":   source_product,          # raw FIRMS product key
            "detected_at":      acq_dt.isoformat(),
            "source_mode":      "live",
        })

    logger.info("fetch_active_fires: mapped %d FIRMS detections", len(fires))
    return fires


def _infer_satellite(source: str, row: dict) -> str:
    """Map FIRMS source product name to human-readable satellite name."""
    satellite_map = {
        "VIIRS_SNPP_SP":  "VIIRS Suomi-NPP (SP)",
        "VIIRS_SNPP_NRT": "VIIRS Suomi-NPP (NRT)",
        "VIIRS_NOAA20_NRT": "VIIRS NOAA-20 (NRT)",
        "MODIS_SP":       "MODIS (SP)",
        "MODIS_NRT":      "MODIS (NRT)",
    }
    if source in satellite_map:
        return satellite_map[source]
    # Try the satellite field in the CSV row directly
    return row.get("satellite", source or "Unknown")


def _infer_sensor(source: str) -> str:
    if "VIIRS" in source:
        return "VIIRS"
    if "MODIS" in source:
        return "MODIS"
    return "Unknown"


# ── OpenWeather — Current Weather ─────────────────────────────────────────────

async def fetch_weather(lat: float, lng: float) -> dict[str, Any]:
    """
    Fetch current weather for the given coordinates from OpenWeather API.

    Returns a dict with standardized fields:
        temperature_c, humidity_pct, wind_speed_kmh, wind_direction_deg,
        wind_direction_compass, precipitation_mm, condition, visibility_km,
        pressure_hpa, observed_at, source

    Raises WeatherUnavailableError if the key is missing or the request fails.
    """
    if not OPENWEATHER_API_KEY:
        raise WeatherUnavailableError(
            "OPENWEATHER_API_KEY is not configured. "
            "Add it to backend/.env to enable weather data."
        )

    params = {
        "lat":   lat,
        "lon":   lng,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric",
    }

    max_retries = 3
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    OW_BASE, params=params, timeout=OW_TIMEOUT
                )

            if response.status_code == 401:
                raise WeatherUnavailableError(
                    "OpenWeather API key is invalid (401). "
                    "Check OPENWEATHER_API_KEY in backend/.env"
                )
            if response.status_code == 429:
                raise WeatherUnavailableError(
                    "OpenWeather rate limit exceeded (429). "
                    "Wait before retrying."
                )
            if response.status_code == 403:
                raise WeatherUnavailableError(
                    "OpenWeather access forbidden (403). "
                    "Check your API plan."
                )
            if response.status_code != 200:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise WeatherUnavailableError(
                    f"OpenWeather returned HTTP {response.status_code}"
                )

            data = response.json()
            return _parse_openweather(data)

        except WeatherUnavailableError:
            raise
        except httpx.TimeoutException:
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                logger.warning("OpenWeather timeout (attempt %d/%d)", attempt + 1, max_retries)
                continue
            raise WeatherUnavailableError(
                f"OpenWeather request timed out after {max_retries} attempts"
            )
        except Exception as exc:
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                continue
            raise WeatherUnavailableError(f"OpenWeather network error: {exc}") from exc

    raise WeatherUnavailableError("OpenWeather fetch failed after all retries")


def _parse_openweather(data: dict[str, Any]) -> dict[str, Any]:
    """Parse OpenWeather 'current weather' JSON into our standard shape."""
    main     = data.get("main", {})
    wind     = data.get("wind", {})
    weather  = data.get("weather", [{}])[0]
    rain     = data.get("rain", {})
    clouds   = data.get("clouds", {})

    temp_c   = main.get("temp")
    humidity = main.get("humidity")

    wind_speed_ms  = wind.get("speed")
    wind_speed_kmh = round(wind_speed_ms * 3.6, 1) if wind_speed_ms is not None else None
    wind_deg       = wind.get("deg")
    wind_compass   = _degrees_to_compass(wind_deg) if wind_deg is not None else None

    precip_mm = rain.get("1h") or rain.get("3h") or 0.0
    condition = weather.get("description", "unknown").title()

    visibility_m  = data.get("visibility")
    visibility_km = round(visibility_m / 1000, 1) if visibility_m is not None else None
    pressure      = main.get("pressure")

    # Observation time
    dt_unix = data.get("dt")
    observed_at = (
        datetime.fromtimestamp(dt_unix, tz=timezone.utc).isoformat()
        if dt_unix else datetime.now(timezone.utc).isoformat()
    )

    return {
        "temperature_c":       round(temp_c, 1) if temp_c is not None else None,
        "humidity_pct":        humidity,
        "wind_speed_kmh":      wind_speed_kmh,
        "wind_direction_deg":  wind_deg,
        "wind_direction_compass": wind_compass,
        "precipitation_mm":    precip_mm,
        "condition":           condition,
        "visibility_km":       visibility_km,
        "pressure_hpa":        pressure,
        "cloud_cover_pct":     clouds.get("all"),
        "observed_at":         observed_at,
        "source":              "OpenWeather",
    }


def _degrees_to_compass(deg: float) -> str:
    """Convert wind direction degrees to 16-point compass label."""
    dirs = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"
    ]
    idx = round(deg / 22.5) % 16
    return dirs[idx]


# ── OpenWeather — Air Pollution / AQI ─────────────────────────────────────────

async def fetch_aqi(lat: float, lng: float) -> dict[str, Any]:
    """
    Fetch real AQI and pollutant data for the given coordinates from the
    OpenWeather Air Pollution API.

    Endpoint: GET /data/2.5/air_pollution?lat={lat}&lon={lon}&appid={key}

    Returns a dict with standardized fields:
        aqi_index       : int (1=Good, 2=Fair, 3=Moderate, 4=Poor, 5=Very Poor)
        aqi_label       : str  (human-readable label)
        pm2_5           : float | None  (μg/m³)
        pm10            : float | None  (μg/m³)
        co              : float | None  (μg/m³ — Carbon Monoxide)
        no2             : float | None  (μg/m³ — Nitrogen Dioxide)
        o3              : float | None  (μg/m³ — Ozone)
        so2             : float | None  (μg/m³ — Sulphur Dioxide)
        observed_at     : str   (ISO-8601 UTC)
        source          : str   ("OpenWeather Air Pollution API")

    Raises WeatherUnavailableError if:
      - OPENWEATHER_API_KEY is not configured
      - API returns non-200 (rate limit, auth error, network failure)
      - Response JSON is malformed

    IMPORTANT: This function NEVER returns fake/sample data.
    If it fails, it raises an exception — the caller must handle it and
    return status="unavailable" rather than fabricating an AQI value.
    """
    if not OPENWEATHER_API_KEY:
        raise WeatherUnavailableError(
            "OPENWEATHER_API_KEY is not configured. "
            "Add it to backend/.env to enable AQI data."
        )

    params = {
        "lat":   lat,
        "lon":   lng,
        "appid": OPENWEATHER_API_KEY,
    }

    max_retries = 3
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    OW_AQI_BASE, params=params, timeout=OW_TIMEOUT
                )

            if response.status_code == 401:
                raise WeatherUnavailableError(
                    "OpenWeather API key is invalid (401). "
                    "Check OPENWEATHER_API_KEY in backend/.env"
                )
            if response.status_code == 429:
                raise WeatherUnavailableError(
                    "OpenWeather rate limit exceeded (429). "
                    "Wait before retrying."
                )
            if response.status_code != 200:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise WeatherUnavailableError(
                    f"OpenWeather Air Pollution API returned HTTP {response.status_code}"
                )

            data = response.json()
            return _parse_aqi_response(data)

        except WeatherUnavailableError:
            raise
        except httpx.TimeoutException:
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                logger.warning("OpenWeather AQI timeout (attempt %d/%d)", attempt + 1, max_retries)
                continue
            raise WeatherUnavailableError(
                f"OpenWeather AQI request timed out after {max_retries} attempts"
            )
        except Exception as exc:
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                continue
            raise WeatherUnavailableError(f"OpenWeather AQI network error: {exc}") from exc

    raise WeatherUnavailableError("OpenWeather AQI fetch failed after all retries")


def _parse_aqi_response(data: dict[str, Any]) -> dict[str, Any]:
    """
    Parse OpenWeather Air Pollution API JSON response.

    Response shape:
        {
          "list": [
            {
              "main": {"aqi": 3},
              "components": {
                "pm2_5": 12.3, "pm10": 18.4,
                "co": 220.1, "no2": 8.7, "o3": 51.2, "so2": 2.1,
                "nh3": 1.4, "no": 0.8
              },
              "dt": 1694000000
            }
          ]
        }
    """
    try:
        entry     = data["list"][0]
        aqi_index = int(entry["main"]["aqi"])
        components = entry.get("components", {})
        dt_unix    = entry.get("dt")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise WeatherUnavailableError(
            f"OpenWeather AQI response has unexpected structure: {exc}"
        ) from exc

    aqi_label = _AQI_LABELS.get(aqi_index, f"Index {aqi_index}")

    observed_at = (
        datetime.fromtimestamp(dt_unix, tz=timezone.utc).isoformat()
        if dt_unix else datetime.now(timezone.utc).isoformat()
    )

    return {
        "aqi_index":   aqi_index,
        "aqi_label":   aqi_label,
        "pm2_5":       _safe_float(components.get("pm2_5")),
        "pm10":        _safe_float(components.get("pm10")),
        "co":          _safe_float(components.get("co")),
        "no2":         _safe_float(components.get("no2")),
        "o3":          _safe_float(components.get("o3")),
        "so2":         _safe_float(components.get("so2")),
        "nh3":         _safe_float(components.get("nh3")),
        "observed_at": observed_at,
        "source":      "OpenWeather Air Pollution API",
        # latitude/longitude included for provenance verification
        # (callers can assert these match the fire coordinates)
    }


def _safe_float(val: Any) -> float | None:
    """Return a rounded float or None for pollutant values."""
    try:
        return round(float(val), 2) if val is not None else None
    except (TypeError, ValueError):
        return None
