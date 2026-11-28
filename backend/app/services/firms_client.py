from __future__ import annotations

"""
FIRMS active-fire data access layer for FireSight AI.

This module is the ONLY place in the backend that contacts NASA FIRMS.
Routers and audit scripts import from here — they never construct FIRMS
URLs or read the MAP_KEY directly.

API pattern (documented at https://firms.modaps.eosdis.nasa.gov/api/area/):
  GET /api/area/csv/{MAP_KEY}/{SOURCE}/{WEST,SOUTH,EAST,NORTH}/{DAY_RANGE}/{DATE}

Supported sensors:
  VIIRS_SNPP_SP   — VIIRS Suomi-NPP Standard Processing (archive, most complete)
  VIIRS_SNPP_NRT  — VIIRS S-NPP Near Real-Time (last ~7 days)
  MODIS_SP        — MODIS Standard Processing (archive, coarser 1 km)
  MODIS_NRT       — MODIS Near Real-Time

The Area API returns at most 5 days per request. For longer periods the
caller must iterate in 5-day windows (see fetch_firms_date_range()).
"""

import csv
import io
import logging
import os
import time
from datetime import date, timedelta
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("firesight.firms_client")

# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

FIRMS_BASE_URL = "https://firms.modaps.eosdis.nasa.gov"
FIRMS_MAP_KEY: str = os.getenv("FIRMS_MAP_KEY", "").strip()

# Default sensor for archive queries (Standard Processing = quality-controlled)
DEFAULT_SOURCE = "VIIRS_SNPP_SP"

# FIRMS limits each area request to ≤5 days
MAX_DAYS_PER_REQUEST = 5

# HTTP client settings
REQUEST_TIMEOUT_SECONDS = 60.0
RATE_LIMIT_DELAY_SECONDS = 1.0   # polite gap between requests to FIRMS

# Required VIIRS SP CSV columns — used for validation
VIIRS_REQUIRED_COLUMNS = {
    "latitude", "longitude", "acq_date", "acq_time",
    "confidence", "frp", "bright_ti4",
}

# Confidence filter: only keep 'nominal' and 'high' for research use
ACCEPTED_CONFIDENCE = {"nominal", "high", "n", "h"}   # VIIRS uses full words; MODIS uses letters


# -------------------------------------------------------------------
# Credential check (non-raising; callers check this before querying)
# -------------------------------------------------------------------

def is_configured() -> bool:
    """Return True only when FIRMS_MAP_KEY is present in the environment."""
    return bool(FIRMS_MAP_KEY) and len(FIRMS_MAP_KEY) == 32


def configuration_status() -> dict[str, Any]:
    """Machine-readable credential status for health checks and audit scripts."""
    return {
        "firms_key_present": bool(FIRMS_MAP_KEY),
        "firms_key_valid_length": len(FIRMS_MAP_KEY) == 32 if FIRMS_MAP_KEY else False,
        "configured": is_configured(),
        "missing_action": (
            None if is_configured()
            else (
                "Set FIRMS_MAP_KEY in backend/.env — register free at "
                "https://firms.modaps.eosdis.nasa.gov/api/map_key/"
            )
        ),
    }


# -------------------------------------------------------------------
# Low-level HTTP fetch (single window ≤5 days)
# -------------------------------------------------------------------

async def _fetch_firms_window(
    client: httpx.AsyncClient,
    bbox: tuple[float, float, float, float],  # west, south, east, north
    start_date: date,
    day_range: int,
    source: str = DEFAULT_SOURCE,
) -> list[dict[str, str]]:
    """
    Fetch one ≤5-day window from the FIRMS Area API.

    Returns a list of raw CSV row dicts (string values, as returned by the
    API). Raises FirmsAuthError, FirmsApiError, or httpx exceptions.
    """
    if day_range < 1 or day_range > MAX_DAYS_PER_REQUEST:
        raise ValueError(f"day_range must be 1–{MAX_DAYS_PER_REQUEST}, got {day_range}")
    if not is_configured():
        raise FirmsAuthError(
            "FIRMS_MAP_KEY is not set or has wrong length. "
            "Register at https://firms.modaps.eosdis.nasa.gov/api/map_key/"
        )

    west, south, east, north = bbox
    area_str = f"{west},{south},{east},{north}"
    date_str = start_date.isoformat()

    url = (
        f"{FIRMS_BASE_URL}/api/area/csv/"
        f"{FIRMS_MAP_KEY}/{source}/{area_str}/{day_range}/{date_str}"
    )

    logger.debug(
        "FIRMS request: source=%s bbox=%s start=%s days=%d",
        source, area_str, date_str, day_range,
    )

    # The MAP_KEY must NOT appear in logs at INFO level
    response = await client.get(url, timeout=REQUEST_TIMEOUT_SECONDS)

    body = response.text.strip()

    # FIRMS returns 400 text body for invalid keys (not a JSON error)
    if body == "Invalid MAP_KEY.":
        raise FirmsAuthError("FIRMS rejected the MAP_KEY — check it is correct and active.")

    if response.status_code == 429:
        raise FirmsRateLimitError("FIRMS rate limit hit (5000 transactions / 10 min).")

    if response.status_code != 200:
        raise FirmsApiError(
            f"FIRMS returned HTTP {response.status_code} for "
            f"source={source} bbox={area_str} date={date_str}"
        )

    # Empty response (no fires in window) → FIRMS returns only the header row
    # or an empty body.  Both are valid — return empty list.
    if not body or body.startswith("<!"):
        logger.debug("FIRMS returned empty/HTML body — no detections in window.")
        return []

    rows = list(csv.DictReader(io.StringIO(body)))
    logger.debug("FIRMS returned %d raw rows for %s starting %s", len(rows), source, date_str)
    return rows


# -------------------------------------------------------------------
# Multi-window fetch (arbitrary date range)
# -------------------------------------------------------------------

async def fetch_firms_date_range(
    bbox: tuple[float, float, float, float],
    start: date,
    end: date,
    source: str = DEFAULT_SOURCE,
    min_confidence: str | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch all FIRMS detections in [start, end] for a bounding box.

    Automatically paginates in MAX_DAYS_PER_REQUEST-day windows. Applies
    confidence filtering and normalises key fields to Python types.

    Args:
        bbox:           (west, south, east, north) in decimal degrees.
        start:          First date (inclusive).
        end:            Last date (inclusive).
        source:         FIRMS sensor product (default VIIRS_SNPP_SP).
        min_confidence: If set, only keep rows at this confidence or higher.
                        Values: 'low', 'nominal', 'high'  (VIIRS SP words)
                        or 'l', 'n', 'h'  (MODIS single letters).
                        If None, all non-empty confidence values are kept.

    Returns:
        List of dicts with normalised fields:
          latitude (float), longitude (float), acq_date (date),
          acq_time (str), confidence (str), frp (float), source (str),
          plus all original CSV columns.

    Raises:
        FirmsAuthError      — key missing or rejected.
        FirmsApiError       — non-200 response.
        FirmsRateLimitError — 429.
    """
    if end < start:
        raise ValueError(f"end ({end}) must be >= start ({start})")

    all_rows: list[dict[str, Any]] = []
    current = start

    async with httpx.AsyncClient() as client:
        while current <= end:
            remaining = (end - current).days + 1
            window = min(remaining, MAX_DAYS_PER_REQUEST)

            raw_rows = await _fetch_firms_window(
                client, bbox, current, window, source
            )
            for row in raw_rows:
                parsed = _parse_and_validate_row(row, source)
                if parsed is None:
                    continue
                if min_confidence and not _meets_confidence(parsed["confidence"], min_confidence):
                    continue
                all_rows.append(parsed)

            current += timedelta(days=window)

            # Polite delay between paginated requests
            if current <= end:
                time.sleep(RATE_LIMIT_DELAY_SECONDS)

    logger.info(
        "FIRMS fetch complete: source=%s bbox=%s %s→%s — %d detections after filtering",
        source, bbox, start, end, len(all_rows),
    )
    return all_rows


# -------------------------------------------------------------------
# Row parsing / validation
# -------------------------------------------------------------------

def _parse_and_validate_row(row: dict[str, str], source: str) -> dict[str, Any] | None:
    """
    Parse a raw CSV row dict into typed Python values.

    Returns None and logs a warning for rows that cannot be parsed
    (e.g., missing columns, non-numeric lat/lng).
    """
    try:
        lat = float(row["latitude"])
        lng = float(row["longitude"])
        acq_date = date.fromisoformat(row["acq_date"])
        confidence = row.get("confidence", "").lower().strip()
        frp = float(row["frp"]) if row.get("frp") not in ("", None) else None
    except (KeyError, ValueError) as exc:
        logger.warning("Skipping malformed FIRMS row: %s — error: %s", row, exc)
        return None

    return {
        **row,                    # keep all original columns
        "latitude": lat,
        "longitude": lng,
        "acq_date": acq_date,
        "confidence": confidence,
        "frp": frp,
        "source": source,
    }


_CONFIDENCE_RANK = {"low": 0, "l": 0, "nominal": 1, "n": 1, "high": 2, "h": 2}


def _meets_confidence(confidence: str, minimum: str) -> bool:
    """Return True if confidence >= minimum in the 3-level ordering."""
    actual = _CONFIDENCE_RANK.get(confidence, -1)
    required = _CONFIDENCE_RANK.get(minimum.lower(), 0)
    return actual >= required


# -------------------------------------------------------------------
# Custom exceptions
# -------------------------------------------------------------------

class FirmsError(Exception):
    """Base class for FIRMS API errors."""


class FirmsAuthError(FirmsError):
    """MAP_KEY is missing, wrong length, or rejected by FIRMS."""


class FirmsApiError(FirmsError):
    """Unexpected HTTP status code from FIRMS."""


class FirmsRateLimitError(FirmsError):
    """FIRMS 429 — transaction limit exceeded."""
