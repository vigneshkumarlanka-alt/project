from __future__ import annotations

"""
Reverse-geocoding service for FireSight AI.

Uses OpenStreetMap Nominatim to convert fire coordinates (lat, lng)
into human-readable geographic location data (village, district, state).

Rules followed:
- Nominatim Usage Policy: 1 request/second, proper User-Agent
- 24-hour in-memory cache to prevent redundant requests
- Never guesses — returns "unavailable" strings on any failure
- Cache key is rounded to 0.01° (≈1.1 km), appropriate for fire perimeters
"""

import asyncio
import logging
import time
from typing import Any

import httpx

logger = logging.getLogger("firesight.geocoding")

# ── Configuration ─────────────────────────────────────────────────────────────

NOMINATIM_URL  = "https://nominatim.openstreetmap.org/reverse"
USER_AGENT     = "FireSight-AI/1.0 (wildfire-monitoring-fyp; contact@firesight-ai.local)"
REQUEST_TIMEOUT = 10.0
CACHE_TTL_HOURS = 24
RATE_LIMIT_DELAY = 1.1  # seconds between requests (Nominatim policy: 1 req/s)

# ── Cache ─────────────────────────────────────────────────────────────────────

# { "lat_round,lng_round": {"result": {...}, "cached_at": float} }
_cache: dict[str, dict[str, Any]] = {}
_last_request_time: float = 0.0
_cache_lock = asyncio.Lock()


def _cache_key(lat: float, lng: float) -> str:
    """Round to 0.01° (≈1.1 km) for cache grouping."""
    return f"{round(lat, 2)},{round(lng, 2)}"


def _is_cache_valid(entry: dict[str, Any]) -> bool:
    return (time.time() - entry.get("cached_at", 0)) < CACHE_TTL_HOURS * 3600


def _empty_location() -> dict[str, str]:
    return {
        "village":  "unavailable",
        "mandal":   "unavailable",
        "district": "unavailable",
        "state":    "unavailable",
        "source":   "none",
    }


def _parse_nominatim_response(data: dict[str, Any]) -> dict[str, str]:
    """
    Extract village/mandal/district/state from Nominatim JSON.

    Nominatim returns an `address` dict with keys that vary by region.
    We try several fallback keys for each level.
    """
    address = data.get("address", {})

    # Village / Locality
    village = (
        address.get("village")
        or address.get("hamlet")
        or address.get("suburb")
        or address.get("neighbourhood")
        or address.get("locality")
        or address.get("town")
        or address.get("city_district")
        or "unavailable"
    )

    # Mandal / Tehsil / Block (India-specific administrative level)
    mandal = (
        address.get("county")           # sometimes used for tehsil
        or address.get("state_district")
        or address.get("municipality")
        or "unavailable"
    )

    # District
    district = (
        address.get("state_district")
        or address.get("county")
        or address.get("city")
        or "unavailable"
    )

    # State
    state = address.get("state", "unavailable")

    return {
        "village":  village,
        "mandal":   mandal,
        "district": district,
        "state":    state,
        "source":   "Nominatim/OSM",
    }


async def reverse_geocode(lat: float, lng: float) -> dict[str, str]:
    """
    Reverse-geocode a coordinate pair to village/mandal/district/state.

    Returns a dict with keys: village, mandal, district, state, source.
    All values are "unavailable" if the lookup fails — never guessed.

    Respects Nominatim's 1 req/s policy with a global async rate limiter.
    Uses a 24-hour cache keyed by 0.01° rounded coordinates.
    """
    global _last_request_time
    key = _cache_key(lat, lng)

    # Check cache first
    async with _cache_lock:
        cached = _cache.get(key)
        if cached and _is_cache_valid(cached):
            logger.debug("Geocode cache hit: %s", key)
            return cached["result"]

    # Rate limiting — enforce 1.1 s between Nominatim requests
    elapsed = time.time() - _last_request_time
    if elapsed < RATE_LIMIT_DELAY:
        await asyncio.sleep(RATE_LIMIT_DELAY - elapsed)

    try:
        async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}) as client:
            response = await client.get(
                NOMINATIM_URL,
                params={
                    "lat":    lat,
                    "lon":    lng,
                    "format": "json",
                    "zoom":   14,      # village level detail
                    "addressdetails": 1,
                },
                timeout=REQUEST_TIMEOUT,
            )
            _last_request_time = time.time()

            if response.status_code == 429:
                logger.warning("Nominatim rate limit hit for %s,%s", lat, lng)
                return _empty_location()

            if response.status_code != 200:
                logger.warning(
                    "Nominatim returned %d for %s,%s", response.status_code, lat, lng
                )
                return _empty_location()

            data = response.json()
            result = _parse_nominatim_response(data)

    except httpx.TimeoutException:
        logger.warning("Nominatim timeout for %s,%s", lat, lng)
        _last_request_time = time.time()
        return _empty_location()
    except Exception as exc:
        logger.error("Nominatim error for %s,%s: %s", lat, lng, exc)
        _last_request_time = time.time()
        return _empty_location()

    # Store in cache
    async with _cache_lock:
        _cache[key] = {"result": result, "cached_at": time.time()}

    logger.debug(
        "Geocoded %s,%s → village=%s district=%s state=%s",
        lat, lng, result["village"], result["district"], result["state"],
    )
    return result


async def batch_reverse_geocode(
    coords: list[tuple[float, float]],
    max_concurrent: int = 1,   # Nominatim: 1 req/s → no true concurrency
) -> list[dict[str, str]]:
    """Reverse-geocode a list of (lat, lng) pairs sequentially (rate-limited)."""
    results = []
    for lat, lng in coords:
        result = await reverse_geocode(lat, lng)
        results.append(result)
    return results


def geocoding_health() -> str:
    """Return 'ok' if cache has entries (meaning geocoding has worked), else 'unknown'."""
    return "ok" if _cache else "unknown"
