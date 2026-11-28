from __future__ import annotations

"""
Startup environment check for FireSight AI.

Logs API key presence as CONFIGURED / MISSING — NEVER logs actual values.
Called once from lifespan() at server startup.
"""

import logging
import os

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("firesight.startup")


def check_env() -> dict[str, str]:
    """
    Verify required environment variables are present.

    Returns a dict of {name: status} where status is "CONFIGURED" or "MISSING".
    Never logs or returns actual key values.
    """
    checks: dict[str, str] = {}

    # ── NASA FIRMS ────────────────────────────────────────────────────────────
    firms_key = os.getenv("FIRMS_MAP_KEY", "").strip()
    if firms_key and len(firms_key) == 32:
        checks["FIRMS_MAP_KEY"] = "CONFIGURED"
    elif firms_key:
        checks["FIRMS_MAP_KEY"] = "PRESENT_BUT_INVALID_LENGTH"
    else:
        checks["FIRMS_MAP_KEY"] = "MISSING"

    # ── OpenWeather ───────────────────────────────────────────────────────────
    weather_key = os.getenv("OPENWEATHER_API_KEY", "").strip()
    checks["OPENWEATHER_API_KEY"] = "CONFIGURED" if weather_key else "MISSING"

    # ── USE_MOCK_DATA ─────────────────────────────────────────────────────────
    use_mock = os.getenv("USE_MOCK_DATA", "true").strip().lower()
    checks["USE_MOCK_DATA"] = use_mock

    # ── Log results ───────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("FireSight AI — Environment Check")
    logger.info("=" * 60)
    logger.info("NASA FIRMS API key  : %s", checks["FIRMS_MAP_KEY"])
    logger.info("Weather API key     : %s", checks["OPENWEATHER_API_KEY"])
    logger.info("USE_MOCK_DATA       : %s", checks["USE_MOCK_DATA"])

    mode = "DEMO" if use_mock != "false" else "LIVE"
    logger.info("Data mode           : %s", mode)

    if use_mock != "false":
        logger.info(
            "  → Set USE_MOCK_DATA=false in backend/.env to enable LIVE mode."
        )
    elif checks["FIRMS_MAP_KEY"] != "CONFIGURED":
        logger.warning(
            "  → LIVE mode requested but FIRMS_MAP_KEY is %s. "
            "Live fire data will be UNAVAILABLE.",
            checks["FIRMS_MAP_KEY"],
        )
    else:
        logger.info("  → LIVE mode active. Backend will fetch from NASA FIRMS.")

    if checks["OPENWEATHER_API_KEY"] == "MISSING":
        logger.info(
            "  → OPENWEATHER_API_KEY not set. Weather data will be UNAVAILABLE."
        )

    logger.info("=" * 60)
    return checks
