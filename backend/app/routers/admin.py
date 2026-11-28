from fastapi import APIRouter, Depends
from app.security import require_refresh_key, rate_limit
from app.services import external_apis
from app.data import live_store as _ls
import logging

router = APIRouter(tags=["admin"])
logger = logging.getLogger("firesight.routers.admin")
store = _ls.store


@router.post("/refresh", dependencies=[Depends(require_refresh_key), Depends(rate_limit)])
def trigger_refresh():
    """
    Manually triggers a background data refresh from FIRMS/weather.

    Gated behind an API key (X-API-Key header) and a per-IP rate limit.
    The refresh runs asynchronously in a background thread — this endpoint
    returns immediately with the current store state.
    """
    from app.scheduler import trigger_refresh_sync

    if not external_apis.is_configured():
        return {
            "status": "demo_mode",
            "message": (
                "Running in DEMO mode — no real FIRMS fetch performed. "
                "Set USE_MOCK_DATA=false and add FIRMS_MAP_KEY to backend/.env "
                "to enable live data."
            ),
            "firms_configured": False,
            "fire_count": len(store.get_fires()),
        }

    try:
        trigger_refresh_sync()
        logger.info("Manual refresh triggered via POST /api/refresh")
        return {
            "status": "refresh_triggered",
            "message": (
                "Background refresh started. Fire data will update within 30–90 seconds "
                "depending on FIRMS response time and geocoding."
            ),
            "firms_configured": True,
            "weather_configured": bool(external_apis.OPENWEATHER_API_KEY),
            "current_fire_count": len(store.get_fires()),
            "current_freshness": store.freshness_status(),
            "last_updated": store.last_updated_iso(),
        }
    except Exception as exc:
        logger.error("Manual refresh failed: %s", exc)
        return {
            "status": "error",
            "message": f"Refresh failed: {exc}",
        }
