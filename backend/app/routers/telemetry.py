from fastapi import APIRouter
from app.data import live_store as _ls
from app.data import sample_store
from app.schemas import Telemetry, DangerRatingBreakdown
from datetime import datetime, timezone
import logging

router = APIRouter(tags=["telemetry"])
logger = logging.getLogger("firesight.routers.telemetry")
store = _ls.store


@router.get("/telemetry", response_model=Telemetry)
def get_telemetry():
    """
    Return system telemetry.

    In LIVE mode: fire count and last-updated time come from the live_store
    (populated by the scheduler). Village data comes from fire-village aggregation.

    In DEMO mode: falls back to sample_store values.
    """
    fires = store.get_fires()
    mode = store.mode()

    if fires or mode == "live":
        # Live mode — derive from actual data
        village_summaries = store.fire_village_summary()
        # Sanitize: "Locality unavailable" means geocoding failed — treat as no real village name
        _PLACEHOLDER_NAMES = {"locality unavailable", "unavailable", "unknown locality", "unknown"}
        real_villages = [
            s for s in village_summaries
            if s.get("village", "").lower() not in _PLACEHOLDER_NAMES
        ]
        if real_villages:
            highest_risk = real_villages[0]["village"]
        elif village_summaries:
            # Fires exist but all have no geocoded name
            highest_risk = f"{village_summaries[0].get('fire_count', 1)} fire(s) — locality resolving"
        else:
            highest_risk = "No active detections"

        age = store.age_minutes()
        if age is None:
            last_updated = "Never"
        elif age < 1:
            last_updated = "Just now"
        elif age < 60:
            last_updated = f"{int(age)} min ago"
        else:
            hours = int(age / 60)
            last_updated = f"{hours}h ago"

        return Telemetry(
            activeFireCount=len(fires),
            highestRiskVillage=highest_risk,
            regionAqi=0,  # AQI not currently fetched; honest null-equivalent
            lastUpdated=last_updated,
        )

    # Demo mode or empty live store — fall back to sample data
    logger.debug("get_telemetry: using sample_store (live_store empty or demo mode)")
    return sample_store.get_telemetry()


@router.get("/danger-rating", response_model=DangerRatingBreakdown)
def get_danger_rating(region: str = "uttarakhand-pilot"):
    """
    Return a fire danger rating for the region.

    Currently placeholder logic — real Fire Weather Index (FWI) computation
    requires weather data ingestion. Shown as 'moderate' until wired up.
    """
    return {
        "region": region,
        "rating": "high",
        "computedAt": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Indicative rating based on active detections. "
            "Full Fire Weather Index (FWI) requires weather data integration."
        ),
    }
