"""
Environmental Cause-Context Analysis Service — FireSight AI 2.0
================================================================

PURPOSE
-------
Analyzes available environmental data to describe conditions that may have
contributed to fire risk or spread. This is NOT causal inference — we cannot
determine from satellite detections and weather data what actually ignited
a fire.

CRITICAL SCIENTIFIC CONSTRAINTS
---------------------------------
1. This module NEVER assigns an actual fire cause.
2. The actual_cause field is always "UNKNOWN" unless an authoritative
   investigation record is integrated. This is intentional.
3. Environmental conditions explain RISK — not confirmed ignition sources.
4. "Proximity to roads" or "proximity to agricultural land" suggests
   possible human activity context, NOT confirmed arson or negligence.
5. All weather values must come from real API data — never invented.
6. Historical weather reconstruction is NOT available; this analysis uses
   current/recent weather as available context, with clear labeling.

INPUTS (all optional — only real available data used)
------------------------------------------------------
  fire dict:      FIRMS detection with enriched fields
  weather dict:   OpenWeather current conditions at fire coordinates
  aqi dict:       OpenWeather AQI at fire coordinates
  forest_context: Result from verification._build_forest_context()

OUTPUTS
-------
  observed_conditions:   dict — what the data actually shows
  ignition_risk_factors: list — factors that may have increased ignition risk
  spread_risk_factors:   list — factors that may have increased spread risk
  possible_explanations: list — hypotheses with evidence and caveats
  alternative_explanations: list — other plausible scenarios
  missing_information:   list — data that would improve this analysis
  actual_cause:          str  — always "UNKNOWN" unless authoritative
  cause_determination:   str  — explanation of why cause is unknown
  analysis_limitations:  list — honest scientific limitations
  generated_from:        list — data sources used
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger("firesight.cause_context")

# ---------------------------------------------------------------------------
# Thresholds (documented for transparency — these are heuristic)
# ---------------------------------------------------------------------------

TEMP_HOT    = 35.0   # Celsius — hot and dry conditions
TEMP_WARM   = 28.0
HUMIDITY_VERY_DRY = 30  # % — very dry vegetation
HUMIDITY_DRY      = 50  # %
WIND_STRONG       = 30.0  # km/h — strong wind
WIND_MODERATE     = 15.0
PRECIP_SIGNIFICANT = 2.0  # mm — suppresses fire risk

FRP_HIGH   = 50.0  # MW — high-intensity fire
FRP_MEDIUM = 15.0  # MW — moderate fire


def _season_context(detected_at: Optional[str]) -> dict:
    """
    Return seasonal fire risk context from detection timestamp.

    Fire season in North India is typically March–June (pre-monsoon).
    This is contextual — not causal.
    """
    if not detected_at:
        return {
            "month": None,
            "season": "unknown",
            "seasonal_fire_risk": "unknown",
            "note": "Detection timestamp unavailable — seasonal context cannot be determined.",
        }

    try:
        dt = datetime.fromisoformat(detected_at.replace("Z", "+00:00"))
        month = dt.month
    except (ValueError, AttributeError):
        return {
            "month": None,
            "season": "unknown",
            "seasonal_fire_risk": "unknown",
            "note": "Could not parse detection timestamp.",
        }

    if month in (3, 4, 5, 6):
        season = "pre-monsoon (March–June)"
        risk = "elevated"
        note = (
            "Pre-monsoon (March–June) is the primary forest fire season in North India. "
            "Vegetation dryness, low humidity, and dry winds increase fire risk during this period."
        )
    elif month in (10, 11):
        season = "post-monsoon (October–November)"
        risk = "moderate"
        note = (
            "Post-monsoon months can see localized fires as agricultural residue is burned "
            "and dry conditions return after the monsoon."
        )
    elif month in (7, 8, 9):
        season = "monsoon (July–September)"
        risk = "low"
        note = (
            "Monsoon season typically suppresses forest fires due to high moisture. "
            "Detections during this period may indicate persistent or intense events, "
            "or industrial/agricultural sources."
        )
    else:
        season = "winter (December–February)"
        risk = "low-to-moderate"
        note = (
            "Winter fires are less common in forest areas but can occur in agricultural "
            "zones due to crop residue burning."
        )

    return {
        "month": month,
        "season": season,
        "seasonal_fire_risk": risk,
        "note": note,
    }


def _analyze_weather(weather: dict) -> dict:
    """
    Analyze weather conditions for fire risk contribution.
    Returns only real measured values — never invented.
    """
    if not weather:
        return {
            "available": False,
            "note": "Weather data unavailable at detection coordinates.",
        }

    result = {"available": True, "conditions": [], "ignition_factors": [], "spread_factors": []}

    temp_c = weather.get("temperature_c")
    humidity = weather.get("humidity_pct")
    wind_kmh = weather.get("wind_speed_kmh")
    wind_dir = weather.get("wind_direction_compass")
    precip = weather.get("precipitation_mm") or 0.0
    observed_at = weather.get("observed_at")

    if observed_at:
        result["observed_at"] = observed_at
        result["weather_note"] = (
            "Weather data reflects CURRENT conditions, not necessarily conditions "
            "at the time the fire started. Historical weather reconstruction is not available."
        )

    # Temperature
    if temp_c is not None:
        result["conditions"].append(f"Temperature: {temp_c:.1f}°C")
        if temp_c >= TEMP_HOT:
            result["ignition_factors"].append(
                f"High temperature ({temp_c:.1f}°C) — hot conditions increase vegetation flammability "
                "by reducing moisture content."
            )
        elif temp_c >= TEMP_WARM:
            result["ignition_factors"].append(
                f"Warm temperature ({temp_c:.1f}°C) — above-average warmth may reduce vegetation moisture."
            )

    # Humidity
    if humidity is not None:
        result["conditions"].append(f"Relative humidity: {humidity}%")
        if humidity <= HUMIDITY_VERY_DRY:
            result["ignition_factors"].append(
                f"Very low humidity ({humidity}%) — dry air significantly increases ignition risk "
                "and vegetation flammability."
            )
            result["spread_factors"].append(
                f"Very low humidity ({humidity}%) — dry conditions facilitate rapid fire spread."
            )
        elif humidity <= HUMIDITY_DRY:
            result["ignition_factors"].append(
                f"Low humidity ({humidity}%) — below-average humidity increases fire risk."
            )

    # Wind
    if wind_kmh is not None:
        wind_str = f"{wind_kmh:.1f} km/h"
        if wind_dir:
            wind_str += f" from {wind_dir}"
        result["conditions"].append(f"Wind: {wind_str}")
        if wind_kmh >= WIND_STRONG:
            result["spread_factors"].append(
                f"Strong wind ({wind_kmh:.1f} km/h) — high wind speeds accelerate fire spread "
                "and carry embers ahead of the fire front."
            )
            result["ignition_factors"].append(
                f"Strong wind ({wind_kmh:.1f} km/h) — wind increases oxygen supply to potential ignition sources."
            )
        elif wind_kmh >= WIND_MODERATE:
            result["spread_factors"].append(
                f"Moderate wind ({wind_kmh:.1f} km/h) — sufficient to spread fire if ignited."
            )

    # Precipitation
    if precip > 0:
        result["conditions"].append(f"Precipitation: {precip:.1f} mm")
        if precip >= PRECIP_SIGNIFICANT:
            result["ignition_factors"].append(
                f"Precipitation present ({precip:.1f} mm) — recent rain reduces immediate ignition risk. "
                "Note: this may be current rain, not fire-time conditions."
            )

    # Pressure and visibility (informational only)
    pressure = weather.get("pressure_hpa")
    if pressure:
        result["conditions"].append(f"Pressure: {pressure} hPa")
    condition_str = weather.get("condition")
    if condition_str:
        result["conditions"].append(f"Condition: {condition_str}")

    return result


def _analyze_frp(frp: Optional[float], confidence: Optional[str]) -> dict:
    """Analyze FRP and confidence for fire intensity context."""
    result = {}

    if frp is not None:
        result["frp_mw"] = frp
        if frp >= FRP_HIGH:
            result["intensity"] = "high"
            result["intensity_note"] = (
                f"High Fire Radiative Power ({frp:.1f} MW) indicates a high-intensity thermal event. "
                "High FRP is associated with greater fuel load or active combustion."
            )
        elif frp >= FRP_MEDIUM:
            result["intensity"] = "moderate"
            result["intensity_note"] = (
                f"Moderate Fire Radiative Power ({frp:.1f} MW) indicates a significant thermal event."
            )
        else:
            result["intensity"] = "low-to-moderate"
            result["intensity_note"] = (
                f"Fire Radiative Power ({frp:.1f} MW) indicates a lower-intensity event. "
                "May represent early-stage fire, agricultural burning, or industrial heat source."
            )
    else:
        result["frp_mw"] = None
        result["intensity"] = "unknown"
        result["intensity_note"] = "Fire Radiative Power (FRP) is not available for this detection."

    if confidence:
        result["confidence"] = confidence
        result["confidence_note"] = (
            f"FIRMS detection confidence: {confidence}. "
            "High confidence indicates a stronger satellite thermal anomaly signal."
        )

    return result


def _build_possible_explanations(
    forest_qualified: bool,
    weather_analysis: dict,
    season_ctx: dict,
    frp_analysis: dict,
    location: Optional[dict],
) -> list:
    """
    Build a list of possible ignition hypotheses.

    CRITICAL: These are HYPOTHESES, not confirmed causes.
    No individual or entity is accused. No confirmed cause is stated.
    """
    hypotheses = []

    # Natural ignition hypothesis (lightning, etc.)
    natural_evidence = []
    if season_ctx.get("seasonal_fire_risk") in ("elevated",):
        natural_evidence.append(f"fire season ({season_ctx.get('season', 'seasonal context')})")
    if frp_analysis.get("intensity") in ("high", "moderate"):
        natural_evidence.append(f"high FRP ({frp_analysis.get('frp_mw', 'N/A')} MW)")

    if natural_evidence:
        hypotheses.append({
            "category": "natural_ignition",
            "label": "Natural ignition (e.g., lightning, spontaneous combustion)",
            "evidence": natural_evidence,
            "caveat": (
                "Lightning data is not available in this system. "
                "This is a plausible hypothesis for forest fires during active seasons, "
                "not a confirmed cause."
            ),
            "status": "HYPOTHESIS — not confirmed",
        })

    # Human-activity hypothesis
    human_evidence = []
    if not forest_qualified:
        human_evidence.append(
            "detection did not match forest polygon (may indicate agricultural or non-forest area)"
        )
    if season_ctx.get("month") in (10, 11):
        human_evidence.append("post-monsoon period when agricultural burning is common")

    if human_evidence:
        hypotheses.append({
            "category": "human_related_activity",
            "label": "Human-related activity (e.g., agricultural burning, controlled burning)",
            "evidence": human_evidence,
            "caveat": (
                "Proximity to agricultural areas and seasonal patterns suggest possible "
                "human activity context. This does NOT establish arson, negligence, or "
                "any individual's responsibility. Agricultural burning is sometimes legal "
                "and regulated."
            ),
            "status": "HYPOTHESIS — not confirmed",
        })

    # Unknown cause — always present
    hypotheses.append({
        "category": "unknown",
        "label": "Unknown or undetermined cause",
        "evidence": ["No authoritative investigation record is available"],
        "caveat": (
            "Without ground-based investigation, the actual ignition source cannot be determined. "
            "This is the honest default when no investigation data exists."
        ),
        "status": "DEFAULT — actual cause requires investigation",
    })

    return hypotheses


def analyze_cause_context(
    fire: dict,
    weather: Optional[dict] = None,
    aqi: Optional[dict] = None,
    forest_context: Optional[dict] = None,
    location: Optional[dict] = None,
) -> dict:
    """
    Main entry point for environmental cause-context analysis.

    Parameters
    ----------
    fire : dict
        FIRMS fire detection record from live_store.
    weather : dict or None
        OpenWeather current conditions dict.
    aqi : dict or None
        OpenWeather AQI response dict.
    forest_context : dict or None
        Result from verification._build_forest_context().
    location : dict or None
        Reverse-geocoded location dict.

    Returns
    -------
    dict with:
        fire_id, observed_conditions, weather_analysis, frp_analysis,
        season_context, ignition_risk_factors, spread_risk_factors,
        possible_explanations, alternative_explanations,
        missing_information, actual_cause, cause_determination,
        analysis_limitations, generated_from, analyzed_at
    """
    fire_id = fire.get("id", "unknown")
    detected_at = fire.get("detected_at")

    # Derive components
    season_ctx = _season_context(detected_at)
    wx = weather or fire.get("weather") or {}
    weather_analysis = _analyze_weather(wx)
    frp_analysis = _analyze_frp(fire.get("frp"), fire.get("confidence"))

    forest_qualified = (
        forest_context.get("qualified") is True if forest_context else None
    )

    # Aggregate risk factors
    ignition_factors = []
    spread_factors = []

    if weather_analysis.get("available"):
        ignition_factors.extend(weather_analysis.get("ignition_factors", []))
        spread_factors.extend(weather_analysis.get("spread_factors", []))

    if season_ctx.get("seasonal_fire_risk") in ("elevated",):
        ignition_factors.append(
            f"Seasonal context: {season_ctx['season']} — a period of elevated fire risk in North India."
        )

    if frp_analysis.get("intensity") in ("high",):
        spread_factors.append(
            f"High fire intensity (FRP {frp_analysis.get('frp_mw', 'N/A')} MW) — "
            "suggests active, potentially spreading fire."
        )

    if forest_qualified is True:
        ignition_factors.append(
            "Location within approximate forest polygon — forest vegetation is a fuel source."
        )

    # AQI context
    aqi_section = {}
    if aqi and aqi.get("status") == "available":
        aqi_index = aqi.get("aqi_index")
        aqi_label = aqi.get("aqi_label", "")
        if aqi_index is not None:
            aqi_section = {
                "aqi_index": aqi_index,
                "aqi_label": aqi_label,
                "note": (
                    f"AQI {aqi_index} ({aqi_label}) at fire location. "
                    "Elevated AQI may indicate existing air quality degradation "
                    "from fires, traffic, or industrial sources in the region."
                ),
            }

    # Possible explanations (hypotheses)
    possible_explanations = _build_possible_explanations(
        forest_qualified=forest_qualified or False,
        weather_analysis=weather_analysis,
        season_ctx=season_ctx,
        frp_analysis=frp_analysis,
        location=location,
    )

    # Alternative explanations
    alternative_explanations = [
        {
            "scenario": "Non-wildfire thermal anomaly",
            "description": (
                "FIRMS detections can represent industrial heat sources, "
                "waste burning, gas flares, or other high-temperature events "
                "that are not wildfires. Forest GIS filtering reduces but "
                "does not eliminate this possibility."
            ),
        },
        {
            "scenario": "Agricultural burning",
            "description": (
                "Crop residue burning, field clearing, and orchard management "
                "fires can produce FIRMS detections. These are common in "
                "agricultural zones adjacent to forest areas."
            ),
        },
    ]

    # Missing information
    missing_information = []
    if not wx:
        missing_information.append(
            "Weather data unavailable — cannot assess temperature, humidity, or wind conditions."
        )
    if not aqi or aqi.get("status") != "available":
        missing_information.append("AQI data unavailable — cannot assess air quality context.")
    if not detected_at:
        missing_information.append("Detection timestamp unavailable — seasonal context is limited.")
    missing_information.append(
        "Historical weather at fire-ignition time — current weather may differ from conditions when fire started."
    )
    missing_information.append(
        "Lightning strike data — would help assess natural ignition likelihood."
    )
    missing_information.append(
        "Ground-based investigation — the only reliable way to determine actual cause."
    )

    # Analysis limitations
    analysis_limitations = [
        "Environmental conditions explain RISK — they do not establish actual cause.",
        "Current weather data may not reflect conditions at ignition time.",
        "Forest GIS layer is a development approximation, not authoritative FSI data.",
        "Lightning, soil moisture, and drought indices are not available in this system.",
        "Proximity to infrastructure (roads, agriculture) is contextual, not causal evidence.",
        "No individual or entity can be held responsible based on this analysis alone.",
        "This analysis uses heuristic thresholds — not a validated causal inference model.",
    ]

    # Data sources used
    generated_from = ["NASA FIRMS satellite detection"]
    if wx:
        generated_from.append("OpenWeather current conditions")
    if aqi and aqi.get("status") == "available":
        generated_from.append("OpenWeather Air Pollution API")
    if forest_context and forest_context.get("qualified") is not None:
        generated_from.append("FireSight Forest GIS spatial filter (development_approximation)")
    if detected_at:
        generated_from.append("Detection timestamp (seasonal context)")

    # Observed conditions summary
    observed_conditions = {
        "fire_id": fire_id,
        "latitude": fire.get("lat"),
        "longitude": fire.get("lng"),
        "frp_mw": fire.get("frp"),
        "satellite_confidence": fire.get("confidence"),
        "detected_at": detected_at,
        "location": location or {},
        "weather": {
            "conditions": weather_analysis.get("conditions", []),
            "observed_at": weather_analysis.get("observed_at"),
            "data_note": weather_analysis.get("weather_note"),
        } if weather_analysis.get("available") else {"available": False},
        "aqi": aqi_section,
        "forest": {
            "status": forest_context.get("status") if forest_context else "unknown",
            "forest_class": forest_context.get("forest_class") if forest_context else None,
        },
        "season": {
            "season": season_ctx.get("season"),
            "seasonal_fire_risk": season_ctx.get("seasonal_fire_risk"),
            "note": season_ctx.get("note"),
        },
    }

    return {
        "fire_id": fire_id,
        "observed_conditions": observed_conditions,
        "weather_analysis": weather_analysis,
        "frp_analysis": frp_analysis,
        "season_context": season_ctx,
        "ignition_risk_factors": ignition_factors,
        "spread_risk_factors": spread_factors,
        "possible_explanations": possible_explanations,
        "alternative_explanations": alternative_explanations,
        "missing_information": missing_information,
        "actual_cause": "UNKNOWN",
        "cause_determination": (
            "The actual ignition cause of this fire event is UNKNOWN. "
            "Environmental conditions described here may have influenced fire risk, "
            "but cannot establish what actually ignited the fire. "
            "Cause determination requires an authoritative ground-based investigation."
        ),
        "cause_not_established": True,
        "analysis_limitations": analysis_limitations,
        "generated_from": generated_from,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "environmental_risk_context",
        "disclaimer": (
            "This analysis describes environmental conditions that may have contributed "
            "to fire risk. It does not establish the actual cause of this fire event. "
            "All possible explanations are hypotheses, not confirmed causes."
        ),
    }
