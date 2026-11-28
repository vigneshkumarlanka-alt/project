"""
Fire-Associated Smoke-Risk Estimation Service — FireSight AI
============================================================

PURPOSE
-------
Estimates fire-associated smoke-risk level, direction, and approximate
affected zone from available real-time data.

IMPORTANT SCIENTIFIC DISCLAIMER
---------------------------------
This module produces a fire-associated smoke-risk ESTIMATE.
It does NOT perform:
  - Atmospheric dispersion modeling (Gaussian plume, HYSPLIT, etc.)
  - Satellite smoke detection (MODIS AOD, VIIRS, etc.)
  - CPCB or government AQI measurement
  - Confirmed smoke detection of any kind

The output MUST always be labeled:
  "Fire-associated smoke-risk estimate — not confirmed smoke detection"

INPUTS (only real available data)
----------------------------------
  - fire_lat, fire_lng: FIRMS detection coordinates
  - frp: Fire Radiative Power in MW (if available)
  - confidence: FIRMS confidence level ('high'/'nominal'/'low')
  - wind_speed_kmh: wind speed at fire location (OpenWeather)
  - wind_direction_deg: wind direction in degrees (0=N, 90=E, 180=S, 270=W)
  - humidity_pct: relative humidity at fire location
  - precipitation_mm: rainfall at fire location
  - aqi_index: OpenWeather AQI index 1–5 (if available)
  - pm2_5: PM2.5 concentration μg/m³ (if available)

DIRECTIONAL PLUME MODEL
------------------------
Uses wind direction to estimate the downwind smoke-risk zone.

Conceptually:
  Fire → wind direction → estimated downwind smoke-risk zone

The zone center is offset from the fire in the downwind direction by
half the estimated radius. The zone radius depends on:
  - FRP (higher FRP → larger radius)
  - Wind speed (faster wind → larger dispersal but also dilution)
  - AQI (high existing AQI → elevated baseline risk)

Formula (documented for transparency — not scientifically validated):
  base_radius_km = FRP_factor + wind_factor
  FRP_factor: frp >= 100MW → 8km, >= 50MW → 6km, >= 15MW → 4km, else 2km
              If FRP unavailable: 2km (conservative default)
  wind_factor: wind >= 30 km/h → +2km, >= 15 km/h → +1km, else 0
  AQI_factor:  AQI >= 4 → +2km, AQI >= 3 → +1km, else 0
  Precipitation damping: precip >= 2mm → radius * 0.4

DISTANCE DECAY
--------------
Risk decreases with distance from the fire:
  d <= 0.5 * radius: VERY HIGH (near-source)
  d <= 1.0 * radius: HIGH (in zone)
  d <= 1.5 * radius: MEDIUM (transition zone)
  d > 1.5 * radius: LOW (peripheral)

This formula is heuristic and not observationally validated.

RISK LEVELS
-----------
  VERY HIGH: AQI >= 5 (Very Poor) AND FRP >= 50MW AND wind >= 15 km/h
  HIGH:      AQI >= 4 (Poor) OR (FRP >= 50MW AND wind >= 20 km/h AND humidity < 40%)
             OR (wind >= 20 km/h AND humidity < 50%)
  MEDIUM:    AQI >= 3 (Moderate) OR (FRP >= 15MW AND wind >= 10 km/h)
             OR (wind >= 10 km/h AND humidity < 70%)
  LOW:       All other conditions

LIMITATIONS
-----------
  1. Not an atmospheric dispersion simulation
  2. Terrain effects (valleys, ridges) are ignored
  3. Stability class and mixing height not considered
  4. FRP-to-smoke emission conversion not implemented
  5. Only current-time estimate; forecast requires wind forecast data
  6. AQI is OpenWeather's aggregated index, not CPCB measurement
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Any

logger = logging.getLogger("firesight.smoke_risk")

# ── Risk level thresholds ─────────────────────────────────────────────────────

FRP_VERY_HIGH = 100.0   # MW — extremely energetic fire
FRP_HIGH      = 50.0    # MW — very energetic fire
FRP_MEDIUM    = 15.0    # MW — significant fire

WIND_HIGH     = 30.0    # km/h — strong wind
WIND_MEDIUM   = 15.0    # km/h — moderate wind
WIND_LOW      = 10.0    # km/h — light wind

HUMIDITY_VERY_DRY = 30  # %
HUMIDITY_DRY      = 50  # %
HUMIDITY_MODERATE = 70  # %

PRECIP_DAMPING = 2.0    # mm — rainfall that suppresses smoke risk

# ── Compass to degrees (meteorological convention: direction FROM) ─────────────

_COMPASS_TO_DEG: dict[str, float] = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}

_DEG_TO_COMPASS_16: list[tuple[float, str]] = [
    (0.0, "N"), (22.5, "NNE"), (45.0, "NE"), (67.5, "ENE"),
    (90.0, "E"), (112.5, "ESE"), (135.0, "SE"), (157.5, "SSE"),
    (180.0, "S"), (202.5, "SSW"), (225.0, "SW"), (247.5, "WSW"),
    (270.0, "W"), (292.5, "WNW"), (315.0, "NW"), (337.5, "NNW"),
    (360.0, "N"),
]


def deg_to_compass(deg: float) -> str:
    """Convert degrees to 16-point compass label."""
    deg = deg % 360
    for threshold, label in _DEG_TO_COMPASS_16:
        if deg < threshold + 11.25:
            return label
    return "N"


def compass_to_deg(compass: str) -> Optional[float]:
    """Convert compass string to degrees. Returns None if unknown."""
    return _COMPASS_TO_DEG.get(str(compass).strip().upper())


def _downwind_direction(wind_from_deg: float) -> float:
    """
    Convert wind-from direction to downwind direction.

    Meteorological convention: wind_direction_deg is the direction FROM
    which wind blows. Smoke travels in the OPPOSITE direction (downwind).
    E.g., N wind (from north, 0°) → smoke goes south (180°).
    """
    return (wind_from_deg + 180.0) % 360.0


def _estimated_radius_km(
    frp: Optional[float],
    wind_kmh: Optional[float],
    aqi_index: Optional[int],
    humidity: Optional[float],
    precip: Optional[float],
) -> float:
    """
    Estimate smoke-risk zone radius in km.

    Formula (heuristic — not scientifically validated):
      base = FRP contribution (0–8 km) + wind contribution (0–2 km)
      + AQI burden (0–2 km)
      * precipitation damping (0.4× if raining)

    Documented for transparency. See module docstring.
    """
    # FRP contribution
    if frp is not None:
        if frp >= FRP_VERY_HIGH:
            frp_km = 8.0
        elif frp >= FRP_HIGH:
            frp_km = 6.0
        elif frp >= FRP_MEDIUM:
            frp_km = 4.0
        else:
            frp_km = 2.0
    else:
        frp_km = 2.0  # conservative default when FRP unknown

    # Wind contribution
    if wind_kmh is not None:
        if wind_kmh >= WIND_HIGH:
            wind_km = 2.0
        elif wind_kmh >= WIND_MEDIUM:
            wind_km = 1.0
        else:
            wind_km = 0.0
    else:
        wind_km = 0.0

    # AQI burden (existing pollution extends zone)
    if aqi_index is not None:
        if aqi_index >= 4:
            aqi_km = 2.0
        elif aqi_index >= 3:
            aqi_km = 1.0
        else:
            aqi_km = 0.0
    else:
        aqi_km = 0.0

    radius = frp_km + wind_km + aqi_km

    # Precipitation damping
    if precip is not None and precip >= PRECIP_DAMPING:
        radius *= 0.4

    # Humidity damping
    if humidity is not None and humidity > HUMIDITY_MODERATE:
        radius *= 0.7

    return round(max(0.5, radius), 1)


def _compute_risk_level(
    frp: Optional[float],
    wind_kmh: Optional[float],
    humidity: Optional[float],
    aqi_index: Optional[int],
    pm2_5: Optional[float],
    precip: Optional[float],
) -> str:
    """
    Compute smoke-risk level from available real inputs.

    Returns: "very_high" | "high" | "medium" | "low"

    Precipitation >= 2mm always returns "low" (rain suppresses smoke).
    """
    # Precipitation override
    if precip is not None and precip >= PRECIP_DAMPING:
        return "low"

    # VERY HIGH conditions (requires strong AQI AND fire intensity)
    very_high = (
        (aqi_index is not None and aqi_index >= 5) and
        (frp is not None and frp >= FRP_HIGH) and
        (wind_kmh is not None and wind_kmh >= WIND_MEDIUM)
    )
    if very_high:
        return "very_high"

    # HIGH conditions
    high = any([
        aqi_index is not None and aqi_index >= 4,
        (frp is not None and frp >= FRP_HIGH and
         wind_kmh is not None and wind_kmh >= 20 and
         (humidity is None or humidity < HUMIDITY_DRY)),
        (wind_kmh is not None and wind_kmh >= 20 and
         (humidity is None or humidity < HUMIDITY_DRY)),
        (pm2_5 is not None and pm2_5 >= 35.5),  # WHO 24h guideline exceeded
    ])
    if high:
        return "high"

    # MEDIUM conditions
    medium = any([
        aqi_index is not None and aqi_index >= 3,
        (frp is not None and frp >= FRP_MEDIUM and
         wind_kmh is not None and wind_kmh >= WIND_LOW),
        (wind_kmh is not None and wind_kmh >= WIND_LOW and
         (humidity is None or humidity < HUMIDITY_MODERATE)),
        (pm2_5 is not None and pm2_5 >= 12.0),  # WHO annual guideline exceeded
    ])
    if medium:
        return "medium"

    return "low"


def compute_smoke_risk(
    frp: Optional[float] = None,
    confidence: Optional[str] = None,
    wind_speed_kmh: Optional[float] = None,
    wind_direction_deg: Optional[float] = None,
    wind_direction_compass: Optional[str] = None,
    humidity_pct: Optional[float] = None,
    precipitation_mm: Optional[float] = None,
    aqi_index: Optional[int] = None,
    aqi_label: Optional[str] = None,
    pm2_5: Optional[float] = None,
    pm10: Optional[float] = None,
) -> dict[str, Any]:
    """
    Compute fire-associated smoke-risk estimate from available real inputs.

    Returns a dict matching the SmokeRiskAssessment schema fields, plus:
      - estimated_affected_radius_km: estimated zone radius
      - wind_direction_deg: numeric wind direction
      - plume_description: human-readable downwind description
      - contributing_factors: list of factors that drove the estimate
      - disclaimer: scientific caveat string

    NEVER fabricates data. If no inputs available, returns status=unavailable.
    """
    # Resolve wind direction
    wind_deg = wind_direction_deg
    wind_compass = wind_direction_compass
    if wind_deg is None and wind_compass:
        wind_deg = compass_to_deg(wind_compass)
    if wind_compass is None and wind_deg is not None:
        wind_compass = deg_to_compass(wind_deg)

    # Check if any data is available
    has_any_data = any(x is not None for x in [
        frp, wind_speed_kmh, wind_deg, humidity_pct, aqi_index, pm2_5
    ])

    if not has_any_data:
        return {
            "status": "unavailable",
            "reason": (
                "Neither AQI nor weather data is available at this fire location. "
                "Ensure OPENWEATHER_API_KEY is configured."
            ),
            "source": "none",
            "disclaimer": (
                "This is a fire-associated smoke-risk estimate and does not "
                "constitute confirmed smoke detection."
            ),
        }

    # Compute risk level
    risk_level = _compute_risk_level(
        frp=frp,
        wind_kmh=wind_speed_kmh,
        humidity=humidity_pct,
        aqi_index=aqi_index,
        pm2_5=pm2_5,
        precip=precipitation_mm,
    )

    # Compute estimated zone radius
    radius_km = _estimated_radius_km(
        frp=frp,
        wind_kmh=wind_speed_kmh,
        aqi_index=aqi_index,
        humidity=humidity_pct,
        precip=precipitation_mm,
    )

    # Compute downwind direction for plume
    downwind_deg = None
    downwind_compass = None
    plume_description = None

    if wind_deg is not None:
        downwind_deg = _downwind_direction(wind_deg)
        downwind_compass = deg_to_compass(downwind_deg)
        plume_description = (
            f"Estimated smoke-risk zone extends {downwind_compass} "
            f"(downwind from {wind_compass or 'fire'}) "
            f"up to ~{radius_km} km from fire."
        )
    else:
        plume_description = (
            f"Wind direction unavailable. Estimated circular smoke-risk zone "
            f"radius ~{radius_km} km."
        )

    # Build contributing factors (only from real available data)
    factors: list[str] = []

    if aqi_index is not None:
        factors.append(
            f"AQI {aqi_index} ({aqi_label or 'measured'}) at fire location "
            f"(OpenWeather Air Pollution API)"
        )
    if pm2_5 is not None:
        factors.append(f"PM2.5 {pm2_5:.1f} μg/m³ at fire location")
    if frp is not None:
        if frp >= FRP_VERY_HIGH:
            factors.append(f"Very high fire intensity ({frp:.1f} MW FRP)")
        elif frp >= FRP_HIGH:
            factors.append(f"High fire intensity ({frp:.1f} MW FRP)")
        elif frp >= FRP_MEDIUM:
            factors.append(f"Moderate fire intensity ({frp:.1f} MW FRP)")
        else:
            factors.append(f"Low fire intensity ({frp:.1f} MW FRP)")
    if wind_speed_kmh is not None:
        dir_str = f" from {wind_compass}" if wind_compass else ""
        factors.append(f"Wind {wind_speed_kmh:.0f} km/h{dir_str}")
    if humidity_pct is not None:
        if humidity_pct <= HUMIDITY_VERY_DRY:
            factors.append(f"Very low humidity ({humidity_pct:.0f}%) — dry conditions")
        elif humidity_pct <= HUMIDITY_DRY:
            factors.append(f"Low humidity ({humidity_pct:.0f}%)")
        elif humidity_pct <= HUMIDITY_MODERATE:
            factors.append(f"Moderate humidity ({humidity_pct:.0f}%)")
        else:
            factors.append(f"High humidity ({humidity_pct:.0f}%) — partially suppresses risk")
    if precipitation_mm is not None and precipitation_mm >= PRECIP_DAMPING:
        factors.append(f"Precipitation {precipitation_mm:.1f} mm — suppresses smoke risk")

    # Determine source
    if aqi_index is not None:
        source = "openweather_aqi"
    elif wind_speed_kmh is not None or wind_deg is not None:
        source = "weather_proxy"
    else:
        source = "frp_proxy"

    return {
        "status": "available",
        "risk_level": risk_level,
        "wind_direction": wind_compass,
        "wind_direction_deg": wind_deg,
        "wind_speed_kmh": wind_speed_kmh,
        "estimated_affected_radius_km": radius_km,
        "smoke_extent_km": radius_km,  # backward compat
        "plume_description": plume_description,
        "contributing_factors": factors,
        "aqi_index": aqi_index,
        "aqi_label": aqi_label,
        "pm2_5": pm2_5,
        "pm10": pm10,
        "source": source,
        "disclaimer": (
            "This is a fire-associated smoke-risk estimate and does not "
            "constitute confirmed smoke detection. The directional plume is "
            "approximated from wind direction only — not atmospheric modeling."
        ),
    }


def compute_evidence_score(
    confidence: Optional[str] = None,
    frp: Optional[float] = None,
    nearby_count: int = 0,
    forest_qualified: Optional[bool] = None,
    weather_available: bool = False,
    independent_validation: str = "unavailable",
    temperature_c: Optional[float] = None,
    humidity_pct: Optional[float] = None,
    wind_kmh: Optional[float] = None,
) -> dict[str, Any]:
    """
    Compute an AI-assisted evidence score for a FIRMS fire detection.

    IMPORTANT SCIENTIFIC CAVEAT
    ---------------------------
    This score is a TRANSPARENCY TOOL, not a scientifically validated
    fire probability. It reflects data availability and pattern
    consistency — NOT ground-truth fire confirmation.

    Scoring formula (each sub-score documented):
    --------------------------------------------
    firms_quality (0–25):
      high confidence     → 25
      nominal confidence  → 15
      low confidence      → 5

    frp_intensity (0–20):
      frp >= 100 MW  → 20
      frp >= 50 MW   → 15
      frp >= 15 MW   → 10
      frp < 15 MW    → 5
      frp unavailable → 0

    temporal (0–20):
      >= 5 nearby detections → 20
      >= 3 nearby            → 15
      >= 1 nearby            → 10
      0 nearby               → 0

    spatial (0–15):
      forest_qualified = True  → 15
      forest_qualified = False → 0 (not a deduction, just no support)
      forest_qualified = None  → 5 (unknown)

    environmental (0–10):
      weather available and (temp > 30°C OR humidity < 50% OR wind > 15 km/h)
        → 10 (conditions consistent with fire risk)
      weather available but conditions don't support → 3
      weather unavailable → 0

    independent (0–10):
      matched       → 10
      contradicted  → 0
      unavailable   → 0  (always 0 in current implementation)

    Confidence labels:
      score >= 70 → HIGH
      score >= 40 → MEDIUM
      score  < 40 → LOW
    """
    # 1. FIRMS quality
    if confidence == "high":
        firms_q = 25
    elif confidence == "nominal":
        firms_q = 15
    elif confidence == "low":
        firms_q = 5
    else:
        firms_q = 0

    # 2. FRP intensity
    if frp is not None:
        if frp >= 100.0:
            frp_s = 20
        elif frp >= 50.0:
            frp_s = 15
        elif frp >= 15.0:
            frp_s = 10
        else:
            frp_s = 5
    else:
        frp_s = 0

    # 3. Temporal persistence
    if nearby_count >= 5:
        temporal_s = 20
    elif nearby_count >= 3:
        temporal_s = 15
    elif nearby_count >= 1:
        temporal_s = 10
    else:
        temporal_s = 0

    # 4. Spatial consistency (forest GIS)
    if forest_qualified is True:
        spatial_s = 15
    elif forest_qualified is None:
        spatial_s = 5
    else:
        spatial_s = 0

    # 5. Environmental consistency (weather)
    if weather_available and (
        temperature_c is not None and temperature_c >= 30.0 or
        humidity_pct is not None and humidity_pct < 50.0 or
        wind_kmh is not None and wind_kmh >= 15.0
    ):
        env_s = 10
    elif weather_available:
        env_s = 3
    else:
        env_s = 0

    # 6. Independent validation
    if independent_validation == "matched":
        indep_s = 10
    else:
        indep_s = 0  # unavailable or contradicted

    total = firms_q + frp_s + temporal_s + spatial_s + env_s + indep_s
    total = max(0, min(100, total))

    if total >= 70:
        confidence_label = "HIGH"
    elif total >= 40:
        confidence_label = "MEDIUM"
    else:
        confidence_label = "LOW"

    return {
        "score": total,
        "confidence_label": confidence_label,
        "firms_quality": firms_q,
        "frp_intensity": frp_s,
        "temporal": temporal_s,
        "spatial": spatial_s,
        "environmental": env_s,
        "independent": indep_s,
        "weights_note": (
            "Weights are heuristic and not scientifically validated. "
            "Score reflects data availability, not fire probability."
        ),
    }


def compute_community_exposure(
    fire_lat: float,
    fire_lng: float,
    smoke_radius_km: float,
    wind_direction_deg: Optional[float],
    shelters: list[dict],
    max_locations: int = 8,
) -> dict[str, Any]:
    """
    Identify potentially affected nearby locations within the smoke-risk zone.

    Uses reference shelter/community locations as proxy for nearby settlements.
    NOT authoritative population exposure data.

    Plume geometry: if wind_direction_deg is available, locations within
    ±60° of the downwind direction are considered 'in_plume'. All locations
    within smoke_radius_km are listed as potentially affected.

    Args:
        fire_lat, fire_lng: fire coordinates
        smoke_radius_km: estimated smoke-risk zone radius
        wind_direction_deg: meteorological wind direction (FROM direction)
        shelters: list of shelter dicts with id, name, lat, lng
        max_locations: maximum locations to return

    Returns dict matching CommunityExposure schema.
    """
    if not shelters:
        return {
            "status": "unavailable",
            "locations": [],
            "search_radius_km": smoke_radius_km,
            "note": "No reference location data available for exposure assessment.",
            "disclaimer": (
                "Potentially affected locations are identified by proximity to the "
                "estimated smoke-risk zone, not by confirmed population exposure."
            ),
        }

    downwind_deg = None
    if wind_direction_deg is not None:
        downwind_deg = _downwind_direction(wind_direction_deg)

    locations = []
    for shelter in shelters:
        s_lat = shelter.get("lat")
        s_lng = shelter.get("lng")
        if s_lat is None or s_lng is None:
            continue

        # Haversine distance
        dist_km = _haversine_km(fire_lat, fire_lng, s_lat, s_lng)

        # Direction from fire to shelter
        bearing = _bearing_deg(fire_lat, fire_lng, s_lat, s_lng)
        direction_compass = deg_to_compass(bearing)

        # Determine if in plume
        in_plume = False
        if downwind_deg is not None:
            angle_diff = abs(((bearing - downwind_deg) + 180) % 360 - 180)
            in_plume = angle_diff <= 60  # within ±60° of downwind axis

        # Determine smoke risk at this location (distance decay)
        if dist_km <= 0.5 * smoke_radius_km and in_plume:
            loc_smoke_risk = "high"
        elif dist_km <= smoke_radius_km and in_plume:
            loc_smoke_risk = "high"
        elif dist_km <= smoke_radius_km:
            loc_smoke_risk = "medium"
        elif dist_km <= 1.5 * smoke_radius_km:
            loc_smoke_risk = "low"
        else:
            continue  # outside zone

        locations.append({
            "name": shelter.get("name", f"Location {shelter.get('id', '')}"),
            "lat": s_lat,
            "lng": s_lng,
            "distance_km": round(dist_km, 2),
            "direction": direction_compass,
            "smoke_risk": loc_smoke_risk,
            "in_plume": in_plume,
            "note": "Potentially affected location — not confirmed exposure.",
        })

    # Sort by distance, prioritize in-plume locations
    locations.sort(key=lambda x: (not x["in_plume"], x["distance_km"]))
    locations = locations[:max_locations]

    if not locations:
        return {
            "status": "unavailable",
            "locations": [],
            "search_radius_km": smoke_radius_km,
            "note": "No reference locations found within estimated smoke-risk zone.",
            "disclaimer": (
                "Potentially affected locations are identified by proximity to the "
                "estimated smoke-risk zone, not by confirmed population exposure."
            ),
        }

    return {
        "status": "available",
        "locations": locations,
        "search_radius_km": round(smoke_radius_km * 1.5, 1),
        "note": (
            f"{len(locations)} reference location(s) within estimated smoke-risk zone. "
            "Based on reference shelter/community location data — not authoritative."
        ),
        "disclaimer": (
            "Potentially affected locations are identified by proximity to the "
            "estimated smoke-risk zone, not by confirmed population exposure."
        ),
    }


def build_intelligence_summary(
    fire: dict,
    risk: Optional[dict],
    smoke: Optional[dict],
    spread_risk: Optional[dict],
    weather: Optional[dict],
    aqi: Optional[dict],
    shelters: list,
    verification_status: Optional[str] = None,
) -> dict[str, Any]:
    """
    Generate a high-level intelligence summary from available real data.

    NEVER fabricates reasons. Each concern is derived from actual data.
    Returns a dict matching IntelligenceSummary schema.
    """
    concerns: list[str] = []
    data_gaps: list[str] = []
    notes: list[str] = []
    generated_from: list[str] = ["NASA FIRMS satellite thermal anomaly"]
    limitations: list[str] = [
        "This is decision-support intelligence only — not official emergency guidance.",
        "FIRMS detections are satellite thermal anomalies, not confirmed wildfires.",
    ]

    overall_risk = None

    # --- Fire detection quality ---
    confidence = fire.get("confidence")
    frp = fire.get("frp")
    if confidence == "high":
        concerns.append("High-confidence satellite thermal anomaly detected")
        generated_from.append("FIRMS confidence: high")
    elif confidence == "nominal":
        generated_from.append("FIRMS confidence: nominal")
    if frp is not None and frp >= 50:
        concerns.append(f"Elevated fire intensity detected ({frp:.1f} MW FRP)")
        generated_from.append(f"FIRMS FRP: {frp:.1f} MW")
    elif frp is not None and frp >= 15:
        concerns.append(f"Moderate fire intensity detected ({frp:.1f} MW FRP)")
        generated_from.append(f"FIRMS FRP: {frp:.1f} MW")

    # --- Risk assessment ---
    risk_level = risk.get("risk_level") if risk else None
    if risk_level == "high":
        concerns.append("Fire risk assessment: HIGH")
        overall_risk = "high"
        generated_from.append("Fire risk: real FIRMS + weather inputs")
        if risk.get("factors"):
            for f in risk["factors"][:3]:
                concerns.append(f"Risk driver: {f}")
    elif risk_level == "medium":
        overall_risk = "medium"
        generated_from.append("Fire risk: real FIRMS + weather inputs")

    # --- Smoke risk ---
    smoke_level = smoke.get("risk_level") if smoke else None
    if smoke and smoke.get("status") == "available":
        generated_from.append("Smoke risk: OpenWeather AQI/weather")
        if smoke_level in ("very_high", "high"):
            direction = smoke.get("wind_direction")
            if direction:
                concerns.append(
                    f"Fire-associated smoke-risk estimated HIGH in {direction} downwind direction"
                )
            else:
                concerns.append("Fire-associated smoke-risk estimated HIGH")
        if smoke.get("aqi_index") and smoke["aqi_index"] >= 4:
            concerns.append(
                f"AQI {smoke['aqi_index']} ({smoke.get('aqi_label', '')}) at fire location"
            )
    else:
        data_gaps.append("Smoke-risk estimate unavailable (AQI/weather data not retrieved)")

    # --- Weather context ---
    if weather:
        generated_from.append("Weather: OpenWeather current conditions")
        temp = weather.get("temperature_c")
        humidity = weather.get("humidity_pct")
        wind_kmh = weather.get("wind_speed_kmh")
        wind_dir = weather.get("wind_direction_compass")
        precip = weather.get("precipitation_mm")
        if temp is not None and temp >= 35:
            concerns.append(f"High temperature ({temp}°C) — elevated fire conditions")
        if humidity is not None and humidity <= 30:
            concerns.append(f"Very low humidity ({humidity}%) — dry conditions")
        elif humidity is not None and humidity <= 50:
            concerns.append(f"Low humidity ({humidity}%)")
        if wind_kmh is not None and wind_kmh >= 30:
            dir_str = f" from {wind_dir}" if wind_dir else ""
            concerns.append(f"Strong wind ({wind_kmh:.0f} km/h{dir_str}) — elevated spread risk")
        if precip is not None and precip >= 2:
            concerns.append(f"Rainfall present ({precip:.1f} mm) — partially mitigating")
    else:
        data_gaps.append("Weather data unavailable for this fire location")

    # --- Spread risk ---
    if spread_risk and spread_risk.get("available"):
        zone_count = spread_risk.get("zone_count", 0)
        region = spread_risk.get("region", "")
        if zone_count and zone_count > 0:
            concerns.append(
                f"Attention-ConvLSTM model predicts {zone_count} spread zone(s) "
                f"in {region} region"
            )
            generated_from.append(f"Spread: AttentionConvLSTM_L3 ({region})")
        limitations.append(
            "Attention-ConvLSTM spread prediction is regional, not per-fire. "
            "Weather/AQI are NOT inputs to the ML model."
        )
    else:
        data_gaps.append(
            "ML spread prediction unavailable (fire outside modeled regions or "
            "insufficient history)"
        )

    # --- AQI ---
    if aqi and aqi.get("status") == "available":
        generated_from.append("AQI: OpenWeather Air Pollution API")

    # --- Shelters ---
    if shelters:
        nearest = shelters[0]
        dist = nearest.get("distance_km")
        name = nearest.get("name", "reference shelter")
        if dist is not None:
            notes.append(
                f"Nearest reference shelter ({name}) is {dist:.1f} km "
                f"straight-line distance. Use OSRM route for road estimate."
            )
        generated_from.append("Shelter: reference data")
    else:
        data_gaps.append("No reference shelters within 20 km of fire location")

    # --- Independent validation ---
    if verification_status == "supported":
        generated_from.append("Verification: supported by available evidence")
    else:
        data_gaps.append("Independent wildfire validation unavailable")
        limitations.append(
            "No independent ground-truth confirmation. FIRMS thermal anomaly ≠ confirmed wildfire."
        )

    notes.append(
        "Monitor nearby communities if smoke-risk is elevated in the downwind direction."
    )
    notes.append(
        "Always follow official government and emergency service guidance during fire events."
    )

    # Determine overall risk
    if overall_risk is None and concerns:
        overall_risk = "medium"

    return {
        "overall_risk_level": overall_risk,
        "primary_concerns": concerns[:10],
        "data_gaps": data_gaps,
        "decision_support_notes": notes,
        "generated_from": generated_from,
        "limitations": limitations,
    }


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def _bearing_deg(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Calculate forward bearing from (lat1,lng1) to (lat2,lng2) in degrees (0=N)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lng2 - lng1)
    x = math.sin(dlam) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    bearing = math.degrees(math.atan2(x, y))
    return (bearing + 360) % 360
