from __future__ import annotations

"""
Fire Risk Calculator for FireSight AI.

Computes a fire risk assessment (LOW / MEDIUM / HIGH / unavailable)
from the real available inputs attached to a fire record.

Design rules:
  - Only uses inputs that are actually present on the fire dict
  - Never fabricates risk — if <2 real inputs are available, returns "unavailable"
  - Only shows factors that actually contributed to the assessment
  - Thresholds are intentionally conservative (not alarmist)
  - Returns a structured explanation so the UI can show WHY the risk level was set
"""

import logging
from typing import Any

logger = logging.getLogger("firesight.risk_calculator")

# ── Thresholds ────────────────────────────────────────────────────────────────

# FRP (Fire Radiative Power) thresholds in MW
FRP_HIGH    = 50.0    # > 50 MW → very energetic fire
FRP_MEDIUM  = 15.0    # 15–50 MW → significant fire

# Age thresholds in minutes
AGE_RECENT   = 60     # < 1 hour → recent detection → higher risk
AGE_MODERATE = 360    # 1–6 hours → moderate recency

# Weather thresholds
TEMP_HIGH    = 35.0   # °C — hot and dry conditions
TEMP_MEDIUM  = 28.0
HUMIDITY_LOW  = 30    # % — very dry
HUMIDITY_MED  = 50    # %
WIND_HIGH    = 30.0   # km/h — strong wind
WIND_MEDIUM  = 15.0   # km/h
PRECIP_SAFE  = 5.0    # mm/h — rain reduces risk


def calculate_fire_risk(
    fire: dict[str, Any],
    nearby_count: int = 0,
) -> dict[str, Any]:
    """
    Calculate fire risk level from available real inputs.

    Parameters
    ----------
    fire : dict
        An enriched fire record from the live store.
        Expected keys (all optional): confidence, frp, data_age_minutes,
        weather (nested dict with temperature_c, humidity_pct, wind_speed_kmh,
        precipitation_mm, wind_direction_compass).
    nearby_count : int
        Number of other forest fire detections within 10 km of this fire.
        Higher count → higher risk.

    Returns
    -------
    dict with keys:
        risk_level       : "high" | "medium" | "low" | "unavailable"
        factors          : list[str]  — human-readable contributing factors
        mitigating       : list[str]  — human-readable mitigating factors
        score            : int        — internal score (0–100)
        inputs_used      : int        — how many real data points contributed
        explanation      : str        — one-sentence summary
        calculation_note : str        — disclaimer about the method
    """
    score = 0
    factors: list[str] = []         # risk-increasing factors
    mitigating: list[str] = []      # risk-decreasing factors
    inputs_used = 0

    weather = fire.get("weather") or {}

    # ── 1. FIRMS Confidence ──────────────────────────────────────────────────
    confidence = fire.get("confidence")
    if confidence == "high":
        score += 25
        factors.append("High-confidence satellite detection")
        inputs_used += 1
    elif confidence == "nominal":
        score += 10
        inputs_used += 1
    elif confidence == "low":
        score += 0
        inputs_used += 1

    # ── 2. Fire Radiative Power (FRP) ────────────────────────────────────────
    frp = fire.get("frp")
    if frp is not None:
        inputs_used += 1
        if frp >= FRP_HIGH:
            score += 30
            factors.append(f"High fire intensity ({frp:.1f} MW FRP)")
        elif frp >= FRP_MEDIUM:
            score += 15
            factors.append(f"Moderate fire intensity ({frp:.1f} MW FRP)")
        else:
            score += 5

    # ── 3. Detection Recency ─────────────────────────────────────────────────
    age_min = fire.get("data_age_minutes")
    if age_min is not None:
        inputs_used += 1
        if age_min < AGE_RECENT:
            score += 15
            factors.append(f"Very recent detection ({int(age_min)} min ago)")
        elif age_min < AGE_MODERATE:
            score += 8
            factors.append(f"Recent detection ({int(age_min / 60)} h ago)")
        # older than 6 h → no contribution

    # ── 4. Weather inputs ────────────────────────────────────────────────────
    temp_c = weather.get("temperature_c")
    if temp_c is not None:
        inputs_used += 1
        if temp_c >= TEMP_HIGH:
            score += 10
            factors.append(f"Hot conditions ({temp_c:.0f}°C)")
        elif temp_c >= TEMP_MEDIUM:
            score += 5

    humidity = weather.get("humidity_pct")
    if humidity is not None:
        inputs_used += 1
        if humidity <= HUMIDITY_LOW:
            score += 15
            factors.append(f"Very low humidity ({humidity}%)")
        elif humidity <= HUMIDITY_MED:
            score += 8
            factors.append(f"Low humidity ({humidity}%)")
        else:
            mitigating.append(f"Moderate humidity ({humidity}%)")

    wind_kmh = weather.get("wind_speed_kmh")
    wind_dir = weather.get("wind_direction_compass")
    if wind_kmh is not None:
        inputs_used += 1
        wind_str = f"{wind_kmh:.0f} km/h"
        if wind_dir:
            wind_str += f" {wind_dir}"
        if wind_kmh >= WIND_HIGH:
            score += 15
            factors.append(f"Strong wind ({wind_str})")
        elif wind_kmh >= WIND_MEDIUM:
            score += 8
            factors.append(f"Moderate wind ({wind_str})")

    precip = weather.get("precipitation_mm")
    if precip is not None:
        inputs_used += 1
        if precip >= PRECIP_SAFE:
            score -= 20
            mitigating.append(f"Rainfall present ({precip:.1f} mm)")
        elif precip > 0:
            mitigating.append(f"Light precipitation ({precip:.1f} mm)")

    # ── 5. Nearby detection density ──────────────────────────────────────────
    if nearby_count > 0:
        inputs_used += 1
        if nearby_count >= 3:
            score += 20
            factors.append(f"Multiple nearby detections ({nearby_count} hotspots in area)")
        elif nearby_count >= 1:
            score += 10
            factors.append(f"Adjacent fire detections ({nearby_count} nearby)")

    # ── Gate: require minimum real inputs ────────────────────────────────────
    if inputs_used < 2:
        return {
            "risk_level": "unavailable",
            "factors": [],
            "mitigating": [],
            "score": None,
            "inputs_used": inputs_used,
            "explanation": "Insufficient data for risk assessment.",
            "calculation_note": (
                "Risk assessment requires at least 2 real data inputs. "
                "Ensure FIRMS confidence, FRP, and weather data are available."
            ),
        }

    # ── Score → level ────────────────────────────────────────────────────────
    score = max(0, min(100, score))   # clamp to 0–100

    if score >= 60:
        risk_level = "high"
        explanation = "High risk based on detected fire intensity and environmental conditions."
    elif score >= 30:
        risk_level = "medium"
        explanation = "Moderate risk based on available detection and environmental data."
    else:
        risk_level = "low"
        explanation = "Lower risk based on available data, though monitoring continues."

    logger.debug(
        "Risk calculated: fire_id=%s score=%d level=%s inputs=%d",
        fire.get("id"), score, risk_level, inputs_used,
    )

    return {
        "risk_level": risk_level,
        "factors": factors,
        "mitigating": mitigating,
        "score": score,
        "inputs_used": inputs_used,
        "explanation": explanation,
        "calculation_note": (
            "Risk level is computed from satellite detection data and available "
            "weather readings. It is an automated estimate — not a verified "
            "assessment. Always follow official emergency guidance."
        ),
    }


def count_nearby_fires(fire: dict[str, Any], all_fires: list[dict[str, Any]], radius_km: float = 10.0) -> int:
    """Count how many other fires are within radius_km of this fire."""
    import math
    lat0 = fire.get("lat", 0)
    lng0 = fire.get("lng", 0)
    fid  = fire.get("id")
    count = 0
    for other in all_fires:
        if other.get("id") == fid:
            continue
        dlat = (other.get("lat", 0) - lat0) * 111.0
        dlng = (other.get("lng", 0) - lng0) * 111.0 * math.cos(math.radians(lat0))
        dist = math.sqrt(dlat ** 2 + dlng ** 2)
        if dist <= radius_km:
            count += 1
    return count
