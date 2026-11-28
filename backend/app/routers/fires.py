from __future__ import annotations

from fastapi import APIRouter, HTTPException
from app.data import sample_store, live_store as _ls
from app.schemas import (
    ActiveFire, PredictedSpreadZone, SmokeRiskZone, WeatherData,
    FireRiskAssessment, SmokeRiskAssessment, FireLocation, FireDataSources,
    SpreadRiskSection,
)
from typing import Optional
import logging

router = APIRouter(tags=["fires"])
logger = logging.getLogger("firesight.routers.fires")

store = _ls.store

# Uttarakhand pilot bounding box (west, south, east, north)
UTTARAKHAND_BBOX = (78.5, 28.5, 80.5, 30.5)
_SPREAD_HISTORY_DAYS = 3


# ── Fire list ─────────────────────────────────────────────────────────────────

@router.get("/fires", response_model=list[ActiveFire])
def list_active_fires():
    """
    Return active fire detections.

    In LIVE mode: returns enriched records from the live_store (populated by
    the background scheduler which calls NASA FIRMS). Returns an empty list
    while the first scheduler tick is still running — never substitutes demo data.

    In DEMO mode: returns clearly-labeled sample_store data.

    The response never mixes live and demo data — source_mode field indicates
    which is which.
    """
    fires = store.get_fires()
    mode = store.mode()

    if fires:
        logger.debug("Returning %d fires from live_store (mode=%s)", len(fires), mode)
        return fires

    if mode == "live":
        # Live mode but store is empty: scheduler tick hasn't run yet, or no fires detected.
        logger.info(
            "[FIRMS] Live store is empty — first refresh may still be running. "
            "Returning empty list (no demo substitution in LIVE mode)."
        )
        return []

    # DEMO mode and store empty — serve sample data labeled as demo
    logger.info("live_store empty in DEMO mode — returning sample_store data.")
    return [{**f, "source_mode": "demo"} for f in sample_store.ACTIVE_FIRES]


# ── Per-fire weather ──────────────────────────────────────────────────────────

@router.get("/fires/{fire_id}/weather", response_model=Optional[WeatherData])
def get_fire_weather(fire_id: str):
    """Return cached current weather for the fire location (exact fire coords)."""
    fire = store.get_fire_by_id(fire_id)
    if not fire:
        raise HTTPException(status_code=404, detail=f"Fire '{fire_id}' not found")

    weather = fire.get("weather")
    if not weather:
        return None  # 200 with null body — not a 404
    return weather


# ── Fire Risk Assessment ──────────────────────────────────────────────────────

@router.get("/fires/{fire_id}/risk", response_model=FireRiskAssessment)
def get_fire_risk(fire_id: str):
    """
    Return a fire risk assessment for the given hotspot.

    Risk is calculated from real available inputs only:
      - FIRMS confidence level
      - Fire Radiative Power (FRP)
      - Detection recency
      - Weather conditions (temperature, humidity, wind, precipitation)
        fetched at the EXACT fire coordinates by the scheduler
      - Nearby detection density within 10 km

    Returns risk_level="unavailable" if fewer than 2 real inputs are present.
    Never fabricates risk — only shows factors that actually contributed.

    In DEMO mode: returns a clearly-labeled illustrative assessment.
    """
    fire = store.get_fire_by_id(fire_id)
    if not fire:
        raise HTTPException(status_code=404, detail=f"Fire '{fire_id}' not found")

    is_demo = fire.get("source_mode") == "demo"

    if is_demo:
        return FireRiskAssessment(
            risk_level="high",
            factors=["High-confidence detection (illustrative)", "Dry conditions (illustrative)"],
            mitigating=[],
            score=65,
            inputs_used=2,
            explanation="Illustrative risk assessment — demo mode only.",
            calculation_note="This is demo data. Add FIRMS_MAP_KEY for real risk assessment.",
        )

    from app.services.risk_calculator import calculate_fire_risk, count_nearby_fires
    all_fires = store.get_fires()
    nearby_count = count_nearby_fires(fire, all_fires, radius_km=10.0)
    result = calculate_fire_risk(fire, nearby_count=nearby_count)

    return FireRiskAssessment(
        risk_level=result["risk_level"],
        factors=result["factors"],
        mitigating=result["mitigating"],
        score=result.get("score"),
        inputs_used=result["inputs_used"],
        explanation=result.get("explanation"),
        calculation_note=result.get("calculation_note"),
    )


# ── Per-fire Smoke Risk ───────────────────────────────────────────────────────

@router.get("/fires/{fire_id}/smoke-risk", response_model=SmokeRiskAssessment)
async def get_fire_smoke_risk(fire_id: str):
    """
    Return smoke risk assessment for the given fire location.

    LIVE mode:
      - Fetches real AQI from OpenWeather Air Pollution API (PM2.5, PM10, etc.)
        at the exact fire coordinates. AQI is cached for 60 minutes per grid cell.
      - When AQI is available, uses it as the PRIMARY risk signal:
          AQI 4-5 (Poor/Very Poor) → HIGH smoke risk
          AQI 3   (Moderate)       → MEDIUM smoke risk
          AQI 1-2 (Good/Fair)      → LOW smoke risk
      - When AQI is unavailable, falls back to weather-proxy (wind + humidity).
      - Returns status="unavailable" when NEITHER is available.
      - NEVER returns fabricated smoke zones or sample smoke data.

    DEMO mode:
      - Returns a clearly-labeled illustrative assessment.
    """
    fire = store.get_fire_by_id(fire_id)
    if not fire:
        raise HTTPException(status_code=404, detail=f"Fire '{fire_id}' not found")

    is_demo = fire.get("source_mode") == "demo"

    if is_demo:
        return SmokeRiskAssessment(
            status="available",
            risk_level="moderate",
            wind_direction="NW",
            wind_speed_kmh=12.0,
            reason="Illustrative demo smoke assessment.",
            source="demo",
        )

    lat = fire["lat"]
    lng = fire["lng"]

    # ── Try real AQI first (OpenWeather Air Pollution API) ──────────────────
    aqi_data = store.get_cached_aqi(lat, lng)
    if not aqi_data:
        try:
            from app.services.external_apis import fetch_aqi, WeatherUnavailableError
            aqi_data = await fetch_aqi(lat, lng)
            store.cache_aqi(lat, lng, aqi_data)
            logger.info("AQI fetched for fire=%s: index=%s label=%s",
                        fire_id, aqi_data.get("aqi_index"), aqi_data.get("aqi_label"))
        except Exception as exc:
            logger.warning("AQI fetch failed for fire=%s: %s", fire_id, exc)
            aqi_data = None

    if aqi_data and aqi_data.get("aqi_index") is not None:
        idx = aqi_data["aqi_index"]
        if idx >= 4:
            sl = "high"
        elif idx == 3:
            sl = "medium"
        else:
            sl = "low"

        wx = fire.get("weather") or {}
        return SmokeRiskAssessment(
            status="available",
            risk_level=sl,
            aqi_index=idx,
            aqi_label=aqi_data.get("aqi_label"),
            pm2_5=aqi_data.get("pm2_5"),
            pm10=aqi_data.get("pm10"),
            wind_direction=wx.get("wind_direction_compass"),
            wind_speed_kmh=wx.get("wind_speed_kmh"),
            reason=(
                f"AQI {idx} ({aqi_data['aqi_label']}) at fire location. "
                "Source: OpenWeather Air Pollution API."
            ),
            source="openweather_aqi",
        )

    # ── AQI unavailable — fall back to weather-proxy ──────────────────────
    wx = fire.get("weather") or {}
    wind_dir = wx.get("wind_direction_compass")
    wind_kmh = wx.get("wind_speed_kmh")
    humidity = wx.get("humidity_pct")
    precip   = wx.get("precipitation_mm") or 0.0

    if wind_dir is None and wind_kmh is None:
        return SmokeRiskAssessment(
            status="unavailable",
            reason=(
                "Neither AQI nor weather data is available at this fire location. "
                "Ensure OPENWEATHER_API_KEY is configured."
            ),
            source="none",
        )

    sl = "low"
    if wind_kmh is not None and wind_kmh >= 20 and (humidity or 100) < 50:
        sl = "high"
    elif wind_kmh is not None and wind_kmh >= 10 and (humidity or 100) < 70:
        sl = "medium"
    if precip >= 2.0:
        sl = "low"

    return SmokeRiskAssessment(
        status="available",
        risk_level=sl,
        wind_direction=wind_dir,
        wind_speed_kmh=wind_kmh,
        reason=(
            "Estimated from wind speed and humidity (AQI unavailable). "
            "Configured OPENWEATHER_API_KEY for real AQI data."
        ),
        source="weather_proxy",
    )


# ── Per-fire AQI endpoint ─────────────────────────────────────────────────────────

@router.get("/fires/{fire_id}/aqi")
async def get_fire_aqi(fire_id: str):
    """
    Return real AQI and pollutant data for the fire location.

    Fetches from OpenWeather Air Pollution API at the EXACT fire coordinates.
    Results are cached for 60 minutes per 0.1° grid cell.

    Returns:
        status: "available" | "unavailable"
        aqi_index: 1–5 (1=Good, 5=Very Poor)
        aqi_label: human-readable label
        pm2_5, pm10, co, no2, o3, so2: pollutant concentrations (μg/m³)
        source: "OpenWeather Air Pollution API"

    Returns status="unavailable" with reason if key is missing or API fails.
    NEVER returns fabricated AQI values.
    """
    fire = store.get_fire_by_id(fire_id)
    if not fire:
        raise HTTPException(status_code=404, detail=f"Fire '{fire_id}' not found")

    is_demo = fire.get("source_mode") == "demo"
    if is_demo:
        return {
            "status": "unavailable",
            "reason": "AQI data not available in demo mode.",
            "source": "demo",
        }

    lat = fire["lat"]
    lng = fire["lng"]

    # Check cache first
    aqi_data = store.get_cached_aqi(lat, lng)
    if aqi_data:
        logger.debug("AQI cache hit for fire=%s", fire_id)
        return {"status": "available", **aqi_data}

    # Fetch from OpenWeather
    try:
        from app.services.external_apis import fetch_aqi, WeatherUnavailableError
        aqi_data = await fetch_aqi(lat, lng)
        store.cache_aqi(lat, lng, aqi_data)
        logger.info("AQI fetched for fire=%s: index=%s", fire_id, aqi_data.get("aqi_index"))
        return {"status": "available", **aqi_data}
    except Exception as exc:
        logger.warning("AQI unavailable for fire=%s: %s", fire_id, exc)
        return {
            "status": "unavailable",
            "reason": str(exc),
            "source": "openweather_aqi",
        }


# ── Master Intelligence Endpoint ──────────────────────────────────────────────

@router.get("/fires/{fire_id}/intelligence")
async def get_fire_intelligence(fire_id: str):
    """
    Master intelligence endpoint — all enriched data for a selected hotspot.

    Returns in a single response:
      - fire: detection details (FIRMS coordinates, confidence, FRP, satellite)
      - location: village/district/state from reverse geocoding at EXACT fire coords
      - weather: current conditions at EXACT fire coordinates
      - risk: fire risk level + contributing factors (real inputs only)
      - smoke: per-fire smoke risk (weather-proxy or unavailable)
      - shelters: nearest shelters with distances from fire coordinates
      - data_sources: attribution labels for every data source used

    All data is keyed to the EXACT selected fire — nothing is shared across fires.
    Returns "unavailable" for sections where real data cannot be obtained.

    Geocoding is attempted on-demand if the scheduler hasn't enriched this fire yet
    (respects the geocoder's 24h cache and Nominatim rate limit).
    """
    fire = store.get_fire_by_id(fire_id)
    if not fire:
        raise HTTPException(status_code=404, detail=f"Fire '{fire_id}' not found")

    is_demo = fire.get("source_mode") == "demo"
    lat = fire["lat"]
    lng = fire["lng"]

    # ── Location (geocoding at exact fire coordinates) ────────────────────────
    village  = fire.get("village")
    mandal   = fire.get("mandal")
    district = fire.get("district")
    state    = fire.get("state")
    geo_src  = fire.get("geo_source")

    # On-demand geocoding: if scheduler hasn't enriched this fire yet
    if not is_demo and not geo_src and not village:
        try:
            from app.services.geocoding import reverse_geocode
            geo = await reverse_geocode(lat, lng)
            village  = geo.get("village")
            mandal   = geo.get("mandal")
            district = geo.get("district")
            state    = geo.get("state")
            geo_src  = geo.get("source")
            # Write back so future requests serve from cache
            store.update_fire_field(fire_id, {
                "village": village, "mandal": mandal,
                "district": district, "state": state, "geo_source": geo_src,
            })
        except Exception as exc:
            logger.warning("On-demand geocoding failed for fire=%s: %s", fire_id, exc)

    def _clean(v: Optional[str]) -> Optional[str]:
        return v if v and v != "unavailable" else None

    location = FireLocation(
        latitude=lat,
        longitude=lng,
        village=_clean(village),
        mandal=_clean(mandal),
        district=_clean(district),
        state=_clean(state),
        country="India",
        source=geo_src or "none",
    )

    # ── Weather (fetched at exact fire coords by scheduler) ───────────────────
    weather_dict = fire.get("weather")
    weather_obj  = WeatherData(**weather_dict) if weather_dict else None

    # ── Fire Risk ─────────────────────────────────────────────────────────────
    if is_demo:
        risk = FireRiskAssessment(
            risk_level="high",
            factors=["High-confidence detection (illustrative)"],
            mitigating=[],
            score=65, inputs_used=2,
            explanation="Illustrative risk assessment — demo mode only.",
            calculation_note="This is demo data. Add FIRMS_MAP_KEY for real risk assessment.",
        )
    else:
        from app.services.risk_calculator import calculate_fire_risk, count_nearby_fires
        all_fires = store.get_fires()
        nearby_count = count_nearby_fires(fire, all_fires, radius_km=10.0)
        r = calculate_fire_risk(fire, nearby_count=nearby_count)
        risk = FireRiskAssessment(**r)

    # ── AQI / Air Quality (OpenWeather Air Pollution API) ─────────────────
    if is_demo:
        aqi_section = {"status": "unavailable", "reason": "AQI not available in demo mode."}
    else:
        aqi_data = store.get_cached_aqi(lat, lng)
        if not aqi_data:
            try:
                from app.services.external_apis import fetch_aqi
                aqi_data = await fetch_aqi(lat, lng)
                store.cache_aqi(lat, lng, aqi_data)
            except Exception as exc:
                logger.warning("AQI unavailable in intelligence for fire=%s: %s", fire_id, exc)
                aqi_data = None

        if aqi_data:
            aqi_section = {"status": "available", **aqi_data}
        else:
            aqi_section = {
                "status": "unavailable",
                "reason": "OpenWeather AQI data could not be fetched. Check OPENWEATHER_API_KEY.",
            }

    # ── Smoke Risk (Phase 3 — directional plume via compute_smoke_risk) ──────
    # Uses the full compute_smoke_risk() from smoke_risk.py which provides:
    #   - directional downwind plume (wind_direction_deg → downwind offset)
    #   - estimated_affected_radius_km based on FRP + wind + AQI
    #   - contributing_factors list (only from real available data)
    #   - disclaimer string
    # NEVER fabricates smoke data — returns status="unavailable" when no inputs exist
    if is_demo:
        smoke = SmokeRiskAssessment(
            status="available", risk_level="moderate",
            wind_direction="NW", wind_speed_kmh=12.0,
            reason="Illustrative demo smoke assessment.", source="demo",
        )
    else:
        from app.services.smoke_risk import compute_smoke_risk
        wx = fire.get("weather") or {}
        aqi_for_smoke = aqi_section.get("aqi_index") if aqi_section.get("status") == "available" else None
        aqi_label_for_smoke = aqi_section.get("aqi_label") if aqi_section.get("status") == "available" else None
        pm2_5_for_smoke = aqi_section.get("pm2_5") if aqi_section.get("status") == "available" else None
        pm10_for_smoke  = aqi_section.get("pm10")  if aqi_section.get("status") == "available" else None

        smoke_dict = compute_smoke_risk(
            frp=fire.get("frp"),
            confidence=fire.get("confidence"),
            wind_speed_kmh=wx.get("wind_speed_kmh"),
            wind_direction_deg=wx.get("wind_direction_deg"),
            wind_direction_compass=wx.get("wind_direction_compass"),
            humidity_pct=wx.get("humidity_pct"),
            precipitation_mm=wx.get("precipitation_mm"),
            aqi_index=aqi_for_smoke,
            aqi_label=aqi_label_for_smoke,
            pm2_5=pm2_5_for_smoke,
            pm10=pm10_for_smoke,
        )
        # Build SmokeRiskAssessment from rich compute_smoke_risk output
        smoke = SmokeRiskAssessment(
            status=smoke_dict.get("status", "unavailable"),
            risk_level=smoke_dict.get("risk_level"),
            wind_direction=smoke_dict.get("wind_direction"),
            wind_direction_deg=smoke_dict.get("wind_direction_deg"),
            wind_speed_kmh=smoke_dict.get("wind_speed_kmh"),
            smoke_extent_km=smoke_dict.get("smoke_extent_km"),
            estimated_affected_radius_km=smoke_dict.get("estimated_affected_radius_km"),
            plume_description=smoke_dict.get("plume_description"),
            contributing_factors=smoke_dict.get("contributing_factors", []),
            reason=smoke_dict.get("reason"),
            source=smoke_dict.get("source", "none"),
            disclaimer=smoke_dict.get("disclaimer", SmokeRiskAssessment.model_fields["disclaimer"].default),
            aqi_index=smoke_dict.get("aqi_index"),
            aqi_label=smoke_dict.get("aqi_label"),
            pm2_5=smoke_dict.get("pm2_5"),
            pm10=smoke_dict.get("pm10"),
        )

    # ── Nearby Shelters (from fire coordinates) ───────────────────────────────
    # STRICT 20 km limit — never show shelters beyond 20 km from the fire.
    # The env var SHELTER_MAX_RADIUS_KM is intentionally NOT used here to
    # prevent distant shelters being shown; 20 km is a hard product requirement.
    from app.services.routing import find_nearby_shelters_no_eta
    nearby_shelters = find_nearby_shelters_no_eta(
        fire_lat=lat,
        fire_lng=lng,
        shelters=sample_store.SHELTERS,
        max_count=10,   # return up to 10, all within 20 km, sorted nearest-first
        max_km=20.0,    # HARD 20 km cutoff — never expand to fill UI
    )

    # ── ML Spread Risk (AttentionConvLSTM_L3) ─────────────────────────────────
    # The ML model is a REGIONAL spread predictor — it predicts spread across
    # an entire pilot region, not just for a single fire point.
    # If the fire is outside all modeled regions, spread prediction is not
    # applicable (not a model failure — just a coverage limitation).
    spread_risk: SpreadRiskSection
    if is_demo:
        spread_risk = SpreadRiskSection(
            available=False,
            reason="ML spread prediction not available in demo mode.",
            model_arch="AttentionConvLSTM_L3",
        )
    else:
        from app.services.spread_predictor import (
            predict_spread, select_region, InsufficientHistoryError,
            REGION_REGISTRY, _point_in_bbox, _DEFAULT_ARCH, load_model,
        )
        arch = _DEFAULT_ARCH

        # Check if this fire falls within any ML-modeled pilot region
        fire_region = None
        for rname, rinfo in REGION_REGISTRY.items():
            if _point_in_bbox(lat, lng, rinfo["bbox"]):
                fire_region = rname
                break

        if fire_region is None:
            spread_risk = SpreadRiskSection(
                available=False,
                model_arch=arch,
                reason=(
                    f"Fire at ({lat:.4f}, {lng:.4f}) is outside all ML-modeled pilot "
                    f"regions (Nainital, Almora, Champawat, Bijapur). "
                    f"{arch} is loaded but regional coverage does not include this coordinate."
                ),
                note="Regional spread model — not applicable to this location.",
            )
        else:
            # Fire is in a modeled region — attempt inference
            model_status = "unavailable"
            try:
                load_model(arch, fire_region)
                model_status = "loaded"
            except Exception as exc:
                spread_risk = SpreadRiskSection(
                    available=False,
                    model_arch=arch,
                    region=fire_region,
                    model_status=f"unavailable: {exc}",
                    reason=f"Model checkpoint could not be loaded: {exc}",
                )
                model_status = None  # skip inference below

            if model_status == "loaded":
                try:
                    all_fires_raw = store.get_fires()
                    # Partition fires into temporal buckets for the 3-day sequence
                    day1, day2, day3 = [], [], []
                    for f in all_fires_raw:
                        # detectedHoursAgo is not stored in live fires — use data_age_minutes
                        if isinstance(f, dict):
                            hours = f.get("detectedHoursAgo") or (f.get("data_age_minutes", 0) / 60.0)
                        else:
                            hours = getattr(f, "detectedHoursAgo", 0) or 0
                        if hours >= 48:
                            day1.append(f)
                        elif hours >= 24:
                            day2.append(f)
                        else:
                            day3.append(f)

                    zones = predict_spread(
                        fire_history=[day1, day2, day3],
                        arch=arch,
                        region=fire_region,
                    )
                    spread_risk = SpreadRiskSection(
                        available=True,
                        model_arch=arch,
                        model_status="loaded",
                        region=fire_region,
                        zone_count=len(zones),
                        note=(
                            f"Regional spread prediction for {fire_region} region. "
                            f"{len(zones)} grid cell(s) predicted above threshold. "
                            "This is a regional model output — not a per-fire prediction."
                        ),
                    )
                except InsufficientHistoryError as exc:
                    spread_risk = SpreadRiskSection(
                        available=False,
                        model_arch=arch,
                        model_status="loaded",
                        region=fire_region,
                        reason=f"Insufficient fire history for {arch} (requires 3 days): {exc}",
                        note="Model is loaded and ready. More fire history data needed.",
                    )
                except Exception as exc:
                    logger.error("Spread prediction error for fire=%s: %s", fire_id, exc)
                    spread_risk = SpreadRiskSection(
                        available=False,
                        model_arch=arch,
                        model_status="loaded",
                        region=fire_region,
                        reason=f"Spread prediction inference failed: {exc}",
                    )

    # ── Data Source Attribution ───────────────────────────────────────────────
    # Build a dynamic source label using the actual FIRMS product name
    firms_source = fire.get("source_product", "")
    if firms_source:
        # e.g. "VIIRS_SNPP_NRT" → "NASA FIRMS · VIIRS Suomi-NPP (NRT)"
        from app.services.external_apis import _infer_satellite, _infer_sensor
        sat_label = _infer_satellite(firms_source, fire)
        firms_label = f"NASA FIRMS · {sat_label}" if sat_label else "NASA FIRMS"
    else:
        firms_label = "NASA FIRMS"

    aqi_source = aqi_section.get("source", "unavailable") if aqi_section.get("status") == "available" else "unavailable"
    spread_source = arch if (not is_demo and spread_risk.available) else "unavailable"
    data_sources = FireDataSources(
        fire=firms_label,
        forest=fire.get("forest_gis_source", "development_approximation"),
        weather="OpenWeather" if weather_obj else "unavailable",
        location=geo_src or "Nominatim / OpenStreetMap",
        aqi=aqi_source if aqi_source != "unavailable" else "OpenWeather Air Pollution API (unavailable)",
        smoke="openweather_aqi" if smoke.status == "available" and smoke.source == "openweather_aqi" else
              "weather_proxy" if smoke.status == "available" else "unavailable",
        spread=spread_source if not is_demo else "unavailable",
        shelter="Reference data (unverified — not confirmed emergency shelters)",
        routing="OSRM / OpenStreetMap",
    )

    # ── Forest GIS note ────────────────────────────────────────────────────────────────
    from app.services.forest_filter import GIS_DISCLAIMER, FOREST_FILTER_SOURCE
    forest_section = {
        "status":           fire.get("forest_status"),
        "class":            fire.get("forest_class"),
        "region":           fire.get("forest_region"),
        "matching_regions": fire.get("forest_regions", []),
        "gis_source":       fire.get("forest_gis_source", FOREST_FILTER_SOURCE),
        "gis_disclaimer":   GIS_DISCLAIMER,
    }

    # ── Phase 1: Evidence Score (AI-assisted fire evidence assessment) ────────
    # Score is a TRANSPARENCY TOOL, not a scientifically validated fire probability.
    # Weights: FIRMS quality(0-25) + FRP(0-20) + temporal(0-20) +
    #          spatial/forest(0-15) + environmental/weather(0-10) + independent(0-10)
    from app.services.smoke_risk import compute_evidence_score
    all_fires_for_ev = store.get_fires() if not is_demo else []
    from app.routers.verification import _haversine_km as _hav_ev
    nearby_for_ev = 0
    for _af in all_fires_for_ev:
        if _af.get("id") == fire_id:
            continue
        _af_lat, _af_lng = _af.get("lat"), _af.get("lng")
        if _af_lat is None or _af_lng is None:
            continue
        if _hav_ev(lat, lng, _af_lat, _af_lng) <= 10.0:
            nearby_for_ev += 1

    wx_ev = fire.get("weather") or {}
    if not is_demo:
        evidence_score_dict = compute_evidence_score(
            confidence=fire.get("confidence"),
            frp=fire.get("frp"),
            nearby_count=nearby_for_ev,
            forest_qualified=(True if fire.get("forest_status") == "forest"
                              else False if fire.get("forest_status") == "non_forest"
                              else None),
            weather_available=bool(wx_ev),
            independent_validation="unavailable",
            temperature_c=wx_ev.get("temperature_c"),
            humidity_pct=wx_ev.get("humidity_pct"),
            wind_kmh=wx_ev.get("wind_speed_kmh"),
        )
    else:
        evidence_score_dict = {
            "score": 55, "confidence_label": "MEDIUM",
            "firms_quality": 25, "frp_intensity": 15, "temporal": 10,
            "spatial": 5, "environmental": 0, "independent": 0,
            "weights_note": "Illustrative demo score — not real evidence assessment.",
        }

    # ── Phase 4: Community Exposure (potentially affected locations) ──────────
    # Uses shelter/community reference locations as proxy for nearby settlements.
    # NOT authoritative population exposure data.
    from app.services.smoke_risk import compute_community_exposure
    _smoke_radius = smoke.estimated_affected_radius_km or 3.0
    _wind_deg_exp = (fire.get("weather") or {}).get("wind_direction_deg")
    community_exposure_dict = compute_community_exposure(
        fire_lat=lat,
        fire_lng=lng,
        smoke_radius_km=_smoke_radius,
        wind_direction_deg=_wind_deg_exp,
        shelters=[dict(s) if not isinstance(s, dict) else s for s in sample_store.SHELTERS],
        max_locations=6,
    )

    # ── Phase 2: Intelligence Summary (decision-support engine) ───────────────
    # Generates explanations ONLY from actual available data. Never fabricates.
    from app.services.smoke_risk import build_intelligence_summary
    verif_status_for_summary = "uncertain"  # default: no independent validation available

    intelligence_summary_dict = build_intelligence_summary(
        fire=fire,
        risk=risk.model_dump() if risk else None,
        smoke=smoke.model_dump() if smoke else None,
        spread_risk=spread_risk.model_dump() if spread_risk else None,
        weather=weather_obj.model_dump() if weather_obj else None,
        aqi=aqi_section if aqi_section.get("status") == "available" else None,
        shelters=nearby_shelters,
        verification_status=verif_status_for_summary,
    )

    # ── Phase 1: Verification summary (lightweight inline) ─────────────────
    # Full evidence-based verification at GET /api/fires/{id}/verification
    # Intelligence endpoint includes a compact boolean summary only.
    verification_summary = {
        "status": verif_status_for_summary,
        "evidence_count": (
            1                                                    # FIRMS detection always present
            + (1 if fire.get("forest_status") == "forest" else 0)
            + (1 if nearby_for_ev > 0 else 0)
            + (1 if bool(wx_ev) else 0)
        ),
        "has_firms_detection":   True,
        "has_forest_context":    fire.get("forest_status") is not None,
        "has_temporal_evidence": nearby_for_ev > 0,
        "has_weather_context":   bool(wx_ev),
        "independent_validation": "unavailable",
        "full_verification_url": f"/api/fires/{fire_id}/verification",
        "note": (
            "Satellite thermal anomalies do not by themselves establish a "
            "ground-confirmed wildfire. Independent ground-truth validation "
            "is not available in the current system."
        ),
    }

    # ── Limitations array (Phase 8 — scientific honesty) ──────────────────────────
    limitations = [
        "FIRMS detections are satellite-derived thermal anomalies, not confirmed wildfires.",
        "Smoke-risk is a fire-associated estimate, not confirmed smoke detection.",
        "Forest GIS layer is an approximate development-stage boundary, not official FSI data.",
        "Reference shelters are not independently verified emergency facilities.",
        "OSRM routing is a research estimate — not official evacuation guidance.",
        "Attention-ConvLSTM model inputs are spatial fire history grids only; "
        "weather/AQI are NOT inputs to the ML model.",
        "Evidence score weights are heuristic and not scientifically validated.",
        "Community exposure is estimated from reference locations, not authoritative population data.",
    ]
    if not weather_obj:
        limitations.append("Weather data unavailable — smoke and risk estimates are less reliable.")
    if aqi_section.get("status") == "unavailable":
        limitations.append("AQI data unavailable — smoke risk derived from wind/humidity proxy only.")

    import datetime as _dt
    return {
        "fire":                 fire,
        "location":             location.model_dump(),
        "weather":              weather_obj.model_dump() if weather_obj else None,
        "aqi":                  aqi_section,
        "risk":                 risk.model_dump(),
        "smoke":                smoke.model_dump(),
        "spread_risk":          spread_risk.model_dump(),
        "forest":               forest_section,
        "shelters":             nearby_shelters,
        "data_sources":         data_sources.model_dump(),
        # Phase 1-4 additions:
        "evidence_score":       evidence_score_dict,
        "community_exposure":   community_exposure_dict,
        "intelligence_summary": intelligence_summary_dict,
        "verification":         verification_summary,
        "limitations":          limitations,
        "generated_at":         _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }

# ── Predicted Spread ──────────────────────────────────────────────────────────

@router.get("/predicted-spread", response_model=list[PredictedSpreadZone])
async def list_predicted_spread():
    """
    Return ML-predicted fire-spread zones.

    In DEMO mode: returns sample_store illustrative data.
    In LIVE mode: returns model output, or [] if insufficient history.
    """
    mode = store.mode()
    if mode == "demo":
        logger.debug("list_predicted_spread: demo mode — returning sample_store data")
        return sample_store.PREDICTED_SPREAD

    from app.services.spread_predictor import (
        predict_spread, select_region, InsufficientHistoryError,
    )
    from app.services import external_apis

    try:
        fires_raw = store.get_fires()
        if not fires_raw:
            fires_raw = await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=3)

        day1, day2, day3 = [], [], []
        for f in fires_raw:
            if hasattr(f, "dict"):
                f = f.dict()
            # Live FIRMS fires store age as data_age_minutes, not detectedHoursAgo
            if isinstance(f, dict):
                hours = f.get("detectedHoursAgo") or (f.get("data_age_minutes", 0) / 60.0)
            else:
                hours = getattr(f, "detectedHoursAgo", 0) or 0
            if hours >= 48:
                day1.append(f)
            elif hours >= 24:
                day2.append(f)
            else:
                day3.append(f)

        region = select_region(day3 or day2 or day1)
        zones  = predict_spread(fire_history=[day1, day2, day3], region=region)

        if not zones:
            logger.info("Spread predictor returned 0 cells — no spread predicted")
        else:
            logger.info("Spread predictor: %d zones for %s", len(zones), region)

        return zones

    except InsufficientHistoryError as exc:
        logger.warning("Insufficient history for spread prediction: %s — returning empty (live mode)", exc)
        return []
    except Exception as exc:
        logger.error("Spread prediction error: %s — returning empty (live mode)", exc, exc_info=True)
        return []


# ── Global Smoke Risk Zones ───────────────────────────────────────────────────

@router.get("/smoke-risk", response_model=list[SmokeRiskZone])
def list_smoke_risk_zones():
    """
    Return global smoke-risk zones for the map overlay layer.

    In DEMO mode: returns sample_store illustrative zones.
    In LIVE mode: derives zones from live fire locations + wind data.
      Each fire with wind data generates a smoke zone offset in the
      downwind direction. If no fires or no weather data, returns [].
    """
    if store.mode() == "demo":
        return sample_store.SMOKE_RISK_ZONES

    # LIVE mode: derive smoke circles from live fires
    import math
    fires = store.get_fires()
    zones: list[dict] = []

    for i, fire in enumerate(fires):
        wx = fire.get("weather") or {}
        wind_deg = wx.get("wind_direction_deg")
        wind_kmh = wx.get("wind_speed_kmh")
        humidity = wx.get("humidity_pct")
        precip   = wx.get("precipitation_mm") or 0.0

        # Smoke zone radius based on wind speed and humidity
        # Fires with rain >= 2mm are skipped (precipitation suppresses smoke dispersal)
        if precip >= 2.0:
            continue
        elif wind_kmh is not None and wind_kmh >= 20 and (humidity or 100) < 50:
            level = "high"
            radius_km = 5.0
        elif wind_kmh is not None and wind_kmh >= 10 and (humidity or 100) < 70:
            level = "moderate"
            radius_km = 3.0
        else:
            # No detailed weather available or calm/humid conditions — minimal zone
            level = "low"
            radius_km = 1.5

        # If wind direction is known, offset the smoke zone downwind
        fire_lat = fire.get("lat", 0)
        fire_lng = fire.get("lng", 0)
        if wind_deg is not None:
            # Move zone center ~half a radius downwind
            dist_deg = (radius_km * 0.5) / 111.0
            zone_lat = fire_lat + dist_deg * math.cos(math.radians(wind_deg))
            zone_lng = fire_lng + dist_deg * math.sin(math.radians(wind_deg))
        else:
            zone_lat = fire_lat
            zone_lng = fire_lng

        zones.append({
            "id":       f"smoke_{fire.get('id', i)}",
            "lat":      round(zone_lat, 6),
            "lng":      round(zone_lng, 6),
            "radiusKm": radius_km,
            "level":    level,
        })

    return zones
