from __future__ import annotations

"""
Pydantic schemas for FireSight AI — extended for near-real-time monitoring.

Key principle: every optional field must be truly optional — the API never
returns null data masquerading as real values.
"""

from typing import Literal, Optional, Any
from pydantic import BaseModel, Field

DangerRating = Literal["low", "moderate", "high", "very-high", "extreme"]
Confidence   = Literal["low", "nominal", "high"]
FreshnessStatus = Literal["LIVE", "DELAYED", "STALE", "OFFLINE", "DEMO"]


# ── Fire Data ─────────────────────────────────────────────────────────────────

class ActiveFire(BaseModel):
    """A single fire detection, optionally enriched with location and weather.

    Terminology note:
      source_mode="live" + forest_status="forest" → Potential Forest Fire Hotspot
      source_mode="demo"                          → Illustrative sample detection

    A detection is only accepted and stored when:
      1. inside_india = True
      2. inside_north_india = True
      3. inside_forest_polygon = True  (forest GIS spatial filter)
    """
    id:                 str
    lat:                float
    lng:                float
    confidence:         Confidence
    detectedHoursAgo:   float

    # Enriched fields (None when running in demo mode or data unavailable)
    frp:                Optional[float] = None   # Fire Radiative Power (MW)
    satellite:          Optional[str]   = None   # e.g. "VIIRS Suomi-NPP (NRT)"
    sensor:             Optional[str]   = None   # e.g. "VIIRS"
    detected_at:        Optional[str]   = None   # ISO-8601 UTC datetime
    data_age_minutes:   Optional[float] = None

    # Geographic location (from Nominatim reverse geocoding)
    village:    Optional[str] = None
    mandal:     Optional[str] = None
    district:   Optional[str] = None
    state:      Optional[str] = None
    geo_source: Optional[str] = None   # "Nominatim/OSM" when geocoded

    # Forest GIS spatial filter results
    # forest_status: "forest" when the detection passed the GIS polygon filter.
    # Only set in LIVE mode — demo detections have this as None.
    forest_status: Optional[str] = None   # "forest" | None
    forest_class:  Optional[str] = None   # e.g. "Dense Forest", "Open Forest"
    forest_region: Optional[str] = None   # e.g. "Nainital-Kumaon Forest"

    # Current weather at fire location (fetched using exact fire coordinates)
    weather:    Optional["WeatherData"] = None

    # Data provenance
    source_mode:    Optional[str] = None  # "live" | "demo"
    source_product: Optional[str] = None  # raw FIRMS product key, e.g. "VIIRS_SNPP_NRT"


class WeatherData(BaseModel):
    """Current weather conditions at a location."""
    temperature_c:          Optional[float] = None
    humidity_pct:           Optional[int]   = None
    wind_speed_kmh:         Optional[float] = None
    wind_direction_deg:     Optional[float] = None
    wind_direction_compass: Optional[str]   = None
    precipitation_mm:       Optional[float] = None
    condition:              Optional[str]   = None
    visibility_km:          Optional[float] = None
    pressure_hpa:           Optional[int]   = None
    cloud_cover_pct:        Optional[int]   = None
    observed_at:            Optional[str]   = None
    source:                 Optional[str]   = None  # "OpenWeather"


# Forward-reference resolution
ActiveFire.model_rebuild()


# ── Spread / Smoke ────────────────────────────────────────────────────────────

class PredictedSpreadZone(BaseModel):
    id:          str
    lat:         float
    lng:         float
    radiusKm:    float
    probability: float = Field(ge=0, le=1)


class SmokeRiskZone(BaseModel):
    id:       str
    lat:      float
    lng:      float
    radiusKm: float
    level:    DangerRating


# ── Villages / Shelters ───────────────────────────────────────────────────────

class RiskFactor(BaseModel):
    factor: str
    weight: float


class Village(BaseModel):
    id:              str
    name:            str
    lat:             float
    lng:             float
    fireDistanceKm:  float
    smokeRisk:       DangerRating
    aqi:             int
    spreadRisk:      DangerRating
    dangerRating:    DangerRating
    factors:         list[RiskFactor]


class EvacuationRoute(BaseModel):
    id:        str
    villageId: str
    path:      list[list[float]]


class Shelter(BaseModel):
    id:          str
    name:        str
    lat:          float
    lng:          float
    capacity:    Optional[int] = None   # None in LIVE mode (unverified); demo may populate
    source_mode: Optional[str] = None   # "live" | "demo"
    source:      Optional[str] = None   # "reference" | "verified" (future)
    availability: Optional[str] = None  # "unknown" until live dataset integrated


class NearbyShelter(BaseModel):
    """A shelter with distance from a specific fire. No ETA — use FireShelterRoute for OSRM ETAs."""
    id:           str
    name:         str
    lat:          float
    lng:          float
    capacity:     Optional[int] = None   # None in LIVE mode (unverified)
    distance_km:  float
    source_mode:  Optional[str] = None
    source:       str = "reference"      # "reference" until verified dataset is integrated
    availability: str = "unknown"        # "unknown" until real-time capacity API is available
    capacity_note: Optional[str] = None  # label for demo capacity values


class FireShelterRoute(BaseModel):
    """
    An evacuation route from a fire location to a specific shelter.

    via_osrm=True       → real road-based route from OSRM.
    route_unavailable=True → OSRM failed; no path drawn. distance_km is
                             Haversine geographic only (never call it road distance).

    origin_lat/lng and destination_lat/lng are echoed back from the backend
    so the frontend can verify the route starts at the exact fire coordinates.
    """
    fire_id:            str
    shelter_id:         str
    shelter_name:       str
    distance_km:        Optional[float] = None
    duration_s:         Optional[int]   = None   # road travel time from OSRM (seconds)
    eta_minutes:        Optional[int]   = None   # derived from duration_s when via_osrm
    path:               list[list[float]] = []   # [[lat, lng], ...]; empty when route_unavailable
    via_osrm:           bool = False
    is_estimated:       bool = False             # always False now (no fake estimated routes)
    route_unavailable:  bool = False
    unavailable_reason: Optional[str] = None
    # Origin/destination for provenance validation
    origin_lat:         Optional[float] = None
    origin_lng:         Optional[float] = None
    destination_lat:    Optional[float] = None
    destination_lng:    Optional[float] = None


# ── Telemetry ─────────────────────────────────────────────────────────────────

class Telemetry(BaseModel):
    activeFireCount:      int
    highestRiskVillage:   str
    regionAqi:            int
    lastUpdated:          str


class DangerRatingBreakdown(BaseModel):
    region:     str
    rating:     DangerRating
    computedAt: str
    note: str = (
        "Placeholder logic — replace with real FWI computation once weather "
        "data ingestion is wired up."
    )


# ── Live Monitoring ───────────────────────────────────────────────────────────

class LiveStatus(BaseModel):
    """Data freshness and current system state — the central status object."""
    mode:                   str            # "live" | "demo"
    freshness_status:       FreshnessStatus
    last_updated_iso:       Optional[str]  # ISO-8601 of last FIRMS update
    age_minutes:            Optional[float]
    fire_count:             int
    affected_village_count: int
    shelter_count:          int
    firms_configured:       bool
    weather_configured:     bool

    # Human-readable summary string for the UI
    status_message: str

    # Forest filter and pipeline statistics
    # These are actual live-pipeline counts, never hardcoded.
    monitoring_region:      Optional[str]  = None  # e.g. "NORTH_INDIA"
    forest_filter_active:   bool           = False
    raw_firms_count:        Optional[int]  = None  # raw FIRMS detections before any filter
    india_valid_count:      Optional[int]  = None  # after India boundary check
    north_india_count:      Optional[int]  = None  # after North India region filter
    forest_count:           Optional[int]  = None  # after forest GIS filter (= fire_count)
    non_forest_count:       Optional[int]  = None  # rejected by forest filter
    grouped_hotspot_count:  Optional[int]  = None  # after DBSCAN clustering
    latest_detection_iso:   Optional[str]  = None  # ISO-8601 of most recent detection
    forest_filter_source:   Optional[str]  = None  # "development_approximation" | "FSI"


class SystemHealth(BaseModel):
    """Per-component health status for the System Health panel."""
    firms:         str   # "ok" | "error" | "unknown" | "demo"
    weather:       str
    geocoding:     str
    map:           str   # always "ok" — client-side tiles
    database:      str   # "ok" (in-memory) | "error"
    forest_filter: str   = "unknown"  # "loaded" | "failed" | "unknown"
    forest_gis:    str   = "unknown"  # alias for UI display
    forest_filter_source: Optional[str] = None  # "development_approximation" | "FSI"
    # Routing and shelter services (added for full transparency)
    routing:       str   = "unknown"  # "live" | "error" | "unknown"
    shelters:      str   = "reference_data"  # always "reference_data" — no live feed


class FireVillageSummary(BaseModel):
    """Aggregated summary of fires in one village — for the monitoring list."""
    village:              str
    mandal:               Optional[str] = None
    district:             Optional[str] = None
    state:                Optional[str] = None
    fire_count:           int
    latest_age_minutes:   Optional[float] = None
    latest_detected_at:   Optional[str]   = None
    confidence:           Optional[Confidence] = None
    lat:                  Optional[float] = None
    lng:                  Optional[float] = None


class FireAlert(BaseModel):
    """A new-fire alert notification."""
    fire_id:    str
    village:    Optional[str] = None
    district:   Optional[str] = None
    confidence: Optional[Confidence] = None
    lat:        float
    lng:        float
    detected_at: Optional[str] = None
    age_minutes: Optional[float] = None
    frp:        Optional[float] = None


class FireProgressionEstimate(BaseModel):
    """Direction estimate for a fire cluster — only when sufficient data exists."""
    fire_id:              str
    has_estimate:         bool
    direction_compass:    Optional[str]   = None   # e.g. "NE"
    direction_degrees:    Optional[float] = None
    speed_kmh:            Optional[float] = None
    observations_used:    int             = 0
    confidence:           Optional[str]   = None   # "low" | "moderate" | "high"
    note:                 str             = "Insufficient observations to estimate progression."


# ── Fire Intelligence (Phase 3) ───────────────────────────────────────────────

class FireRiskAssessment(BaseModel):
    """
    Fire risk assessment computed from real available inputs.

    risk_level="unavailable" means fewer than 2 real inputs were present —
    never a fabricated value.
    """
    risk_level:       str                    # "high" | "medium" | "low" | "unavailable"
    factors:          list[str]  = []        # risk-increasing factors (only real ones)
    mitigating:       list[str]  = []        # risk-decreasing factors
    score:            Optional[int]  = None  # 0–100 internal score
    inputs_used:      int         = 0
    explanation:      Optional[str]  = None
    calculation_note: Optional[str]  = None


class SmokeRiskAssessment(BaseModel):
    """
    Per-fire fire-associated smoke-risk estimate.

    IMPORTANT DISCLAIMER: This is a fire-associated smoke-risk ESTIMATE,
    not a confirmed smoke detection. It is derived from fire intensity
    (FRP), wind direction/speed, humidity, and AQI at fire coordinates.
    A directional plume approximation is computed using wind direction.
    The distance-decay formula is documented in services/smoke_risk.py.

    status="unavailable" when neither AQI nor weather is available.
    Never returns fabricated smoke data.
    """
    status:          str                    # "available" | "unavailable"
    risk_level:      Optional[str]  = None  # "very_high" | "high" | "medium" | "low"
    wind_direction:  Optional[str]  = None  # compass direction from fire weather
    wind_direction_deg: Optional[float] = None  # numeric degrees (0=N, 90=E)
    wind_speed_kmh:  Optional[float] = None
    smoke_extent_km: Optional[float] = None
    estimated_affected_radius_km: Optional[float] = None  # estimated smoke-risk zone radius
    plume_description: Optional[str] = None  # human-readable directional description
    contributing_factors: list[str] = []  # real factors that drove this estimate
    reason:          Optional[str]  = None  # why unavailable, or model note
    source:          Optional[str]  = None  # "model" | "weather_proxy" | "openweather_aqi"
    disclaimer:      str = (
        "This is a fire-associated smoke-risk estimate and does not "
        "constitute confirmed smoke detection."
    )

    # AQI fields (populated when source="openweather_aqi")
    aqi_index:   Optional[int]   = None   # OpenWeather AQI 1–5
    aqi_label:   Optional[str]   = None   # "Good" | "Fair" | "Moderate" | "Poor" | "Very Poor"
    pm2_5:       Optional[float] = None   # PM2.5 μg/m³
    pm10:        Optional[float] = None   # PM10 μg/m³


class FireLocation(BaseModel):
    """Reverse-geocoded location for a specific fire detection."""
    latitude:    float
    longitude:   float
    village:     Optional[str] = None   # "unavailable" when geocoding fails
    mandal:      Optional[str] = None
    district:    Optional[str] = None
    state:       Optional[str] = None
    country:     str           = "India"
    source:      Optional[str] = None   # "Nominatim/OSM" | "none"
    note:        str           = "Location derived from satellite detection coordinates."


class FireDataSources(BaseModel):
    """Attribution labels for all data sources used in this fire's intelligence."""
    fire:      str = "NASA FIRMS"
    forest:    str = "development_approximation"
    weather:   Optional[str] = None   # "OpenWeather" | "unavailable"
    location:  str = "Nominatim / OpenStreetMap"
    aqi:       str = "OpenWeather Air Pollution API"
    smoke:     str = "unavailable"
    spread:    Optional[str] = None  # "AttentionConvLSTM_L3" | "unavailable"
    shelter:   str = "Reference data (unverified — not confirmed emergency shelters)"
    routing:   str = "OSRM / OpenStreetMap"


class SpreadRiskSection(BaseModel):
    """
    Per-fire ML spread risk section in the intelligence response.

    When the fire is outside all ML-modeled pilot regions (Nainital/Almora/
    Champawat/Bijapur), spread prediction is not applicable — this is NOT
    a model failure, just a coverage limitation.

    When the fire IS in a modeled region, the AttentionConvLSTM_L3 model
    runs real inference and returns the number of predicted spread cells.
    """
    available:       bool
    model_arch:      Optional[str]  = None    # "AttentionConvLSTM_L3"
    model_status:    Optional[str]  = None    # "loaded" | "unavailable: <reason>"
    region:          Optional[str]  = None    # pilot region name ("Nainital" etc.)
    zone_count:      Optional[int]  = None    # cells above threshold
    reason:          Optional[str]  = None    # if available=False
    note:            Optional[str]  = None    # e.g. "Regional prediction, not per-fire"
    source:          str = "AttentionConvLSTM_L3 (Stage 5 fine-tuned checkpoint)"
    # Spread risk level derived from zone_count — not a model output
    spread_risk_level: Optional[str] = None  # "high" | "medium" | "low" | None


class EvidenceScore(BaseModel):
    """
    Structured evidence score for AI-assisted fire evidence assessment.

    IMPORTANT: This score is a transparency tool, not a scientifically
    validated probability. Each factor, weight, and normalization is
    explicitly documented. Do NOT interpret as fire confirmation probability.

    Scoring formula (documented for transparency):
      firms_quality (0–25)     : FIRMS confidence level
      + frp_intensity (0–20)   : Fire Radiative Power (MW)
      + temporal (0–20)        : Nearby detections within 10 km
      + spatial (0–15)         : Spatial cluster coherence
      + environmental (0–10)   : Weather consistency (hot, dry, windy)
      + independent (0–10)     : Independent validation (always 0 currently)
    Total max: 100 (normalized)
    Confidence label: HIGH ≥ 70, MEDIUM ≥ 40, LOW < 40
    """
    score:            int        # 0–100 composite evidence score
    confidence_label: str        # "HIGH" | "MEDIUM" | "LOW"
    firms_quality:    int        # sub-score: FIRMS detection quality
    frp_intensity:    int        # sub-score: FRP evidence
    temporal:         int        # sub-score: temporal persistence
    spatial:          int        # sub-score: spatial consistency
    environmental:    int        # sub-score: environmental consistency
    independent:      int        # sub-score: independent corroboration
    weights_note:     str = (
        "Weights are heuristic and not scientifically validated. "
        "Score reflects data availability, not fire probability."
    )


class CommunityExposureLocation(BaseModel):
    """
    A potentially affected nearby location in the estimated smoke-risk zone.

    IMPORTANT: 'potentially affected' means within the estimated smoke-risk
    directional zone. Actual exposure depends on meteorology, terrain, and
    building conditions — not modelled here.
    """
    name:          str
    lat:           float
    lng:           float
    distance_km:   float
    direction:     Optional[str] = None   # compass direction from fire
    smoke_risk:    Optional[str] = None   # "high" | "medium" | "low"
    in_plume:      bool = False           # within estimated downwind zone
    note:          str = "Potentially affected location — not confirmed exposure."


class CommunityExposure(BaseModel):
    """
    Potential community exposure assessment within the smoke-risk zone.

    Based on reference shelter/community locations within the estimated
    smoke-risk radius. Not authoritative population exposure data.
    """
    status:     str                         # "available" | "unavailable"
    locations:  list[CommunityExposureLocation] = []
    search_radius_km: Optional[float] = None
    note:       str = (
        "Community exposure is estimated from reference location data "
        "and smoke-risk zone geometry. Not authoritative exposure data."
    )
    disclaimer: str = (
        "Potentially affected locations are identified by proximity to the "
        "estimated smoke-risk zone, not by confirmed population exposure."
    )


class IntelligenceSummary(BaseModel):
    """
    High-level intelligence summary for a selected fire.

    Generated only from real available data. Never fabricates reasons.
    Each reason string references the actual data point that generated it.
    """
    overall_risk_level: Optional[str] = None   # "high" | "medium" | "low" | None
    primary_concerns:   list[str] = []         # key risk drivers (from real data)
    data_gaps:          list[str] = []         # what information is missing
    decision_support_notes: list[str] = []    # context-appropriate recommendations
    generated_from:     list[str] = []        # data sources used to generate summary
    limitations:        list[str] = []        # honest limitations


class FireIntelligence(BaseModel):
    """
    Master composite intelligence object for a selected fire hotspot.

    Served by GET /api/fires/{fire_id}/intelligence.
    All sections use real data; sections with unavailable data say so explicitly.
    """
    fire:             Any                              # ActiveFire dict
    location:         Optional[FireLocation]   = None
    weather:          Optional[WeatherData]    = None
    risk:             Optional[FireRiskAssessment] = None
    smoke:            Optional[SmokeRiskAssessment] = None
    shelters:         list[Any]                = []   # list of NearbyShelter
    data_sources:     FireDataSources          = FireDataSources()
    community_exposure: Optional[CommunityExposure] = None
    intelligence_summary: Optional[IntelligenceSummary] = None
    evidence_score:   Optional[EvidenceScore]  = None
