// ---------------------------------------------------------------------------
// API client — connects the FireSight AI frontend to the FastAPI backend.
//
// Architecture: Frontend → Our Backend → NASA FIRMS / OpenWeather
// No external API calls from the frontend. All data flows through the backend.
//
// All functions return plain JSON or throw Error on failure.
// ---------------------------------------------------------------------------

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api";

/**
 * Core fetch wrapper with timeout and structured error handling.
 * Never exposes raw HTTP errors to the UI — returns null on non-critical failures.
 */
async function getJSON(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000); // 15s timeout
  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: controller.signal,
    });
    clearTimeout(timeout);
    if (!res.ok) {
      throw new Error(`API ${res.status} on ${path}`);
    }
    return res.json();
  } catch (err) {
    clearTimeout(timeout);
    if (err.name === "AbortError") {
      throw new Error(`Request timeout: ${path}`);
    }
    throw err;
  }
}

/**
 * POST wrapper with API-key header for protected endpoints.
 */
async function postJSON(path, apiKey = "") {
  return getJSON(path, {
    method: "POST",
    headers: { "X-API-Key": apiKey },
  });
}

// ---------------------------------------------------------------------------
// Core data endpoints
// ---------------------------------------------------------------------------

export const api = {
  // Fire data
  getFires:            () => getJSON("/fires"),
  getFireWeather:      (fireId) => getJSON(`/fires/${fireId}/weather`),
  getPredictedSpread:  () => getJSON("/predicted-spread"),
  getSmokeRiskZones:   () => getJSON("/smoke-risk"),

  // ── Phase 3: Per-fire intelligence ─────────────────────────────────────────

  /**
   * Fire risk assessment: risk_level (high/medium/low/unavailable) + contributing factors.
   * Computed from real FIRMS + weather inputs at the exact fire coordinates.
   */
  getFireRisk:         (fireId) => getJSON(`/fires/${fireId}/risk`),

  /**
   * Per-fire smoke risk: weather-proxy estimate (or status=unavailable).
   * Based on wind direction + speed + humidity at the exact fire location.
   */
  getFireSmoke:        (fireId) => getJSON(`/fires/${fireId}/smoke-risk`),

  /**
   * Master intelligence endpoint: fire + location + weather + risk + smoke + shelters.
   * All data is anchored to the exact FIRMS coordinates of the selected fire.
   */
  getFireIntelligence: (fireId) => getJSON(`/fires/${fireId}/intelligence`),

  // Per-fire shelter and routing (individual routes per fire)
  getFireShelters:     (fireId, maxCount = 5, maxKm = null) => getJSON(`/fires/${fireId}/shelters?max_count=${maxCount}${maxKm != null ? `&max_km=${maxKm}` : ""}`),
  getFireRoutes:       (fireId, shelterId = null) =>
    getJSON(`/fires/${fireId}/routes${shelterId ? `?shelter_id=${shelterId}` : ""}`),

  // Villages and shelters (reference/static data)
  getVillages:         () => getJSON("/villages"),
  getVillage:          (id) => getJSON(`/villages/${id}`),
  getShelters:         () => getJSON("/shelters"),
  getEvacuationRoutes: () => getJSON("/evacuation-routes"),

  // Telemetry
  getTelemetry:        () => getJSON("/telemetry"),
  getDangerRating:     (region) => getJSON(`/danger-rating${region ? `?region=${region}` : ""}`),

  // ── Live Monitoring endpoints ──────────────────────────────────────────────

  /** System-wide freshness status — LIVE / DELAYED / STALE / OFFLINE / DEMO */
  getLiveStatus:       () => getJSON("/live-status"),

  /** Per-component health: firms / weather / geocoding / map / database */
  getSystemHealth:     () => getJSON("/system-health"),

  /** Village-aggregated fire list for the monitoring panel */
  getFireVillages:     () => getJSON("/fire-villages"),

  /** New fire alerts since a unix timestamp (defaults to last 5 min) */
  getAlerts:           (since) => getJSON(`/alerts${since ? `?since=${since}` : ""}`),

  /** Hotspot progression estimate for a fire (returns direction or has_estimate=false) */
  getFireProgression:  (fireId) => getJSON(`/fire-progression/${fireId}`),

  /** Real AQI + pollutants from OpenWeather Air Pollution API at fire coordinates */
  getFireAqi:          (fireId) => getJSON(`/fires/${fireId}/aqi`),

  /**
   * Evidence-based verification for an individual fire detection.
   * Strictly keyed to fire_id — never mixes evidence across fires.
   * Supports AbortController signal for stale-request cancellation.
   */
  getFireVerification: (fireId, signal) =>
    getJSON(`/fires/${fireId}/verification`, signal ? { signal } : {}),

  /** Manually trigger a backend FIRMS refresh (requires X-API-Key) */
  triggerRefresh:      (apiKey) => postJSON("/refresh", apiKey),

  /** General health check */
  getHealth:           () => getJSON("/health").catch(() => null),
};

// ---------------------------------------------------------------------------
// Composite fetch — loads everything for initial dashboard render
// ---------------------------------------------------------------------------

/** Fetches all dashboard data in parallel. Handles partial failures gracefully. */
export async function fetchAllDashboardData() {
  const results = await Promise.allSettled([
    api.getFires(),
    api.getPredictedSpread(),
    api.getSmokeRiskZones(),
    api.getVillages(),
    api.getShelters(),
    api.getEvacuationRoutes(),
    api.getTelemetry(),
  ]);

  const [fires, predictedSpread, smokeRiskZones, villages, shelters, evacuationRoutes, telemetry] =
    results.map((r) => (r.status === "fulfilled" ? r.value : []));

  return {
    fires:            Array.isArray(fires)           ? fires           : [],
    predictedSpread:  Array.isArray(predictedSpread) ? predictedSpread : [],
    smokeRiskZones:   Array.isArray(smokeRiskZones)  ? smokeRiskZones  : [],
    villages:         Array.isArray(villages)         ? villages         : [],
    shelters:         Array.isArray(shelters)         ? shelters         : [],
    evacuationRoutes: Array.isArray(evacuationRoutes) ? evacuationRoutes : [],
    telemetry:        telemetry && !Array.isArray(telemetry) ? telemetry : null,
  };
}
