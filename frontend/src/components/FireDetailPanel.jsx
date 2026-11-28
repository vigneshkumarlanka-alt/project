import { useState, useEffect, useCallback, useRef } from "react";
import { useNavigate } from "react-router-dom";
import {
  X, MapPin, Thermometer, Wind, Droplets, Eye, Gauge,
  ArrowUpRight, Navigation, Route, ChevronRight, AlertTriangle,
  ChevronDown, ChevronUp, Shield, CloudFog, Flame, Info, ShieldCheck,
} from "lucide-react";
import { api } from "../api/client";

// ---------------------------------------------------------------------------
// FireDetailPanel — Phase 3: Exact Village Intelligence
//
// Displays per-fire location-specific intelligence:
//  • Exact FIRMS coordinates → reverse-geocoded village/district/state
//  • Current weather at the EXACT fire coordinates
//  • Fire risk (HIGH/MEDIUM/LOW) from real inputs + explanation
//  • Smoke risk (weather-proxy or unavailable)
//  • Hotspot progression estimate
//  • Nearby shelters measured from fire coordinates
//  • Evacuation routing (fire → shelter)
//  • Data source attribution (collapsible)
//
// LIVE mode rules:
//  • No sample villages — "Locality unavailable" if geocoding fails
//  • No fake risk — "unavailable" if insufficient data
//  • No fake smoke — "unavailable" or weather-proxy only
//  • Shelter labeled "Reference data" until live dataset integrated
//  • All data synchronized to the SELECTED fire
// ---------------------------------------------------------------------------

const CONFIDENCE_LABELS = {
  high:    { label: "High",    color: "#ff5c2b" },
  nominal: { label: "Nominal", color: "#ffd60a" },
  low:     { label: "Low",     color: "#888" },
};

const RISK_CONFIG = {
  high:        { label: "HIGH RISK",    color: "#ff5c2b", bg: "rgba(255,92,43,0.12)",   border: "rgba(255,92,43,0.35)" },
  medium:      { label: "MEDIUM RISK",  color: "#ff9f0a", bg: "rgba(255,159,10,0.12)",  border: "rgba(255,159,10,0.35)" },
  low:         { label: "LOW RISK",     color: "#34c759", bg: "rgba(52,199,89,0.10)",   border: "rgba(52,199,89,0.30)" },
  unavailable: { label: "UNAVAILABLE",  color: "#888",    bg: "rgba(136,136,136,0.10)", border: "rgba(136,136,136,0.25)" },
};

const SMOKE_RISK_CONFIG = {
  high:   { label: "HIGH",   color: "#ff9f0a" },
  medium: { label: "MEDIUM", color: "#ffd60a" },
  low:    { label: "LOW",    color: "#34c759" },
};

// ── Utility components ─────────────────────────────────────────────────────

function InfoRow({ label, value, mono = false }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", padding: "5px 0", borderBottom: "1px solid var(--border)", gap: 8 }}>
      <span style={{ fontSize: 11, color: "var(--text-tertiary)", flexShrink: 0 }}>{label}</span>
      <span style={{
        fontSize: 12, color: "var(--text-primary)", fontWeight: 500,
        fontFamily: mono ? "JetBrains Mono, monospace" : "inherit",
        textAlign: "right",
      }}>
        {value ?? <span style={{ color: "var(--text-tertiary)", fontStyle: "italic" }}>unavailable</span>}
      </span>
    </div>
  );
}

function SectionHeader({ emoji, label, extra }) {
  return (
    <div style={{
      fontSize: 11, fontWeight: 700, letterSpacing: "0.08em",
      color: "var(--text-tertiary)", textTransform: "uppercase",
      marginBottom: 8, display: "flex", alignItems: "center", gap: 6,
    }}>
      {emoji} {label}
      {extra && <span style={{ fontWeight: 400, fontSize: 9, color: "var(--text-tertiary)", letterSpacing: 0, textTransform: "none" }}>{extra}</span>}
    </div>
  );
}

// ── Weather Card ───────────────────────────────────────────────────────────

function WeatherSection({ weather }) {
  if (!weather) {
    return (
      <div style={{ padding: "12px 0" }}>
        <SectionHeader emoji="🌤" label="Current Weather" />
        <div style={{ fontSize: 12, color: "var(--text-tertiary)", fontStyle: "italic" }}>
          Weather data unavailable for this fire region.
        </div>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 4 }}>Source: OpenWeather at fire coordinates</div>
      </div>
    );
  }

  const windStr = [
    weather.wind_speed_kmh != null ? `${weather.wind_speed_kmh} km/h` : null,
    weather.wind_direction_compass,
  ].filter(Boolean).join(" ");

  const observedAgo = weather.observed_at
    ? (() => {
        const mins = Math.round((Date.now() - new Date(weather.observed_at).getTime()) / 60000);
        return mins < 1 ? "just now" : `${mins} min ago`;
      })()
    : null;

  return (
    <div>
      <SectionHeader emoji="🌤" label="Current Weather"
        extra={observedAgo ? `· observed ${observedAgo}` : null} />
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginBottom: 8 }}>
        {[
          { icon: Thermometer, label: "Temperature", value: weather.temperature_c != null ? `${weather.temperature_c}°C` : null },
          { icon: Droplets,    label: "Humidity",    value: weather.humidity_pct != null ? `${weather.humidity_pct}%` : null },
          { icon: Wind,        label: "Wind",        value: windStr || null },
          { icon: Droplets,    label: "Rainfall",    value: weather.precipitation_mm != null ? `${weather.precipitation_mm} mm` : "0 mm" },
          { icon: Eye,         label: "Visibility",  value: weather.visibility_km != null ? `${weather.visibility_km} km` : null },
          { icon: Gauge,       label: "Pressure",    value: weather.pressure_hpa != null ? `${weather.pressure_hpa} hPa` : null },
        ].map(({ icon: Icon, label, value }) => (
          <div key={label} style={{ background: "var(--bg-surface2)", borderRadius: 8, padding: "8px 10px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 4, marginBottom: 3 }}>
              <Icon size={10} color="var(--text-tertiary)" />
              <span style={{ fontSize: 9, color: "var(--text-tertiary)", letterSpacing: "0.06em" }}>{label.toUpperCase()}</span>
            </div>
            <div style={{ fontSize: 13, fontWeight: 600, color: "var(--text-primary)" }}>
              {value ?? <span style={{ color: "var(--text-tertiary)", fontWeight: 400, fontSize: 11 }}>–</span>}
            </div>
          </div>
        ))}
      </div>
      {weather.condition && (
        <div style={{ fontSize: 11, color: "var(--text-secondary)", textAlign: "center", marginBottom: 4 }}>
          {weather.condition}
        </div>
      )}
      <div style={{ fontSize: 9, color: "var(--text-tertiary)", textAlign: "right" }}>
        Weather at detected fire location · Source: {weather.source || "OpenWeather"}
      </div>
    </div>
  );
}

// ── Fire Risk Card ─────────────────────────────────────────────────────────

function FireRiskSection({ risk, loading }) {
  if (loading) {
    return (
      <div style={{ padding: "12px 0" }}>
        <SectionHeader emoji="⚠️" label="Fire Risk" />
        <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic" }}>
          Calculating risk…
        </div>
      </div>
    );
  }

  if (!risk) return null;

  const cfg = RISK_CONFIG[risk.risk_level] || RISK_CONFIG.unavailable;

  return (
    <div>
      <SectionHeader emoji="⚠️" label="Fire Risk" />

      {/* Risk badge */}
      <div style={{
        display: "inline-flex", alignItems: "center", gap: 8,
        padding: "6px 14px", borderRadius: 8, marginBottom: 10,
        background: cfg.bg, border: `1px solid ${cfg.border}`,
      }}>
        <div style={{ width: 8, height: 8, borderRadius: "50%", background: cfg.color, boxShadow: `0 0 6px ${cfg.color}` }} />
        <span style={{ fontSize: 13, fontWeight: 700, color: cfg.color }}>{cfg.label}</span>
      </div>

      {/* Explanation */}
      {risk.explanation && risk.risk_level !== "unavailable" && (
        <div style={{ fontSize: 11, color: "var(--text-secondary)", marginBottom: 8, lineHeight: 1.5 }}>
          {risk.explanation}
        </div>
      )}

      {/* Contributing factors */}
      {risk.factors && risk.factors.length > 0 && (
        <div style={{ marginBottom: 6 }}>
          <div style={{ fontSize: 10, fontWeight: 600, color: "var(--text-tertiary)", marginBottom: 5, textTransform: "uppercase", letterSpacing: "0.06em" }}>
            Risk factors
          </div>
          {risk.factors.map((f, i) => (
            <div key={i} style={{
              display: "flex", alignItems: "flex-start", gap: 6,
              fontSize: 11, color: "var(--text-secondary)", marginBottom: 4, lineHeight: 1.4,
            }}>
              <span style={{ color: cfg.color, marginTop: 2, flexShrink: 0 }}>▲</span>
              {f}
            </div>
          ))}
        </div>
      )}

      {/* Mitigating factors */}
      {risk.mitigating && risk.mitigating.length > 0 && (
        <div style={{ marginBottom: 6 }}>
          {risk.mitigating.map((f, i) => (
            <div key={i} style={{
              display: "flex", alignItems: "flex-start", gap: 6,
              fontSize: 11, color: "var(--text-secondary)", marginBottom: 4, lineHeight: 1.4,
            }}>
              <span style={{ color: "#34c759", marginTop: 2, flexShrink: 0 }}>▼</span>
              {f}
            </div>
          ))}
        </div>
      )}

      {/* Unavailable state */}
      {risk.risk_level === "unavailable" && (
        <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic", lineHeight: 1.5 }}>
          Insufficient live data for risk assessment ({risk.inputs_used || 0} inputs available, minimum 2 required).
        </div>
      )}

      {/* Disclaimer */}
      {risk.calculation_note && (
        <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 6, lineHeight: 1.4, fontStyle: "italic" }}>
          {risk.calculation_note}
        </div>
      )}
    </div>
  );
}

// ── Smoke Risk Card ────────────────────────────────────────────────────────

function SmokeRiskSection({ smoke, loading, showProxyLabel = false }) {
  if (loading) {
    return (
      <div style={{ padding: "12px 0" }}>
        <SectionHeader emoji="💨" label="Smoke Exposure Risk" />
        <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic" }}>
          Assessing smoke risk…
        </div>
      </div>
    );
  }

  if (!smoke) return null;

  const isUnavailable = smoke.status === "unavailable";
  const isProxy = smoke.source === "weather_proxy";
  const isAqi = smoke.source === "openweather_aqi";
  const smokeCfg = SMOKE_RISK_CONFIG[smoke.risk_level] || { label: smoke.risk_level?.toUpperCase(), color: "#888" };

  // Label the section clearly based on source
  const sectionLabel = isProxy
    ? "Smoke Exposure Risk (Proxy)"
    : isAqi
    ? "Smoke Exposure Risk (AQI-based)"
    : "Smoke Exposure Risk";

  return (
    <div>
      <SectionHeader emoji="💨" label={sectionLabel} />
      {isUnavailable ? (
        <>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic", marginBottom: 4 }}>
            Smoke risk assessment unavailable
          </div>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", lineHeight: 1.5 }}>
            {smoke.reason || "Neither AQI nor weather data available at this fire location."}
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 4 }}>Source: OpenWeather (unavailable)</div>
        </>
      ) : (
        <>
          <div style={{
            display: "inline-flex", alignItems: "center", gap: 8,
            padding: "5px 12px", borderRadius: 8, marginBottom: 8,
            background: `${smokeCfg.color}15`, border: `1px solid ${smokeCfg.color}40`,
          }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: smokeCfg.color }}>
              {smokeCfg.label}
            </span>
          </div>
          {/* Show AQI index prominently when available */}
          {smoke.aqi_index != null && (
            <InfoRow
              label="OpenWeather AQI Index"
              value={<span style={{ color: smoke.aqi_index >= 4 ? "#ff5c2b" : smoke.aqi_index === 3 ? "#ff9f0a" : "#34c759" }}>
                {smoke.aqi_index} — {smoke.aqi_label || ""}
              </span>}
            />
          )}
          {smoke.pm2_5 != null && <InfoRow label="PM2.5" value={`${smoke.pm2_5.toFixed(1)} μg/m³`} />}
          {smoke.wind_direction && (
            <InfoRow label="Wind direction" value={smoke.wind_direction} />
          )}
          {smoke.wind_speed_kmh != null && (
            <InfoRow label="Wind speed" value={`${smoke.wind_speed_kmh} km/h`} />
          )}
          {/* Always show the derivation note */}
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 6, fontStyle: "italic", lineHeight: 1.4 }}>
            {isProxy
              ? "⚠ Derived proxy — estimated from wind speed and humidity. Not a confirmed smoke detection."
              : isAqi
              ? "Based on OpenWeather Air Pollution API (AQI 1–5 scale). Not a direct smoke measurement."
              : smoke.reason || ""}
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 4 }}>
            Source: {isProxy ? "Weather proxy (wind + humidity at fire coords)" : isAqi ? "OpenWeather Air Pollution API" : smoke.source || "Model"}
          </div>
        </>
      )}
    </div>
  );
}

// ── Hotspot Progression ────────────────────────────────────────────────────

function ProgressionSection({ progression }) {
  if (!progression) return null;

  if (!progression.has_estimate) {
    return (
      <div style={{ padding: "10px 0", borderTop: "1px solid var(--border)" }}>
        <SectionHeader emoji="🔥" label="Hotspot Progression" />
        <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic", lineHeight: 1.5 }}>
          {progression.note || "Insufficient observations to estimate progression."}
        </div>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 4 }}>
          Detections used: {progression.observations_used || 1}
        </div>
      </div>
    );
  }

  return (
    <div style={{ padding: "10px 0", borderTop: "1px solid var(--border)" }}>
      <SectionHeader emoji="🔥" label="Observed Hotspot Progression" />
      <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 8 }}>
        <div style={{
          width: 48, height: 48, borderRadius: "50%",
          background: "var(--spread-glow)", border: "1px solid var(--spread)",
          display: "flex", alignItems: "center", justifyContent: "center",
        }}>
          <ArrowUpRight size={24} color="var(--spread)" style={{
            transform: `rotate(${(progression.direction_degrees || 0) - 45}deg)`,
            transition: "transform 0.3s",
          }} />
        </div>
        <div>
          <div style={{ fontSize: 18, fontWeight: 700, color: "var(--text-primary)" }}>
            {progression.direction_compass || "--"}
          </div>
          {progression.speed_kmh != null && (
            <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
              ~{progression.speed_kmh} km/h
            </div>
          )}
        </div>
      </div>
      <div style={{ fontSize: 10, color: "var(--text-tertiary)", lineHeight: 1.5, fontStyle: "italic" }}>
        {progression.note}
      </div>
      <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 4 }}>
        Confidence: {progression.confidence || "low"} · Detections: {progression.observations_used}
      </div>
    </div>
  );
}

// ── Shelter Row ────────────────────────────────────────────────────────────

function ShelterRow({ shelter, index, isSelected, onShowRoute, routeLoading, routeData }) {
  const rankColors = ["#34c759", "#ffd60a", "#ff9f0a", "#ff5c2b"];
  const color = rankColors[Math.min(index, rankColors.length - 1)];
  const unavailable = routeData?.route_unavailable;
  const routeReady = routeData && !unavailable && !routeLoading && routeData.via_osrm;

  // Determine button label and style based on route state
  let btnLabel, btnColor, btnBg, btnBorder;
  if (routeLoading) {
    // Actively requesting — waiting for OSRM response
    btnLabel = "Requesting route from OSRM…";
    btnColor = "var(--text-tertiary)";
    btnBg = "transparent";
    btnBorder = "var(--border)";
  } else if (unavailable) {
    // OSRM returned route_unavailable — no line drawn
    btnLabel = "Route Unavailable";
    btnColor = "#ff9f0a";
    btnBg = "rgba(255,159,10,0.08)";
    btnBorder = "rgba(255,159,10,0.4)";
  } else if (routeReady) {
    // OSRM returned valid road geometry — line is on map
    btnLabel = "Route Shown on Map";
    btnColor = "#34c759";
    btnBg = "rgba(52,199,89,0.10)";
    btnBorder = "rgba(52,199,89,0.35)";
  } else if (isSelected && !routeData) {
    // Selected but route not yet loaded — do NOT claim it's shown
    btnLabel = "Loading route…";
    btnColor = "var(--text-tertiary)";
    btnBg = "transparent";
    btnBorder = "var(--border)";
  } else {
    // Default: not yet selected
    btnLabel = "View Route";
    btnColor = "var(--text-secondary)";
    btnBg = "transparent";
    btnBorder = "var(--border-strong)";
  }

  return (
    <div style={{
      background: isSelected ? `${color}12` : "var(--bg-surface2)",
      border: `1px solid ${isSelected ? color : "var(--border)"}`,
      borderRadius: 8, padding: "10px 12px", marginBottom: 6,
      transition: "all 0.2s",
    }}>
      {/* Shelter name + REFERENCE DATA badge */}
      <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", marginBottom: 6 }}>
        <div style={{ flex: 1 }}>
          <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-primary)", marginBottom: 2, display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <span style={{
              display: "inline-flex", alignItems: "center", justifyContent: "center",
              width: 18, height: 18, borderRadius: "50%",
              background: color, color: "#000", fontSize: 9, fontWeight: 700,
              flexShrink: 0,
            }}>{index + 1}</span>
            <span>{shelter.name}</span>
            <span style={{
              fontSize: 8, fontWeight: 700, color: "#ff9f0a",
              background: "rgba(255,159,10,0.15)", border: "1px solid rgba(255,159,10,0.35)",
              borderRadius: 3, padding: "1px 4px", letterSpacing: "0.04em", flexShrink: 0,
            }}>REFERENCE DATA</span>
          </div>

          {/* Straight-line distance — explicitly labeled to distinguish from road distance */}
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", display: "flex", gap: 8, flexWrap: "wrap" }}>
            <span>
              Straight-line: {shelter.distance_km != null
                ? `${shelter.distance_km} km`
                : "Distance unknown"}
            </span>
          </div>
        </div>
      </div>

      {/* Capacity and Availability as labeled fields — always show, never guess */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, marginBottom: 8 }}>
        <div style={{ background: "var(--bg-surface)", borderRadius: 5, padding: "5px 8px" }}>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginBottom: 2, letterSpacing: "0.05em", textTransform: "uppercase" }}>Capacity</div>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic" }}>
            {shelter.capacity != null ? `~${shelter.capacity}` : "Unknown"}
          </div>
        </div>
        <div style={{ background: "var(--bg-surface)", borderRadius: 5, padding: "5px 8px" }}>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginBottom: 2, letterSpacing: "0.05em", textTransform: "uppercase" }}>Availability</div>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic" }}>Unknown</div>
        </div>
      </div>

      {/* Route result — OSRM success */}
      {routeReady && (
        <div style={{
          fontSize: 10, color: "var(--text-secondary)", marginBottom: 6,
          background: "rgba(52,199,89,0.08)", borderRadius: 5, padding: "6px 8px",
          border: "1px solid rgba(52,199,89,0.2)",
        }}>
          <div style={{ color: "#34c759", fontWeight: 600, marginBottom: 3, fontSize: 11 }}>✓ Road Route Available</div>
          <div>Road distance: <strong>{routeData.distance_km} km</strong></div>
          <div>Est. travel time: <strong>{routeData.eta_minutes} min</strong></div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2 }}>
            Source: OSRM · Road routing verified
          </div>
          {routeData.origin_lat != null && (
            <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 1 }}>
              Origin: {routeData.origin_lat.toFixed(5)}, {routeData.origin_lng.toFixed(5)}
            </div>
          )}
        </div>
      )}

      {/* Route result — unavailable: visually distinct from success */}
      {unavailable && (
        <div style={{
          fontSize: 10, marginBottom: 6,
          background: "rgba(136,136,136,0.08)", borderRadius: 5, padding: "6px 8px",
          border: "1px solid rgba(136,136,136,0.25)",
        }}>
          <div style={{ color: "#888", fontWeight: 600, marginBottom: 2, display: "flex", alignItems: "center", gap: 4 }}>
            <AlertTriangle size={10} color="#ff9f0a" />
            <span style={{ color: "#ff9f0a" }}>Road route unavailable</span>
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", lineHeight: 1.4 }}>
            Road routing could not be verified. OSRM returned no valid route.
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2 }}>Source: OSRM</div>
          {/* Show straight-line geographic distance as reference only — clearly labeled */}
          {routeData.distance_km != null && (
            <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2, fontStyle: "italic" }}>
              Geographic straight-line reference: {routeData.distance_km} km — NOT a road distance
            </div>
          )}
        </div>
      )}

      <button
        id={`shelter-route-btn-${shelter.id}`}
        onClick={() => onShowRoute(shelter.id)}
        disabled={routeLoading}
        style={{
          width: "100%", padding: "6px 0", borderRadius: 6,
          border: `1px solid ${btnBorder}`,
          background: btnBg,
          color: btnColor,
          fontSize: 11, fontWeight: 600, cursor: routeLoading ? "wait" : "pointer",
          display: "flex", alignItems: "center", justifyContent: "center", gap: 6,
          transition: "all 0.2s", opacity: routeLoading ? 0.6 : 1,
        }}
      >
        <Route size={11} />
        {btnLabel}
      </button>
    </div>
  );
}

// ── Data Sources (collapsible) ─────────────────────────────────────────────

function DataSourcesSection({ fire, weather, geocodingSource }) {
  const [open, setOpen] = useState(false);
  const isDemo = fire?.source_mode === "demo";

  return (
    <div style={{ borderTop: "1px solid var(--border)", paddingTop: 8 }}>
      <button
        onClick={() => setOpen(o => !o)}
        style={{
          display: "flex", alignItems: "center", gap: 6, width: "100%",
          background: "none", border: "none", cursor: "pointer", padding: "4px 0",
          color: "var(--text-tertiary)", fontSize: 10, textAlign: "left",
        }}
      >
        <Info size={10} />
        Technical Details & Data Sources
        {open ? <ChevronUp size={10} /> : <ChevronDown size={10} />}
      </button>

      {open && (
        <div style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 4 }}>
          {[
            { label: "Fire detection", value: fire?.source_product
                ? `NASA FIRMS (${fire.source_product.replace(/_/g, " ")})`
                : "NASA FIRMS / VIIRS NRT" },
            { label: "Forest filter", value: "Development GIS approximation (not official FSI data)" },
            { label: "Location",      value: geocodingSource || "Nominatim / OpenStreetMap" },
            { label: "Weather",       value: weather ? "OpenWeather (at exact fire coords)" : "unavailable" },
            { label: "Risk model",    value: isDemo ? "Illustrative (demo)" : "Real inputs: FIRMS + weather" },
            { label: "Smoke model",   value: "OpenWeather AQI (primary) / weather proxy (fallback)" },
            { label: "Shelter data",  value: "Reference data (unverified — not confirmed emergency shelters)" },
            { label: "Routing",       value: "OSRM road routing / OpenStreetMap" },
          ].map(({ label, value }) => (
            <div key={label} style={{ display: "flex", justifyContent: "space-between", gap: 8, fontSize: 10 }}>
              <span style={{ color: "var(--text-tertiary)", flexShrink: 0 }}>{label}</span>
              <span style={{ color: "var(--text-secondary)", textAlign: "right", fontFamily: "JetBrains Mono, monospace", fontSize: 9 }}>{value}</span>
            </div>
          ))}
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 4, lineHeight: 1.5, fontStyle: "italic" }}>
            Coordinates: {fire?.lat?.toFixed(6)}, {fire?.lng?.toFixed(6)}
            <br />All intelligence is derived from these satellite detection coordinates.
          </div>
        </div>
      )}
    </div>
  );
}

// ── Main FireDetailPanel ───────────────────────────────────────────────────

export default function FireDetailPanel({ fire, shelters, onClose, onFlyTo, onRoutesChange }) {
  const navigate = useNavigate();
  const [weather, setWeather]               = useState(fire?.weather ?? undefined);
  const [risk, setRisk]                     = useState(null);
  const [smoke, setSmoke]                   = useState(null);
  const [progression, setProgression]       = useState(null);
  const [loadingExtra, setLoadingExtra]     = useState(true);
  const [nearbyShelters, setNearbyShelters] = useState([]);
  const [loadingShelters, setLoadingShelters] = useState(false);
  const [selectedShelterId, setSelectedShelterId] = useState(null);
  const [routesByShelterId, setRoutesByShelterId] = useState({});
  const [routeLoading, setRouteLoading]     = useState(false);
  const [routesVisible, setRoutesVisible]   = useState(false);
  // Stale-route guard: each route request gets a unique ID.
  // If the fire changes before the response returns, we discard the stale result.
  const routeRequestIdRef = useRef(0);

  // Detect mobile/tablet viewport for bottom-sheet layout
  const [isMobile, setIsMobile] = useState(() => window.innerWidth < 900);
  useEffect(() => {
    const handler = () => setIsMobile(window.innerWidth < 900);
    window.addEventListener("resize", handler);
    return () => window.removeEventListener("resize", handler);
  }, []);

  // Load all per-fire intelligence when fire changes
  useEffect(() => {
    if (!fire?.id) return;
    let cancelled = false;

    // Reset state for new fire — ensures no cross-fire data contamination
    setSelectedShelterId(null);
    setRoutesByShelterId({});
    setRoutesVisible(false);
    setRisk(null);
    setSmoke(null);
    setProgression(null);
    if (onRoutesChange) onRoutesChange([]);

    async function loadFireData() {
      setLoadingExtra(true);
      setLoadingShelters(true);

      // ── Load all in parallel; each is independent ─────────────────────────

      // 1. Weather (exact fire coordinates)
      const weatherPromise = (async () => {
        if (fire.weather) return fire.weather;
        try { return await api.getFireWeather(fire.id); }
        catch { return null; }
      })();

      // 2. Fire risk (from real inputs)
      const riskPromise = (async () => {
        try { return await api.getFireRisk(fire.id); }
        catch { return null; }
      })();

      // 3. Smoke risk (per-fire, exact coords)
      const smokePromise = (async () => {
        try { return await api.getFireSmoke(fire.id); }
        catch { return null; }
      })();

      // 4. Progression estimate
      const progressionPromise = (async () => {
        try { return await api.getFireProgression(fire.id); }
        catch { return null; }
      })();

      // 5. Nearby shelters — max 20 km from fire, sorted nearest→farthest
      const sheltersPromise = (async () => {
        try {
          // max_count=10 covers all realistic shelters within 20 km
          // max_km=20 enforces the 20 km hard limit at the backend
          const nearby = await api.getFireShelters(fire.id, 10, 20);
          return Array.isArray(nearby) ? nearby : [];
        } catch {
          // Backend shelter API failed — return empty.
          // Do NOT compute client-side: the client-side calculation
          // bypasses the max_km radius filter and uses inaccurate flat-earth math.
          // If no shelters are available, the UI correctly shows "No reference shelter found within 20 km".
          return [];
        }
      })();

      const [wx, rsk, smk, prog, nearby] = await Promise.all([
        weatherPromise, riskPromise, smokePromise, progressionPromise, sheltersPromise,
      ]);

      if (!cancelled) {
        setWeather(wx ?? null);
        setRisk(rsk ?? null);
        setSmoke(smk ?? null);
        setProgression(prog ?? null);
        setNearbyShelters(nearby);
        setLoadingExtra(false);
        setLoadingShelters(false);
      }
    }

    loadFireData();
    return () => { cancelled = true; };
  }, [fire?.id]);

  const handleShowRoute = useCallback(async (shelterId) => {
    if (selectedShelterId === shelterId) {
      setSelectedShelterId(null);
      setRoutesVisible(false);
      if (onRoutesChange) onRoutesChange([]);
      return;
    }

    setSelectedShelterId(shelterId);
    setRoutesVisible(true);

    if (routesByShelterId[shelterId]) {
      if (onRoutesChange) onRoutesChange([routesByShelterId[shelterId]]);
      return;
    }

    // ── Stale-route guard ────────────────────────────────────────────────────
    // Increment the request counter. When the async response returns, we check
    // whether the counter still matches. If the fire changed in the meantime,
    // the counter won't match and we discard the result.
    routeRequestIdRef.current += 1;
    const thisRequestId = routeRequestIdRef.current;
    const thisFireId = fire?.id;

    setRouteLoading(true);
    try {
      const routes = await api.getFireRoutes(thisFireId, shelterId);

      // Discard if a newer request was made (rapid fire switching)
      if (routeRequestIdRef.current !== thisRequestId) return;

      const route = Array.isArray(routes) && routes.length > 0 ? routes[0] : null;
      if (route) {
        setRoutesByShelterId(prev => ({ ...prev, [shelterId]: route }));
        if (onRoutesChange) onRoutesChange([route]);
      } else {
        if (onRoutesChange) onRoutesChange([]);
      }
    } catch {
      // Discard stale error responses too
      if (routeRequestIdRef.current !== thisRequestId) return;

      const fallback = {
        fire_id: thisFireId, shelter_id: shelterId,
        shelter_name: "", path: [], route_unavailable: true,
        unavailable_reason: "Could not reach routing service",
        is_estimated: false, via_osrm: false,
      };
      setRoutesByShelterId(prev => ({ ...prev, [shelterId]: fallback }));
      if (onRoutesChange) onRoutesChange([fallback]);
    } finally {
      if (routeRequestIdRef.current === thisRequestId) {
        setRouteLoading(false);
      }
    }
  }, [fire?.id, selectedShelterId, routesByShelterId, onRoutesChange]);

  const handleShowAllRoutes = useCallback(async () => {
    if (!nearbyShelters.length) return;

    // Stale-route guard — same pattern as single-shelter handler
    routeRequestIdRef.current += 1;
    const thisRequestId = routeRequestIdRef.current;
    const thisFireId = fire?.id;

    setRouteLoading(true);
    try {
      const allRoutes = await api.getFireRoutes(thisFireId);

      // Discard if a newer request was issued (rapid fire switching)
      if (routeRequestIdRef.current !== thisRequestId) return;

      const routeMap = {};
      allRoutes.forEach(r => { routeMap[r.shelter_id] = r; });
      setRoutesByShelterId(routeMap);
      setRoutesVisible(true);
      setSelectedShelterId(null);
      if (onRoutesChange) onRoutesChange(allRoutes.filter(r => !r.route_unavailable));
    } catch {
      // Discard stale error too
      if (routeRequestIdRef.current !== thisRequestId) return;
      // silently ignore — show unavailable in individual rows
    } finally {
      if (routeRequestIdRef.current === thisRequestId) {
        setRouteLoading(false);
      }
    }
  }, [fire?.id, nearbyShelters, onRoutesChange]);

  const handleHideRoutes = useCallback(() => {
    setSelectedShelterId(null);
    setRoutesVisible(false);
    if (onRoutesChange) onRoutesChange([]);
  }, [onRoutesChange]);

  if (!fire) return null;

  const conf = CONFIDENCE_LABELS[fire.confidence] || CONFIDENCE_LABELS.nominal;
  const isDemo = fire.source_mode === "demo";

  const ageStr = fire.data_age_minutes != null
    ? (fire.data_age_minutes < 1 ? "just now"
      : fire.data_age_minutes < 60 ? `${Math.round(fire.data_age_minutes)} min ago`
      : `${(fire.data_age_minutes / 60).toFixed(1)}h ago`)
    : fire.detectedHoursAgo != null ? `${fire.detectedHoursAgo}h ago` : "--";

  // Village/locality display — show "Locality unavailable" if geocoding fails
  const villageDisplay = (fire.village && fire.village !== "unavailable") ? fire.village : null;
  const districtDisplay = (fire.district && fire.district !== "unavailable") ? fire.district : null;
  const stateDisplay = (fire.state && fire.state !== "unavailable") ? fire.state : null;

  // Panel layout: right-side panel on desktop/tablet, bottom sheet on mobile
  const panelStyle = isMobile ? {
    position: "fixed",
    bottom: 0, left: 0, right: 0,
    maxHeight: "88vh",
    borderRadius: "20px 20px 0 0",
    borderTop: "1px solid var(--border-strong)",
    borderLeft: "none",
    boxShadow: "0 -12px 40px rgba(0,0,0,0.25), 0 -2px 8px rgba(0,0,0,0.15)",
    animation: "slideUp 0.35s cubic-bezier(0.25,0.46,0.45,0.94) both",
    overflowY: "auto",
    WebkitOverflowScrolling: "touch",
  } : {
    position: "absolute",
    top: 0, right: 0, bottom: 0,
    width: "clamp(360px, 28vw, 460px)",
    borderLeft: "1px solid var(--border-strong)",
    boxShadow: "var(--shadow-panel)",
    animation: "slideLeft 0.3s cubic-bezier(0.25,0.46,0.45,0.94) both",
    overflowY: "auto",
    WebkitOverflowScrolling: "touch",
  };

  return (
    <div
      role="dialog"
      aria-label="Forest Fire Hotspot Details"
      style={{
        background: "var(--bg-glass)",
        backdropFilter: "blur(24px) saturate(180%)",
        WebkitBackdropFilter: "blur(24px) saturate(180%)",
        zIndex: 1400,
        display: "flex",
        flexDirection: "column",
        ...panelStyle,
      }}
    >
      {/* Mobile drag handle */}
      {isMobile && (
        <div style={{ display: "flex", justifyContent: "center", padding: "8px 0 4px" }}>
          <div style={{ width: 40, height: 4, borderRadius: 2, background: "var(--border-strong)" }} />
        </div>
      )}

      {/* ── Header ──────────────────────────────────────────────────────── */}
      <div style={{
        display: "flex", alignItems: "flex-start", justifyContent: "space-between",
        padding: "14px 16px 12px", borderBottom: "1px solid var(--border)", flexShrink: 0,
      }}>
        <div style={{ flex: 1, minWidth: 0 }}>
          {/* Title row */}
          <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 4, flexWrap: "wrap" }}>
            <div style={{ fontSize: 9, fontWeight: 700, letterSpacing: "0.1em", color: "var(--ember)", textTransform: "uppercase" }}>
              🔥 {fire.forest_status === "forest" ? "Forest Fire Hotspot" : "Thermal Detection"}
            </div>
            {isDemo && (
              <span style={{ fontSize: 8, color: "var(--smoke)", background: "var(--smoke-dim)", border: "1px solid rgba(0,130,160,0.3)", borderRadius: 3, padding: "1px 4px", fontWeight: 700 }}>DEMO</span>
            )}
            {fire.forest_status === "forest" && !isDemo && (
              <span style={{ fontSize: 8, color: "var(--green)", background: "rgba(26,153,64,0.10)", border: "1px solid rgba(26,153,64,0.28)", borderRadius: 3, padding: "1px 4px", fontWeight: 700 }}>FOREST</span>
            )}
            {!isDemo && (
              <span style={{ fontSize: 8, color: "var(--green)", background: "rgba(26,153,64,0.08)", border: "1px solid rgba(26,153,64,0.20)", borderRadius: 3, padding: "1px 4px", fontWeight: 700 }}>● LIVE</span>
            )}
          </div>

          {/* Village/locality headline */}
          <div style={{ fontSize: 14, fontWeight: 700, color: "var(--text-primary)", lineHeight: 1.2, marginBottom: 2 }}>
            {villageDisplay || (
              <span style={{ color: "var(--text-tertiary)", fontWeight: 400, fontSize: 12, fontStyle: "italic" }}>Locality unavailable</span>
            )}
          </div>
          {(districtDisplay || stateDisplay) && (
            <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
              {[districtDisplay, stateDisplay].filter(Boolean).join(", ")}
            </div>
          )}

          {/* Coordinates */}
          <div style={{ fontSize: 10, color: "var(--text-tertiary)", fontFamily: "JetBrains Mono, monospace", marginTop: 3 }}>
            {fire.lat?.toFixed(6)}, {fire.lng?.toFixed(6)}
          </div>

          {/* Detected time */}
          <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 2 }}>
            Detected: {ageStr}
          </div>
        </div>

        <button onClick={onClose} aria-label="Close panel" style={{
          background: "none", border: "none", cursor: "pointer",
          color: "var(--text-tertiary)", padding: 6, borderRadius: 8, display: "flex", flexShrink: 0,
        }}
          onMouseEnter={(e) => { e.currentTarget.style.background = "var(--bg-glass-hover)"; e.currentTarget.style.color = "var(--text-primary)"; }}
          onMouseLeave={(e) => { e.currentTarget.style.background = "none"; e.currentTarget.style.color = "var(--text-tertiary)"; }}
        >
          <X size={16} />
        </button>
      </div>

      {/* ── Body ────────────────────────────────────────────────────────── */}
      <div style={{ padding: "14px 16px", display: "flex", flexDirection: "column", gap: 12 }}>

        {/* 1. Location */}
        <div>
          <SectionHeader emoji="📍" label="Exact Location" />
          <InfoRow label="Village / Locality"
            value={villageDisplay || <span style={{ fontStyle: "italic", color: "var(--text-tertiary)" }}>Locality unavailable</span>} />
          {fire.mandal && fire.mandal !== "unavailable" && (
            <InfoRow label="Mandal / Block" value={fire.mandal} />
          )}
          <InfoRow label="District" value={districtDisplay || null} />
          <InfoRow label="State" value={stateDisplay || null} />
          <InfoRow label="Coordinates" value={`${fire.lat?.toFixed(6)}, ${fire.lng?.toFixed(6)}`} mono />
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 5, fontStyle: "italic" }}>
            Location derived from satellite detection coordinates.
            {fire.geo_source ? ` · Source: ${fire.geo_source}` : ""}
          </div>
        </div>

        {/* 2. Detection Details */}
        <div>
          <SectionHeader emoji="🛰" label="Detection Details" />
          <InfoRow label="Detected" value={ageStr} />
          <InfoRow label="Confidence" value={
            <span style={{ color: conf.color, fontWeight: 600 }}>{conf.label}</span>
          } />
          {fire.frp != null && (
            <InfoRow label="FRP (Fire Radiative Power)" value={`${fire.frp.toFixed(1)} MW`} mono />
          )}
          <InfoRow label="Satellite" value={fire.satellite} />
          <InfoRow label="Sensor" value={fire.sensor} />
          <InfoRow label="Source"
            value={fire.source_product
              ? `NASA FIRMS · ${fire.source_product.replace(/_/g, " ")}`
              : "NASA FIRMS · Near Real-Time"}
          />
        </div>

        {/* 3. Forest GIS Classification (LIVE mode only) */}
        {!isDemo && (
          <div>
            <SectionHeader emoji="🌲" label="Forest Classification" />
            {fire.forest_status === "forest" ? (
              <>
                <InfoRow label="GIS Status" value={
                  <span style={{ color: "var(--green)", fontWeight: 600 }}>✓ Forest Zone</span>
                } />
                {fire.forest_class && <InfoRow label="Forest Class" value={fire.forest_class} />}
                {fire.forest_region && <InfoRow label="Primary Region" value={fire.forest_region} />}
                {Array.isArray(fire.forest_regions) && fire.forest_regions.length > 1 && (
                  <InfoRow label="All Matching Regions" value={fire.forest_regions.join(", ")} />
                )}
                <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 6, lineHeight: 1.5, fontStyle: "italic" }}>
                  ⚠ This detection is within a known North India forest polygon (GIS approximation — not official FSI data). It is a <strong>potential</strong> forest fire — NOT confirmed without field verification.
                </div>
              </>
            ) : (
              <>
                <InfoRow label="GIS Status" value={
                  <span style={{ color: "var(--text-tertiary)", fontStyle: "italic" }}>Not classified</span>
                } />
              </>
            )}
          </div>
        )}

        {/* 4. Weather */}
        <div style={{ borderTop: "1px solid var(--border)", paddingTop: 10 }}>
          {loadingExtra ? (
            <div style={{ fontSize: 11, color: "var(--text-tertiary)", textAlign: "center", padding: "12px 0" }}>
              Loading weather, risk & smoke data…
            </div>
          ) : (
            <WeatherSection weather={weather} />
          )}
        </div>

        {/* 5. Fire Risk */}
        <div style={{ borderTop: "1px solid var(--border)", paddingTop: 10 }}>
          {!loadingExtra && <FireRiskSection risk={risk} loading={false} />}
          {loadingExtra && <FireRiskSection risk={null} loading={true} />}
        </div>

        {/* 6. Smoke Risk */}
        <div style={{ borderTop: "1px solid var(--border)", paddingTop: 10 }}>
          {!loadingExtra && <SmokeRiskSection smoke={smoke} loading={false} showProxyLabel={true} />}
          {loadingExtra && <SmokeRiskSection smoke={null} loading={true} showProxyLabel={false} />}
        </div>

        {/* 7. Hotspot Progression */}
        {!loadingExtra && <ProgressionSection progression={progression} />}

        {/* 8. Shelters & Evacuation Routes */}
        <div style={{ borderTop: "1px solid var(--border)", paddingTop: 10 }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
            <SectionHeader emoji="🏠" label="Reference Shelter Locations & Routes" />
            {nearbyShelters.length > 0 && routesVisible && (
              <button
                onClick={handleHideRoutes}
                style={{
                  fontSize: 9, color: "var(--text-tertiary)", background: "none",
                  border: "1px solid var(--border)", borderRadius: 4,
                  padding: "2px 6px", cursor: "pointer",
                }}
              >
                Hide Routes
              </button>
            )}
          </div>

          {/* Persistent REFERENCE DATA disclaimer — always visible, not hidden in docs */}
          <div style={{
            display: "flex", alignItems: "flex-start", gap: 8,
            fontSize: 9, color: "#ff9f0a", marginBottom: 8, lineHeight: 1.5,
            padding: "6px 10px", background: "rgba(255,159,10,0.08)",
            borderRadius: 6, border: "1px solid rgba(255,159,10,0.25)",
          }}>
            <span style={{ fontWeight: 700, letterSpacing: "0.05em", flexShrink: 0 }}>REFERENCE DATA</span>
            <span style={{ color: "var(--text-tertiary)" }}>
              These are reference locations (government buildings, community halls). Capacity, availability, and operational status are NOT independently verified by FireSight AI. Always follow official emergency guidance.
            </span>
          </div>

          {loadingShelters ? (
            <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic", padding: "8px 0" }}>
              Finding nearby shelters…
            </div>
          ) : nearbyShelters.length === 0 ? (
            <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic", padding: "8px 0" }}>
              No reference shelter found within 20 km of this fire location.
            </div>
          ) : (
            <>
              {nearbyShelters.map((s, idx) => (
                <ShelterRow
                  key={s.id}
                  shelter={s}
                  index={idx}
                  isSelected={selectedShelterId === s.id}
                  onShowRoute={handleShowRoute}
                  routeLoading={routeLoading && selectedShelterId === s.id}
                  routeData={routesByShelterId[s.id] || null}
                />
              ))}

              <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
                <button
                  onClick={handleShowAllRoutes}
                  disabled={routeLoading}
                  style={{
                    flex: 1, padding: "7px 0", borderRadius: 7,
                    cursor: routeLoading ? "wait" : "pointer",
                    background: "var(--bg-surface2)", border: "1px solid var(--border-strong)",
                    color: "var(--text-secondary)", fontSize: 11, fontWeight: 600,
                    display: "flex", alignItems: "center", justifyContent: "center", gap: 5,
                    opacity: routeLoading ? 0.6 : 1,
                  }}
                >
                  <Route size={11} />
                  {routeLoading ? "Requesting routes from OSRM…" : "Show All Evacuation Routes"}
                </button>
              </div>

              <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 8, lineHeight: 1.5 }}>
                Solid lines = verified OSRM road route. Distances from fire coordinates (Haversine, straight-line).
                Road routes only drawn when OSRM returns a valid response.
              </div>
            </>
          )}
        </div>

        {/* 9. Action buttons */}
        <div style={{ display: "flex", gap: 8, marginTop: 4, flexWrap: "wrap" }}>
          <button
            onClick={() => onFlyTo && onFlyTo(fire.lat, fire.lng, 14)}
            style={{
              flex: 1, minWidth: 80, padding: "9px 0", borderRadius: 8, cursor: "pointer",
              background: "var(--bg-surface2)", border: "1px solid var(--border-strong)",
              color: "var(--text-secondary)", fontSize: 11, fontWeight: 600,
              display: "flex", alignItems: "center", justifyContent: "center", gap: 5,
            }}
          >
            <MapPin size={12} /> View on Map
          </button>
          <button
            onClick={() => navigate(`/intelligence/${fire.id}`)}
            style={{
              flex: 1, minWidth: 80, padding: "9px 0", borderRadius: 8, cursor: "pointer",
              background: "var(--ember-dim)", border: "1px solid rgba(255,92,43,0.3)",
              color: "var(--ember)", fontSize: 11, fontWeight: 600,
              display: "flex", alignItems: "center", justifyContent: "center", gap: 5,
            }}
          >
            🔥 Intelligence
          </button>
          <button
            onClick={() => navigate(`/ai-proof/${fire.id}`)}
            style={{
              flex: 1, minWidth: 80, padding: "9px 0", borderRadius: 8, cursor: "pointer",
              background: "rgba(52,199,89,0.08)", border: "1px solid rgba(52,199,89,0.25)",
              color: "#1a9940", fontSize: 11, fontWeight: 600,
              display: "flex", alignItems: "center", justifyContent: "center", gap: 5,
            }}
          >
            <ShieldCheck size={12} /> AI Proof
          </button>
        </div>

        {/* 10. Data Sources (collapsible) */}
        <DataSourcesSection fire={fire} weather={weather} geocodingSource={fire.geo_source} />

      </div>
    </div>
  );
}
