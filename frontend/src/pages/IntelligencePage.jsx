import { useState, useEffect, useRef, useCallback } from "react";
import { useParams, useNavigate } from "react-router-dom";
import {
  ArrowLeft, BarChart2, Map as MapIcon, Thermometer, Wind, Droplets,
  Eye, Gauge, CloudFog, MapPin, Activity, ChevronDown, ChevronUp,
  Route, AlertTriangle, X, Navigation, ShieldCheck, TrendingUp,
  Users, Info, Layers,
} from "lucide-react";
import { MapContainer, TileLayer, Marker, Polyline, Tooltip, useMap } from "react-leaflet";
import L from "leaflet";
import { api } from "../api/client";
// VerificationSection moved to dedicated AIProofPage (/ai-proof/:fireId)
import SmokeRiskVisualization from "../components/SmokeRiskVisualization";

// ---------------------------------------------------------------------------
// IntelligencePage — Full-page Detailed Intelligence for a specific fire
//
// Route: /intelligence/:fireId
// Fetches: GET /api/fires/{fireId}/intelligence
// Phase 2+3: Now includes inline route workflow with mini Leaflet map
// ---------------------------------------------------------------------------

// Fix Leaflet default icon for bundlers
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png",
  iconUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png",
  shadowUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png",
});

// ── Icon creators ──────────────────────────────────────────────────────────

function createFireMarkerIcon() {
  return L.divIcon({
    className: "",
    html: `<div style="width:20px;height:20px;border-radius:50%;background:radial-gradient(circle at 40% 35%,#fff8f0 0%,#ffcc44 20%,#ff6a00 55%,#cc3300 100%);box-shadow:0 0 10px rgba(255,100,0,0.9),0 0 20px rgba(255,50,0,0.5);border:1px solid rgba(255,80,0,0.3);"></div>`,
    iconSize: [20, 20],
    iconAnchor: [10, 10],
  });
}

function createShelterMarkerIcon(isSelected) {
  const border = isSelected ? "2px solid #34c759" : "2px solid #1a9940";
  const shadow = isSelected ? "0 0 10px rgba(52,199,89,0.8)" : "0 2px 10px rgba(0,0,0,0.15)";
  return L.divIcon({
    className: "",
    html: `<div style="width:28px;height:28px;border-radius:8px;background:rgba(255,255,255,0.92);border:${border};display:flex;align-items:center;justify-content:center;box-shadow:${shadow};backdrop-filter:blur(4px);">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#1a9940" stroke-width="2.2">
        <path d="M12 2l9 4.5V12c0 5-3.6 8.7-9 10.5C6.6 20.7 3 17 3 12V6.5L12 2z"/>
      </svg>
    </div>`,
    iconSize: [28, 28],
    iconAnchor: [14, 14],
    popupAnchor: [0, -18],
  });
}

// ── Map helpers ────────────────────────────────────────────────────────────

function MapInvalidateOnMount() {
  const map = useMap();
  useEffect(() => {
    const t1 = setTimeout(() => map.invalidateSize(), 0);
    const t2 = setTimeout(() => map.invalidateSize(), 300);
    const onResize = () => map.invalidateSize();
    window.addEventListener("resize", onResize);
    return () => { clearTimeout(t1); clearTimeout(t2); window.removeEventListener("resize", onResize); };
  }, [map]);
  return null;
}

function FitMapBounds({ fireLat, fireLng, route, shelterLat, shelterLng }) {
  const map = useMap();
  const lastKey = useRef(null);

  useEffect(() => {
    const hasRoute = route && route.via_osrm && route.path && route.path.length >= 2;
    const key = hasRoute
      ? `route:${route.path.length}`
      : (shelterLat != null ? `shelter:${shelterLat},${shelterLng}` : `fire:${fireLat},${fireLng}`);

    if (key === lastKey.current) return;
    lastKey.current = key;

    if (hasRoute) {
      const bounds = L.latLngBounds(route.path);
      map.fitBounds(bounds, { padding: [30, 30], maxZoom: 14 });
    } else if (shelterLat != null) {
      const bounds = L.latLngBounds([[fireLat, fireLng], [shelterLat, shelterLng]]);
      map.fitBounds(bounds, { padding: [40, 40], maxZoom: 13 });
    } else {
      map.setView([fireLat, fireLng], 12);
    }
  }, [map, fireLat, fireLng, route, shelterLat, shelterLng]);

  return null;
}

// ── Route status colors ────────────────────────────────────────────────────

const routeLineColors = ["#34c759", "#ffd60a", "#ff9f0a", "#ff5c2b"];

// ── Design constants ───────────────────────────────────────────────────────

const RISK_CONFIG = {
  high:        { label: "HIGH RISK",   color: "#ff5c2b", bg: "rgba(255,92,43,0.10)",  border: "rgba(255,92,43,0.30)"  },
  medium:      { label: "MEDIUM RISK", color: "#ff9f0a", bg: "rgba(255,159,10,0.10)", border: "rgba(255,159,10,0.30)" },
  low:         { label: "LOW RISK",    color: "#34c759", bg: "rgba(52,199,89,0.08)",  border: "rgba(52,199,89,0.25)"  },
  unavailable: { label: "UNAVAILABLE", color: "#888",    bg: "rgba(136,136,136,0.08)", border: "rgba(136,136,136,0.20)" },
};

const SMOKE_CONFIG = {
  high: { label: "HIGH", color: "#ff9f0a" }, medium: { label: "MEDIUM", color: "#ffd60a" },
  low: { label: "LOW", color: "#34c759" }, moderate: { label: "MODERATE", color: "#ff9f0a" },
};

const AQI_COLORS = { 1: "#34c759", 2: "#ffd60a", 3: "#ff9f0a", 4: "#ff5c2b", 5: "#c4402e" };

const CONF = {
  high: { label: "High", color: "#ff5c2b" }, nominal: { label: "Nominal", color: "#ffd60a" }, low: { label: "Low", color: "#888" },
};

function formatFirmsSource(sourceProduct) {
  if (!sourceProduct) return "Near Real-Time";
  return sourceProduct
    .replace("VIIRS_SNPP", "VIIRS Suomi-NPP")
    .replace("VIIRS_NOAA20", "VIIRS NOAA-20")
    .replace("MODIS_NRT", "MODIS NRT")
    .replace("MODIS_SP", "MODIS SP")
    .replace(/_NRT$/, " (NRT)")
    .replace(/_SP$/, " (SP)")
    .replace(/_/g, " ");
}

// ── UI Primitives ──────────────────────────────────────────────────────────

function Card({ children, style }) {
  return (
    <div style={{ background: "var(--bg-surface)", border: "1px solid var(--border)", borderRadius: 16, padding: "20px 24px", ...style }}>
      {children}
    </div>
  );
}

function SectionTitle({ emoji, label, badge }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 16 }}>
      <span style={{ fontSize: 16 }}>{emoji}</span>
      <span style={{ fontSize: 14, fontWeight: 700, color: "var(--text-primary)" }}>{label}</span>
      {badge}
    </div>
  );
}

function Row({ label, value, mono = false }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", padding: "6px 0", borderBottom: "1px solid var(--border)", gap: 12 }}>
      <span style={{ fontSize: 12, color: "var(--text-tertiary)", flexShrink: 0 }}>{label}</span>
      <span style={{ fontSize: 13, color: "var(--text-primary)", fontWeight: 500, fontFamily: mono ? "JetBrains Mono, monospace" : "inherit", textAlign: "right" }}>
        {value ?? <span style={{ color: "var(--text-tertiary)", fontStyle: "italic" }}>unavailable</span>}
      </span>
    </div>
  );
}

function Unavailable({ reason }) {
  return (
    <div style={{ padding: "10px 14px", borderRadius: 10, background: "rgba(136,136,136,0.08)", border: "1px solid rgba(136,136,136,0.20)", fontSize: 12, color: "var(--text-tertiary)", fontStyle: "italic", lineHeight: 1.5 }}>
      📊 {reason || "Data unavailable"}
    </div>
  );
}

function WeatherCard({ weather }) {
  if (!weather) return <Unavailable reason="Weather data unavailable for this fire location." />;
  const windStr = [weather.wind_speed_kmh != null ? `${weather.wind_speed_kmh} km/h` : null, weather.wind_direction_compass].filter(Boolean).join(" ");
  return (
    <div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8, marginBottom: 10 }}>
        {[
          { icon: Thermometer, label: "Temperature", value: weather.temperature_c != null ? `${weather.temperature_c}°C` : null },
          { icon: Droplets, label: "Humidity", value: weather.humidity_pct != null ? `${weather.humidity_pct}%` : null },
          { icon: Wind, label: "Wind", value: windStr || null },
          { icon: Droplets, label: "Rainfall", value: weather.precipitation_mm != null ? `${weather.precipitation_mm} mm` : "0 mm" },
          { icon: Eye, label: "Visibility", value: weather.visibility_km != null ? `${weather.visibility_km} km` : null },
          { icon: Gauge, label: "Pressure", value: weather.pressure_hpa != null ? `${weather.pressure_hpa} hPa` : null },
        ].map(({ icon: Icon, label, value }) => (
          <div key={label} style={{ background: "var(--bg-surface2)", borderRadius: 10, padding: "10px 12px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 5, marginBottom: 4 }}>
              <Icon size={11} color="var(--text-tertiary)" />
              <span style={{ fontSize: 9, color: "var(--text-tertiary)", letterSpacing: "0.06em", textTransform: "uppercase" }}>{label}</span>
            </div>
            <div style={{ fontSize: 14, fontWeight: 600, color: "var(--text-primary)" }}>
              {value ?? <span style={{ color: "var(--text-tertiary)", fontWeight: 400, fontSize: 11 }}>–</span>}
            </div>
          </div>
        ))}
      </div>
      {weather.condition && <div style={{ fontSize: 12, color: "var(--text-secondary)", textAlign: "center" }}>{weather.condition}</div>}
      <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 8, textAlign: "right", fontStyle: "italic" }}>
        Source: {weather.source || "OpenWeather"} · {weather.observed_at ? new Date(weather.observed_at).toLocaleTimeString() : ""}
      </div>
    </div>
  );
}

function AQICard({ aqi }) {
  if (!aqi || aqi.status === "unavailable") return <Unavailable reason={aqi?.reason || "AQI unavailable. Ensure OPENWEATHER_API_KEY is configured."} />;
  const idx = aqi.aqi_index;
  const color = AQI_COLORS[idx] || "#888";
  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", gap: 16, marginBottom: 16, padding: "14px 18px", borderRadius: 12, background: `${color}10`, border: `1px solid ${color}35` }}>
        <div style={{ textAlign: "center", minWidth: 60 }}>
          <div style={{ fontSize: 36, fontWeight: 800, color, lineHeight: 1 }}>{idx}</div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", textTransform: "uppercase", letterSpacing: "0.06em", marginTop: 2 }}>OPENWEATHER AQI</div>
        </div>
        <div style={{ flex: 1 }}>
          <div style={{ fontSize: 18, fontWeight: 700, color }}>{aqi.aqi_label}</div>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 3, lineHeight: 1.4 }}>Air quality at fire location · Scale: 1 (Good) → 5 (Very Poor)</div>
          <div style={{ marginTop: 8, height: 5, borderRadius: 3, background: "var(--bg-surface2)", overflow: "hidden" }}>
            <div style={{ width: `${(idx / 5) * 100}%`, height: "100%", background: color, borderRadius: 3, transition: "width 0.5s ease" }} />
          </div>
        </div>
      </div>
      <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontWeight: 600, letterSpacing: "0.05em", textTransform: "uppercase", marginBottom: 8 }}>
        Pollutant Concentrations (μg/m³)
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 6 }}>
        {[
          { label: "PM2.5", value: aqi.pm2_5 }, { label: "PM10", value: aqi.pm10 },
          { label: "CO",    value: aqi.co    }, { label: "NO₂",  value: aqi.no2  },
          { label: "O₃",   value: aqi.o3    }, { label: "SO₂",  value: aqi.so2  },
        ].map(({ label, value }) => (
          <div key={label} style={{ background: "var(--bg-surface2)", borderRadius: 8, padding: "8px 10px", textAlign: "center", border: "1px solid var(--border)" }}>
            <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginBottom: 3 }}>{label}</div>
            <div style={{ fontSize: 13, fontWeight: 600, color: "var(--text-primary)" }}>
              {value != null ? value.toFixed(1) : <span style={{ color: "var(--text-tertiary)", fontStyle: "italic" }}>–</span>}
            </div>
          </div>
        ))}
      </div>
      <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 10, textAlign: "right", fontStyle: "italic" }}>
        Source: OpenWeather Air Pollution API (NOT CPCB AQI) · {aqi.observed_at ? new Date(aqi.observed_at).toLocaleTimeString() : ""}
      </div>
    </div>
  );
}

function RiskCard({ risk }) {
  if (!risk) return <Unavailable reason="Fire risk data unavailable." />;
  const cfg = RISK_CONFIG[risk.risk_level] || RISK_CONFIG.unavailable;
  return (
    <div>
      <div style={{ display: "inline-flex", alignItems: "center", gap: 10, padding: "8px 16px", borderRadius: 10, marginBottom: 14, background: cfg.bg, border: `1px solid ${cfg.border}` }}>
        <div style={{ width: 10, height: 10, borderRadius: "50%", background: cfg.color, boxShadow: `0 0 8px ${cfg.color}` }} />
        <span style={{ fontSize: 14, fontWeight: 700, color: cfg.color }}>{cfg.label}</span>
      </div>
      {risk.explanation && risk.risk_level !== "unavailable" && (
        <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 10, lineHeight: 1.6 }}>{risk.explanation}</div>
      )}
      {risk.factors?.length > 0 && (
        <div style={{ marginBottom: 8 }}>
          {risk.factors.map((f, i) => (
            <div key={i} style={{ display: "flex", gap: 8, fontSize: 12, color: "var(--text-secondary)", marginBottom: 5, lineHeight: 1.4 }}>
              <span style={{ color: cfg.color, flexShrink: 0 }}>▲</span>{f}
            </div>
          ))}
        </div>
      )}
      {risk.mitigating?.length > 0 && risk.mitigating.map((f, i) => (
        <div key={i} style={{ display: "flex", gap: 8, fontSize: 12, color: "var(--text-secondary)", marginBottom: 5, lineHeight: 1.4 }}>
          <span style={{ color: "#34c759", flexShrink: 0 }}>▼</span>{f}
        </div>
      ))}
      {risk.risk_level === "unavailable" && (
        <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic" }}>
          Insufficient live data ({risk.inputs_used || 0} inputs available, minimum 2 required).
        </div>
      )}
    </div>
  );
}

function SmokeCard({ smoke }) {
  if (!smoke || smoke.status === "unavailable") return <Unavailable reason={smoke?.reason || "Smoke risk unavailable."} />;
  const cfg = SMOKE_CONFIG[smoke.risk_level] || { label: String(smoke.risk_level || "").toUpperCase(), color: "#888" };
  const isProxy = smoke.source === "weather_proxy";
  const isAqi   = smoke.source === "openweather_aqi";
  const provenanceLabel = isProxy
    ? "Fire-associated smoke-risk proxy (wind + humidity)"
    : isAqi ? "OpenWeather Air Quality Index" : null;

  return (
    <div>
      {provenanceLabel && (
        <div style={{ fontSize: 9, color: "#ff9f0a", fontWeight: 700, letterSpacing: "0.05em",
          textTransform: "uppercase", marginBottom: 8,
          padding: "3px 8px", borderRadius: 4,
          background: "rgba(255,159,10,0.08)", border: "1px solid rgba(255,159,10,0.25)",
          display: "inline-block" }}>
          {provenanceLabel}
        </div>
      )}
      <div style={{ display: "inline-flex", alignItems: "center", gap: 8, padding: "6px 14px", borderRadius: 8, marginBottom: 12, background: `${cfg.color}15`, border: `1px solid ${cfg.color}40` }}>
        <CloudFog size={14} color={cfg.color} />
        <span style={{ fontSize: 13, fontWeight: 700, color: cfg.color }}>{cfg.label}</span>
      </div>
      {smoke.aqi_index != null && (
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10, padding: "6px 12px", borderRadius: 8, background: `${AQI_COLORS[smoke.aqi_index] || "#888"}15`, border: `1px solid ${AQI_COLORS[smoke.aqi_index] || "#888"}30` }}>
          <span style={{ fontSize: 12, fontWeight: 700, color: AQI_COLORS[smoke.aqi_index] }}>
            OpenWeather AQI {smoke.aqi_index} — {smoke.aqi_label}
          </span>
          {smoke.pm2_5 != null && <span style={{ fontSize: 11, color: "var(--text-tertiary)" }}>PM2.5: {smoke.pm2_5.toFixed(1)} μg/m³</span>}
        </div>
      )}
      {smoke.wind_direction && <Row label="Wind direction" value={smoke.wind_direction} />}
      {smoke.wind_speed_kmh != null && <Row label="Wind speed" value={`${smoke.wind_speed_kmh} km/h`} />}
      <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 8, fontStyle: "italic", lineHeight: 1.5 }}>
        {isProxy
          ? "⚠ Derived proxy — estimated from wind speed and humidity at fire coordinates. NOT a confirmed smoke or aerosol detection."
          : isAqi
          ? "Based on OpenWeather Air Pollution API (AQI 1–5 scale). NOT a direct smoke measurement or CPCB AQI."
          : smoke.reason || ""}
      </div>
      <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 4 }}>
        Source: {smoke.source === "openweather_aqi" ? "OpenWeather Air Pollution API" : smoke.source === "weather_proxy" ? "Weather proxy (wind + humidity at fire coords)" : smoke.source || "model"}
      </div>
    </div>
  );
}

function SpreadRiskCard({ spreadRisk }) {
  if (!spreadRisk) return <Unavailable reason="ML spread prediction data unavailable." />;
  if (!spreadRisk.available) {
    return (
      <div>
        <div style={{ padding: "10px 14px", borderRadius: 10, background: "rgba(136,136,136,0.06)", border: "1px solid rgba(136,136,136,0.18)", fontSize: 12, color: "var(--text-tertiary)", lineHeight: 1.6 }}>
          <div style={{ fontWeight: 600, marginBottom: 4, color: "var(--text-secondary)" }}>
            {spreadRisk.model_arch || "AttentionConvLSTM_L3"}
            {" "}·{" "}
            <span style={{ fontWeight: 400, fontStyle: "italic" }}>
              {spreadRisk.model_status === "loaded" ? "Model loaded" : "Model status unknown"}
            </span>
          </div>
          <div style={{ fontStyle: "italic" }}>{spreadRisk.reason || "Spread prediction unavailable."}</div>
          {spreadRisk.note && <div style={{ marginTop: 4, fontSize: 10 }}>{spreadRisk.note}</div>}
        </div>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 8, fontStyle: "italic" }}>
          Source: {spreadRisk.source || "AttentionConvLSTM_L3 (Stage 5 fine-tuned checkpoint)"}
        </div>
      </div>
    );
  }
  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12, padding: "10px 14px", borderRadius: 10, background: "rgba(255,159,10,0.08)", border: "1px solid rgba(255,159,10,0.28)" }}>
        <div style={{ fontSize: 28, lineHeight: 1 }}>🔮</div>
        <div>
          <div style={{ fontSize: 16, fontWeight: 700, color: "#ff9f0a" }}>{spreadRisk.zone_count ?? 0} predicted spread zone{spreadRisk.zone_count !== 1 ? "s" : ""}</div>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 2 }}>Region: {spreadRisk.region}</div>
        </div>
      </div>
      {spreadRisk.note && <div style={{ fontSize: 11, color: "var(--text-secondary)", lineHeight: 1.5, fontStyle: "italic", marginBottom: 8 }}>{spreadRisk.note}</div>}
      <div style={{ fontSize: 9, color: "var(--text-tertiary)", fontStyle: "italic" }}>
        Model: {spreadRisk.model_arch} · Source: Stage 5 fine-tuned checkpoint
      </div>
    </div>
  );
}

// ── Phase 1: Evidence Score Card ──────────────────────────────────────────

const SCORE_BANDS = [
  { key: "firms_quality",  label: "FIRMS Detection Quality",       max: 25, icon: "🛰" },
  { key: "frp_intensity",  label: "Fire Radiative Power (FRP)",    max: 20, icon: "⚡" },
  { key: "temporal",       label: "Temporal Persistence",          max: 20, icon: "🕐" },
  { key: "spatial",        label: "Forest / Spatial Context",      max: 15, icon: "🌲" },
  { key: "environmental",  label: "Environmental Consistency",     max: 10, icon: "🌡" },
  { key: "independent",    label: "Independent Corroboration",     max: 10, icon: "🔬" },
];

function EvidenceScoreCard({ evidenceScore }) {
  if (!evidenceScore) return null;
  const score = evidenceScore.score ?? 0;
  const label = evidenceScore.confidence_label || "LOW";
  const labelColors = { HIGH: "#34c759", MEDIUM: "#ff9f0a", LOW: "#888" };
  const scoreColor = labelColors[label] || "#888";
  const circumference = 2 * Math.PI * 36;
  const offset = circumference - (score / 100) * circumference;

  return (
    <div>
      {/* Score ring + label */}
      <div style={{ display: "flex", alignItems: "center", gap: 20, marginBottom: 18 }}>
        {/* SVG ring */}
        <div style={{ position: "relative", flexShrink: 0 }}>
          <svg width={84} height={84} style={{ transform: "rotate(-90deg)" }}>
            <circle cx={42} cy={42} r={36} fill="none" stroke="var(--border)" strokeWidth={6} />
            <circle
              cx={42} cy={42} r={36} fill="none"
              stroke={scoreColor} strokeWidth={6}
              strokeDasharray={circumference}
              strokeDashoffset={offset}
              strokeLinecap="round"
              style={{ transition: "stroke-dashoffset 0.8s ease" }}
            />
          </svg>
          <div style={{
            position: "absolute", top: 0, left: 0, width: 84, height: 84,
            display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center",
          }}>
            <span style={{ fontSize: 20, fontWeight: 800, color: scoreColor, lineHeight: 1 }}>{score}</span>
            <span style={{ fontSize: 8, color: "var(--text-tertiary)", letterSpacing: "0.05em" }}>/100</span>
          </div>
        </div>
        <div style={{ flex: 1 }}>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 4 }}>Evidence Confidence</div>
          <div style={{ fontSize: 22, fontWeight: 800, color: scoreColor, marginBottom: 4 }}>{label}</div>
          <div style={{
            fontSize: 9, color: "#ff9f0a", background: "rgba(255,159,10,0.08)",
            border: "1px solid rgba(255,159,10,0.25)", borderRadius: 5, padding: "3px 8px",
            display: "inline-block", lineHeight: 1.5,
          }}>
            ⚠ Heuristic score — not a fire confirmation probability
          </div>
        </div>
      </div>

      {/* Sub-score bars */}
      <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
        {SCORE_BANDS.map(({ key, label: bLabel, max, icon }) => {
          const val = evidenceScore[key] ?? 0;
          const pct = max > 0 ? Math.round((val / max) * 100) : 0;
          const barColor = val === 0 ? "var(--border)" : val >= max * 0.7 ? "#34c759" : val >= max * 0.4 ? "#ff9f0a" : "#ff5c2b";
          return (
            <div key={key}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 3 }}>
                <span style={{ fontSize: 10, color: "var(--text-secondary)" }}>{icon} {bLabel}</span>
                <span style={{ fontSize: 10, fontWeight: 700, color: barColor, fontFamily: "JetBrains Mono, monospace" }}>{val}/{max}</span>
              </div>
              <div style={{ height: 5, borderRadius: 3, background: "var(--bg-surface2)", overflow: "hidden" }}>
                <div style={{
                  width: `${pct}%`, height: "100%",
                  background: barColor, borderRadius: 3,
                  transition: "width 0.7s ease",
                }} />
              </div>
            </div>
          );
        })}
      </div>

      <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 10, lineHeight: 1.5, fontStyle: "italic" }}>
        {evidenceScore.weights_note || "Weights are heuristic and not scientifically validated."}
      </div>
    </div>
  );
}

// ── Phase 2: Intelligence Summary Panel ───────────────────────────────────

function IntelligenceSummaryPanel({ summary }) {
  if (!summary) return null;
  const risk = summary.overall_risk_level;
  const riskCfg = risk ? (RISK_CONFIG[risk] || RISK_CONFIG.unavailable) : null;
  const concerns = summary.primary_concerns || [];
  const gaps = summary.data_gaps || [];
  const notes = summary.decision_support_notes || [];
  const from = summary.generated_from || [];
  const lims = summary.limitations || [];

  return (
    <div style={{
      background: "linear-gradient(135deg, rgba(255,159,10,0.06), rgba(255,92,43,0.04))",
      border: "1px solid rgba(255,159,10,0.22)",
      borderRadius: 16, padding: "18px 20px",
    }}>
      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 14 }}>
        <TrendingUp size={16} color="#ff9f0a" />
        <span style={{ fontSize: 13, fontWeight: 700, color: "var(--text-primary)" }}>Intelligent Fire Intelligence Summary</span>
        {riskCfg && (
          <span style={{
            fontSize: 9, fontWeight: 700, color: riskCfg.color,
            background: riskCfg.bg, border: `1px solid ${riskCfg.border}`,
            borderRadius: 4, padding: "2px 7px",
          }}>{riskCfg.label}</span>
        )}
      </div>

      {/* Primary concerns */}
      {concerns.length > 0 && (
        <div style={{ marginBottom: 12 }}>
          <div style={{ fontSize: 9, fontWeight: 700, color: "#ff5c2b", textTransform: "uppercase", letterSpacing: "0.07em", marginBottom: 6 }}>Primary Concerns</div>
          {concerns.map((c, i) => (
            <div key={i} style={{ display: "flex", gap: 8, fontSize: 11, color: "var(--text-secondary)", marginBottom: 4, lineHeight: 1.5 }}>
              <span style={{ color: "#ff5c2b", flexShrink: 0 }}>▲</span>{c}
            </div>
          ))}
        </div>
      )}

      {/* Decision support notes */}
      {notes.length > 0 && (
        <div style={{ marginBottom: 12 }}>
          <div style={{ fontSize: 9, fontWeight: 700, color: "#34c759", textTransform: "uppercase", letterSpacing: "0.07em", marginBottom: 6 }}>Decision Support</div>
          {notes.map((n, i) => (
            <div key={i} style={{ display: "flex", gap: 8, fontSize: 11, color: "var(--text-secondary)", marginBottom: 4, lineHeight: 1.5 }}>
              <span style={{ color: "#34c759", flexShrink: 0 }}>→</span>{n}
            </div>
          ))}
        </div>
      )}

      {/* Data gaps */}
      {gaps.length > 0 && (
        <div style={{ marginBottom: 10 }}>
          <div style={{ fontSize: 9, fontWeight: 700, color: "var(--text-tertiary)", textTransform: "uppercase", letterSpacing: "0.07em", marginBottom: 6 }}>Data Gaps</div>
          {gaps.map((g, i) => (
            <div key={i} style={{ display: "flex", gap: 8, fontSize: 10, color: "var(--text-tertiary)", marginBottom: 3, lineHeight: 1.5 }}>
              <span style={{ flexShrink: 0 }}>✗</span>{g}
            </div>
          ))}
        </div>
      )}

      {/* Generated from */}
      {from.length > 0 && (
        <div style={{ fontSize: 9, color: "var(--text-tertiary)", fontStyle: "italic", lineHeight: 1.5 }}>
          Generated from: {from.join(" · ")}
        </div>
      )}

      {/* Limitations */}
      {lims.length > 0 && (
        <div style={{ marginTop: 8, padding: "6px 10px", background: "rgba(136,136,136,0.06)", borderRadius: 8, border: "1px solid var(--border)" }}>
          {lims.map((l, i) => (
            <div key={i} style={{ fontSize: 9, color: "var(--text-tertiary)", marginBottom: 2, lineHeight: 1.5 }}>• {l}</div>
          ))}
        </div>
      )}
    </div>
  );
}

// ── Phase 4: Community Exposure Card ──────────────────────────────────────

const SMOKE_RISK_COLORS = { high: "#ff5c2b", medium: "#ff9f0a", low: "#34c759" };

function CommunityExposureCard({ communityExposure, smoke }) {
  const [open, setOpen] = useState(false);
  if (!communityExposure || communityExposure.status === "unavailable") {
    return (
      <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic", padding: "8px 0" }}>
        📍 {communityExposure?.note || "Community exposure assessment unavailable — no reference locations within estimated smoke-risk zone."}
      </div>
    );
  }
  const locations = communityExposure.locations || [];
  const radius = communityExposure.search_radius_km;

  return (
    <div>
      {/* Disclaimer */}
      <div style={{
        fontSize: 9, color: "#ff9f0a", background: "rgba(255,159,10,0.06)",
        border: "1px solid rgba(255,159,10,0.2)", borderRadius: 6,
        padding: "5px 10px", marginBottom: 10, lineHeight: 1.5,
      }}>
        ⚠ Proximity-based estimate. NOT confirmed population exposure data.
        Based on reference shelter/community location data only.
      </div>

      {/* Summary row */}
      <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 10 }}>
        <div style={{ fontSize: 24, lineHeight: 1 }}>🏘</div>
        <div>
          <div style={{ fontSize: 14, fontWeight: 700, color: "var(--text-primary)" }}>
            {locations.length} reference location{locations.length !== 1 ? "s" : ""} in estimated zone
          </div>
          <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 2 }}>
            Within ~{radius ? `${radius} km` : "smoke-risk zone"} · Sorted by distance
          </div>
        </div>
        <button
          onClick={() => setOpen(o => !o)}
          style={{
            marginLeft: "auto", padding: "5px 10px", borderRadius: 7,
            background: "var(--bg-surface2)", border: "1px solid var(--border)",
            color: "var(--text-secondary)", fontSize: 11, cursor: "pointer",
          }}
        >
          {open ? "Hide" : "Show"} locations
        </button>
      </div>

      {open && (
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          {locations.map((loc, i) => {
            const rc = SMOKE_RISK_COLORS[loc.smoke_risk] || "#888";
            return (
              <div key={i} style={{
                display: "flex", alignItems: "center", gap: 10,
                padding: "8px 10px", borderRadius: 8,
                background: `${rc}08`, border: `1px solid ${rc}20`,
              }}>
                <div style={{ width: 8, height: 8, borderRadius: "50%", background: rc, flexShrink: 0 }} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{loc.name}</div>
                  <div style={{ fontSize: 9, color: "var(--text-tertiary)" }}>
                    {loc.distance_km} km {loc.direction ? `· ${loc.direction}` : ""}
                    {loc.in_plume && <span style={{ color: "#ff9f0a", marginLeft: 4 }}>· Downwind</span>}
                  </div>
                </div>
                <span style={{
                  fontSize: 9, fontWeight: 700, color: rc,
                  background: `${rc}12`, border: `1px solid ${rc}25`,
                  borderRadius: 4, padding: "2px 7px", flexShrink: 0,
                }}>
                  {(loc.smoke_risk || "low").toUpperCase()}
                </span>
              </div>
            );
          })}
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 4, lineHeight: 1.5, fontStyle: "italic" }}>
            {communityExposure.disclaimer}
          </div>
        </div>
      )}
    </div>
  );
}

// ── Phase 8: Limitations Disclosure ───────────────────────────────────────

function LimitationsDisclosure({ limitations }) {
  const [open, setOpen] = useState(false);
  if (!limitations || limitations.length === 0) return null;
  return (
    <div style={{ background: "var(--bg-surface)", border: "1px solid var(--border)", borderRadius: 12 }}>
      <button onClick={() => setOpen(o => !o)} style={{
        width: "100%", display: "flex", alignItems: "center", gap: 8,
        padding: "12px 16px", background: "none", border: "none", cursor: "pointer",
        color: "var(--text-tertiary)",
      }}>
        <Info size={13} color="var(--text-tertiary)" />
        <span style={{ fontSize: 12, fontWeight: 600, flex: 1, textAlign: "left" }}>Scientific Limitations &amp; Disclaimers</span>
        {open ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
      </button>
      {open && (
        <div style={{ padding: "0 16px 14px" }}>
          {limitations.map((l, i) => (
            <div key={i} style={{ display: "flex", gap: 8, fontSize: 11, color: "var(--text-tertiary)", marginBottom: 5, lineHeight: 1.6 }}>
              <span style={{ flexShrink: 0 }}>•</span><span>{l}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ── Mini-map for route visualization ──────────────────────────────────────

function RouteMap({ fireLat, fireLng, selectedShelter, routeData }) {
  const hasShelter = selectedShelter != null;
  const hasRoute = routeData && routeData.via_osrm && !routeData.route_unavailable && routeData.path && routeData.path.length >= 2;

  return (
    <div style={{ height: 260, borderRadius: 12, overflow: "hidden", border: "1px solid var(--border)", position: "relative", marginTop: 16 }}>
      <MapContainer
        center={[fireLat, fireLng]}
        zoom={11}
        style={{ height: "100%", width: "100%" }}
        zoomControl={true}
        scrollWheelZoom={true}
        attributionControl={false}
      >
        <MapInvalidateOnMount />
        <FitMapBounds
          fireLat={fireLat}
          fireLng={fireLng}
          route={routeData}
          shelterLat={selectedShelter?.lat}
          shelterLng={selectedShelter?.lng}
        />
        <TileLayer
          url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
          maxZoom={19}
          attribution='&copy; OpenStreetMap'
        />
        {/* Fire marker */}
        <Marker position={[fireLat, fireLng]} icon={createFireMarkerIcon()}>
          <Tooltip direction="top" permanent={false}>🔥 Fire origin</Tooltip>
        </Marker>
        {/* Shelter marker */}
        {hasShelter && (
          <Marker
            position={[selectedShelter.lat, selectedShelter.lng]}
            icon={createShelterMarkerIcon(true)}
          >
            <Tooltip direction="top" permanent={false}>🏠 {selectedShelter.name}</Tooltip>
          </Marker>
        )}
        {/* OSRM route polyline — only drawn for real road routes */}
        {hasRoute && (
          <Polyline
            positions={routeData.path}
            pathOptions={{ color: "#34c759", weight: 4, opacity: 0.9, dashArray: "8 0" }}
          >
            <Tooltip sticky>
              <div style={{ fontSize: 11 }}>
                <div style={{ color: "#34c759", fontWeight: 600 }}>🗺 Road Route (OSRM)</div>
                <div>{routeData.distance_km} km · ~{routeData.eta_minutes} min</div>
              </div>
            </Tooltip>
          </Polyline>
        )}
      </MapContainer>
      {/* Map overlay label */}
      <div style={{
        position: "absolute", bottom: 8, left: 8, zIndex: 1000,
        background: "rgba(0,0,0,0.6)", color: "#fff", borderRadius: 6,
        padding: "3px 8px", fontSize: 9, backdropFilter: "blur(4px)",
        pointerEvents: "none",
      }}>
        {hasRoute
          ? `OSRM Road Route · ${routeData.distance_km} km`
          : hasShelter
          ? "Select a shelter to see route"
          : "Fire location"}
      </div>
    </div>
  );
}

// ── Shelter card with inline route ────────────────────────────────────────

function ShelterCard({ shelter, index, fire, isSelected, onSelectRoute, routeLoading, routeData }) {
  const colors = ["#34c759", "#ffd60a", "#ff9f0a", "#ff5c2b", "#c4402e"];
  const color = colors[Math.min(index, colors.length - 1)];
  const unavailable = routeData?.route_unavailable;
  const routeReady = routeData && !unavailable && !routeLoading && routeData.via_osrm;

  let btnLabel, btnStyle;
  if (routeLoading && isSelected) {
    btnLabel = "Requesting OSRM route…";
    btnStyle = { color: "var(--text-tertiary)", background: "transparent", border: "1px solid var(--border)" };
  } else if (unavailable && isSelected) {
    btnLabel = "Route unavailable";
    btnStyle = { color: "#ff9f0a", background: "rgba(255,159,10,0.08)", border: "1px solid rgba(255,159,10,0.4)" };
  } else if (routeReady && isSelected) {
    btnLabel = "Route shown on map ✓";
    btnStyle = { color: "#34c759", background: "rgba(52,199,89,0.10)", border: "1px solid rgba(52,199,89,0.35)" };
  } else if (isSelected && !routeData) {
    btnLabel = "Loading route…";
    btnStyle = { color: "var(--text-tertiary)", background: "transparent", border: "1px solid var(--border)" };
  } else {
    btnLabel = "View Route";
    btnStyle = { color: "var(--text-secondary)", background: "transparent", border: "1px solid var(--border-strong)" };
  }

  return (
    <div style={{
      background: isSelected ? `${color}10` : "var(--bg-surface2)",
      border: `1px solid ${isSelected ? color + "60" : "var(--border)"}`,
      borderRadius: 12, padding: "14px 16px", marginBottom: 10,
      transition: "all 0.2s",
    }}>
      {/* Header row */}
      <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", marginBottom: 8 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flex: 1 }}>
          <div style={{
            width: 22, height: 22, borderRadius: "50%",
            background: color, color: "#000", fontSize: 10, fontWeight: 700,
            display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0,
          }}>{index + 1}</div>
          <span style={{ fontSize: 13, fontWeight: 600, color: "var(--text-primary)" }}>{shelter.name}</span>
          <span style={{
            fontSize: 8, fontWeight: 700, color: "#ff9f0a",
            background: "rgba(255,159,10,0.12)", border: "1px solid rgba(255,159,10,0.35)",
            borderRadius: 3, padding: "1px 5px", letterSpacing: "0.04em", flexShrink: 0,
          }}>REF</span>
        </div>
      </div>

      {/* Distance + metadata */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6, marginBottom: 10 }}>
        <div style={{ background: "var(--bg-surface)", borderRadius: 7, padding: "7px 10px" }}>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginBottom: 2, textTransform: "uppercase", letterSpacing: "0.05em" }}>Distance</div>
          <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-primary)" }}>
            {shelter.distance_km != null ? `${shelter.distance_km} km` : "—"}
          </div>
          <div style={{ fontSize: 8, color: "var(--text-tertiary)", fontStyle: "italic" }}>straight-line</div>
        </div>
        <div style={{ background: "var(--bg-surface)", borderRadius: 7, padding: "7px 10px" }}>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginBottom: 2, textTransform: "uppercase", letterSpacing: "0.05em" }}>Capacity</div>
          <div style={{ fontSize: 12, color: "var(--text-tertiary)", fontStyle: "italic" }}>
            {shelter.capacity != null ? `~${shelter.capacity}` : "Unknown"}
          </div>
        </div>
        <div style={{ background: "var(--bg-surface)", borderRadius: 7, padding: "7px 10px" }}>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginBottom: 2, textTransform: "uppercase", letterSpacing: "0.05em" }}>Status</div>
          <div style={{ fontSize: 12, color: "var(--text-tertiary)", fontStyle: "italic" }}>Unknown</div>
        </div>
      </div>

      {/* Route result display */}
      {routeReady && isSelected && (
        <div style={{
          fontSize: 11, marginBottom: 8,
          background: "rgba(52,199,89,0.08)", borderRadius: 8, padding: "8px 10px",
          border: "1px solid rgba(52,199,89,0.25)",
        }}>
          <div style={{ color: "#34c759", fontWeight: 600, marginBottom: 4 }}>✓ OSRM Road Route</div>
          <div style={{ display: "flex", gap: 12 }}>
            <span>Road dist: <strong>{routeData.distance_km} km</strong></span>
            <span>Travel time: <strong>~{routeData.eta_minutes} min</strong></span>
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 3 }}>
            Source: OSRM / OpenStreetMap road network
          </div>
        </div>
      )}
      {unavailable && isSelected && (
        <div style={{
          fontSize: 11, marginBottom: 8,
          background: "rgba(136,136,136,0.06)", borderRadius: 8, padding: "8px 10px",
          border: "1px solid rgba(136,136,136,0.2)",
        }}>
          <div style={{ display: "flex", alignItems: "center", gap: 4, color: "#ff9f0a", fontWeight: 600, marginBottom: 3 }}>
            <AlertTriangle size={11} /> Road route unavailable
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", lineHeight: 1.4 }}>
            Road-network route could not be retrieved from OSRM. No substitute line is drawn.
          </div>
          {routeData.distance_km != null && (
            <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2, fontStyle: "italic" }}>
              Geographic straight-line reference only: {routeData.distance_km} km
            </div>
          )}
        </div>
      )}

      {/* View Route button */}
      <button
        id={`intel-shelter-route-${shelter.id}`}
        onClick={() => onSelectRoute(shelter)}
        disabled={routeLoading && isSelected}
        style={{
          width: "100%", padding: "7px 0", borderRadius: 7,
          ...btnStyle,
          fontSize: 12, fontWeight: 600, cursor: (routeLoading && isSelected) ? "wait" : "pointer",
          display: "flex", alignItems: "center", justifyContent: "center", gap: 6,
          transition: "all 0.2s", opacity: (routeLoading && isSelected) ? 0.6 : 1,
        }}
      >
        <Route size={12} />
        {btnLabel}
      </button>
    </div>
  );
}

function DataSources({ intelligence }) {
  const [open, setOpen] = useState(false);
  const ds = intelligence?.data_sources || {};
  return (
    <Card>
      <button onClick={() => setOpen(o => !o)} style={{ display: "flex", alignItems: "center", gap: 8, width: "100%", background: "none", border: "none", cursor: "pointer", padding: 0, color: "var(--text-tertiary)", fontSize: 12, fontWeight: 600 }}>
        <Activity size={13} />
        Technical Details & Data Sources
        {open ? <ChevronUp size={13} style={{ marginLeft: "auto" }} /> : <ChevronDown size={13} style={{ marginLeft: "auto" }} />}
      </button>
      {open && (
        <div style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 5 }}>
          {[
            { label: "Fire detection", value: ds.fire || "NASA FIRMS" },
            { label: "Forest filter",  value: ds.forest || "development_approximation" },
            { label: "Location",       value: ds.location || "Nominatim / OpenStreetMap" },
            { label: "Weather",        value: ds.weather || "unavailable" },
            { label: "AQI",            value: ds.aqi || "OpenWeather Air Pollution API" },
            { label: "Smoke model",    value: ds.smoke || "unavailable" },
            { label: "ML Spread",      value: ds.spread || "unavailable" },
            { label: "Shelter data",   value: ds.shelter || "Reference data (unverified)" },
            { label: "Routing",        value: ds.routing || "OSRM / OpenStreetMap" },
          ].map(({ label, value }) => (
            <div key={label} style={{ display: "flex", justifyContent: "space-between", gap: 12, fontSize: 11 }}>
              <span style={{ color: "var(--text-tertiary)", flexShrink: 0 }}>{label}</span>
              <span style={{ color: "var(--text-secondary)", textAlign: "right", fontFamily: "JetBrains Mono, monospace", fontSize: 10 }}>{value}</span>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}

// ── Main IntelligencePage ─────────────────────────────────────────────────

export default function IntelligencePage() {
  const { fireId } = useParams();
  const navigate = useNavigate();

  const [intelligence, setIntelligence] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Route workflow state
  const [selectedShelter, setSelectedShelter] = useState(null);
  const [routesByShelterId, setRoutesByShelterId] = useState({});
  const [routeLoading, setRouteLoading] = useState(false);
  const routeRequestIdRef = useRef(0);

  useEffect(() => {
    if (!fireId) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setSelectedShelter(null);
    setRoutesByShelterId({});
    api.getFireIntelligence(fireId)
      .then(data => { if (!cancelled) { setIntelligence(data); setLoading(false); } })
      .catch(err => { if (!cancelled) { setError(err?.message || "Failed to load fire intelligence."); setLoading(false); } });
    return () => { cancelled = true; };
  }, [fireId]);

  const handleSelectRoute = useCallback(async (shelter) => {
    // Toggle: if same shelter clicked, deselect
    if (selectedShelter?.id === shelter.id) {
      setSelectedShelter(null);
      return;
    }
    setSelectedShelter(shelter);

    // If we already have a route for this shelter, don't re-fetch
    if (routesByShelterId[shelter.id]) return;

    // Stale-route guard
    routeRequestIdRef.current += 1;
    const thisRequestId = routeRequestIdRef.current;

    setRouteLoading(true);
    try {
      const routes = await api.getFireRoutes(fireId, shelter.id);
      if (routeRequestIdRef.current !== thisRequestId) return;
      const route = Array.isArray(routes) && routes.length > 0 ? routes[0] : null;
      if (route) {
        setRoutesByShelterId(prev => ({ ...prev, [shelter.id]: route }));
      }
    } catch {
      if (routeRequestIdRef.current !== thisRequestId) return;
      setRoutesByShelterId(prev => ({
        ...prev,
        [shelter.id]: {
          fire_id: fireId, shelter_id: shelter.id,
          path: [], route_unavailable: true,
          unavailable_reason: "Could not reach routing service",
          is_estimated: false, via_osrm: false,
        },
      }));
    } finally {
      if (routeRequestIdRef.current === thisRequestId) setRouteLoading(false);
    }
  }, [fireId, selectedShelter, routesByShelterId]);

  const fire     = intelligence?.fire     || null;
  const location = intelligence?.location || null;
  const weather  = intelligence?.weather  || null;
  const aqi      = intelligence?.aqi      || null;
  const risk     = intelligence?.risk     || null;
  const smoke    = intelligence?.smoke    || null;
  const shelters = intelligence?.shelters || [];
  const spreadRisk = intelligence?.spread_risk || null;
  const forestInfo = intelligence?.forest  || null;

  const evidenceScore    = intelligence?.evidence_score     || null;
  const communityExposure = intelligence?.community_exposure  || null;
  const intelligenceSummary = intelligence?.intelligence_summary || null;
  const verificationInline  = intelligence?.verification       || null;
  const limitationsArr      = intelligence?.limitations        || [];

  const ageStr = fire?.data_age_minutes != null
    ? (fire.data_age_minutes < 1 ? "just now" : fire.data_age_minutes < 60
      ? `${Math.round(fire.data_age_minutes)} min ago` : `${(fire.data_age_minutes / 60).toFixed(1)}h ago`)
    : fire?.detectedHoursAgo != null ? `${fire.detectedHoursAgo}h ago` : "--";

  const villageDisplay  = (location?.village  && location.village  !== "unavailable") ? location.village  : null;
  const districtDisplay = (location?.district && location.district !== "unavailable") ? location.district : null;
  const stateDisplay    = (location?.state    && location.state    !== "unavailable") ? location.state    : null;
  const isDemo = fire?.source_mode === "demo";

  const activeRoute = selectedShelter ? routesByShelterId[selectedShelter.id] : null;

  return (
    <div style={{ minHeight: "100vh", background: "var(--bg-base)", overflowY: "auto" }}>

      {/* Sticky header */}
      <div style={{ position: "sticky", top: 0, zIndex: 100, background: "var(--bg-surface)", backdropFilter: "blur(24px)", borderBottom: "1px solid var(--border)", padding: "0 16px", display: "flex", alignItems: "center", justifyContent: "space-between", height: 60, gap: 12 }}>
        <button onClick={() => navigate("/")} style={{ display: "flex", alignItems: "center", gap: 6, background: "none", border: "none", cursor: "pointer", color: "var(--text-secondary)", padding: "6px 10px", borderRadius: 10, fontSize: 13, fontWeight: 600, flexShrink: 0 }}
          onMouseEnter={e => { e.currentTarget.style.background = "var(--bg-glass-hover)"; e.currentTarget.style.color = "var(--text-primary)"; }}
          onMouseLeave={e => { e.currentTarget.style.background = "none"; e.currentTarget.style.color = "var(--text-secondary)"; }}
        >
          <ArrowLeft size={15} /><MapIcon size={13} /><span className="intel-nav-label">Map</span>
        </button>

        <div style={{ flex: 1, textAlign: "center", minWidth: 0 }}>
          <div style={{ fontSize: 11, fontWeight: 700, color: "var(--ember)", letterSpacing: "0.08em", textTransform: "uppercase" }}>🔥 Fire Intelligence</div>
          {fire && <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{villageDisplay || (districtDisplay ? `${districtDisplay} Region` : "Fire Hotspot")}</div>}
        </div>

        <div style={{ display: "flex", gap: 8, alignItems: "center", flexShrink: 0 }}>
          {fireId && (
            <button onClick={() => navigate(`/ai-proof/${fireId}`)} style={{ display: "flex", alignItems: "center", gap: 5, background: "rgba(52,199,89,0.08)", border: "1px solid rgba(52,199,89,0.25)", borderRadius: 8, padding: "6px 10px", cursor: "pointer", color: "#1a9940", fontSize: 11, fontWeight: 700, flexShrink: 0 }}>
              <ShieldCheck size={12} /><span className="intel-nav-label">AI Proof</span>
            </button>
          )}
          <button onClick={() => navigate("/dashboard")} style={{ display: "flex", alignItems: "center", gap: 6, background: "var(--ember-dim)", border: "1px solid rgba(255,92,43,0.3)", borderRadius: 10, padding: "6px 12px", cursor: "pointer", color: "var(--ember)", fontSize: 12, fontWeight: 600, flexShrink: 0 }}>
            <BarChart2 size={13} /><span className="intel-nav-label">Dashboard</span>
          </button>
        </div>
      </div>

      {/* Loading */}
      {loading && (
        <div style={{ textAlign: "center", padding: "80px 24px" }}>
          <div style={{ fontSize: 36, marginBottom: 14 }}>🛰️</div>
          <div style={{ fontSize: 14, color: "var(--text-secondary)" }}>Loading fire intelligence…</div>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 6 }}>Fetching weather, AQI, risk, shelters and routing data</div>
        </div>
      )}

      {/* Error */}
      {!loading && error && (
        <div style={{ textAlign: "center", padding: "80px 24px" }}>
          <div style={{ fontSize: 36, marginBottom: 14 }}>⚠️</div>
          <div style={{ fontSize: 14, color: "var(--ember)" }}>Intelligence unavailable</div>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 6 }}>{error}</div>
          <button onClick={() => navigate(-1)} style={{ marginTop: 20, padding: "10px 24px", borderRadius: 10, background: "var(--ember-dim)", border: "1px solid rgba(255,92,43,0.3)", color: "var(--ember)", fontSize: 13, fontWeight: 600, cursor: "pointer" }}>← Go Back</button>
        </div>
      )}

      {/* Content */}
      {!loading && !error && intelligence && (
        <div style={{ maxWidth: 1100, margin: "0 auto", padding: "20px 16px 60px", display: "flex", flexDirection: "column", gap: 16 }}>

          {/* Fire Banner */}
          <div style={{
            background: isDemo ? "linear-gradient(135deg, rgba(103,197,212,0.08), rgba(103,197,212,0.03))" : "linear-gradient(135deg, rgba(255,92,43,0.08), rgba(255,92,43,0.03))",
            border: isDemo ? "1px solid rgba(103,197,212,0.25)" : "1px solid rgba(255,92,43,0.25)",
            borderRadius: 16, padding: "16px 20px",
            display: "flex", alignItems: "flex-start", gap: 16, flexWrap: "wrap",
          }}>
            <div style={{ fontSize: 36 }}>🔥</div>
            <div style={{ flex: 1, minWidth: 200 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4, flexWrap: "wrap" }}>
                <span style={{ fontSize: 9, fontWeight: 700, color: "var(--ember)", textTransform: "uppercase", letterSpacing: "0.1em" }}>{fire?.forest_status === "forest" ? "Forest Fire Hotspot" : "Thermal Detection"}</span>
                {isDemo && <span style={{ fontSize: 9, color: "var(--smoke)", background: "var(--smoke-dim)", border: "1px solid rgba(0,130,160,0.3)", borderRadius: 4, padding: "1px 6px", fontWeight: 700 }}>DEMO</span>}
                {!isDemo && <span style={{ fontSize: 9, color: "var(--green)", background: "rgba(26,153,64,0.08)", border: "1px solid rgba(26,153,64,0.22)", borderRadius: 4, padding: "1px 6px", fontWeight: 700 }}>● LIVE</span>}
              </div>
              <div style={{ fontSize: 20, fontWeight: 800, color: "var(--text-primary)", lineHeight: 1.2, marginBottom: 4 }}>
                {villageDisplay || <span style={{ color: "var(--text-tertiary)", fontWeight: 400, fontSize: 15, fontStyle: "italic" }}>Locality unavailable</span>}
              </div>
              {(districtDisplay || stateDisplay) && <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 4 }}>{[districtDisplay, stateDisplay].filter(Boolean).join(", ")}</div>}
              <div style={{ fontSize: 10, color: "var(--text-tertiary)", fontFamily: "JetBrains Mono, monospace" }}>{fire?.lat?.toFixed(6)}, {fire?.lng?.toFixed(6)} · Detected {ageStr}</div>
            </div>
            <button
              onClick={() => fire?.lat != null ? navigate(`/?fly=${fire.lat},${fire.lng},14&fire_id=${encodeURIComponent(fire.id || "")}`) : navigate("/")}
              style={{ display: "flex", alignItems: "center", gap: 6, padding: "8px 16px", borderRadius: 10, background: "var(--ember-dim)", border: "1px solid rgba(255,92,43,0.3)", color: "var(--ember)", fontSize: 12, fontWeight: 700, cursor: "pointer", flexShrink: 0 }}
            >
              <MapPin size={13} /> View on Map
            </button>
          </div>

          {/* Phase 2: Intelligence Summary (full width, above columns) */}
          {intelligenceSummary && (
            <IntelligenceSummaryPanel summary={intelligenceSummary} />
          )}

          {/* Two-column grid (stacks on mobile via responsive CSS class) */}
          <div className="intel-two-col">

            {/* Col 1 */}
            <div className="intel-col">
              <Card>
                <SectionTitle emoji="📍" label="Exact Location" />
                <Row label="Village / Locality" value={villageDisplay || <span style={{ fontStyle: "italic", color: "var(--text-tertiary)" }}>Locality unavailable</span>} />
                {location?.mandal && location.mandal !== "unavailable" && <Row label="Mandal / Block" value={location.mandal} />}
                <Row label="District" value={districtDisplay || null} />
                <Row label="State"    value={stateDisplay    || null} />
                <Row label="Country"  value="India" />
                <Row label="Coordinates" value={`${fire?.lat?.toFixed(6)}, ${fire?.lng?.toFixed(6)}`} mono />
                <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 8, fontStyle: "italic" }}>Location derived from satellite detection coordinates.{location?.source ? ` · ${location.source}` : ""}</div>
              </Card>

              <Card>
                <SectionTitle emoji="🛰" label="Detection Details" />
                <Row label="Detected" value={ageStr} />
                <Row label="Confidence" value={<span style={{ color: CONF[fire?.confidence]?.color || "#888", fontWeight: 600 }}>{CONF[fire?.confidence]?.label || fire?.confidence}</span>} />
                {fire?.frp != null && <Row label="FRP" value={`${fire.frp.toFixed(1)} MW`} mono />}
                <Row label="Satellite" value={fire?.satellite} />
                <Row label="Sensor"   value={fire?.sensor} />
                {fire?.forest_class  && <Row label="Forest Class"  value={fire.forest_class} />}
                {fire?.forest_region && <Row label="Forest Region" value={fire.forest_region} />}
                <Row label="Source" value={`NASA FIRMS · ${formatFirmsSource(fire?.source_product)}`} />
                {forestInfo?.gis_disclaimer && (
                  <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 6, lineHeight: 1.5, fontStyle: "italic", padding: "5px 8px", background: "var(--bg-surface2)", borderRadius: 6 }}>
                    ⚠ {forestInfo.gis_disclaimer}
                  </div>
                )}
              </Card>

              <Card>
                <SectionTitle emoji="🌤" label="Current Weather" />
                <WeatherCard weather={weather} />
              </Card>
            </div>

            {/* Col 2 */}
            <div className="intel-col">
              <Card>
                <SectionTitle emoji="💨" label="Air Quality Index (AQI)"
                  badge={aqi?.status === "available" && (
                    <span style={{ fontSize: 9, fontWeight: 700, color: AQI_COLORS[aqi.aqi_index] || "#888", background: `${AQI_COLORS[aqi.aqi_index] || "#888"}15`, border: `1px solid ${AQI_COLORS[aqi.aqi_index] || "#888"}30`, borderRadius: 4, padding: "2px 6px" }}>REAL DATA</span>
                  )}
                />
                <AQICard aqi={aqi} />
              </Card>

              <Card>
                <SectionTitle emoji="⚠️" label="Fire Risk Assessment" />
                <RiskCard risk={risk} />
              </Card>

              <Card>
                <SectionTitle emoji="🌫" label="Fire-Associated Smoke Risk"
                  badge={smoke?.status === "available" && (
                    <span style={{ fontSize: 9, fontWeight: 700, color: "#ff9f0a", background: "rgba(255,159,10,0.12)", border: "1px solid rgba(255,159,10,0.3)", borderRadius: 4, padding: "2px 6px" }}>REAL DATA</span>
                  )}
                />
                {(!smoke || smoke.status === "unavailable") ? (
                  <Unavailable reason={smoke?.reason || "Smoke risk unavailable."} />
                ) : (
                  <SmokeRiskVisualization smoke={smoke} />
                )}
              </Card>

              {/* Phase 1: Evidence Score */}
              <Card>
                <SectionTitle emoji="🔬" label="AI Evidence Assessment Score"
                  badge={evidenceScore ? (
                    <span style={{
                      fontSize: 9, fontWeight: 700,
                      color: { HIGH: "#34c759", MEDIUM: "#ff9f0a", LOW: "#888" }[evidenceScore.confidence_label] || "#888",
                      background: { HIGH: "rgba(52,199,89,0.1)", MEDIUM: "rgba(255,159,10,0.1)", LOW: "rgba(136,136,136,0.08)" }[evidenceScore.confidence_label] || "rgba(136,136,136,0.08)",
                      border: `1px solid ${{ HIGH: "rgba(52,199,89,0.3)", MEDIUM: "rgba(255,159,10,0.3)", LOW: "rgba(136,136,136,0.2)" }[evidenceScore.confidence_label] || "rgba(136,136,136,0.2)"}`,
                      borderRadius: 4, padding: "2px 6px",
                    }}>{evidenceScore.confidence_label}</span>
                  ) : null}
                />
                <EvidenceScoreCard evidenceScore={evidenceScore} />
              </Card>

              <Card>
                <SectionTitle emoji="🔥" label="ML Fire Spread Prediction"
                  badge={
                    spreadRisk?.available
                      ? <span style={{ fontSize: 9, fontWeight: 700, color: "#ff9f0a", background: "rgba(255,159,10,0.15)", border: "1px solid rgba(255,159,10,0.3)", borderRadius: 4, padding: "2px 6px" }}>REAL DATA</span>
                      : <span style={{ fontSize: 9, color: "#888", background: "rgba(136,136,136,0.08)", border: "1px solid rgba(136,136,136,0.2)", borderRadius: 4, padding: "2px 6px" }}>UNAVAILABLE</span>
                  }
                />
                <SpreadRiskCard spreadRisk={spreadRisk} />
              </Card>
            </div>
          </div>

          {/* Phase 4: Community Exposure — full width */}
          <Card>
            <SectionTitle emoji="🏘" label="Potentially Affected Communities"
              badge={<span style={{ fontSize: 9, color: "#888", background: "rgba(136,136,136,0.06)", border: "1px solid rgba(136,136,136,0.18)", borderRadius: 4, padding: "2px 6px", fontWeight: 700 }}>ESTIMATE · NOT CONFIRMED</span>}
            />
            <CommunityExposureCard communityExposure={communityExposure} smoke={smoke} />
          </Card>

          {/* Shelters + Routes — full width, with inline map */}
          <Card>
            <SectionTitle emoji="🏠" label="Nearest Reference Shelters — within 20 km"
              badge={<span style={{ fontSize: 9, color: "#ff9f0a", background: "rgba(255,159,10,0.08)", border: "1px solid rgba(255,159,10,0.25)", borderRadius: 4, padding: "2px 6px", fontWeight: 700 }}>REFERENCE DATA · ≤ 20 KM</span>}
            />

            {/* Disclaimer banner */}
            <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginBottom: 14, padding: "10px 14px", background: "rgba(255,92,43,0.05)", borderRadius: 10, border: "1px solid rgba(255,92,43,0.15)", lineHeight: 1.6 }}>
              ⚠ <strong>Research routing estimate — not an official evacuation instruction.</strong> Reference shelter data — these are government buildings / community halls used as potential shelter locations.
              Capacity, availability, and operational status are <strong>NOT independently verified</strong> by FireSight AI.
              Road routing provided by OSRM / OpenStreetMap. Closures, bridges, traffic, emergency restrictions and real-time hazards may NOT be represented.
              Always follow official government and emergency service guidance.
            </div>

            {shelters.length === 0 ? (
              <div style={{ fontSize: 12, color: "var(--text-tertiary)", fontStyle: "italic", padding: "16px 0" }}>
                No reference shelters found within 20 km of this fire location.
              </div>
            ) : (
              <div className="intel-shelter-grid">
                {/* Shelter cards column */}
                <div>
                  {shelters.map((s, i) => (
                    <ShelterCard
                      key={s.id}
                      shelter={s}
                      index={i}
                      fire={fire}
                      isSelected={selectedShelter?.id === s.id}
                      onSelectRoute={handleSelectRoute}
                      routeLoading={routeLoading && selectedShelter?.id === s.id}
                      routeData={routesByShelterId[s.id] || null}
                    />
                  ))}
                  <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 8, lineHeight: 1.5 }}>
                    Distances shown are <strong>straight-line geographic distances</strong> — NOT road distances.
                    Road distance and travel time are available only after OSRM routing completes.
                    Solid green line = verified OSRM road route.
                  </div>
                </div>

                {/* Mini-map column */}
                {fire?.lat != null && (
                  <div>
                    <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)", marginBottom: 8 }}>
                      🗺 Route Map {selectedShelter ? `→ ${selectedShelter.name}` : ""}
                    </div>
                    <RouteMap
                      fireLat={fire.lat}
                      fireLng={fire.lng}
                      selectedShelter={selectedShelter}
                      routeData={activeRoute}
                    />
                    {selectedShelter && activeRoute?.via_osrm && !activeRoute.route_unavailable && (
                      <div style={{ marginTop: 8, padding: "8px 12px", background: "rgba(52,199,89,0.08)", borderRadius: 8, border: "1px solid rgba(52,199,89,0.25)", fontSize: 11 }}>
                        <div style={{ fontWeight: 600, color: "#34c759", marginBottom: 2 }}>ROUTING ESTIMATE</div>
                        <div style={{ color: "var(--text-secondary)" }}>
                          Road distance: {activeRoute.distance_km} km ·
                          Est. travel time: ~{activeRoute.eta_minutes} min
                        </div>
                        <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 3 }}>
                          Source: OSRM / OpenStreetMap · Research estimate only
                        </div>
                      </div>
                    )}
                    {selectedShelter && activeRoute?.route_unavailable && (
                      <div style={{ marginTop: 8, padding: "8px 12px", background: "rgba(136,136,136,0.06)", borderRadius: 8, border: "1px solid rgba(136,136,136,0.2)", fontSize: 11 }}>
                        <div style={{ color: "#ff9f0a", fontWeight: 600, marginBottom: 2 }}>Road route unavailable</div>
                        <div style={{ fontSize: 9, color: "var(--text-tertiary)" }}>
                          Road-network route could not be retrieved. No route line is drawn.
                        </div>
                      </div>
                    )}
                    {!selectedShelter && (
                      <div style={{ marginTop: 8, fontSize: 11, color: "var(--text-tertiary)", textAlign: "center", fontStyle: "italic" }}>
                        Click "View Route" on a shelter to see the road route
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </Card>

          {/* AI Proof link — links to dedicated page */}
          {fire?.id && (
            <div style={{
              background: "rgba(52,199,89,0.06)",
              border: "1px solid rgba(52,199,89,0.22)",
              borderRadius: 14, padding: "16px 20px",
              display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16, flexWrap: "wrap",
            }}>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
                  <ShieldCheck size={18} color="#1a9940" />
                  <span style={{ fontSize: 13, fontWeight: 700, color: "var(--text-primary)" }}>AI Proof — Evidence Assessment</span>
                </div>
                <div style={{ fontSize: 11, color: "var(--text-tertiary)", lineHeight: 1.5 }}>
                  See a complete evidence-based assessment for this detection: SUPPORTED / UNCERTAIN / NOT SUPPORTED — with transparent scientific limitations.
                </div>
              </div>
              <button
                onClick={() => navigate(`/ai-proof/${fire.id}`)}
                style={{
                  padding: "9px 18px", borderRadius: 10, cursor: "pointer",
                  background: "rgba(52,199,89,0.12)", border: "1px solid rgba(52,199,89,0.30)",
                  color: "#1a9940", fontSize: 12, fontWeight: 700,
                  display: "flex", alignItems: "center", gap: 7, flexShrink: 0,
                }}
              >
                <ShieldCheck size={14} /> Open AI Proof
              </button>
            </div>
          )}

          <DataSources intelligence={intelligence} />

          {/* Phase 8: Scientific limitations disclosure */}
          <LimitationsDisclosure limitations={limitationsArr} />

          <div style={{ textAlign: "center", fontSize: 10, color: "var(--text-tertiary)", lineHeight: 1.7 }}>
            🛡 AI-generated predictions are probabilistic and should be used as decision-support only.<br />
            Always follow official government and emergency service guidance during active fire events.
          </div>

        </div>
      )}
    </div>
  );
}
