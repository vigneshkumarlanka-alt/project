import { useState } from "react";
import { Activity, Flame, ShieldCheck, Home, Database, Cloud, Satellite, Map, AlertCircle, RefreshCw } from "lucide-react";

// ---------------------------------------------------------------------------
// LiveMonitoringPanel — real-time fire monitoring sidebar
//
// Shows: system status, data source health, active fire village list,
// filter tabs that control map layers, and new fire alerts.
// All data comes from the backend via useLiveData — never fabricated.
// ---------------------------------------------------------------------------

const FILTER_TABS = [
  { key: "all",      label: "ALL",       icon: "🗺️" },
  { key: "fires",    label: "FIRES",     icon: "🔥" },
  { key: "shelters", label: "SHELTERS",  icon: "🏠" },
  { key: "villages", label: "VILLAGES",  icon: "📍" },
];

// Map freshness_status → visual style
const FRESHNESS_CONFIG = {
  LIVE:    { dot: "#34c759", label: "LIVE",         textColor: "#34c759" },
  DELAYED: { dot: "#ffd60a", label: "DELAYED",      textColor: "#ffd60a" },
  STALE:   { dot: "#ff5c2b", label: "STALE",        textColor: "#ff5c2b" },
  OFFLINE: { dot: "#c4402e", label: "OFFLINE",      textColor: "#c4402e" },
  DEMO:    { dot: "#67c5d4", label: "DEMO MODE",    textColor: "#67c5d4" },
};

// Health dot colors
const HEALTH_COLOR = {
  ok:              "#34c759",
  demo:            "#67c5d4",
  unknown:         "#ffd60a",
  error:           "#ff5c2b",
  not_configured:  "#888",
};

function HealthDot({ status }) {
  const color = HEALTH_COLOR[status] || HEALTH_COLOR.unknown;
  return (
    <div style={{
      width: 8, height: 8, borderRadius: "50%",
      background: color,
      boxShadow: status === "ok" ? `0 0 6px ${color}` : "none",
      flexShrink: 0,
    }} />
  );
}

function FreshnessStatusBadge({ freshness, ageMinutes }) {
  const cfg = FRESHNESS_CONFIG[freshness] || FRESHNESS_CONFIG.OFFLINE;
  const ageStr = ageMinutes != null
    ? (ageMinutes < 1 ? "just now" : `${Math.round(ageMinutes)} min ago`)
    : "--";

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{
        width: 8, height: 8, borderRadius: "50%",
        background: cfg.dot,
        boxShadow: `0 0 8px ${cfg.dot}`,
        animation: freshness === "LIVE" ? "pulseSoft 2s ease-in-out infinite" : "none",
      }} />
      <div>
        <div style={{ fontSize: 11, fontWeight: 700, color: cfg.textColor, letterSpacing: "0.06em" }}>
          {cfg.label}
        </div>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 1 }}>
          {freshness === "DEMO" ? "Sample illustrative data" : `Updated ${ageStr}`}
        </div>
      </div>
    </div>
  );
}

function ConfidenceDot({ confidence }) {
  const col = confidence === "high" ? "#ff5c2b" : confidence === "nominal" ? "#ffd60a" : "#888";
  return <div style={{ width: 6, height: 6, borderRadius: "50%", background: col, flexShrink: 0 }} />;
}

function VillageRow({ village, onFlyTo }) {
  const age = village.latest_age_minutes;
  const ageStr = age != null
    ? (age < 1 ? "just now" : age < 60 ? `${Math.round(age)} min ago` : `${Math.round(age / 60)}h ago`)
    : "--";

  return (
    <button
      onClick={() => onFlyTo && onFlyTo(village.lat, village.lng, 13)}
      style={{
        display: "flex", alignItems: "center", justifyContent: "space-between",
        padding: "9px 0", background: "none", border: "none",
        borderBottom: "1px solid var(--border)", cursor: "pointer", textAlign: "left",
        width: "100%", gap: 8, transition: "opacity 0.15s",
      }}
      onMouseEnter={(e) => e.currentTarget.style.opacity = "0.75"}
      onMouseLeave={(e) => e.currentTarget.style.opacity = "1"}
    >
      <ConfidenceDot confidence={village.confidence} />
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 13, fontWeight: 600, color: "var(--text-primary)", truncate: true, overflow: "hidden", whiteSpace: "nowrap", textOverflow: "ellipsis" }}>
          {village.village && village.village !== "unavailable" ? village.village : "Locality unavailable"}
        </div>
        <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 1 }}>
          {[village.district, village.state].filter(Boolean).join(", ") || "Location unavailable"}
        </div>
      </div>
      <div style={{ textAlign: "right", flexShrink: 0 }}>
        <div style={{ fontSize: 12, color: "var(--ember)", fontWeight: 600 }}>
          {village.fire_count} {village.fire_count === 1 ? "fire" : "fires"}
        </div>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 1 }}>{ageStr}</div>
      </div>
    </button>
  );
}

export default function LiveMonitoringPanel({ liveStatus, systemHealth, fireVillages, alerts, layers, onToggleLayer, onFlyTo }) {
  const [activeFilter, setActiveFilter] = useState("all");

  const freshness = liveStatus?.freshness_status ?? "OFFLINE";
  const isDemo    = freshness === "DEMO";

  // Apply filter tab → map layer toggles
  const handleFilter = (key) => {
    setActiveFilter(key);
    if (key === "all") {
      ["fires", "villages", "shelters"].forEach((l) => {
        if (!layers[l]) onToggleLayer(l);
      });
    } else if (key === "fires") {
      if (!layers.fires) onToggleLayer("fires");
      if (layers.villages) onToggleLayer("villages");
      if (layers.shelters) onToggleLayer("shelters");
    } else if (key === "villages") {
      if (!layers.villages) onToggleLayer("villages");
      if (layers.fires) onToggleLayer("fires");
      if (layers.shelters) onToggleLayer("shelters");
    } else if (key === "shelters") {
      if (!layers.shelters) onToggleLayer("shelters");
      if (layers.fires) onToggleLayer("fires");
      if (layers.villages) onToggleLayer("villages");
    }
  };

  return (
    <div className="glass" style={{
      width: 300,
      display: "flex",
      flexDirection: "column",
      gap: 0,
      maxHeight: "calc(100vh - 110px)",
      overflowY: "auto",
    }}>
      {/* ── Header ──────────────────────────────────────────────────────────── */}
      <div style={{ padding: "14px 16px 12px", borderBottom: "1px solid var(--border)" }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <div style={{ width: 24, height: 24, borderRadius: 7, background: "var(--ember-dim)", display: "flex", alignItems: "center", justifyContent: "center" }}>
              <Activity size={13} color="var(--ember)" />
            </div>
            <span style={{ fontSize: 13, fontWeight: 700, color: "var(--text-primary)" }}>LIVE MONITORING</span>
          </div>
          {isDemo && (
            <span style={{ fontSize: 9, fontWeight: 700, letterSpacing: "0.08em", color: "#67c5d4", background: "rgba(103,197,212,0.12)", border: "1px solid rgba(103,197,212,0.3)", borderRadius: 4, padding: "2px 6px" }}>
              DEMO
            </span>
          )}
        </div>

        {/* Freshness status */}
        <FreshnessStatusBadge freshness={freshness} ageMinutes={liveStatus?.age_minutes} />

        {/* Stats row */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6, marginTop: 12 }}>
          {[
            { icon: "🔥", count: liveStatus?.fire_count ?? 0, label: "Fires" },
            { icon: "📍", count: liveStatus?.affected_village_count ?? 0, label: "Villages" },
            { icon: "🏠", count: liveStatus?.shelter_count ?? 0, label: "Shelters" },
          ].map(({ icon, count, label }) => (
            <div key={label} style={{ background: "var(--bg-surface2)", borderRadius: 8, padding: "8px 6px", textAlign: "center" }}>
              <div style={{ fontSize: 9, marginBottom: 3 }}>{icon}</div>
              <div style={{ fontSize: 16, fontWeight: 700, color: "var(--text-primary)", lineHeight: 1 }}>{count}</div>
              <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2 }}>{label}</div>
            </div>
          ))}
        </div>
      </div>

      {/* ── Filter Tabs ──────────────────────────────────────────────────────── */}
      <div style={{ display: "flex", gap: 4, padding: "10px 12px", borderBottom: "1px solid var(--border)" }}>
        {FILTER_TABS.map(({ key, label, icon }) => {
          const active = activeFilter === key;
          return (
            <button
              key={key}
              onClick={() => handleFilter(key)}
              style={{
                flex: 1, display: "flex", flexDirection: "column", alignItems: "center",
                gap: 2, padding: "6px 2px",
                background: active ? "var(--ember-dim)" : "var(--bg-surface2)",
                border: active ? "1px solid rgba(255,92,43,0.3)" : "1px solid var(--border)",
                borderRadius: 8, cursor: "pointer", transition: "all 0.2s",
              }}
            >
              <span style={{ fontSize: 14 }}>{icon}</span>
              <span style={{ fontSize: 8, fontWeight: 700, letterSpacing: "0.05em", color: active ? "var(--ember)" : "var(--text-tertiary)" }}>
                {label}
              </span>
            </button>
          );
        })}
      </div>

      {/* ── System Health ────────────────────────────────────────────────────── */}
      {systemHealth && (
        <div style={{ padding: "10px 16px 8px", borderBottom: "1px solid var(--border)" }}>
          <div style={{ fontSize: 9, fontWeight: 700, letterSpacing: "0.1em", textTransform: "uppercase", color: "var(--text-tertiary)", marginBottom: 8 }}>
            Data Sources
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
            {[
              { icon: Satellite, label: "NASA FIRMS",   status: systemHealth.firms },
              { icon: Cloud,     label: "OpenWeather",  status: systemHealth.weather },
              { icon: Map,       label: "Map Tiles",    status: systemHealth.map },
              { icon: Database,  label: "Data Store",   status: systemHealth.database },
            ].map(({ icon: Icon, label, status }) => (
              <div key={label} style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <Icon size={11} color="var(--text-tertiary)" />
                <span style={{ flex: 1, fontSize: 11, color: "var(--text-secondary)" }}>{label}</span>
                <HealthDot status={status} />
                <span style={{ fontSize: 9, color: HEALTH_COLOR[status] || "#888", width: 70, textAlign: "right" }}>
                  {status === "ok" ? "Connected" : status === "demo" ? "Demo Mode" : status === "not_configured" ? "Not configured" : status === "error" ? "Error" : "Unknown"}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Active Fire Villages ─────────────────────────────────────────────── */}
      <div style={{ padding: "10px 16px", flex: 1 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
          <div style={{ fontSize: 9, fontWeight: 700, letterSpacing: "0.1em", textTransform: "uppercase", color: "var(--text-tertiary)" }}>
            {isDemo ? "📋 Sample Fire Villages (Demo)" : "🔥 Active Fire Villages"}
          </div>
          {isDemo && (
            <span style={{ fontSize: 8, color: "var(--text-tertiary)" }}>Real data needs FIRMS key</span>
          )}
        </div>

        {fireVillages.length === 0 ? (
          <div style={{ padding: "16px 0", textAlign: "center" }}>
            <div style={{ fontSize: 24, marginBottom: 8 }}>🛰️</div>
            <div style={{ fontSize: 12, color: "var(--text-tertiary)" }}>
              {freshness === "OFFLINE" ? "Satellite feed offline" : "No active fire detections"}
            </div>
            <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 4 }}>
              {isDemo ? "Configure FIRMS_MAP_KEY for live data" : "Area is clear"}
            </div>
          </div>
        ) : (
          <div>
            {fireVillages.map((v, i) => (
              <VillageRow key={v.village + i} village={v} onFlyTo={onFlyTo} />
            ))}
          </div>
        )}
      </div>

      {/* ── New Fire Alerts ──────────────────────────────────────────────────── */}
      {alerts.length > 0 && !isDemo && (
        <div style={{ padding: "10px 16px", borderTop: "1px solid var(--border)", background: "rgba(255,92,43,0.05)" }}>
          <div style={{ fontSize: 9, fontWeight: 700, letterSpacing: "0.1em", textTransform: "uppercase", color: "var(--ember)", marginBottom: 8, display: "flex", alignItems: "center", gap: 6 }}>
            <AlertCircle size={10} color="var(--ember)" />
            New Fire Alerts
          </div>
          {alerts.slice(0, 3).map((alert, i) => {
            const ageStr = alert.age_minutes != null
              ? (alert.age_minutes < 1 ? "just now" : `${Math.round(alert.age_minutes)} min ago`)
              : "--";
            return (
              <div key={alert.fire_id + i} style={{ padding: "6px 0", borderBottom: i < 2 ? "1px solid var(--border)" : "none" }}>
                <div style={{ fontSize: 12, fontWeight: 600, color: "var(--ember)" }}>
                  🔥 {alert.village && alert.village !== "unavailable" ? alert.village : "Locality unavailable"}
                </div>
                <div style={{ fontSize: 10, color: "var(--text-secondary)", marginTop: 2 }}>
                  {alert.district ? `${alert.district} · ` : ""}{ageStr} · {alert.confidence || "nominal"} confidence
                  {alert.frp ? ` · FRP ${alert.frp.toFixed(1)} MW` : ""}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* ── Source Attribution ────────────────────────────────────────────────── */}
      <div style={{ padding: "8px 16px", borderTop: "1px solid var(--border)", display: "flex", gap: 12, flexWrap: "wrap" }}>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)" }}>
          🛰 Fire: NASA FIRMS
        </div>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)" }}>
          🌤 Weather: OpenWeather
        </div>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)" }}>
          📍 Geo: OpenStreetMap/Nominatim
        </div>
      </div>
    </div>
  );
}
