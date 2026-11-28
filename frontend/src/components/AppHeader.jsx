import { Map as MapIcon, BarChart2, RefreshCw, BrainCircuit, ShieldCheck } from "lucide-react";
import { useNavigate } from "react-router-dom";

// ---------------------------------------------------------------------------
// AppHeader — top navigation bar for FireSight AI
//
// LIVE/DELAYED/STALE status comes from the backend via liveStatus prop.
// Nothing is hardcoded — the backend is the single source of truth
// for data freshness.
//
// Forest filter status reflects live pipeline stats from the backend.
// ---------------------------------------------------------------------------

const FRESHNESS_CONFIG = {
  LIVE:    { dot: "var(--green)",  label: "LIVE",         dotGlow: true  },
  DELAYED: { dot: "var(--yellow)", label: "DATA DELAYED", dotGlow: false },
  STALE:   { dot: "var(--ember)",  label: "DATA STALE",   dotGlow: false },
  OFFLINE: { dot: "#c4402e",       label: "FEED OFFLINE", dotGlow: false },
  DEMO:    { dot: "var(--smoke)",  label: "DEMO MODE",    dotGlow: false },
};


function LiveStatusBadge({ liveStatus }) {
  if (!liveStatus) {
    return (
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <div style={{ width: 8, height: 8, borderRadius: "50%", background: "var(--text-tertiary)" }} />
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-tertiary)", letterSpacing: "0.06em", lineHeight: 1 }}>
            CONNECTING
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2 }}>
            Establishing connection…
          </div>
        </div>
      </div>
    );
  }

  const freshness = liveStatus.freshness_status ?? "OFFLINE";
  const cfg = FRESHNESS_CONFIG[freshness] || FRESHNESS_CONFIG.OFFLINE;

  const age = liveStatus.age_minutes;
  const ageStr = age != null
    ? (age < 1 ? "just now" : age < 60 ? `${Math.round(age)} min ago` : `${Math.round(age / 60)}h ago`)
    : null;

  // Sub-label
  let subLabel;
  if (freshness === "DEMO") {
    subLabel = "Illustrative sample data";
  } else if (freshness === "OFFLINE") {
    subLabel = "Satellite feed unavailable";
  } else if (ageStr) {
    subLabel = `NASA FIRMS · ${ageStr}`;
  } else {
    subLabel = "NASA FIRMS · Near Real-Time";
  }

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{
        width: 8, height: 8, borderRadius: "50%",
        background: cfg.dot,
        boxShadow: cfg.dotGlow ? `0 0 8px ${cfg.dot}` : "none",
        animation: cfg.dotGlow ? "pulseSoft 2s ease-in-out infinite" : "none",
      }} />
      <div>
        <div style={{ fontSize: 11, fontWeight: 700, color: cfg.dot, letterSpacing: "0.06em", lineHeight: 1 }}>
          {cfg.label}
        </div>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2 }}>
          {subLabel}
        </div>
      </div>
    </div>
  );
}

function ForestFilterBadge({ liveStatus }) {
  if (!liveStatus || liveStatus.freshness_status === "DEMO") return null;
  const { forest_filter_active, forest_count, non_forest_count, forest_filter_source } = liveStatus;
  if (!forest_filter_active && forest_count == null) return null;

  const filtered = typeof non_forest_count === "number" && non_forest_count > 0;
  const dotColor = forest_filter_active ? "var(--green)" : "var(--yellow)";
  const label    = forest_filter_active ? "FOREST GIS" : "GIS INACTIVE";
  const count    = forest_count ?? 0;

  // Surface the data source clearly — never claim official accuracy for approximate polygons
  const sourceLabel = forest_filter_source === "development_approximation"
    ? "Approx. forest-region layer"
    : forest_filter_source === "FSI"
    ? "Official FSI boundary"
    : "Forest GIS";

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{
        width: 8, height: 8, borderRadius: "50%",
        background: dotColor,
      }} />
      <div>
        <div style={{ fontSize: 11, fontWeight: 700, color: dotColor, letterSpacing: "0.06em", lineHeight: 1 }}>
          {label}
        </div>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2 }}>
          {count} hotspot{count !== 1 ? "s" : ""} · {sourceLabel}
          {filtered ? ` · ${non_forest_count} rejected` : ""}
        </div>
      </div>
    </div>
  );
}

export default function AppHeader({
  telemetry, dangerRating, predictedSpread, liveStatus, onRefresh, activePage = "map",
}) {
  const navigate = useNavigate();

  return (
    <div style={{
      position: "absolute",
      top: 0, left: 0, right: 0,
      height: 72,
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      padding: "0 24px",
      zIndex: 1000,
      background: "var(--bg-surface)",
      borderBottom: "1px solid var(--border-strong)",
      pointerEvents: "none",
      boxShadow: "var(--shadow-sm)",
    }}>

      {/* Left: Brand */}
      <div style={{ display: "flex", alignItems: "center", gap: 12, pointerEvents: "auto" }}>
        <div style={{
          width: 36, height: 36, borderRadius: 10,
          background: "linear-gradient(135deg, #e84c1f, #b53010)",
          display: "flex", alignItems: "center", justifyContent: "center",
          boxShadow: "0 4px 14px var(--ember-glow), 0 2px 6px rgba(0,0,0,0.12)",
          flexShrink: 0,
        }}>
          <span style={{ fontSize: 20 }}>🔥</span>
        </div>
        <div style={{ display: "flex", flexDirection: "column" }} className="header-brand-text">
          <span style={{ fontSize: 17, fontWeight: 700, letterSpacing: "-0.02em", color: "var(--text-primary)", lineHeight: 1.1 }}>
            FireSight AI
          </span>
          <span style={{ fontSize: 10, color: "var(--text-tertiary)", letterSpacing: "0.04em", marginTop: 2 }} className="header-subtitle">
            North India · Near Real-Time Forest Fire Intelligence
          </span>
        </div>
      </div>

      {/* Center: Nav tabs */}
      <div style={{ pointerEvents: "auto", display: "flex", alignItems: "center" }}>
        <div style={{
          display: "flex",
          background: "var(--bg-glass)",
          backdropFilter: "blur(20px) saturate(180%)",
          border: "1px solid var(--border)",
          borderRadius: 30,
          padding: 4,
          gap: 2,
        }}>
          {[
            { key: "map",       label: "Map",       Icon: MapIcon,     path: "/" },
            { key: "dashboard", label: "Dashboard", Icon: BarChart2,   path: "/dashboard" },
            { key: "ai-proof",  label: "AI Proof",  Icon: ShieldCheck, path: "/ai-proof" },
          ].map(({ key, label, Icon, path }) => {
            const isActive = activePage === key;
            return (
              <button
                key={key}
                onClick={() => navigate(path)}
                style={{
                  display: "flex", alignItems: "center", gap: 7,
                  padding: "8px clamp(8px, 2vw, 18px)",
                  background: isActive ? "var(--bg-surface2)" : "transparent",
                  border: "none",
                  borderRadius: 26,
                  cursor: "pointer",
                  color: isActive ? "var(--text-primary)" : "var(--text-tertiary)",
                  fontSize: 13,
                  fontWeight: isActive ? 700 : 500,
                  boxShadow: isActive ? "var(--shadow-sm)" : "none",
                  transition: "all 0.2s",
                  whiteSpace: "nowrap",
                }}
                onMouseEnter={(e) => { if (!isActive) e.currentTarget.style.color = "var(--text-secondary)"; }}
                onMouseLeave={(e) => { if (!isActive) e.currentTarget.style.color = "var(--text-tertiary)"; }}
              >
                <Icon size={14} />
                {label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Right: Status strip + controls */}
      <div className="header-status-strip" style={{ display: "flex", alignItems: "center", gap: 16, pointerEvents: "auto" }}>

        {/* Live status badge */}
        <LiveStatusBadge liveStatus={liveStatus} />

        <div style={{ width: 1, height: 24, background: "var(--border-strong)" }} />

        {/* Forest GIS filter badge */}
        <ForestFilterBadge liveStatus={liveStatus} />

        {liveStatus?.forest_filter_active && (
          <div style={{ width: 1, height: 24, background: "var(--border-strong)" }} />
        )}

        {/* Active fire detections count */}
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <div style={{
            width: 28, height: 28, borderRadius: "50%",
            background: "var(--ember-dim)",
            display: "flex", alignItems: "center", justifyContent: "center",
          }}>
            <span style={{ fontSize: 14 }}>🔥</span>
          </div>
          <div>
            <div style={{ fontSize: 14, fontWeight: 700, color: "var(--text-primary)", lineHeight: 1 }}>
              {liveStatus?.fire_count ?? telemetry?.activeFireCount ?? 0}
            </div>
            <div style={{ fontSize: 10, color: "var(--text-secondary)" }}>
              {liveStatus?.forest_filter_active ? "Forest Detections" : "Active Fires"}
            </div>
            {/* Show grouped hotspot count separately when available and different */}
            {liveStatus?.forest_filter_active
              && liveStatus?.grouped_hotspot_count != null
              && liveStatus.grouped_hotspot_count !== liveStatus.fire_count && (
              <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 1 }}>
                {liveStatus.grouped_hotspot_count} hotspot{liveStatus.grouped_hotspot_count !== 1 ? "s" : ""} clustered
              </div>
            )}
          </div>
        </div>

        <div style={{ width: 1, height: 24, background: "var(--border-strong)" }} />

        {/* Risk level */}
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <div style={{
            width: 28, height: 28, borderRadius: "50%",
            background: "rgba(160,118,0,0.12)",
            display: "flex", alignItems: "center", justifyContent: "center",
          }}>
            <div style={{
              width: 14, height: 14, borderRadius: "50%",
              border: "2px solid var(--yellow)", opacity: 0.8,
            }} />
          </div>
          <div>
            <div style={{ fontSize: 13, fontWeight: 600, color: "var(--text-primary)", textTransform: "capitalize", lineHeight: 1.1 }}>
              {dangerRating?.rating || "—"}
            </div>
            <div style={{ fontSize: 10, color: "var(--text-secondary)", marginTop: 1 }}>Risk Level</div>
          </div>
        </div>

        <div style={{ width: 1, height: 24, background: "var(--border-strong)" }} />

        {/* Model status */}
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <BrainCircuit size={20} color="var(--smoke)" style={{ opacity: 0.8 }} />
          <div>
            <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-primary)", lineHeight: 1 }}>Model</div>
            <div style={{ fontSize: 10, color: liveStatus?.fire_count > 0 ? "var(--smoke)" : "var(--text-tertiary)", marginTop: 2 }}>
              {!liveStatus ? "—"
                : liveStatus.mode === "demo" ? "Demo"
                : liveStatus.fire_count > 0 ? "Active"
                : "Awaiting data"}
            </div>
          </div>
        </div>

        {/* Refresh button */}
        {onRefresh && (
          <>
            <div style={{ width: 1, height: 24, background: "var(--border-strong)" }} />
            <button
              onClick={onRefresh}
              title="Refresh fire data"
              style={{
                background: "none", border: "none", cursor: "pointer",
                color: "var(--text-tertiary)", padding: 6, borderRadius: 8,
                display: "flex", transition: "all 0.15s",
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.color = "var(--text-primary)";
                e.currentTarget.style.background = "var(--bg-glass)";
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.color = "var(--text-tertiary)";
                e.currentTarget.style.background = "none";
              }}
            >
              <RefreshCw size={16} />
            </button>
          </>
        )}

      </div>
    </div>
  );
}
