import { useNavigate } from "react-router-dom";
import { BarChart2 } from "lucide-react";

// ---------------------------------------------------------------------------
// StatsPill — compact bottom-center map overlay
//
// Shows key real-time stats (fires, villages, risk) as a non-blocking pill.
// Clicking "Dashboard →" navigates to the full dashboard page.
// All data comes from live props — nothing fabricated.
// ---------------------------------------------------------------------------

const RISK_COLORS = {
  low:        "#34c759",
  moderate:   "#ffd60a",
  high:       "#ff9f0a",
  "very-high": "#ff5c2b",
  extreme:    "#c4402e",
};

const FRESHNESS_DOT = {
  LIVE:    "#34c759",
  DELAYED: "#ffd60a",
  STALE:   "#ff5c2b",
  OFFLINE: "#c4402e",
  DEMO:    "#67c5d4",
};

export default function StatsPill({ liveStatus, dangerRating }) {
  const navigate = useNavigate();

  const fireCount    = liveStatus?.fire_count ?? 0;
  const villageCount = liveStatus?.affected_village_count ?? 0;
  const risk         = dangerRating?.rating ?? null;
  const riskCol      = RISK_COLORS[risk] ?? "var(--text-tertiary)";
  const freshness    = liveStatus?.freshness_status ?? "OFFLINE";
  const dotCol       = FRESHNESS_DOT[freshness] ?? "#888";
  const isDemo       = freshness === "DEMO";
  const forestActive = liveStatus?.forest_filter_active && !isDemo;
  const rawCount     = liveStatus?.raw_firms_count;
  const nonForest    = liveStatus?.non_forest_count;

  return (
    <div
      className="stats-pill"
      style={{
        display: "flex",
        alignItems: "center",
        gap: 0,
        background: "var(--bg-glass)",
        backdropFilter: "blur(24px) saturate(180%)",
        WebkitBackdropFilter: "blur(24px) saturate(180%)",
        border: "1px solid var(--border-strong)",
        borderRadius: 50,
        boxShadow: "var(--shadow-panel)",
        overflow: "hidden",
        height: 42,
        userSelect: "none",
      }}
    >
      {/* Live dot */}
      <div style={{ padding: "0 14px 0 16px", display: "flex", alignItems: "center", gap: 7 }}>
        <div style={{
          width: 7, height: 7, borderRadius: "50%",
          background: dotCol,
          boxShadow: freshness === "LIVE" ? `0 0 6px ${dotCol}` : "none",
          animation: freshness === "LIVE" ? "pulseSoft 2s ease-in-out infinite" : "none",
          flexShrink: 0,
        }} />
        <span style={{ fontSize: 10, fontWeight: 700, color: dotCol, letterSpacing: "0.07em" }}>
          {isDemo ? "DEMO" : freshness}
        </span>
      </div>

      <div style={{ width: 1, height: 24, background: "var(--border)" }} />

      {/* Fires / Forest Detections */}
      <div style={{ padding: "0 14px", display: "flex", alignItems: "center", gap: 6 }}>
        <span style={{ fontSize: 13 }}>🔥</span>
        <div>
          <span style={{ fontSize: 14, fontWeight: 700, color: "var(--text-primary)" }}>{fireCount}</span>
          <span style={{ fontSize: 10, color: "var(--text-tertiary)", marginLeft: 4 }}>
            {forestActive ? "Detections" : "Fires"}
          </span>
          {forestActive && typeof nonForest === "number" && nonForest > 0 && (
            <span style={{ fontSize: 9, color: "var(--text-tertiary)", marginLeft: 4 }}>/ {rawCount} raw</span>
          )}
          {forestActive && typeof liveStatus?.grouped_hotspot_count === "number"
            && liveStatus.grouped_hotspot_count !== fireCount && (
            <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 1 }}>
              {liveStatus.grouped_hotspot_count} clustered
            </div>
          )}
        </div>
      </div>

      <div style={{ width: 1, height: 24, background: "var(--border)" }} />

      {/* Villages */}
      <div style={{ padding: "0 14px", display: "flex", alignItems: "center", gap: 6 }}>
        <span style={{ fontSize: 13 }}>📍</span>
        <div>
          <span style={{ fontSize: 14, fontWeight: 700, color: "var(--text-primary)" }}>{villageCount}</span>
          <span style={{ fontSize: 10, color: "var(--text-tertiary)", marginLeft: 4 }}>Areas</span>
        </div>
      </div>

      <div style={{ width: 1, height: 24, background: "var(--border)" }} />

      {/* Risk */}
      <div style={{ padding: "0 14px", display: "flex", alignItems: "center", gap: 6 }}>
        <div style={{ width: 8, height: 8, borderRadius: "50%", border: `2px solid ${riskCol}`, flexShrink: 0 }} />
        <div>
          <span style={{ fontSize: 12, fontWeight: 600, color: riskCol, textTransform: "capitalize" }}>
            {risk ?? "—"}
          </span>
          <span style={{ fontSize: 10, color: "var(--text-tertiary)", marginLeft: 4 }}>Risk</span>
        </div>
      </div>

      <div style={{ width: 1, height: 24, background: "var(--border)" }} />

      {/* Dashboard link */}
      <button
        onClick={() => navigate("/dashboard")}
        title="Open full dashboard"
        style={{
          display: "flex", alignItems: "center", gap: 6,
          padding: "0 16px 0 14px",
          background: "none", border: "none", cursor: "pointer",
          color: "var(--text-secondary)", height: "100%",
          fontSize: 12, fontWeight: 600, letterSpacing: "0.02em",
          transition: "all 0.2s",
        }}
        onMouseEnter={(e) => {
          e.currentTarget.style.color = "var(--text-primary)";
          e.currentTarget.style.background = "var(--bg-glass-hover)";
        }}
        onMouseLeave={(e) => {
          e.currentTarget.style.color = "var(--text-secondary)";
          e.currentTarget.style.background = "none";
        }}
      >
        <BarChart2 size={14} />
        Dashboard
      </button>
    </div>
  );
}
