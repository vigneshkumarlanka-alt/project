import { Navigation, AlertTriangle, ArrowRight, Activity, BrainCircuit } from "lucide-react";

// ---------------------------------------------------------------------------
// IntelligencePanel — right-side intelligence summary panel
//
// Changed: removed MOCK_CHART, removed hardcoded "New fire detected (Nainital)"
// activity items. Real activity feed now comes from the `alerts` prop (API data).
// Village list now comes from `fireVillages` prop (aggregated live data).
// ---------------------------------------------------------------------------

function Card({ children }) {
  return (
    <div style={{
      background: "var(--bg-surface)",
      border: "1px solid var(--border)",
      borderRadius: 14,
      padding: 16,
      display: "flex",
      flexDirection: "column",
      gap: 12,
    }}>
      {children}
    </div>
  );
}

function ActivityItem({ icon, text, timeStr, color }) {
  return (
    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <div style={{ width: 16, height: 16, borderRadius: "50%", background: color, display: "flex", alignItems: "center", justifyContent: "center" }}>
          <span style={{ fontSize: 10 }}>{icon}</span>
        </div>
        <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>{text}</span>
      </div>
      <span style={{ fontSize: 10, color: "var(--text-tertiary)", flexShrink: 0 }}>{timeStr}</span>
    </div>
  );
}

export default function IntelligencePanel({ telemetry, dangerRating, villages, fireVillages, alerts, currentRegion, onSelectVillage, liveStatus }) {
  const isDemo = liveStatus?.freshness_status === "DEMO" || !liveStatus;
  const mode   = liveStatus?.mode ?? "demo";

  // Build activity feed from real alerts (demo = empty)
  const activityItems = (() => {
    if (isDemo || !alerts?.length) return [];
    return alerts.slice(0, 4).map((a) => {
      const ageStr = a.age_minutes != null
        ? (a.age_minutes < 1 ? "just now" : `${Math.round(a.age_minutes)} min ago`)
        : "--";
      return {
        icon: "🔥",
        text: `Fire detected — ${a.village || a.district || "Unknown locality"}`,
        timeStr: ageStr,
        color: "var(--ember-dim)",
      };
    });
  })();

  // Village list — in LIVE mode ONLY use fireVillages (real detections).
  // Never fall back to `villages` in live mode — those are sample data.
  // In DEMO mode, fall back to sample villages for the demo experience.
  const villageListRaw = fireVillages?.length
    ? fireVillages
    : isDemo
      ? (villages || [])
      : [];

  // Normalize both formats for display
  const villageList = villageListRaw.slice(0, 3).map((v) => ({
    id: v.id || v.village,
    name: v.name || v.village || "Unknown",
    fires: v.fire_count ?? 1,
    isLive: !!fireVillages?.length,
  }));

  return (
    <div className="glass" style={{
      width: 320,
      display: "flex",
      flexDirection: "column",
      gap: 16,
      padding: 16,
      maxHeight: "calc(100vh - 120px)",
      overflowY: "auto",
    }}>

      {/* Location Header */}
      <div style={{ display: "flex", alignItems: "center", gap: 12, paddingBottom: 8, borderBottom: "1px solid var(--border-strong)" }}>
        <div style={{ width: 32, height: 32, borderRadius: "50%", background: "var(--bg-surface2)", display: "flex", alignItems: "center", justifyContent: "center" }}>
          <Navigation size={16} color="var(--text-primary)" style={{ transform: "rotate(45deg)", marginLeft: -2, marginTop: 2 }} />
        </div>
        <div>
          <div style={{ fontSize: 16, fontWeight: 600, color: "var(--text-primary)" }}>{currentRegion} Region</div>
          <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
            Uttarakhand, India
            {isDemo && <span style={{ marginLeft: 6, color: "#67c5d4", fontWeight: 600 }}>[DEMO]</span>}
          </div>
        </div>
      </div>

      {/* Risk Alert */}
      <div style={{
        background: "rgba(255,92,43,0.1)",
        border: "1px solid rgba(255,92,43,0.2)",
        borderRadius: 12,
        padding: 16,
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        cursor: "pointer",
        transition: "var(--transition)",
      }}
        onMouseEnter={(e) => e.currentTarget.style.background = "rgba(255,92,43,0.15)"}
        onMouseLeave={(e) => e.currentTarget.style.background = "rgba(255,92,43,0.1)"}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ animation: "pulseSoft 2s infinite" }}><span style={{ fontSize: 24 }}>🔥</span></div>
          <div>
            <div style={{ fontSize: 13, fontWeight: 700, color: "var(--ember)", letterSpacing: "0.05em", textTransform: "uppercase" }}>
              {dangerRating?.rating ? dangerRating.rating.charAt(0).toUpperCase() + dangerRating.rating.slice(1) + " Risk" : "Risk Elevated"}
            </div>
            <div style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 2 }}>
              {liveStatus?.fire_count ? `${liveStatus.fire_count} active fire detection${liveStatus.fire_count !== 1 ? "s" : ""}` : "Monitoring active"}
            </div>
          </div>
        </div>
        <ArrowRight size={16} color="var(--text-tertiary)" />
      </div>

      {/* Stats Grid */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8, paddingBottom: 8, borderBottom: "1px solid var(--border)" }}>
        <div>
          <div style={{ fontSize: 20, fontWeight: 600, color: "var(--text-primary)" }}>
            {liveStatus?.fire_count ?? telemetry?.activeFireCount ?? 0}
          </div>
          <div style={{ fontSize: 10, color: "var(--text-secondary)" }}>Active Fires</div>
        </div>
        <div>
          <div style={{ fontSize: 20, fontWeight: 600, color: "var(--text-primary)" }}>
            {liveStatus?.affected_village_count ?? villageList.length}
          </div>
          <div style={{ fontSize: 10, color: "var(--text-secondary)" }}>
            {fireVillages?.length ? "Affected Areas" : "Villages"}
          </div>
        </div>
        <div>
          <div style={{ fontSize: 20, fontWeight: 600, color: "var(--smoke)" }}>
            {isDemo ? "—" : liveStatus?.shelter_count ?? 0}
          </div>
          <div style={{ fontSize: 10, color: "var(--text-secondary)" }}>Shelters</div>
        </div>
      </div>

      {/* Top Affected Areas */}
      <Card>
        <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, fontWeight: 600, color: "var(--text-primary)" }}>
          <div style={{ width: 20, height: 20, borderRadius: 6, background: "var(--bg-surface2)", display: "flex", alignItems: "center", justifyContent: "center" }}>
            <Navigation size={12} color="var(--blue)" />
          </div>
          {fireVillages?.length ? "Active Fire Villages" : "Top Affected Areas"}
        </div>
        {villageList.length > 0 ? (
          <div style={{ display: "flex", flexDirection: "column" }}>
            {villageList.map((v) => (
              <button key={v.id} onClick={() => onSelectVillage && onSelectVillage(v.id)} style={{
                display: "flex", alignItems: "center", justifyContent: "space-between", padding: "10px 0",
                background: "none", border: "none", borderBottom: "1px solid var(--border)",
                cursor: "pointer", textAlign: "left", transition: "opacity 0.2s",
              }}
                onMouseEnter={(e) => e.currentTarget.style.opacity = "0.7"}
                onMouseLeave={(e) => e.currentTarget.style.opacity = "1"}
              >
                <span style={{ fontSize: 13, color: "var(--text-secondary)", fontWeight: 500 }}>{v.name}</span>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  {v.isLive && v.fires > 1 && (
                    <span style={{ fontSize: 10, color: "var(--ember)" }}>{v.fires} fires</span>
                  )}
                  <div style={{ width: 6, height: 6, borderRadius: "50%", background: v.isLive ? "var(--ember)" : "var(--blue)" }} />
                </div>
              </button>
            ))}
          </div>
        ) : (
          <div style={{ fontSize: 12, color: "var(--text-tertiary)", fontStyle: "italic" }}>
            {isDemo ? "Sample areas shown — configure FIRMS key for live data" : "No active fire areas"}
          </div>
        )}
      </Card>

      {/* AI Explanation */}
      <Card>
        <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, fontWeight: 600, color: "var(--text-primary)" }}>
          <div style={{ width: 20, height: 20, borderRadius: 6, background: "var(--bg-surface2)", display: "flex", alignItems: "center", justifyContent: "center" }}>
            <BrainCircuit size={12} color="var(--smoke)" />
          </div>
          AI Spread Model
        </div>
        <p style={{ margin: 0, fontSize: 12, color: "var(--text-secondary)", lineHeight: 1.5 }}>
          {isDemo
            ? "Spread prediction model output is shown as illustrative example in demo mode. In live mode, the AttentionConvLSTM model uses actual FIRMS detections."
            : "Spread prediction uses an AttentionConvLSTM model trained on historical fire progression data. Zones shown are probabilistic estimates, not guarantees."}
        </p>
        <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontStyle: "italic" }}>
          Model: AttentionConvLSTM Stage 5 · Near Real-Time
        </div>
      </Card>

      {/* Recent Activity */}
      <Card>
        <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, fontWeight: 600, color: "var(--text-primary)" }}>
          <div style={{ width: 20, height: 20, borderRadius: 6, background: "var(--bg-surface2)", display: "flex", alignItems: "center", justifyContent: "center" }}>
            <Activity size={12} color="var(--text-primary)" />
          </div>
          Recent Alerts
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {activityItems.length > 0 ? (
            activityItems.map((item, i) => (
              <ActivityItem key={i} {...item} />
            ))
          ) : (
            <div style={{ fontSize: 12, color: "var(--text-tertiary)", fontStyle: "italic" }}>
              {isDemo
                ? "No real-time alerts in demo mode. Live alerts appear here when FIRMS is connected."
                : "No new fire alerts in the last 5 minutes."}
            </div>
          )}
        </div>
      </Card>
    </div>
  );
}
