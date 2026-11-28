import { useNavigate } from "react-router-dom";
import { Activity, Satellite, Cloud, Database, Map as MapIcon, AlertCircle, ArrowLeft, BrainCircuit, ArrowRight, BarChart2, Flame, ExternalLink, ShieldCheck } from "lucide-react";

// ---------------------------------------------------------------------------
// DashboardPage — full-page intelligence & monitoring dashboard
//
// Presents LiveMonitoringPanel content + IntelligencePanel content as a
// proper scrollable page (not a map overlay). All data flows via props from
// the root App — same live data, just presented differently.
// ---------------------------------------------------------------------------

/* ── Design tokens (used inline for self-containment) ─────────────────── */
const FRESHNESS_CONFIG = {
  LIVE:    { dot: "var(--green)",  label: "LIVE",         textColor: "var(--green)"  },
  DELAYED: { dot: "var(--yellow)", label: "DATA DELAYED", textColor: "var(--yellow)" },
  STALE:   { dot: "var(--ember)",  label: "DATA STALE",   textColor: "var(--ember)"  },
  OFFLINE: { dot: "var(--ember)",  label: "FEED OFFLINE", textColor: "var(--ember)"  },
  DEMO:    { dot: "var(--smoke)",  label: "DEMO MODE",    textColor: "var(--smoke)"  },
};

const HEALTH_COLOR = {
  ok:             "var(--green)",
  demo:           "var(--smoke)",
  unknown:        "var(--yellow)",
  error:          "var(--ember)",
  not_configured: "var(--text-tertiary)",
};

const DANGER_LABELS = {
  low:         { color: "var(--green)",  label: "Low Risk" },
  moderate:    { color: "var(--yellow)", label: "Moderate Risk" },
  high:        { color: "#ff9f0a",       label: "High Risk" },
  "very-high": { color: "var(--ember)",  label: "Very High Risk" },
  extreme:     { color: "var(--ember)",  label: "Extreme Risk" },
};

/* ── Sub-components ────────────────────────────────────────────────────── */

function SectionCard({ children, style }) {
  return (
    <div style={{
      background: "var(--bg-surface)",
      border: "1px solid var(--border)",
      borderRadius: 16,
      padding: 20,
      ...style,
    }}>
      {children}
    </div>
  );
}

function SectionTitle({ icon, label, badge }) {
  return (
    <div style={{
      display: "flex", alignItems: "center", justifyContent: "space-between",
      marginBottom: 16,
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <div style={{
          width: 28, height: 28, borderRadius: 8,
          background: "var(--ember-dim)",
          display: "flex", alignItems: "center", justifyContent: "center",
        }}>
          {icon}
        </div>
        <span style={{ fontSize: 13, fontWeight: 700, color: "var(--text-primary)", letterSpacing: "0.02em" }}>
          {label}
        </span>
      </div>
      {badge}
    </div>
  );
}

function StatBox({ emoji, value, label }) {
  return (
    <div style={{
      background: "var(--bg-surface2)",
      borderRadius: 12,
      padding: "14px 12px",
      textAlign: "center",
      border: "1px solid var(--border)",
    }}>
      <div style={{ fontSize: 18, marginBottom: 4 }}>{emoji}</div>
      <div style={{ fontSize: 24, fontWeight: 700, color: "var(--text-primary)", lineHeight: 1 }}>{value}</div>
      <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 4 }}>{label}</div>
    </div>
  );
}

function HealthRow({ Icon, label, status }) {
  const color = HEALTH_COLOR[status] || HEALTH_COLOR.unknown;
  const statusLabel = status === "ok" ? "Connected"
    : status === "demo" ? "Demo Mode"
    : status === "not_configured" ? "Not configured"
    : status === "error" ? "Error"
    : status === "unknown" ? "Pending…"
    : "Unknown";

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "8px 0", borderBottom: "1px solid var(--border)" }}>
      <Icon size={13} color="var(--text-tertiary)" />
      <span style={{ flex: 1, fontSize: 13, color: "var(--text-secondary)" }}>{label}</span>
      <div style={{ width: 8, height: 8, borderRadius: "50%", background: color, boxShadow: status === "ok" ? `0 0 6px ${color}` : "none" }} />
      <span style={{ fontSize: 11, color, minWidth: 80, textAlign: "right" }}>{statusLabel}</span>
    </div>
  );
}

function VillageRow({ village, onFlyTo, navigate }) {
  const age = village.latest_age_minutes;
  const ageStr = age != null
    ? (age < 1 ? "just now" : age < 60 ? `${Math.round(age)} min ago` : `${Math.round(age / 60)}h ago`)
    : "--";

  return (
    <div style={{
      display: "flex", alignItems: "center", justifyContent: "space-between",
      padding: "11px 0", borderBottom: "1px solid var(--border)",
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10, flex: 1, minWidth: 0 }}>
        <div style={{ width: 8, height: 8, borderRadius: "50%", background: village.confidence === "high" ? "var(--ember)" : "var(--yellow)", flexShrink: 0 }} />
        <div style={{ minWidth: 0 }}>
          <div style={{ fontSize: 14, fontWeight: 600, color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
            {village.village && village.village !== "unavailable" ? village.village : "Locality unavailable"}
          </div>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 2 }}>
            {[village.district, village.state].filter(Boolean).join(", ") || "Location unavailable"}
          </div>
        </div>
      </div>
      <div style={{ display: "flex", alignItems: "center", gap: 14, flexShrink: 0 }}>
        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: 13, fontWeight: 700, color: "var(--ember)" }}>
            {village.fire_count} {village.fire_count === 1 ? "fire" : "fires"}
          </div>
          <div style={{ fontSize: 10, color: "var(--text-tertiary)" }}>{ageStr}</div>
        </div>
        {village.lat != null && village.lng != null && isFinite(village.lat) && isFinite(village.lng) && (
          <button
            onClick={() => navigate(`/?fly=${village.lat},${village.lng},13`)}
            style={{
              background: "var(--ember-dim)", border: "1px solid rgba(255,92,43,0.3)",
              borderRadius: 8, padding: "5px 10px", cursor: "pointer",
              color: "var(--ember)", fontSize: 11, fontWeight: 600,
            }}
          >
            View
          </button>
        )}
      </div>
    </div>
  );
}

function AlertRow({ alert, index, total }) {
  const ageStr = alert.age_minutes != null
    ? (alert.age_minutes < 1 ? "just now" : `${Math.round(alert.age_minutes)} min ago`)
    : "--";
  return (
    <div style={{ padding: "10px 0", borderBottom: index < total - 1 ? "1px solid var(--border)" : "none" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <span style={{ fontSize: 14 }}>🔥</span>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ fontSize: 13, fontWeight: 600, color: "var(--ember)" }}>
            {alert.village && alert.village !== "unavailable" ? alert.village : "Locality unavailable"}
          </div>
          <div style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 2 }}>
            {alert.district ? `${alert.district} · ` : ""}{ageStr}
            {alert.confidence ? ` · ${alert.confidence} confidence` : ""}
            {alert.frp ? ` · FRP ${alert.frp.toFixed(1)} MW` : ""}
          </div>
        </div>
        <span style={{
          fontSize: 10, fontWeight: 700, color: "var(--ember)",
          background: "var(--ember-dim)", border: "1px solid rgba(201,63,26,0.3)",
          borderRadius: 5, padding: "2px 7px",
        }}>
          NEW
        </span>
      </div>
    </div>
  );
}

function ActiveFireRow({ fire, onFlyTo, navigate }) {
  const ageStr = fire.data_age_minutes != null
    ? (fire.data_age_minutes < 1 ? "just now"
      : fire.data_age_minutes < 60 ? `${Math.round(fire.data_age_minutes)} min ago`
      : `${(fire.data_age_minutes / 60).toFixed(1)}h ago`)
    : fire.detectedHoursAgo != null ? `${fire.detectedHoursAgo}h ago` : "--";

  const confColor = fire.confidence === "high" ? "var(--ember)" : fire.confidence === "nominal" ? "var(--yellow)" : "#888";
  const isDemo    = fire.source_mode === "demo";

  return (
    <div style={{
      display: "flex", alignItems: "flex-start", justifyContent: "space-between",
      padding: "12px 0", borderBottom: "1px solid var(--border)", gap: 12, flexWrap: "wrap",
    }}>
      <div style={{ display: "flex", alignItems: "flex-start", gap: 10, flex: 1, minWidth: 0 }}>
        <div style={{ width: 8, height: 8, borderRadius: "50%", background: confColor, marginTop: 5, flexShrink: 0, boxShadow: fire.confidence === "high" ? `0 0 6px ${confColor}` : "none" }} />
        <div style={{ minWidth: 0 }}>
          <div style={{ fontSize: 13, fontWeight: 600, color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
            {(fire.village && fire.village !== "unavailable") ? fire.village
              : (fire.district && fire.district !== "unavailable") ? `${fire.district} Region`
              : `Fire zone (${fire.lat.toFixed(3)}, ${fire.lng.toFixed(3)})`}
          </div>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 2 }}>
            <span style={{ color: confColor, fontWeight: 600 }}>{fire.confidence}</span>
            {fire.frp != null && ` · FRP ${fire.frp.toFixed(1)} MW`}
            {` · ${ageStr}`}
            {isDemo && <span style={{ marginLeft: 6, fontSize: 9, color: "var(--smoke)", fontWeight: 700 }}>DEMO</span>}
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 1, fontFamily: "JetBrains Mono, monospace" }}>
            {fire.lat.toFixed(5)}, {fire.lng.toFixed(5)}
          </div>
        </div>
      </div>

      <div style={{ display: "flex", gap: 6, flexShrink: 0, alignSelf: "center", flexWrap: "wrap" }} className="dashboard-fire-row-actions">
        {/* View Map — navigates to map with ?fly= param so MapPage can fly after mount */}
        <button
          id={`fire-view-map-${fire.id}`}
          onClick={() => navigate(`/?fly=${fire.lat},${fire.lng},14&fire_id=${encodeURIComponent(fire.id)}`)}
          style={{
            background: "transparent", border: "1px solid var(--border-strong)",
            borderRadius: 7, padding: "5px 10px", cursor: "pointer",
            color: "var(--text-secondary)", fontSize: 11, fontWeight: 600,
            display: "flex", alignItems: "center", gap: 5,
          }}
          title="View this fire on the map"
        >
          <MapIcon size={11} /> Map
        </button>

        {/* Detailed Intelligence */}
        <button
          id={`fire-intelligence-${fire.id}`}
          onClick={() => navigate(`/intelligence/${fire.id}`)}
          style={{
            background: "var(--ember-dim)", border: "1px solid rgba(255,92,43,0.3)",
            borderRadius: 7, padding: "5px 10px", cursor: "pointer",
            color: "var(--ember)", fontSize: 11, fontWeight: 600,
            display: "flex", alignItems: "center", gap: 5,
          }}
          title="View detailed intelligence for this fire"
        >
          <Flame size={11} /> Intelligence
        </button>

        {/* AI Proof */}
        <button
          id={`fire-ai-proof-${fire.id}`}
          onClick={() => navigate(`/ai-proof/${fire.id}`)}
          style={{
            background: "rgba(52,199,89,0.08)", border: "1px solid rgba(52,199,89,0.25)",
            borderRadius: 7, padding: "5px 10px", cursor: "pointer",
            color: "#1a9940", fontSize: 11, fontWeight: 600,
            display: "flex", alignItems: "center", gap: 5,
          }}
          title="View AI evidence proof for this fire"
        >
          <ShieldCheck size={11} /> AI Proof
        </button>
      </div>
    </div>
  );
}


export default function DashboardPage({
  liveStatus, systemHealth, fireVillages, alerts,
  telemetry, dangerRating, villages, fires,
  onFlyTo,
}) {
  const navigate = useNavigate();

  const freshness = liveStatus?.freshness_status ?? "OFFLINE";
  const freshnessConfig = FRESHNESS_CONFIG[freshness] || FRESHNESS_CONFIG.OFFLINE;
  const isDemo    = freshness === "DEMO";

  const ageStr = liveStatus?.age_minutes != null
    ? (liveStatus.age_minutes < 1 ? "just now"
      : liveStatus.age_minutes < 60 ? `${Math.round(liveStatus.age_minutes)} min ago`
      : `${Math.round(liveStatus.age_minutes / 60)}h ago`)
    : null;

  const riskConfig  = DANGER_LABELS[dangerRating?.rating] ?? null;
  const fireCount   = liveStatus?.fire_count ?? 0;
  const villageCount= liveStatus?.affected_village_count ?? 0;
  const shelterCount= liveStatus?.shelter_count ?? 0;

  return (
    <div style={{
      minHeight: "100vh",
      background: "var(--bg-base)",
      overflowY: "auto",
    }}>

      {/* ── Sticky header bar ─────────────────────────────────────────────── */}
      <div style={{
        position: "sticky", top: 0, zIndex: 100,
        background: "var(--bg-surface)",
        backdropFilter: "blur(24px) saturate(180%)",
        borderBottom: "1px solid var(--border)",
        padding: "0 24px",
        display: "flex", alignItems: "center", justifyContent: "space-between",
        height: 64,
      }}>
        {/* Left: Back to map */}
        <button
          onClick={() => navigate("/")}
          style={{
            display: "flex", alignItems: "center", gap: 10,
            background: "none", border: "none", cursor: "pointer",
            color: "var(--text-secondary)", padding: "8px 12px",
            borderRadius: 10, transition: "all 0.2s",
          }}
          onMouseEnter={(e) => { e.currentTarget.style.background = "var(--bg-glass-hover)"; e.currentTarget.style.color = "var(--text-primary)"; }}
          onMouseLeave={(e) => { e.currentTarget.style.background = "none"; e.currentTarget.style.color = "var(--text-secondary)"; }}
        >
          <ArrowLeft size={16} />
          <span style={{ fontSize: 14, fontWeight: 600 }}>Back to Map</span>
        </button>

        {/* Center: Nav tabs — matching AppHeader */}
        <div style={{ display: "flex", alignItems: "center" }}>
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
              const isActive = key === "dashboard";
              return (
                <button
                  key={key}
                  onClick={() => navigate(path)}
                  style={{
                    display: "flex", alignItems: "center", gap: 7,
                    padding: "8px 18px",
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
                >
                  <Icon size={14} />
                  {label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Right: live status badge */}
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <div style={{
            width: 8, height: 8, borderRadius: "50%",
            background: freshnessConfig.dot,
            boxShadow: freshness === "LIVE" ? `0 0 8px ${freshnessConfig.dot}` : "none",
            animation: freshness === "LIVE" ? "pulseSoft 2s ease-in-out infinite" : "none",
          }} />
          <div>
            <div style={{ fontSize: 11, fontWeight: 700, color: freshnessConfig.textColor, letterSpacing: "0.06em", lineHeight: 1 }}>
              {freshnessConfig.label}
            </div>
            <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2 }}>
              {isDemo ? "Illustrative sample data" : ageStr ? `NASA FIRMS · ${ageStr}` : "NASA FIRMS · Near Real-Time"}
            </div>
          </div>
        </div>
      </div>

      {/* ── Page content ──────────────────────────────────────────────────── */}
      <div style={{
        maxWidth: 1200,
        margin: "0 auto",
        padding: "28px 24px 60px",
        display: "flex",
        flexDirection: "column",
        gap: 24,
      }}>

        {/* ── HERO: Risk + Stats Row ─────────────────────────────────────── */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 16 }}>
          {/* Risk banner (spans 1 col on wider screens) */}
          <div style={{
            gridColumn: "1 / -1",
            background: riskConfig
              ? `linear-gradient(135deg, ${riskConfig.color}18, ${riskConfig.color}08)`
              : "var(--bg-surface)",
            border: `1px solid ${riskConfig ? riskConfig.color + "40" : "var(--border)"}`,
            borderRadius: 16, padding: "18px 24px",
            display: "flex", alignItems: "center", justifyContent: "space-between",
            flexWrap: "wrap", gap: 16,
          }}>
            <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
              <div style={{ animation: "pulseSoft 2s infinite", fontSize: 32 }}>🔥</div>
              <div>
                <div style={{ fontSize: 11, color: "var(--text-tertiary)", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 4 }}>
                  Current Risk Level
                </div>
                <div style={{ fontSize: 28, fontWeight: 800, color: riskConfig?.color ?? "var(--text-primary)", letterSpacing: "-0.03em", lineHeight: 1 }}>
                  {riskConfig?.label ?? "Unknown"}
                </div>
              </div>
            </div>
            <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
              {[
                { emoji: "🔥", value: fireCount,    label: "Active Fires" },
                { emoji: "📍", value: villageCount,  label: "Affected Areas" },
                { emoji: "🏠", value: shelterCount,  label: "Shelters" },
              ].map(({ emoji, value, label }) => (
                <div key={label} style={{
                  background: "var(--bg-surface2)", borderRadius: 12,
                  padding: "10px 20px", textAlign: "center",
                  border: "1px solid var(--border)",
                  minWidth: 90,
                }}>
                  <div style={{ fontSize: 16, marginBottom: 2 }}>{emoji}</div>
                  <div style={{ fontSize: 22, fontWeight: 700, color: "var(--text-primary)" }}>{value}</div>
                  <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 2 }}>{label}</div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* ── Main Content Grid ──────────────────────────────────────────── */}
        <div className="dashboard-two-col" style={{ gap: 20 }}>

          {/* ── Col 1: Active Fire Villages ──────────────────────────────── */}
          <SectionCard>
            <SectionTitle
              icon={<span style={{ fontSize: 14 }}>🔥</span>}
              label={isDemo ? "Sample Fire Villages (Demo)" : "Active Fire Villages"}
              badge={isDemo ? (
                <span style={{ fontSize: 9, fontWeight: 700, color: "#67c5d4", background: "rgba(103,197,212,0.12)", border: "1px solid rgba(103,197,212,0.3)", borderRadius: 4, padding: "2px 6px" }}>
                  DEMO
                </span>
              ) : (
                <span style={{ fontSize: 10, color: "var(--text-tertiary)" }}>{fireVillages.length} areas</span>
              )}
            />
            {fireVillages.length === 0 ? (
              <div style={{ textAlign: "center", padding: "24px 0" }}>
                <div style={{ fontSize: 32, marginBottom: 10 }}>🛰️</div>
                <div style={{ fontSize: 13, color: "var(--text-tertiary)" }}>
                  {freshness === "OFFLINE" ? "Satellite feed offline" : "No active fire detections"}
                </div>
                <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 6 }}>
                  {isDemo ? "Configure FIRMS_MAP_KEY for live data" : "Monitoring area is clear"}
                </div>
              </div>
            ) : (
              <div>
                {fireVillages.slice(0, 8).map((v, i) => (
                  <VillageRow
                    key={v.village + i}
                    village={v}
                    onFlyTo={onFlyTo}
                    navigate={navigate}
                  />
                ))}
                {fireVillages.length > 8 && (
                  <div style={{ textAlign: "center", padding: "10px 0", fontSize: 12, color: "var(--text-tertiary)" }}>
                    +{fireVillages.length - 8} more areas…
                  </div>
                )}
              </div>
            )}
          </SectionCard>

          {/* ── Col 2: System Status + Alerts ────────────────────────────── */}
          <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>

            {/* System Health */}
            <SectionCard>
              <SectionTitle
                icon={<Activity size={14} color="var(--ember)" />}
                label="System Health"
              />
              {systemHealth ? (
                <div>
                  {[
                    { Icon: Satellite, label: "NASA FIRMS",   status: systemHealth.firms },
                    { Icon: Cloud,     label: "OpenWeather",  status: systemHealth.weather },
                    { Icon: MapIcon,   label: "Map Tiles",    status: systemHealth.map },
                    { Icon: Database,  label: "Data Store",   status: systemHealth.database },
                  ].map(({ Icon, label, status }) => (
                    <HealthRow key={label} Icon={Icon} label={label} status={status} />
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 12, color: "var(--text-tertiary)", textAlign: "center", padding: "12px 0" }}>
                  Health data unavailable
                </div>
              )}
            </SectionCard>

            {/* New Fire Alerts */}
            <SectionCard>
              <SectionTitle
                icon={<AlertCircle size={14} color="var(--ember)" />}
                label="New Fire Alerts"
                badge={alerts.length > 0 && !isDemo ? (
                  <span style={{ fontSize: 10, fontWeight: 700, color: "var(--ember)", background: "rgba(255,92,43,0.12)", border: "1px solid rgba(255,92,43,0.3)", borderRadius: 5, padding: "2px 8px" }}>
                    {alerts.length} alerts
                  </span>
                ) : null}
              />
              {alerts.length > 0 && !isDemo ? (
                <div>
                  {alerts.slice(0, 6).map((alert, i) => (
                    <AlertRow key={alert.fire_id + i} alert={alert} index={i} total={Math.min(alerts.length, 6)} />
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 12, color: "var(--text-tertiary)", textAlign: "center", padding: "12px 0", fontStyle: "italic" }}>
                  {isDemo
                    ? "No real-time alerts in demo mode. Live alerts appear here when FIRMS is connected."
                    : "No new fire alerts in the last 5 minutes. Area is clear."}
                </div>
              )}
            </SectionCard>
          </div>
        </div>

        {/* ── Active Fire Hotspots — per-fire View Map + Detailed Intelligence ── */}
        {fires && fires.length > 0 && (
          <SectionCard>
            <SectionTitle
              icon={<Flame size={14} color="var(--ember)" />}
              label={isDemo ? "Fire Hotspots (Demo)" : "Active Fire Hotspots"}
              badge={
                <span style={{ fontSize: 10, color: "var(--text-tertiary)" }}>
                  {fires.length} detection{fires.length !== 1 ? "s" : ""}
                </span>
              }
            />
            <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginBottom: 12, lineHeight: 1.5 }}>
              Click <strong style={{ color: "var(--ember)" }}>Intelligence</strong> for full per-fire AQI, risk, smoke, shelters and routing.
              Click <strong>Map</strong> to fly to the fire location.
            </div>
            {fires.map((fire, i) => (
              <ActiveFireRow
                key={fire.id + i}
                fire={fire}
                onFlyTo={onFlyTo}
                navigate={navigate}
              />
            ))}
          </SectionCard>
        )}

        {/* ── Bottom Row: AI Model + Source Attribution ──────────────────── */}
        <div className="dashboard-two-col" style={{ gap: 20 }}>

          {/* AI Model Info */}
          <SectionCard>
            <SectionTitle
              icon={<BrainCircuit size={14} color="var(--smoke)" />}
              label="AI Spread Model"
            />
            <p style={{ margin: "0 0 12px", fontSize: 13, color: "var(--text-secondary)", lineHeight: 1.7 }}>
              {isDemo
                ? "Spread prediction model output is shown as an illustrative example in demo mode. In live mode, the AttentionConvLSTM model uses actual FIRMS satellite detections."
                : "Spread prediction uses an AttentionConvLSTM model trained on historical fire progression data. Zones shown are probabilistic estimates, not guarantees."}
            </p>
            <div style={{
              background: "var(--bg-surface2)", borderRadius: 10, padding: "10px 14px",
              border: "1px solid var(--border)",
            }}>
              <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginBottom: 4 }}>MODEL DETAILS</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                {[
                  ["Architecture", "AttentionConvLSTM"],
                  ["Stage",        "Stage 5"],
                  ["Latency",      "Near Real-Time"],
                  ["Status",       isDemo ? "Demo mode" : fireCount > 0 ? "Active" : "Awaiting data"],
                ].map(([k, v]) => (
                  <div key={k}>
                    <span style={{ fontSize: 10, color: "var(--text-tertiary)" }}>{k}</span>
                    <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-primary)", marginTop: 1 }}>{v}</div>
                  </div>
                ))}
              </div>
            </div>
          </SectionCard>

          {/* Data Sources */}
          <SectionCard>
            <SectionTitle
              icon={<span style={{ fontSize: 14 }}>🛰️</span>}
              label="Data Sources"
            />
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {[
                { emoji: "🛰", name: "NASA FIRMS", desc: "Near Real-Time fire detections via VIIRS/MODIS satellites", status: systemHealth?.firms },
                { emoji: "🌤", name: "OpenWeather", desc: "Current weather at fire locations (temperature, wind, humidity)", status: systemHealth?.weather },
                { emoji: "📍", name: "OpenStreetMap / Nominatim", desc: "Geocoding — reverse-resolve coordinates to village / district names", status: "ok" },
              ].map(({ emoji, name, desc, status }) => (
                <div key={name} style={{
                  display: "flex", alignItems: "flex-start", gap: 12,
                  padding: "10px 0", borderBottom: "1px solid var(--border)",
                }}>
                  <span style={{ fontSize: 18, flexShrink: 0 }}>{emoji}</span>
                  <div style={{ flex: 1 }}>
                    <div style={{ fontSize: 13, fontWeight: 600, color: "var(--text-primary)" }}>{name}</div>
                    <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 3, lineHeight: 1.5 }}>{desc}</div>
                  </div>
                  {status && (
                    <div style={{ width: 8, height: 8, borderRadius: "50%", background: HEALTH_COLOR[status] ?? "#888", boxShadow: status === "ok" ? `0 0 6px ${HEALTH_COLOR[status]}` : "none", marginTop: 4, flexShrink: 0 }} />
                  )}
                </div>
              ))}
            </div>
          </SectionCard>
        </div>

        {/* ── Back to Map ────────────────────────────────────────────── */}
        <div style={{ display: "flex", justifyContent: "center", gap: 12, paddingTop: 8, flexWrap: "wrap" }}>
          <button
            onClick={() => navigate("/")}
            style={{
              display: "flex", alignItems: "center", gap: 10,
              background: "var(--ember-dim)", border: "1px solid rgba(255,92,43,0.3)",
              borderRadius: 30, padding: "12px 28px", cursor: "pointer",
              color: "var(--ember)", fontSize: 14, fontWeight: 700,
              transition: "all 0.2s",
            }}
            onMouseEnter={(e) => { e.currentTarget.style.background = "rgba(255,92,43,0.2)"; }}
            onMouseLeave={(e) => { e.currentTarget.style.background = "var(--ember-dim)"; }}
          >
            <span style={{ fontSize: 16 }}>🗺️</span>
            Return to Live Map
            <ArrowRight size={16} />
          </button>
        </div>

        {/* ── Responsible AI footnote ────────────────────────────────────── */}
        <div style={{ textAlign: "center", fontSize: 10, color: "var(--text-tertiary)", lineHeight: 1.6 }}>
          🛡 AI-generated predictions are probabilistic and should be used as decision-support only.<br />
          Always follow official government and emergency service guidance during active fire events.
        </div>

      </div>
    </div>
  );
}
