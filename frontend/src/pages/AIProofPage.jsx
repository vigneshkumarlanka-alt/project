import { useState, useEffect, useRef } from "react";
import { useParams, useNavigate } from "react-router-dom";
import {
  ArrowLeft, Map as MapIcon, ShieldCheck, AlertTriangle,
  Info, CheckCircle, XCircle, HelpCircle, MapPin, ChevronDown, ChevronUp,
  TrendingUp,
} from "lucide-react";
import { api } from "../api/client";

// ---------------------------------------------------------------------------
// AIProofPage — Dedicated "AI Proof" page for FireSight AI
// Route: /ai-proof or /ai-proof/:fireId
// Answers: "How much evidence do we have that this detected event is real?"
// Evidence states: SUPPORTED / UNCERTAIN / NOT SUPPORTED / INDEPENDENT VALIDATION UNAVAILABLE
// ---------------------------------------------------------------------------

const STATUS_CONFIG = {
  supported: {
    icon: CheckCircle, label: "SUPPORTED", color: "#34c759",
    bg: "rgba(52,199,89,0.10)", border: "rgba(52,199,89,0.30)",
    shortDesc: "Multiple evidence sources corroborate this satellite thermal anomaly.",
  },
  uncertain: {
    icon: HelpCircle, label: "UNCERTAIN", color: "#ff9f0a",
    bg: "rgba(255,159,10,0.10)", border: "rgba(255,159,10,0.30)",
    shortDesc: "NASA FIRMS detection present with partial corroborating evidence. Independent ground-truth unavailable.",
  },
  not_supported: {
    icon: XCircle, label: "NOT SUPPORTED", color: "#ff5c2b",
    bg: "rgba(255,92,43,0.10)", border: "rgba(255,92,43,0.30)",
    shortDesc: "Independent evidence contradicts or does not support this detection.",
  },
  unavailable: {
    icon: AlertTriangle, label: "INDEPENDENT VALIDATION UNAVAILABLE", color: "#888",
    bg: "rgba(136,136,136,0.08)", border: "rgba(136,136,136,0.20)",
    shortDesc: "Insufficient evidence to determine verification status.",
  },
};

function NavBar({ activePage }) {
  const navigate = useNavigate();
  const tabs = [
    { key: "map",       label: "Map",      path: "/" },
    { key: "dashboard", label: "Dashboard", path: "/dashboard" },
    { key: "ai-proof",  label: "AI Proof", path: "/ai-proof" },
  ];
  return (
    <div style={{
      position: "sticky", top: 0, zIndex: 200,
      background: "var(--bg-surface)",
      backdropFilter: "blur(24px) saturate(180%)",
      borderBottom: "1px solid var(--border)",
      padding: "0 16px",
      display: "flex", alignItems: "center", justifyContent: "space-between",
      height: 64, gap: 12,
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <div style={{
          width: 32, height: 32, borderRadius: 9, flexShrink: 0,
          background: "linear-gradient(135deg, #e84c1f, #b53010)",
          display: "flex", alignItems: "center", justifyContent: "center",
        }}>
          <span style={{ fontSize: 17 }}>🔥</span>
        </div>
        <div>
          <div style={{ fontSize: 14, fontWeight: 700, color: "var(--text-primary)", lineHeight: 1.1 }}>FireSight AI</div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)" }}>AI Proof</div>
        </div>
      </div>
      <div style={{
        display: "flex", background: "var(--bg-glass)",
        backdropFilter: "blur(20px)", border: "1px solid var(--border)",
        borderRadius: 30, padding: 4, gap: 2,
      }}>
        {tabs.map(({ key, label, path }) => {
          const isActive = activePage === key;
          return (
            <button key={key} onClick={() => navigate(path)} style={{
              display: "flex", alignItems: "center", gap: 6,
              padding: "7px 14px",
              background: isActive ? "var(--bg-surface2)" : "transparent",
              border: "none", borderRadius: 24, cursor: "pointer",
              color: isActive ? "var(--text-primary)" : "var(--text-tertiary)",
              fontSize: 12, fontWeight: isActive ? 700 : 500,
              transition: "all 0.2s", whiteSpace: "nowrap",
            }}>
              {key === "ai-proof" && <ShieldCheck size={12} />}
              {label}
            </button>
          );
        })}
      </div>
      <button onClick={() => navigate(-1)} style={{
        display: "flex", alignItems: "center", gap: 7,
        background: "none", border: "none", cursor: "pointer",
        color: "var(--text-secondary)", padding: "6px 10px",
        borderRadius: 8, fontSize: 12,
      }}>
        <ArrowLeft size={14} /> Back
      </button>
    </div>
  );
}

// ── Evidence Score Mini-viz (from intelligence endpoint) ─────────────────────

const EV_BANDS = [
  { key: "firms_quality", label: "FIRMS Quality",        max: 25, icon: "🛰" },
  { key: "frp_intensity", label: "Fire Radiative Power", max: 20, icon: "⚡" },
  { key: "temporal",      label: "Temporal Persistence", max: 20, icon: "🕐" },
  { key: "spatial",       label: "Spatial Context",      max: 15, icon: "🌲" },
  { key: "environmental", label: "Environmental",        max: 10, icon: "🌡" },
  { key: "independent",   label: "Independent",          max: 10, icon: "🔬" },
];

function EvidenceScoreViz({ evidenceScore }) {
  if (!evidenceScore) return null;
  const score = evidenceScore.score ?? 0;
  const clabel = evidenceScore.confidence_label || "LOW";
  const clrMap = { HIGH: "#34c759", MEDIUM: "#ff9f0a", LOW: "#888" };
  const color = clrMap[clabel] || "#888";
  const circ = 2 * Math.PI * 30;
  const offset = circ - (score / 100) * circ;

  return (
    <div style={{ background: "var(--bg-surface2)", border: "1px solid var(--border)", borderRadius: 14, padding: "16px 18px", marginBottom: 16 }}>
      <div style={{ fontSize: 10, fontWeight: 700, color: "var(--text-tertiary)", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 12 }}>AI Evidence Assessment Score</div>
      <div style={{ display: "flex", alignItems: "center", gap: 16, marginBottom: 14 }}>
        {/* Ring */}
        <div style={{ position: "relative", flexShrink: 0 }}>
          <svg width={72} height={72} style={{ transform: "rotate(-90deg)" }}>
            <circle cx={36} cy={36} r={30} fill="none" stroke="var(--border)" strokeWidth={5} />
            <circle cx={36} cy={36} r={30} fill="none" stroke={color} strokeWidth={5}
              strokeDasharray={circ} strokeDashoffset={offset} strokeLinecap="round"
              style={{ transition: "stroke-dashoffset 0.9s ease" }} />
          </svg>
          <div style={{ position: "absolute", top: 0, left: 0, width: 72, height: 72, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center" }}>
            <span style={{ fontSize: 18, fontWeight: 800, color, lineHeight: 1 }}>{score}</span>
            <span style={{ fontSize: 8, color: "var(--text-tertiary)" }}>/100</span>
          </div>
        </div>
        <div>
          <div style={{ fontSize: 18, fontWeight: 800, color, marginBottom: 4 }}>{clabel} CONFIDENCE</div>
          <div style={{ fontSize: 10, color: "#ff9f0a", lineHeight: 1.5 }}>⚠ Heuristic — not a fire confirmation probability</div>
        </div>
      </div>
      {/* Sub-score bars */}
      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        {EV_BANDS.map(({ key, label, max, icon }) => {
          const val = evidenceScore[key] ?? 0;
          const pct = max > 0 ? Math.round((val / max) * 100) : 0;
          const bc = val === 0 ? "var(--border)" : val >= max * 0.7 ? "#34c759" : val >= max * 0.4 ? "#ff9f0a" : "#ff5c2b";
          return (
            <div key={key}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
                <span style={{ fontSize: 9, color: "var(--text-secondary)" }}>{icon} {label}</span>
                <span style={{ fontSize: 9, fontWeight: 700, color: bc, fontFamily: "JetBrains Mono, monospace" }}>{val}/{max}</span>
              </div>
              <div style={{ height: 4, borderRadius: 2, background: "var(--bg-surface)", overflow: "hidden" }}>
                <div style={{ width: `${pct}%`, height: "100%", background: bc, borderRadius: 2, transition: "width 0.7s ease" }} />
              </div>
            </div>
          );
        })}
      </div>
      <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 8, fontStyle: "italic" }}>
        {evidenceScore.weights_note || "Weights are heuristic and not scientifically validated."}
      </div>
    </div>
  );
}

function EvidenceRow({ emoji, label, value, status }) {
  const colors = { confirmed: "#34c759", partial: "#ff9f0a", absent: "#888", unavailable: "#888" };
  const labels = { confirmed: "Present", partial: "Partial", absent: "Absent", unavailable: "Unavailable" };
  return (
    <div style={{ display: "flex", alignItems: "flex-start", gap: 12, padding: "10px 0", borderBottom: "1px solid var(--border)" }}>
      <span style={{ fontSize: 16, flexShrink: 0, marginTop: 1 }}>{emoji}</span>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-secondary)", marginBottom: 2 }}>{label}</div>
        <div style={{ fontSize: 12, color: "var(--text-primary)", lineHeight: 1.5, wordBreak: "break-word" }}>
          {value ?? <span style={{ color: "var(--text-tertiary)", fontStyle: "italic" }}>Data unavailable</span>}
        </div>
      </div>
      {status && (
        <span style={{
          fontSize: 9, fontWeight: 700, padding: "2px 7px", borderRadius: 4,
          color: colors[status] || "#888",
          background: `${colors[status] || "#888"}15`,
          border: `1px solid ${colors[status] || "#888"}30`,
          flexShrink: 0, marginTop: 2,
        }}>
          {labels[status] || status}
        </span>
      )}
    </div>
  );
}

function CollapsibleSection({ title, emoji, defaultOpen, badge, children }) {
  const [open, setOpen] = useState(!!defaultOpen);
  return (
    <div style={{ border: "1px solid var(--border)", borderRadius: 14, overflow: "hidden" }}>
      <button onClick={() => setOpen(o => !o)} style={{
        width: "100%", display: "flex", alignItems: "center", gap: 10,
        padding: "14px 18px", background: "var(--bg-surface2)",
        border: "none", cursor: "pointer", textAlign: "left",
      }}>
        <span style={{ fontSize: 15 }}>{emoji}</span>
        <span style={{ fontSize: 13, fontWeight: 700, color: "var(--text-primary)", flex: 1 }}>{title}</span>
        {badge}
        {open ? <ChevronUp size={15} color="var(--text-tertiary)" /> : <ChevronDown size={15} color="var(--text-tertiary)" />}
      </button>
      {open && <div style={{ padding: "16px 20px", background: "var(--bg-surface)" }}>{children}</div>}
    </div>
  );
}

function FireSelector({ fires }) {
  const navigate = useNavigate();
  if (!fires || fires.length === 0) {
    return (
      <div style={{ textAlign: "center", padding: "60px 24px" }}>
        <div style={{ fontSize: 48, marginBottom: 16 }}>🛰️</div>
        <div style={{ fontSize: 16, fontWeight: 600, color: "var(--text-secondary)", marginBottom: 8 }}>No active fire detections</div>
        <div style={{ fontSize: 13, color: "var(--text-tertiary)", lineHeight: 1.6 }}>
          When NASA FIRMS detects satellite thermal anomalies, they will appear here for evidence-based verification.
        </div>
        <button onClick={() => navigate("/")} style={{
          marginTop: 20, padding: "10px 24px", borderRadius: 20, cursor: "pointer",
          background: "var(--ember-dim)", border: "1px solid rgba(201,63,26,0.3)",
          color: "var(--ember)", fontSize: 13, fontWeight: 600,
        }}>
          🗺️ Return to Live Map
        </button>
      </div>
    );
  }
  return (
    <div>
      <div style={{ marginBottom: 20 }}>
        <div style={{ fontSize: 16, fontWeight: 700, color: "var(--text-primary)", marginBottom: 6 }}>
          Select a fire to inspect its evidence
        </div>
        <div style={{ fontSize: 12, color: "var(--text-tertiary)" }}>
          {fires.length} active satellite thermal anomal{fires.length !== 1 ? "ies" : "y"} available.
        </div>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))", gap: 12 }}>
        {fires.map(fire => {
          const v = (fire.village && fire.village !== "unavailable") ? fire.village : null;
          const age = fire.data_age_minutes != null
            ? (fire.data_age_minutes < 1 ? "just now"
              : fire.data_age_minutes < 60 ? `${Math.round(fire.data_age_minutes)} min ago`
              : `${(fire.data_age_minutes / 60).toFixed(1)}h ago`)
            : "--";
          return (
            <button key={fire.id} onClick={() => navigate(`/ai-proof/${fire.id}`)}
              style={{
                background: "var(--bg-surface)", border: "1px solid var(--border)",
                borderRadius: 12, padding: "14px 16px", cursor: "pointer",
                textAlign: "left", transition: "all 0.2s",
                display: "flex", flexDirection: "column", gap: 6,
              }}
              onMouseEnter={e => { e.currentTarget.style.borderColor = "rgba(201,63,26,0.4)"; e.currentTarget.style.background = "var(--bg-surface2)"; }}
              onMouseLeave={e => { e.currentTarget.style.borderColor = "var(--border)"; e.currentTarget.style.background = "var(--bg-surface)"; }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span style={{ fontSize: 14 }}>🔥</span>
                <span style={{ fontSize: 13, fontWeight: 700, color: "var(--text-primary)" }}>
                  {v || (fire.district ? `${fire.district} Region` : `Fire ${fire.id.slice(-6)}`)}
                </span>
                {fire.forest_status === "forest" && (
                  <span style={{ fontSize: 8, fontWeight: 700, color: "var(--green)", background: "rgba(26,153,64,0.10)", border: "1px solid rgba(26,153,64,0.25)", borderRadius: 3, padding: "1px 5px" }}>FOREST</span>
                )}
              </div>
              <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontFamily: "JetBrains Mono, monospace" }}>
                {fire.lat?.toFixed(5)}, {fire.lng?.toFixed(5)}
              </div>
              <div style={{ display: "flex", gap: 8, fontSize: 10, color: "var(--text-tertiary)", flexWrap: "wrap" }}>
                <span>{age}</span>
                {fire.confidence && <span>· {fire.confidence} conf.</span>}
                {fire.satellite && <span>· {fire.satellite}</span>}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

function FireProof({ fireId, fires }) {
  const navigate = useNavigate();
  const [verification, setVerification] = useState(null);
  const [intelligence, setIntelligence] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);
  const fire = fires?.find(f => f.id === fireId);

  useEffect(() => {
    if (!fireId) return;
    if (abortRef.current) abortRef.current.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true); setError(null); setVerification(null); setIntelligence(null);
    // Fetch both verification and intelligence in parallel
    Promise.allSettled([
      api.getFireVerification(fireId, ctrl.signal),
      api.getFireIntelligence(fireId),
    ]).then(([verRes, intRes]) => {
      if (ctrl.signal.aborted) return;
      if (verRes.status === "fulfilled") setVerification(verRes.value);
      else setError("Verification data temporarily unavailable.");
      if (intRes.status === "fulfilled") setIntelligence(intRes.value);
      setLoading(false);
    });
    return () => ctrl.abort();
  }, [fireId]);

  const evidenceScore = intelligence?.evidence_score || null;

  const status = verification?.status || "unavailable";
  const cfg = STATUS_CONFIG[status] || STATUS_CONFIG.unavailable;
  const StatusIcon = cfg.icon;
  const v = fire ? ((fire.village && fire.village !== "unavailable") ? fire.village : null) : null;
  const district = fire?.district || null;
  const state = fire?.state || null;
  const age = fire?.data_age_minutes != null
    ? (fire.data_age_minutes < 1 ? "just now" : fire.data_age_minutes < 60 ? `${Math.round(fire.data_age_minutes)} min ago` : `${(fire.data_age_minutes / 60).toFixed(1)}h ago`)
    : "--";
  const lat = fire?.lat;
  const lng = fire?.lng;

  if (!fire && !loading && !verification) {
    return (
      <div style={{ textAlign: "center", padding: "60px 24px" }}>
        <div style={{ fontSize: 48, marginBottom: 16 }}>⚠️</div>
        <div style={{ fontSize: 16, fontWeight: 600, color: "var(--text-secondary)", marginBottom: 8 }}>Fire not found</div>
        <div style={{ fontSize: 13, color: "var(--text-tertiary)", marginBottom: 20 }}>
          Fire ID <code>{fireId}</code> is not in the current active fire list.
        </div>
        <button onClick={() => navigate("/ai-proof")} style={{
          padding: "9px 20px", borderRadius: 20, cursor: "pointer",
          background: "var(--ember-dim)", border: "1px solid rgba(201,63,26,0.3)",
          color: "var(--ember)", fontSize: 13, fontWeight: 600,
        }}>← Select a Different Fire</button>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>

      {/* Fire header */}
      <div style={{ background: "var(--bg-surface)", border: "1px solid var(--border)", borderRadius: 16, padding: "20px 24px" }}>
        <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div style={{ fontSize: 10, fontWeight: 700, letterSpacing: "0.10em", color: "var(--ember)", textTransform: "uppercase", marginBottom: 6 }}>
              🔥 Satellite Thermal Anomaly · Evidence Review
            </div>
            <div style={{ fontSize: 20, fontWeight: 800, color: "var(--text-primary)", lineHeight: 1.2, marginBottom: 4 }}>
              {v || (district ? `${district} Region` : "Location unavailable")}
            </div>
            {(district || state) && <div style={{ fontSize: 13, color: "var(--text-secondary)", marginBottom: 4 }}>{[district, state].filter(Boolean).join(", ")}</div>}
            {lat != null && <div style={{ fontSize: 11, color: "var(--text-tertiary)", fontFamily: "JetBrains Mono, monospace" }}>{lat.toFixed(6)}, {lng?.toFixed(6)}</div>}
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {lat != null && (
              <button onClick={() => navigate(`/?fly=${lat},${lng},14&fire_id=${encodeURIComponent(fireId)}`)} style={{
                display: "flex", alignItems: "center", gap: 6,
                padding: "8px 14px", borderRadius: 8, cursor: "pointer",
                background: "var(--bg-surface2)", border: "1px solid var(--border-strong)",
                color: "var(--text-secondary)", fontSize: 12, fontWeight: 600,
              }}><MapPin size={12} /> View on Map</button>
            )}
            <button onClick={() => navigate("/ai-proof")} style={{
              padding: "8px 14px", borderRadius: 8, cursor: "pointer",
              background: "none", border: "1px solid var(--border-strong)",
              color: "var(--text-tertiary)", fontSize: 12,
            }}>← All Fires</button>
          </div>
        </div>
      </div>

      {loading ? (
        <div style={{ background: "var(--bg-surface)", border: "1px solid var(--border)", borderRadius: 16, padding: "32px 24px", textAlign: "center" }}>
          <div style={{ fontSize: 32, marginBottom: 12, animation: "pulseSoft 1.5s ease-in-out infinite" }}>🔍</div>
          <div style={{ fontSize: 14, color: "var(--text-secondary)", fontWeight: 600 }}>Analysing evidence…</div>
          <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 6 }}>Checking FIRMS metadata, satellite data, environmental context…</div>
        </div>
      ) : error ? (
        <div style={{ background: "var(--bg-surface)", border: "1px solid rgba(255,92,43,0.3)", borderRadius: 16, padding: "24px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 10 }}>
            <AlertTriangle size={20} color="#ff9f0a" />
            <span style={{ fontSize: 14, fontWeight: 600, color: "var(--text-primary)" }}>Verification service unavailable</span>
          </div>
          <div style={{ fontSize: 12, color: "var(--text-tertiary)", lineHeight: 1.5, marginBottom: 12 }}>{error}</div>
          <button onClick={() => window.location.reload()} style={{
            padding: "7px 16px", borderRadius: 8, cursor: "pointer",
            background: "var(--bg-surface2)", border: "1px solid var(--border-strong)",
            color: "var(--text-secondary)", fontSize: 12, fontWeight: 600,
          }}>Retry</button>
        </div>
      ) : (
        <>
          {/* STATUS CARD */}
          <div style={{ background: cfg.bg, border: `1px solid ${cfg.border}`, borderRadius: 16, padding: "24px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 14, marginBottom: 16 }}>
              <div style={{ width: 52, height: 52, borderRadius: 14, background: `${cfg.color}18`, border: `2px solid ${cfg.color}40`, display: "flex", alignItems: "center", justifyContent: "center" }}>
                <StatusIcon size={26} color={cfg.color} />
              </div>
              <div>
                <div style={{ fontSize: 10, fontWeight: 700, letterSpacing: "0.10em", color: "var(--text-tertiary)", textTransform: "uppercase", marginBottom: 4 }}>Evidence Status</div>
                <div style={{ fontSize: 18, fontWeight: 800, color: cfg.color }}>{cfg.label}</div>
              </div>
            </div>
            <div style={{ fontSize: 13, color: "var(--text-secondary)", lineHeight: 1.6, marginBottom: 14 }}>{cfg.shortDesc}</div>
            {verification?.explanation && (
              <div style={{ background: "var(--bg-surface2)", borderRadius: 10, padding: "14px 16px", border: "1px solid var(--border)", marginBottom: 14 }}>
                <div style={{ fontSize: 10, fontWeight: 700, color: "var(--text-tertiary)", textTransform: "uppercase", letterSpacing: "0.07em", marginBottom: 8 }}>Plain-Language Explanation</div>
                <div style={{ fontSize: 13, color: "var(--text-primary)", lineHeight: 1.7 }}>{verification.explanation}</div>
              </div>
            )}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))", gap: 8 }}>
              {[
                { label: "Detection Source", value: fire?.source_product ? `NASA FIRMS · ${fire.source_product.replace(/_/g, " ")}` : "NASA FIRMS / VIIRS NRT" },
                { label: "Detected", value: age },
                { label: "Satellite", value: fire?.satellite || null },
                { label: "Confidence", value: fire?.confidence ? fire.confidence.charAt(0).toUpperCase() + fire.confidence.slice(1) : null },
                { label: "FRP", value: fire?.frp != null ? `${fire.frp.toFixed(1)} MW` : null },
                { label: "Forest Zone", value: fire?.forest_status === "forest" ? "Yes (GIS approx.)" : fire?.forest_status === "non-forest" ? "Outside forest" : "Unclassified" },
              ].map(({ label, value }) => (
                <div key={label} style={{ background: "var(--bg-surface)", borderRadius: 8, padding: "8px 10px", border: "1px solid var(--border)" }}>
                  <div style={{ fontSize: 9, color: "var(--text-tertiary)", textTransform: "uppercase", letterSpacing: "0.06em", marginBottom: 3 }}>{label}</div>
                  <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-primary)" }}>
                    {value ?? <span style={{ color: "var(--text-tertiary)", fontWeight: 400, fontStyle: "italic" }}>Unavailable</span>}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Evidence Score Viz */}
          {evidenceScore && (
            <EvidenceScoreViz evidenceScore={evidenceScore} />
          )}

          {/* Available evidence */}
          <CollapsibleSection title="Available Evidence" emoji="🔬" defaultOpen={true}
            badge={<span style={{ fontSize: 9, fontWeight: 700, padding: "2px 7px", borderRadius: 4, color: cfg.color, background: cfg.bg, border: `1px solid ${cfg.border}` }}>{verification?.evidence_count || 0} sources</span>}
          >
            <div>
              <EvidenceRow emoji="🛰" label="NASA FIRMS Thermal Anomaly Detection"
                value={lat != null ? `Detected at (${lat.toFixed(6)}, ${lng?.toFixed(6)}) · ${age}${fire?.source_product ? ` · ${fire.source_product.replace(/_/g, " ")}` : ""}` : null}
                status="confirmed" />
              {fire?.confidence && (
                <EvidenceRow emoji="📊" label="Detection Confidence Level"
                  value={`${fire.confidence.charAt(0).toUpperCase() + fire.confidence.slice(1)} — as reported by FIRMS algorithm`}
                  status={fire.confidence === "high" ? "confirmed" : "partial"} />
              )}
              {fire?.frp != null && (
                <EvidenceRow emoji="⚡" label="Fire Radiative Power (FRP)"
                  value={`${fire.frp.toFixed(1)} MW — thermal energy flux detected by satellite sensor`}
                  status="confirmed" />
              )}
              {fire?.satellite && (
                <EvidenceRow emoji="🔭" label="Satellite / Sensor"
                  value={`${fire.satellite}${fire.sensor ? ` · ${fire.sensor}` : ""}`}
                  status="confirmed" />
              )}
              {fire?.forest_status === "forest" && (
                <EvidenceRow emoji="🌲" label="Forest Zone Classification (GIS approximation)"
                  value={`Detection is within a known forest polygon${fire.forest_class ? ` (${fire.forest_class})` : ""}. Not official FSI boundary data.`}
                  status="partial" />
              )}
              {verification?.evidence_items?.map((item, i) => (
                <EvidenceRow key={i} emoji={item.emoji || "📌"} label={item.label} value={item.value} status={item.status} />
              ))}
              {fire?.weather && (() => {
                const w = fire.weather;
                const parts = [
                  w.temperature_c != null ? `${w.temperature_c}°C` : null,
                  w.humidity_pct != null ? `${w.humidity_pct}% humidity` : null,
                  w.wind_speed_kmh != null ? `${w.wind_speed_kmh} km/h wind` : null,
                  w.wind_direction_compass || null,
                ].filter(Boolean);
                return parts.length > 0 ? (
                  <EvidenceRow emoji="🌡" label="Environmental Context (Weather at Fire Location)"
                    value={parts.join(" · ")} status="confirmed" />
                ) : null;
              })()}
              {(v || district) && (
                <EvidenceRow emoji="📍" label="Reverse Geocoding (Coordinate → Location)"
                  value={[v, district, state].filter(Boolean).join(", ")} status="confirmed" />
              )}
            </div>
            <div style={{ marginTop: 16, padding: "12px 14px", background: "rgba(136,136,136,0.06)", borderRadius: 10, border: "1px solid rgba(136,136,136,0.18)" }}>
              <div style={{ fontSize: 10, fontWeight: 700, color: "var(--text-tertiary)", textTransform: "uppercase", letterSpacing: "0.07em", marginBottom: 8 }}>
                Evidence That Does NOT Exist (Honest Assessment)
              </div>
              {[
                { label: "Independent wildfire confirmation", note: "No field-verified report. FIRMS thermal anomaly ≠ confirmed wildfire." },
                { label: "Ground-truth observation", note: "No on-the-ground visual confirmation in this system." },
                { label: "Official government fire declaration", note: "Not cross-referenced with State Forest Department records." },
                ...(verification?.missing_evidence || []),
              ].map(({ label, note }, i) => (
                <div key={i} style={{ display: "flex", gap: 8, fontSize: 11, color: "var(--text-tertiary)", marginBottom: 6, lineHeight: 1.5 }}>
                  <span style={{ color: "#888", flexShrink: 0 }}>✗</span>
                  <div>
                    <strong style={{ color: "var(--text-secondary)" }}>{label}</strong>
                    {note && <span> — {note}</span>}
                  </div>
                </div>
              ))}
            </div>
          </CollapsibleSection>

          {/* Technical log */}
          <CollapsibleSection title="Technical Evidence Log" emoji="🔧" defaultOpen={false}>
            {[
              ["Fire ID", fireId, true],
              ["Coordinates", lat != null ? `${lat.toFixed(6)}, ${lng?.toFixed(6)}` : null, true],
              ["Detected", age, false],
              ["Satellite", fire?.satellite || null, false],
              ["Sensor", fire?.sensor || null, false],
              ["Source product", fire?.source_product || null, false],
              ["Confidence", fire?.confidence || null, false],
              ["FRP (MW)", fire?.frp?.toFixed(2) || null, true],
              ["Forest status", fire?.forest_status || null, false],
              ["Forest class", fire?.forest_class || null, false],
              ["Source mode", fire?.source_mode || "live", false],
              ["Geocoding src", fire?.geo_source || null, false],
              ["Verif. status", status, false],
            ].map(([label, value, mono]) => (
              <div key={label} style={{ display: "flex", justifyContent: "space-between", gap: 12, padding: "4px 0", borderBottom: "1px solid var(--border)", fontSize: 11 }}>
                <span style={{ color: "var(--text-tertiary)", flexShrink: 0 }}>{label}</span>
                <span style={{ color: "var(--text-primary)", fontFamily: mono ? "JetBrains Mono, monospace" : "inherit", textAlign: "right", wordBreak: "break-all" }}>
                  {value ?? <span style={{ color: "var(--text-tertiary)", fontStyle: "italic" }}>unavailable</span>}
                </span>
              </div>
            ))}
          </CollapsibleSection>

          {/* Scientific limitations */}
          <div style={{ background: "var(--bg-surface)", border: "1px solid var(--border)", borderRadius: 14, padding: "16px 20px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 12 }}>
              <Info size={15} color="var(--text-tertiary)" />
              <span style={{ fontSize: 12, fontWeight: 700, color: "var(--text-secondary)", textTransform: "uppercase", letterSpacing: "0.06em" }}>Scientific Limitations</span>
            </div>
            {[
              "FIRMS thermal anomaly detection identifies elevated thermal signatures, not confirmed wildfires. Industrial heat sources, agricultural burning, and instrument noise can produce similar signatures.",
              "Forest GIS classification uses development-stage approximate polygon boundaries, not official FSI (Forest Survey of India) certified data.",
              '"Satellite-detected thermal anomaly" is the scientifically correct term — not "confirmed wildfire".',
              "Absence of independent validation does not prove the detection is false. It reflects limits of available corroborating data.",
            ].map((text, i) => (
              <div key={i} style={{ display: "flex", gap: 10, fontSize: 11, color: "var(--text-tertiary)", lineHeight: 1.6, marginBottom: 6 }}>
                <span style={{ flexShrink: 0 }}>•</span><span>{text}</span>
              </div>
            ))}
          </div>

          {/* Actions */}
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
            {lat != null && (
              <button onClick={() => navigate(`/?fly=${lat},${lng},14&fire_id=${encodeURIComponent(fireId)}`)} style={{
                flex: 1, minWidth: 130, padding: "11px 0", borderRadius: 10, cursor: "pointer",
                background: "var(--bg-surface2)", border: "1px solid var(--border-strong)",
                color: "var(--text-secondary)", fontSize: 13, fontWeight: 600,
                display: "flex", alignItems: "center", justifyContent: "center", gap: 7,
              }}><MapIcon size={14} /> Open on Map</button>
            )}
            <button onClick={() => navigate(`/intelligence/${fireId}`)} style={{
              flex: 1, minWidth: 130, padding: "11px 0", borderRadius: 10, cursor: "pointer",
              background: "var(--ember-dim)", border: "1px solid rgba(201,63,26,0.3)",
              color: "var(--ember)", fontSize: 13, fontWeight: 600,
              display: "flex", alignItems: "center", justifyContent: "center", gap: 7,
            }}>🔥 Full Intelligence</button>
          </div>
        </>
      )}
    </div>
  );
}

export default function AIProofPage() {
  const { fireId } = useParams();
  const [fires, setFires] = useState([]);
  const [firesLoading, setFiresLoading] = useState(true);

  useEffect(() => {
    api.getFires()
      .then(data => { setFires(Array.isArray(data) ? data : []); setFiresLoading(false); })
      .catch(() => { setFires([]); setFiresLoading(false); });
  }, []);

  return (
    <div style={{ minHeight: "100vh", background: "var(--bg-base)", overflowY: "auto" }}>
      <NavBar activePage="ai-proof" />
      <div style={{
        background: "linear-gradient(135deg, rgba(201,63,26,0.08), rgba(201,63,26,0.03))",
        borderBottom: "1px solid var(--border)", padding: "20px 24px",
      }}>
        <div style={{ maxWidth: 900, margin: "0 auto" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 6 }}>
            <ShieldCheck size={22} color="var(--ember)" />
            <h1 style={{ fontSize: 20, fontWeight: 800, color: "var(--text-primary)", margin: 0 }}>
              AI Proof — Detection Evidence
            </h1>
          </div>
          <p style={{ fontSize: 13, color: "var(--text-tertiary)", margin: 0, lineHeight: 1.6 }}>
            Evidence-based assessment for every satellite thermal anomaly detected by FireSight AI.
            Answers: <em>"How much evidence do we have that this detected event is real?"</em>
          </p>
          <div style={{
            marginTop: 12, padding: "10px 14px",
            background: "rgba(255,159,10,0.08)", borderRadius: 8,
            border: "1px solid rgba(255,159,10,0.25)",
            fontSize: 11, color: "#ff9f0a", lineHeight: 1.6,
          }}>
            <strong>Scientific Honesty:</strong> A NASA FIRMS thermal anomaly is NOT automatically a confirmed wildfire.
            Evidence states reflect actual available data — not system confidence scores.
          </div>
        </div>
      </div>
      <div style={{ maxWidth: 900, margin: "0 auto", padding: "28px 24px 60px" }}>
        {firesLoading ? (
          <div style={{ textAlign: "center", padding: "60px 0" }}>
            <div style={{ fontSize: 32, marginBottom: 12, animation: "pulseSoft 1.5s ease-in-out infinite" }}>🛰️</div>
            <div style={{ fontSize: 14, color: "var(--text-secondary)" }}>Loading active fire detections…</div>
          </div>
        ) : fireId ? (
          <FireProof fireId={fireId} fires={fires} />
        ) : (
          <FireSelector fires={fires} />
        )}
      </div>
      <div style={{ textAlign: "center", fontSize: 10, color: "var(--text-tertiary)", padding: "16px 24px 32px", lineHeight: 1.7 }}>
        🛡 AI Proof uses only real backend data. No evidence is fabricated.<br />
        Always follow official emergency service guidance during active fire events.
      </div>
    </div>
  );
}
