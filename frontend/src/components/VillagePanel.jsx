import { useEffect } from "react";
import { X, MapPin, Wind, Gauge } from "lucide-react";
import {
  BarChart, Bar, XAxis, YAxis, Cell, ResponsiveContainer, ReferenceLine,
} from "recharts";

const DANGER_COLORS = {
  low:        "var(--green)",
  moderate:   "var(--yellow)",
  high:       "#ff9f0a",
  "very-high": "var(--ember)",
  extreme:    "#c4402e",
};

function MetricCard({ icon: Icon, label, value, color }) {
  return (
    <div style={{
      background: "var(--bg-glass-hover)",
      border: "1px solid var(--border)",
      borderRadius: 10,
      padding: "10px 12px",
    }}>
      <div style={{
        display: "flex", alignItems: "center", gap: 5,
        fontSize: 10, color: "var(--text-tertiary)",
        letterSpacing: "0.08em", textTransform: "uppercase",
        fontWeight: 600, marginBottom: 5,
      }}>
        {Icon && <Icon size={10} />}
        {label}
      </div>
      <div style={{ fontSize: 14, fontWeight: 600, color: color ?? "var(--text-primary)" }}>
        {value}
      </div>
    </div>
  );
}

export default function VillagePanel({ village, onClose }) {
  useEffect(() => {
    if (!village) return;
    const onKeyDown = (e) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [village, onClose]);

  if (!village) return null;

  const chartData = [...(village.factors ?? [])].sort((a, b) => a.weight - b.weight);
  const col = DANGER_COLORS[village.dangerRating] ?? "var(--text-primary)";

  return (
    <div
      role="dialog"
      aria-label={`Risk detail for ${village.name}`}
      style={{
        position: "absolute",
        top: 0, right: 0, bottom: 0,
        width: 300,
        background: "var(--bg-glass)",
        backdropFilter: "blur(24px) saturate(180%)",
        WebkitBackdropFilter: "blur(24px) saturate(180%)",
        borderLeft: "1px solid var(--border-strong)",
        boxShadow: "var(--shadow-panel)",
        zIndex: 1300,
        display: "flex",
        flexDirection: "column",
        animation: "slideLeft 0.3s cubic-bezier(0.25,0.46,0.45,0.94) both",
        overflowY: "auto",
      }}
    >
      {/* Header */}
      <div style={{
        display: "flex", alignItems: "flex-start", justifyContent: "space-between",
        padding: "16px 16px 12px",
        borderBottom: "1px solid var(--border)",
        flexShrink: 0,
      }}>
        <div>
          <div style={{ fontSize: 9, fontWeight: 700, letterSpacing: "0.1em", textTransform: "uppercase", color: "var(--ember)", marginBottom: 4 }}>📍 Fire Location</div>
          <h2 style={{ margin: 0, fontSize: 15, fontWeight: 700, color: "var(--text-primary)", letterSpacing: "-0.02em" }}>
            {village.name.startsWith("Fire zone") ? (
              <span style={{ color: "var(--text-secondary)", fontWeight: 400, fontSize: 13, fontStyle: "italic" }}>Locality unavailable</span>
            ) : village.name}
          </h2>
          <p style={{ margin: "3px 0 0", fontSize: 11, color: "var(--text-tertiary)", fontFamily: "JetBrains Mono, monospace" }}>
            {village.lat.toFixed(6)}, {village.lng.toFixed(6)}
          </p>
        </div>
        <button
          onClick={onClose}
          aria-label="Close panel"
          style={{
            background: "none", border: "none", cursor: "pointer",
            color: "var(--text-tertiary)", padding: 6, borderRadius: 8,
            display: "flex", transition: "all 0.15s",
          }}
          onMouseEnter={(e) => { e.currentTarget.style.background = "var(--bg-glass-hover)"; e.currentTarget.style.color = "var(--text-primary)"; }}
          onMouseLeave={(e) => { e.currentTarget.style.background = "none"; e.currentTarget.style.color = "var(--text-tertiary)"; }}
        >
          <X size={16} />
        </button>
      </div>

      <div style={{ padding: "14px 16px", display: "flex", flexDirection: "column", gap: 14, overflowY: "auto" }}>
        {/* Danger rating badge */}
        <div>
          <div style={{
            fontSize: 10, fontWeight: 600, letterSpacing: "0.1em", textTransform: "uppercase",
            color: "var(--text-tertiary)", marginBottom: 8,
          }}>
            Overall Danger Rating
          </div>
          <div style={{
            display: "inline-flex", alignItems: "center", gap: 8,
            padding: "8px 14px",
            borderRadius: 10,
            background: `${col}15`,
            border: `1px solid ${col}30`,
          }}>
            <div style={{
              width: 8, height: 8, borderRadius: "50%",
              background: col,
              boxShadow: `0 0 6px ${col}`,
            }} />
            <span style={{
              fontSize: 14, fontWeight: 700, color: col,
              textTransform: "capitalize", letterSpacing: "-0.01em",
            }}>
              {village.dangerRating.replace("-", " ")}
            </span>
          </div>
        </div>

        {/* Metrics grid */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
          <MetricCard icon={MapPin} label="Fire Distance" value={village.fireDistanceKm > 0 ? `${village.fireDistanceKm} km` : "At location"} />
          <MetricCard icon={Wind} label="Smoke Risk"
            value={village.smokeRisk && village.smokeRisk !== "low" ? village.smokeRisk : "Not assessed"}
            color={DANGER_COLORS[village.smokeRisk]} />
          <MetricCard icon={Gauge} label="AQI" value={village.aqi > 0 ? village.aqi : "N/A"} />
          <MetricCard label="Spread Risk"
            value={village.spreadRisk && village.spreadRisk !== "low" ? village.spreadRisk : "Not assessed"}
            color={DANGER_COLORS[village.spreadRisk]} />
        </div>
        <div style={{ fontSize: 9, color: "var(--text-tertiary)", fontStyle: "italic", lineHeight: 1.5, marginTop: 4 }}>
          Fire location derived from satellite detection coordinates.
          Smoke, AQI and spread values are not computed in the current version —
          click the fire marker for detailed risk assessment.
        </div>

        {/* Factor chart */}
        {chartData.length > 0 && (
          <div>
            <div style={{
              fontSize: 10, fontWeight: 600, letterSpacing: "0.1em", textTransform: "uppercase",
              color: "var(--text-tertiary)", marginBottom: 10,
            }}>
              Risk Factors
            </div>
            <div style={{ height: chartData.length * 34 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} layout="vertical" margin={{ left: 0, right: 12 }}>
                  <ReferenceLine x={0} stroke="var(--border)" />
                  <XAxis type="number" hide domain={[-0.5, 0.5]} />
                  <YAxis
                    type="category"
                    dataKey="factor"
                    width={140}
                    tick={{ fill: "var(--text-secondary)", fontSize: 11, fontFamily: "Inter, sans-serif" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Bar dataKey="weight" radius={4} barSize={12}>
                    {chartData.map((entry, i) => (
                      <Cell key={i} fill={entry.weight >= 0 ? "#ff5c2b" : "#67c5d4"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 4, lineHeight: 1.4 }}>
              🔴 Increases risk · 🔵 Decreases risk — illustrative factor weights.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
