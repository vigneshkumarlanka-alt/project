import { Map as MapIcon, Flame, BrainCircuit, CloudFog, Home, Navigation, ShieldCheck, ChevronRight } from "lucide-react";

const LAYER_CONFIG = [
  { key: "fires",    icon: Flame,        label: "Active Fires",    color: "var(--ember)" },
  { key: "spread",   icon: BrainCircuit, label: "Predicted Spread", color: "var(--spread)" },
  { key: "smoke",    icon: CloudFog,     label: "Smoke Risk",      color: "var(--smoke)" },
  { key: "villages", icon: Home,         label: "Communities",     color: "var(--blue)" },
  { key: "routes",   icon: Navigation,   label: "Evacuation Routes", color: "var(--yellow)" },
  { key: "shelters", icon: ShieldCheck,  label: "Shelters",        color: "var(--green)" },
];

function ToggleItem({ icon: Icon, label, active, color, onClick }) {
  return (
    <div style={{
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      padding: "8px 0",
      cursor: "pointer",
    }} onClick={onClick}>
      <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
        <div style={{
          width: 28, height: 28, borderRadius: 8,
          background: active ? `${color}20` : "var(--bg-surface2)",
          display: "flex", alignItems: "center", justifyContent: "center",
          transition: "var(--transition)",
        }}>
          <Icon size={14} color={active ? color : "var(--text-secondary)"} />
        </div>
        <span style={{ fontSize: 13, color: active ? "var(--text-primary)" : "var(--text-secondary)", transition: "color 0.2s" }}>
          {label}
        </span>
      </div>

      {/* iOS style toggle */}
      <div style={{
        width: 36, height: 20, borderRadius: 10,
        background: active ? "var(--blue)" : "var(--border-strong)",
        position: "relative",
        transition: "var(--transition)",
      }}>
        <div style={{
          position: "absolute", top: 2, left: active ? 18 : 2,
          width: 16, height: 16, borderRadius: "50%",
          background: "#fff",
          boxShadow: "0 2px 4px rgba(0,0,0,0.2)",
          transition: "var(--transition)",
        }} />
      </div>
    </div>
  );
}

export default function LayerRail({ layers, onToggle }) {
  return (
    <div className="glass" style={{
      width: 260,
      display: "flex",
      flexDirection: "column",
      padding: 16,
      gap: 16,
    }}>
      {/* Top Map button */}
      <div style={{
        background: "var(--bg-surface)",
        border: "1px solid var(--border)",
        borderRadius: 12,
        padding: "10px 14px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        cursor: "pointer",
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{ width: 28, height: 28, borderRadius: 8, background: "var(--blue)", display: "flex", alignItems: "center", justifyContent: "center" }}>
            <MapIcon size={14} color="#fff" />
          </div>
          <span style={{ fontSize: 14, fontWeight: 600, color: "var(--text-primary)" }}>Map</span>
        </div>
        <ChevronRight size={16} color="var(--text-tertiary)" />
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
        {LAYER_CONFIG.map(({ key, icon, label, color }) => (
          <ToggleItem
            key={key}
            icon={icon}
            label={label}
            active={layers[key]}
            color={color}
            onClick={() => onToggle(key)}
          />
        ))}
      </div>
    </div>
  );
}
