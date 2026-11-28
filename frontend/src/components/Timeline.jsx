import { Play, Apple } from "lucide-react";

export default function Timeline() {
  return (
    <div className="glass" style={{
      width: "100%",
      display: "flex",
      flexDirection: "column",
      padding: "16px 24px",
      gap: 16,
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
        
        {/* Play button */}
        <button style={{
          width: 36, height: 36, borderRadius: "50%",
          background: "var(--bg-surface2)", border: "1px solid var(--border)",
          display: "flex", alignItems: "center", justifyContent: "center",
          cursor: "not-allowed", opacity: 0.7,
        }}>
          <Play size={16} color="var(--text-primary)" style={{ marginLeft: 2 }} />
        </button>

        {/* Scrubber */}
        <div style={{ flex: 1, position: "relative", height: 24, display: "flex", alignItems: "center" }}>
          
          {/* Base track */}
          <div style={{ position: "absolute", left: 0, right: 0, height: 4, background: "var(--border-strong)", borderRadius: 2 }} />
          
          {/* Active track (only 'Now' is active based on real data constraint) */}
          <div style={{ position: "absolute", left: 0, width: "15%", height: 4, background: "var(--blue)", borderRadius: 2 }} />
          
          {/* Thumb */}
          <div style={{ position: "absolute", left: "15%", width: 14, height: 14, borderRadius: "50%", background: "#fff", boxShadow: "0 2px 4px rgba(0,0,0,0.3)", transform: "translateX(-50%)" }} />
        </div>
      </div>

      {/* Labels */}
      <div style={{ display: "flex", justifyContent: "space-between", paddingLeft: 52 }}>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "center", transform: "translateX(-50%)" }}>
          <span style={{ fontSize: 11, fontWeight: 700, color: "var(--text-primary)" }}>Now</span>
        </div>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "center", transform: "translateX(-50%)" }}>
          <span style={{ fontSize: 11, color: "var(--text-tertiary)" }}>+24h</span>
        </div>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "center", transform: "translateX(-50%)" }}>
          <span style={{ fontSize: 11, color: "var(--text-tertiary)" }}>+48h</span>
        </div>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "center", transform: "translateX(0)" }}>
          <span style={{ fontSize: 11, color: "var(--text-tertiary)" }}>+72h</span>
        </div>
      </div>

      {/* Footer / Branding */}
      <div style={{ display: "flex", alignItems: "center", gap: 6, position: "absolute", left: -180, bottom: 20 }}>
        <Apple size={14} color="var(--text-tertiary)" />
        <span style={{ fontSize: 10, color: "var(--text-tertiary)", letterSpacing: "0.02em" }}>Better insights. Safer communities.</span>
      </div>
    </div>
  );
}
