export default function Legend() {
  return (
    <div className="glass" style={{
      padding: "16px 20px",
      display: "flex",
      flexDirection: "column",
      gap: 12,
      minWidth: 280,
    }}>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "12px 24px" }}>
        
        {/* Left column */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 14, height: 14, borderRadius: "50%", background: "var(--ember)", boxShadow: "0 0 6px var(--ember-glow)" }} />
            <span style={{ fontSize: 11, color: "var(--text-primary)", fontWeight: 500 }}>Active Fire <span style={{ color: "var(--text-tertiary)", fontWeight: 400 }}>(FIRMS)</span></span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 18, height: 10, borderRadius: 5, background: "var(--spread)", border: "1px dashed #ff5c2b", opacity: 0.8 }} />
            <span style={{ fontSize: 11, color: "var(--text-primary)", fontWeight: 500 }}>Predicted Spread <span style={{ color: "var(--text-tertiary)", fontWeight: 400 }}>(AI)</span></span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 14, height: 14, borderRadius: "50%", background: "var(--smoke)", opacity: 0.6 }} />
            <span style={{ fontSize: 11, color: "var(--text-primary)", fontWeight: 500 }}>Smoke Risk</span>
          </div>
        </div>

        {/* Right column */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 14, height: 14, borderRadius: "50%", border: "2px solid var(--blue)", background: "rgba(10,13,16,0.8)" }} />
            <span style={{ fontSize: 11, color: "var(--text-primary)", fontWeight: 500 }}>Village</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 14, height: 14, borderRadius: 4, border: "2px solid var(--green)", background: "rgba(10,13,16,0.8)" }} />
            <span style={{ fontSize: 11, color: "var(--text-primary)", fontWeight: 500 }}>Shelter</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 18, height: 2, background: "var(--yellow)" }} />
            <span style={{ fontSize: 11, color: "var(--text-primary)", fontWeight: 500 }}>Evacuation Route</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 18, height: 1, borderTop: "1px dashed var(--text-tertiary)" }} />
            <span style={{ fontSize: 11, color: "var(--text-primary)", fontWeight: 500 }}>Region Boundary</span>
          </div>
        </div>
      </div>
    </div>
  );
}
