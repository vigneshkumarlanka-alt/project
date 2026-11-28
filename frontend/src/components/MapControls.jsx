import { useState } from "react";
import { Plus, Minus, LocateFixed, ChevronDown, MapPin } from "lucide-react";

// ---------------------------------------------------------------------------
// Region definitions for the Region Selector
// "India" is the neutral default (no specific region hardcoded).
// Other regions are valid manual navigation targets for forest-fire areas.
// ---------------------------------------------------------------------------

const REGIONS = [
  {
    key:    "India",
    label:  "All India",
    sub:    "National overview · All fire data",
    center: [23.0, 80.0],
    zoom:   5,
    emoji:  "🇮🇳",
  },
  {
    key:    "Nainital",
    label:  "Nainital",
    sub:    "Uttarakhand · Kumaon Hills",
    center: [29.39, 79.46],
    zoom:   11,
    emoji:  "🌲",
  },
  {
    key:    "Dehradun",
    label:  "Dehradun",
    sub:    "Uttarakhand · Rajaji Forest",
    center: [30.32, 78.03],
    zoom:   11,
    emoji:  "🏔️",
  },
  {
    key:    "Chamoli",
    label:  "Chamoli",
    sub:    "Uttarakhand · Nanda Devi",
    center: [30.42, 79.33],
    zoom:   10,
    emoji:  "🦌",
  },
  {
    key:    "Shimla",
    label:  "Shimla",
    sub:    "Himachal Pradesh",
    center: [31.10, 77.17],
    zoom:   10,
    emoji:  "🌿",
  },
  {
    key:    "Kullu",
    label:  "Kullu",
    sub:    "Himachal Pradesh · Great Himalayan NP",
    center: [31.95, 77.11],
    zoom:   10,
    emoji:  "🏕️",
  },
  {
    key:    "Doda",
    label:  "Doda",
    sub:    "Jammu & Kashmir · Kishtwar Forest",
    center: [33.15, 75.55],
    zoom:   10,
    emoji:  "🗻",
  },
];

export function ZoomControls({ mapRef }) {
  const handleZoomIn  = () => mapRef.current?.zoomIn();
  const handleZoomOut = () => mapRef.current?.zoomOut();

  return (
    <div className="glass-sm" style={{ display: "flex", flexDirection: "column" }}>
      <button
        onClick={handleZoomIn}
        style={{
          background: "none", border: "none",
          borderBottom: "1px solid var(--border)",
          padding: 10, cursor: "pointer",
          color: "var(--text-primary)",
        }}
      >
        <Plus size={18} />
      </button>
      <button
        onClick={handleZoomOut}
        style={{ background: "none", border: "none", padding: 10, cursor: "pointer", color: "var(--text-primary)" }}
      >
        <Minus size={18} />
      </button>
    </div>
  );
}

export function LocateBtn({ mapRef, currentRegion }) {
  const handleLocate = () => {
    if (!mapRef.current) return;
    const region = REGIONS.find((r) => r.key === currentRegion) || REGIONS[0];
    mapRef.current.flyTo(region.center, region.zoom, { duration: 1.5, easeLinearity: 0.25 });
  };

  return (
    <button
      className="glass-sm"
      onClick={handleLocate}
      title={`Locate ${currentRegion}`}
      style={{
        padding: 10, cursor: "pointer",
        color: "var(--text-primary)",
        display: "flex", alignItems: "center", justifyContent: "center",
        border: "1px solid var(--border)",
      }}
    >
      <LocateFixed size={18} />
    </button>
  );
}

export function RegionSelector({ currentRegion, onRegionChange, mapRef }) {
  const [open, setOpen] = useState(false);

  const currentDef = REGIONS.find((r) => r.key === currentRegion) || REGIONS[0];

  const handleSelect = (region) => {
    setOpen(false);
    onRegionChange(region.key);
    mapRef.current?.flyTo(region.center, region.zoom, { duration: 1.5, easeLinearity: 0.25 });
  };

  return (
    <div style={{ position: "relative" }}>
      <button
        className="glass"
        onClick={() => setOpen(!open)}
        style={{
          display: "flex", alignItems: "center", justifyContent: "space-between",
          padding: "10px 14px", width: 270, cursor: "pointer",
          border: "1px solid var(--border)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{
            width: 32, height: 32, borderRadius: 8,
            background: "linear-gradient(135deg, #5db868 0%, #2d7a3a 50%, #4fa050 100%)",
            display: "flex", alignItems: "center", justifyContent: "center",
            fontSize: 16, flexShrink: 0,
          }}>
            {currentDef.emoji}
          </div>
          <div style={{ display: "flex", flexDirection: "column", textAlign: "left" }}>
            <span style={{ fontSize: 10, color: "var(--text-tertiary)", letterSpacing: "0.06em" }}>MAP VIEW · NORTH INDIA</span>
            <span style={{ fontSize: 13, fontWeight: 600, color: "var(--text-primary)", marginTop: 1 }}>{currentDef.label}</span>
            <span style={{ fontSize: 10, color: "var(--text-secondary)", marginTop: 1 }}>Map view only — data filtered by backend</span>
          </div>
        </div>
        <ChevronDown
          size={16}
          color="var(--text-tertiary)"
          style={{ transform: open ? "rotate(180deg)" : "none", transition: "0.2s", flexShrink: 0 }}
        />
      </button>

      {open && (
        <div
          className="glass anim-scale-in"
          style={{
            position: "absolute", top: "calc(100% + 4px)", left: 0, width: "100%",
            padding: "6px", display: "flex", flexDirection: "column", gap: 2,
            zIndex: 100,
          }}
        >
          {REGIONS.map((r) => {
            const isActive = r.key === currentRegion;
            return (
              <button
                key={r.key}
                onClick={() => handleSelect(r)}
                style={{
                  background: isActive ? "var(--bg-surface2)" : "transparent",
                  border: "none", padding: "8px 10px", borderRadius: 8,
                  textAlign: "left", cursor: "pointer",
                  display: "flex", alignItems: "center", gap: 8,
                }}
              >
                <span style={{ fontSize: 14 }}>{r.emoji}</span>
                <div>
                  <div style={{
                    fontSize: 13,
                    fontWeight: isActive ? 600 : 500,
                    color: isActive ? "var(--text-primary)" : "var(--text-secondary)",
                    lineHeight: 1.2,
                  }}>
                    {r.label}
                  </div>
                  <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 1 }}>
                    {r.sub}
                  </div>
                </div>
                {isActive && (
                  <MapPin size={12} color="var(--ember)" style={{ marginLeft: "auto" }} />
                )}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

// Export regions for use by other components
export { REGIONS };
