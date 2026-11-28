import { useState } from "react";
import { Map, Flame, MapPin, Home, BarChart2, Bell, X, ChevronUp } from "lucide-react";

// ---------------------------------------------------------------------------
// BottomNav — mobile-only navigation bar
// Shown only at <768px viewport width.
// ---------------------------------------------------------------------------

const NAV_ITEMS = [
  { id: "map",       icon: Map,       label: "Map"    },
  { id: "fires",     icon: Flame,     label: "Fires"  },
  { id: "villages",  icon: MapPin,    label: "Villages" },
  { id: "shelters",  icon: Home,      label: "Shelters" },
];

const MENU_ITEMS = [
  { id: "dashboard", icon: BarChart2, label: "Live Dashboard", emoji: "📊" },
  { id: "alerts",    icon: Bell,      label: "Alerts",         emoji: "🚨" },
];

export default function BottomNav({ currentPage, onNavigate, liveStatus, alerts }) {
  const [menuOpen, setMenuOpen] = useState(false);

  const freshness  = liveStatus?.freshness_status ?? "OFFLINE";
  const dotColor   = {
    LIVE: "#34c759", DELAYED: "#ffd60a", STALE: "#ff5c2b",
    OFFLINE: "#c4402e", DEMO: "#67c5d4",
  }[freshness] || "#888";

  const isActive = (id) =>
    currentPage === id ||
    (currentPage === "fire-detail" && id === "fires") ||
    (currentPage === "village-detail" && id === "villages");

  const handleNav = (id) => {
    setMenuOpen(false);
    onNavigate(id);
  };

  return (
    <>
      {/* Full-screen menu overlay */}
      {menuOpen && (
        <div
          className="bottom-nav-overlay"
          onClick={() => setMenuOpen(false)}
        >
          <div
            className="bottom-nav-sheet"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Sheet handle */}
            <div className="bottom-nav-sheet-handle" />

            {/* Header */}
            <div className="bottom-nav-sheet-header">
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <div className="sidebar-logo" style={{ width: 32, height: 32, fontSize: 18 }}>🔥</div>
                <div>
                  <div style={{ fontSize: 15, fontWeight: 700, color: "var(--text-primary)" }}>FireSight AI</div>
                  <div style={{ fontSize: 10, color: dotColor, fontWeight: 600 }}>
                    ● {freshness === "LIVE" ? "LIVE DATA" : freshness === "DEMO" ? "DEMO MODE" : freshness}
                  </div>
                </div>
              </div>
              <button
                className="bottom-nav-close"
                onClick={() => setMenuOpen(false)}
                aria-label="Close menu"
              >
                <X size={18} />
              </button>
            </div>

            {/* All nav items */}
            <div className="bottom-nav-sheet-items">
              {[...NAV_ITEMS, ...MENU_ITEMS].map(({ id, icon: Icon, label, emoji }) => (
                <button
                  key={id}
                  className={`bottom-nav-sheet-item ${isActive(id) ? "active" : ""}`}
                  onClick={() => handleNav(id)}
                  aria-current={isActive(id) ? "page" : undefined}
                >
                  <span className="bottom-nav-sheet-icon"><Icon size={20} /></span>
                  <span className="bottom-nav-sheet-label">{label}</span>
                  {isActive(id) && <div className="bottom-nav-sheet-active-dot" />}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Bottom bar */}
      <nav className="bottom-nav" aria-label="Mobile navigation">
        {/* Regular nav items */}
        {NAV_ITEMS.map(({ id, icon: Icon, label }) => (
          <button
            key={id}
            className={`bottom-nav-item ${isActive(id) ? "active" : ""}`}
            onClick={() => handleNav(id)}
            aria-label={label}
            aria-current={isActive(id) ? "page" : undefined}
          >
            <Icon size={20} />
            <span className="bottom-nav-label">{label}</span>
          </button>
        ))}

        {/* Menu button */}
        <button
          className={`bottom-nav-item ${menuOpen ? "active" : ""}`}
          onClick={() => setMenuOpen((o) => !o)}
          aria-label="More navigation options"
          aria-expanded={menuOpen}
        >
          {menuOpen ? <ChevronUp size={20} /> : <span style={{ fontSize: 18 }}>☰</span>}
          <span className="bottom-nav-label">More</span>
        </button>
      </nav>
    </>
  );
}
