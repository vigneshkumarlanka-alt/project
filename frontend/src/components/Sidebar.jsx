import { useState } from "react";
import { Map, Flame, MapPin, Home, BarChart2, Bell, ChevronLeft, ChevronRight, Menu } from "lucide-react";

// ---------------------------------------------------------------------------
// Sidebar — unified left navigation for all FireSight AI pages
//
// Desktop (≥1200px): expanded (240px labels) or collapsed (64px icons)
// Tablet (768–1199px): collapsed by default, toggle button
// Mobile (<768px): hidden — BottomNav handles navigation
// ---------------------------------------------------------------------------

const NAV_ITEMS = [
  { id: "map",       icon: Map,       label: "Map",           emoji: "🗺️" },
  { id: "fires",     icon: Flame,     label: "Active Fires",  emoji: "🔥" },
  { id: "villages",  icon: MapPin,    label: "Villages",      emoji: "📍" },
  { id: "shelters",  icon: Home,      label: "Shelters",      emoji: "🏠" },
  { id: "dashboard", icon: BarChart2, label: "Live Dashboard",emoji: "📊" },
  { id: "alerts",    icon: Bell,      label: "Alerts",        emoji: "🚨" },
];

export default function Sidebar({ currentPage, onNavigate, liveStatus, alerts }) {
  const [collapsed, setCollapsed] = useState(false);

  const fireCount  = liveStatus?.fire_count ?? 0;
  const alertCount = alerts?.length ?? 0;
  const freshness  = liveStatus?.freshness_status ?? "OFFLINE";

  const dotColor = {
    LIVE:    "#34c759",
    DELAYED: "#ffd60a",
    STALE:   "#ff5c2b",
    OFFLINE: "#c4402e",
    DEMO:    "#67c5d4",
  }[freshness] || "#888";

  const isLive = freshness === "LIVE";

  return (
    <>
      {/* ── Desktop / Tablet Sidebar ────────────────────────────────────── */}
      <aside
        className="sidebar"
        style={{
          width: collapsed ? 64 : 220,
          transition: "width 0.25s cubic-bezier(0.25,0.46,0.45,0.94)",
        }}
      >
        {/* Brand */}
        <div className="sidebar-brand">
          <div className="sidebar-logo">🔥</div>
          {!collapsed && (
            <div className="sidebar-brand-text">
              <span className="sidebar-brand-name">FireSight</span>
              <span className="sidebar-brand-sub">AI</span>
            </div>
          )}
        </div>

        {/* Live status chip */}
        <div className="sidebar-status" style={{ justifyContent: collapsed ? "center" : "flex-start" }}>
          <div
            className="sidebar-status-dot"
            style={{
              background: dotColor,
              boxShadow: isLive ? `0 0 6px ${dotColor}` : "none",
              animation: isLive ? "pulseSoft 2s ease-in-out infinite" : "none",
            }}
          />
          {!collapsed && (
            <span className="sidebar-status-label" style={{ color: dotColor }}>
              {freshness === "LIVE" ? "LIVE DATA" : freshness === "DEMO" ? "DEMO MODE" : freshness === "DELAYED" ? "DATA DELAYED" : freshness === "STALE" ? "DATA STALE" : "OFFLINE"}
            </span>
          )}
        </div>

        <div className="sidebar-divider" />

        {/* Navigation */}
        <nav className="sidebar-nav">
          {NAV_ITEMS.map(({ id, icon: Icon, label, emoji }) => {
            const isActive = currentPage === id || (currentPage === "fire-detail" && id === "fires") || (currentPage === "village-detail" && id === "villages");
            const badge = id === "fires" && fireCount > 0 ? fireCount : id === "alerts" && alertCount > 0 ? alertCount : 0;

            return (
              <button
                key={id}
                className={`sidebar-nav-item ${isActive ? "active" : ""}`}
                onClick={() => onNavigate(id)}
                title={collapsed ? label : undefined}
                aria-label={label}
                aria-current={isActive ? "page" : undefined}
                style={{ justifyContent: collapsed ? "center" : "flex-start" }}
              >
                <span className="sidebar-nav-icon">
                  <Icon size={18} />
                </span>
                {!collapsed && (
                  <span className="sidebar-nav-label">{label}</span>
                )}
                {badge > 0 && (
                  <span
                    className="sidebar-badge"
                    style={{ marginLeft: collapsed ? -8 : "auto" }}
                  >
                    {badge > 99 ? "99+" : badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div style={{ flex: 1 }} />

        {/* NASA FIRMS attribution */}
        {!collapsed && (
          <div className="sidebar-footer">
            <div className="sidebar-footer-source">🛰 NASA FIRMS</div>
            <div className="sidebar-footer-source">🌤 OpenWeather</div>
          </div>
        )}

        {/* Collapse toggle */}
        <button
          className="sidebar-collapse-btn"
          onClick={() => setCollapsed((c) => !c)}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {collapsed ? <ChevronRight size={14} /> : <ChevronLeft size={14} />}
        </button>
      </aside>
    </>
  );
}
