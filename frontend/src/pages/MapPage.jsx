import { useState, useRef, useCallback, useEffect } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import MapView from "../components/MapView";
import AppHeader from "../components/AppHeader";
import LayerRail from "../components/LayerRail";
import MapLegend from "../components/Legend";
import StatsPill from "../components/StatsPill";
import FireDetailPanel from "../components/FireDetailPanel";
import VillagePanel from "../components/VillagePanel";
import ResponsibleAIBand from "../components/ResponsibleAIBand";
import { ZoomControls, LocateBtn, RegionSelector } from "../components/MapControls";
import { api } from "../api/client";

// ---------------------------------------------------------------------------
// MapPage — full-screen map, zero permanent right sidebar
//
// Overlays (all non-blocking, compact):
//   • Header (top) — brand + nav tabs + status badge
//   • Left: Region Selector + Layer Rail
//   • Bottom-center: StatsPill (fires · villages · risk → Dashboard)
//   • Bottom-right: Zoom + Locate controls
//   • Bottom-left: Legend (collapsible)
//
// Contextual slide-in drawers (appear on user interaction only):
//   • FireDetailPanel — slides in from right when a fire marker is clicked
//   • VillagePanel    — slides in from right when a village marker is clicked
//
// Per-fire route isolation:
//   • selectedFireRoutes is managed here and passed to both MapView and FireDetailPanel
//   • When a new fire is selected, previous routes are CLEARED immediately
//   • Routes only appear on map when Fire Detail Panel is open
// ---------------------------------------------------------------------------

const DEFAULT_LAYERS = {
  fires:    true,
  spread:   true,
  smoke:    true,
  villages: true,
  routes:   true,    // routes layer: shows routes when a fire is selected
  shelters: false,
};

export default function MapPage({
  fires, predictedSpread, smokeRiskZones,
  villages, shelters, evacuationRoutes,
  telemetry, liveStatus, systemHealth,
  fireVillages, alerts,
  dangerRating,
  loading, refresh,
  flyToRef: flyToRefProp,   // shared ref from App so Dashboard can trigger flyTo
}) {
  // ── Local UI state ────────────────────────────────────────────────────────
  const [layers, setLayers]                       = useState(DEFAULT_LAYERS);
  const [selectedVillageId, setSelectedVillageId] = useState(null);
  const [selectedVillage, setSelectedVillage]     = useState(null);
  const [selectedFire, setSelectedFire]           = useState(null);
  const [currentRegion, setCurrentRegion]         = useState("India");
  const [legendOpen, setLegendOpen]               = useState(false);

  // ── Read ?fly=lat,lng,zoom URL param from Dashboard "View Map" ──────────────
  const location = useLocation();
  const navigate  = useNavigate();
  const hasFlewRef = useRef(false);  // prevent re-flying on re-renders

  // ── Per-fire route state ──────────────────────────────────────────────────
  // Routes belong to the currently selected fire only.
  // Cleared when a different fire is selected or the panel is closed.
  const [selectedFireRoutes, setSelectedFireRoutes] = useState([]);

  const mapRef        = useRef(null);
  const localFlyToRef = useRef(null);
  const flyToRef      = flyToRefProp ?? localFlyToRef;

  // Must be after flyToRef is declared to avoid TDZ error
  useEffect(() => {
    if (hasFlewRef.current) return;
    const params = new URLSearchParams(location.search);
    const fly = params.get("fly");
    const fireIdParam = params.get("fire_id");  // exact fire ID for precise matching
    if (!fly) return;

    // Safe-parse: each part must be a finite number
    const parts = fly.split(",").map(Number);
    if (parts.length < 2 || parts.some((n) => !isFinite(n) || isNaN(n))) return;

    const [lat, lng, zoom = 14] = parts;

    // Delay slightly to ensure Leaflet map has fully initialised and flyToRef is wired
    const tid = setTimeout(() => {
      if (!flyToRef.current) return;

      flyToRef.current(lat, lng, zoom);
      hasFlewRef.current = true;

      // Auto-select the matching fire so the detail panel opens.
      // Prefer exact fire_id match; fall back to proximity match (within ~100 m).
      // Only attempt match if fires have been loaded (non-empty or no fire_id expected)
      if (fires && fires.length > 0) {
        let match = null;
        if (fireIdParam) {
          // Exact match by fire_id (most reliable)
          match = fires.find((f) => f.id === fireIdParam);
        }
        if (!match) {
          // Proximity fallback for backward compatibility
          const THRESH = 0.001; // ~100 m in decimal degrees
          match = fires.find(
            (f) => Math.abs(f.lat - lat) < THRESH && Math.abs(f.lng - lng) < THRESH
          );
        }
        if (match) {
          setSelectedFire(match);
          setSelectedVillage(null);
          setSelectedVillageId(null);
          setSelectedFireRoutes([]);
        }
        // Clear the ?fly= param so a page refresh does not re-execute the fly.
        // Only clear after successfully processing the URL params.
        navigate("/", { replace: true });
      } else if (!fireIdParam) {
        // No specific fire to select — just clear the fly param
        navigate("/", { replace: true });
      }
      // If fires haven't loaded yet and fire_id was specified,
      // leave the URL intact — the effect will re-run when fires loads
      // (hasFlewRef is NOT set yet in this case to allow retry)
      if (!fires || fires.length === 0) {
        hasFlewRef.current = false;  // allow re-attempt when fires load
      }
    }, 400);
    return () => clearTimeout(tid);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.search, fires]);

  // ── Handlers ──────────────────────────────────────────────────────────────

  const handleFlyTo = useCallback((lat, lng, zoom = 13) => {
    if (flyToRef.current) flyToRef.current(lat, lng, zoom);
  }, []);

  const handleSelectVillage = useCallback(async (id) => {
    if (id === selectedVillageId) {
      setSelectedVillageId(null);
      setSelectedVillage(null);
      return;
    }
    setSelectedVillageId(id);
    setSelectedFire(null);
    setSelectedFireRoutes([]);   // clear routes when village selected
    try {
      const v = await api.getVillage(id);
      setSelectedVillage(v);
    } catch {
      const v = villages.find((v) => v.id === id);
      setSelectedVillage(v ?? null);
    }
  }, [selectedVillageId, villages]);

  const handleCloseVillage = useCallback(() => {
    setSelectedVillageId(null);
    setSelectedVillage(null);
  }, []);

  const handleSelectFire = useCallback((fire) => {
    // Clear previous fire's routes immediately when a new fire is selected
    setSelectedFireRoutes([]);
    setSelectedFire(fire);
    setSelectedVillage(null);
    setSelectedVillageId(null);
    if (fire?.lat && fire?.lng) handleFlyTo(fire.lat, fire.lng, 14);
  }, [handleFlyTo]);

  const handleCloseFire = useCallback(() => {
    setSelectedFire(null);
    setSelectedFireRoutes([]);   // clear routes when panel closes
  }, []);

  // Callback from FireDetailPanel when routes are calculated/changed
  const handleRoutesChange = useCallback((routes) => {
    setSelectedFireRoutes(routes || []);
  }, []);

  const handleToggleLayer = useCallback((key) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  // ── Render ─────────────────────────────────────────────────────────────────

  return (
    <div style={{ position: "fixed", inset: 0, overflow: "hidden", background: "var(--bg-base)" }}>

      {/* 1 ── Full-screen Base Map ──────────────────────────────────────────── */}
      <div style={{ position: "absolute", inset: 0, zIndex: 1 }}>
        <MapView
          layers={layers}
          onSelectVillage={handleSelectVillage}
          onSelectFire={handleSelectFire}
          selectedVillageId={selectedVillageId}
          selectedFireId={selectedFire?.id ?? null}
          fires={fires}
          predictedSpread={predictedSpread}
          smokeRiskZones={smokeRiskZones}
          villages={villages}
          evacuationRoutes={evacuationRoutes}
          shelters={shelters}
          selectedFireRoutes={selectedFireRoutes}
          showAllRoutes={false}
          mapRef={mapRef}
          flyToRef={flyToRef}
        />
      </div>

      {/* 2 ── UI Overlays (pointer-events: none wrapper, children opt back in) */}
      <div style={{ position: "absolute", inset: 0, pointerEvents: "none", zIndex: 900 }}>

        {/* ── Header ───────────────────────────────────────────────────────── */}
        <AppHeader
          telemetry={telemetry}
          dangerRating={dangerRating}
          predictedSpread={predictedSpread}
          liveStatus={liveStatus}
          onRefresh={refresh}
          activePage="map"
        />

        {/* ── Left: Region + Layers ─────────────────────────────────────────── */}
        <div
          className="anim-slide-right map-left-rail"
          style={{
            position: "absolute", top: 82, left: 16,
            display: "flex", flexDirection: "column", gap: 10,
            pointerEvents: "auto",
          }}
        >
          <RegionSelector currentRegion={currentRegion} onRegionChange={setCurrentRegion} mapRef={mapRef} />
          <LayerRail layers={layers} onToggle={handleToggleLayer} />
        </div>

        {/* ── Bottom-right: Zoom + Locate ──────────────────────────────────── */}
        <div
          className="anim-fade-in"
          style={{
            position: "absolute",
            bottom: 80,
            right: selectedFire || selectedVillage ? "clamp(380px, 30vw, 480px)" : 20,
            display: "flex", flexDirection: "column", gap: 8,
            pointerEvents: "auto",
            transition: "right 0.3s cubic-bezier(0.25,0.46,0.45,0.94)",
          }}
        >
          <ZoomControls mapRef={mapRef} />
          <LocateBtn mapRef={mapRef} currentRegion={currentRegion} />
        </div>

        {/* ── Bottom-center: StatsPill ─────────────────────────────────────── */}
        <div
          className="anim-slide-up"
          style={{
            position: "absolute",
            bottom: 24,
            left: "50%",
            transform: "translateX(-50%)",
            pointerEvents: "auto",
            zIndex: 950,
          }}
        >
          <StatsPill liveStatus={liveStatus} dangerRating={dangerRating} />
        </div>

        {/* ── Bottom-left: Legend toggle ───────────────────────────────────── */}
        <div
          className="anim-slide-up"
          style={{ position: "absolute", bottom: 24, left: 16, pointerEvents: "auto" }}
        >
          <button
            onClick={() => setLegendOpen((o) => !o)}
            style={{
              height: 42, padding: "0 16px",
              background: "var(--bg-glass)",
              backdropFilter: "blur(24px) saturate(180%)",
              WebkitBackdropFilter: "blur(24px) saturate(180%)",
              border: "1px solid var(--border-strong)",
              borderRadius: 21, cursor: "pointer",
              color: "var(--text-secondary)",
              fontSize: 12, fontWeight: 600,
              display: "flex", alignItems: "center", gap: 8,
              boxShadow: "var(--shadow-panel)",
              transition: "all 0.2s",
            }}
            onMouseEnter={(e) => { e.currentTarget.style.color = "var(--text-primary)"; }}
            onMouseLeave={(e) => { e.currentTarget.style.color = "var(--text-secondary)"; }}
          >
            <span style={{ fontSize: 14 }}>🗺️</span>
            Legend
            <span style={{ fontSize: 10, opacity: 0.6 }}>{legendOpen ? "▲" : "▼"}</span>
          </button>

          {legendOpen && (
            <div
              className="anim-scale-in"
              style={{
                position: "absolute",
                bottom: "calc(100% + 8px)",
                left: 0,
              }}
            >
              <MapLegend />
            </div>
          )}
        </div>

        {/* ── Responsible AI band ──────────────────────────────────────────── */}
        <ResponsibleAIBand />

      </div>

      {/* 3 ── Fire Detail Panel (slide-in drawer, right side) ─────────────── */}
      {selectedFire && (
        <div style={{ position: "absolute", inset: 0, pointerEvents: "none", zIndex: 1400 }}>
          <div style={{ pointerEvents: "auto", position: "absolute", top: 0, right: 0, bottom: 0 }}>
            <FireDetailPanel
              fire={selectedFire}
              shelters={shelters}
              onClose={handleCloseFire}
              onFlyTo={handleFlyTo}
              onRoutesChange={handleRoutesChange}
            />
          </div>
        </div>
      )}

      {/* 4 ── Village Detail Panel (slide-in drawer, right side) ──────────── */}
      {selectedVillage && !selectedFire && (
        <div style={{ position: "absolute", inset: 0, pointerEvents: "none", zIndex: 1200 }}>
          <div style={{ pointerEvents: "auto", position: "absolute", top: 0, right: 0, bottom: 0 }}>
            <VillagePanel village={selectedVillage} onClose={handleCloseVillage} />
          </div>
        </div>
      )}

      {/* 5 ── Non-blocking data loading indicator (compact banner) */}
      {loading && (
        <div
          className="loading-banner"
          style={{
            position: "absolute",
            top: 76,
            left: "50%",
            transform: "translateX(-50%)",
            borderRadius: 20,
            padding: "6px 16px",
            display: "flex",
            alignItems: "center",
            gap: 8,
            zIndex: 950,
            pointerEvents: "none",
            fontSize: 12,
          }}
        >
          <span style={{
            width: 7, height: 7, borderRadius: "50%",
            background: "var(--green)",
            display: "inline-block",
            animation: "pulseSoft 1.5s ease-in-out infinite",
          }} />
          Connecting to near-real-time satellite data…
        </div>
      )}
    </div>
  );
}
