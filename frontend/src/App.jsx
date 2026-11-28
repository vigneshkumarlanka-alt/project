import { useRef, useCallback, useEffect, useState } from "react";
import { BrowserRouter, Routes, Route, useLocation } from "react-router-dom";
import MapPage from "./pages/MapPage";
import DashboardPage from "./pages/DashboardPage";
import IntelligencePage from "./pages/IntelligencePage";
import AIProofPage from "./pages/AIProofPage";
import ErrorBoundary from "./ErrorBoundary";
import { useLiveData } from "./hooks/useLiveData";
import { api } from "./api/client";

// ---------------------------------------------------------------------------
// App — root component for FireSight AI (multi-page routing)
//
// Architecture:
//  BrowserRouter → Routes → MapPage | DashboardPage
//  useLiveData hook  →  polls backend every 30s (shared across all pages)
//  Backend           →  fetches from NASA FIRMS / OpenWeather
//  Never calls external APIs directly from the frontend
//
// Pages each render their own header:
//  MapPage     → AppHeader (with map nav tab active)
//  DashboardPage → its own sticky header
// ---------------------------------------------------------------------------

function AppShell() {
  const location = useLocation();

  // ── Live data (auto-refreshes every 30s) ──────────────────────────────────
  const {
    fires, predictedSpread, smokeRiskZones,
    villages, shelters, evacuationRoutes,
    telemetry, liveStatus, systemHealth,
    fireVillages, alerts,
    loading, lastError, refresh,
  } = useLiveData();

  // ── Shared state ──────────────────────────────────────────────────────────
  const [dangerRating, setDangerRating] = useState(null);

  // Shared flyTo ref so DashboardPage can trigger map flyTo then navigate back
  const flyToRef = useRef(null);

  useEffect(() => {
    api.getDangerRating().then(setDangerRating).catch(() => {});
  }, []);

  const handleFlyTo = useCallback((lat, lng, zoom = 13) => {
    if (flyToRef.current) flyToRef.current(lat, lng, zoom);
  }, []);

  // Research page removed from user-facing routing (research files remain in repo for paper)
  const activePage = location.pathname === "/dashboard" ? "dashboard"
    : location.pathname.startsWith("/ai-proof") ? "ai-proof"
    : "map";

  return (
    <>
      <Routes>
        {/* Map page — full-screen, no permanent right sidebar */}
        <Route
          path="/"
          element={
            <ErrorBoundary>
              <MapPage
                fires={fires}
                predictedSpread={predictedSpread}
                smokeRiskZones={smokeRiskZones}
                villages={villages}
                shelters={shelters}
                evacuationRoutes={evacuationRoutes}
                telemetry={telemetry}
                liveStatus={liveStatus}
                systemHealth={systemHealth}
                fireVillages={fireVillages}
                alerts={alerts}
                dangerRating={dangerRating}
                loading={loading}
                refresh={refresh}
                flyToRef={flyToRef}
              />
            </ErrorBoundary>
          }
        />

        {/* Dashboard page — full-page intelligence view */}
        <Route
          path="/dashboard"
          element={
            <ErrorBoundary>
              <DashboardPage
                liveStatus={liveStatus}
                systemHealth={systemHealth}
                fireVillages={fireVillages ?? []}
                alerts={alerts ?? []}
                telemetry={telemetry}
                dangerRating={dangerRating}
                villages={villages ?? []}
                fires={fires ?? []}
                onFlyTo={handleFlyTo}
              />
            </ErrorBoundary>
          }
        />

        {/* Detailed Intelligence page — full-page per-fire intelligence */}
        <Route
          path="/intelligence/:fireId"
          element={
            <ErrorBoundary>
              <IntelligencePage />
            </ErrorBoundary>
          }
        />

        {/* /research route removed — research files preserved in repo for paper */}

        {/* AI Proof page — evidence-based verification for a selected fire */}
        <Route
          path="/ai-proof"
          element={
            <ErrorBoundary>
              <AIProofPage />
            </ErrorBoundary>
          }
        />
        <Route
          path="/ai-proof/:fireId"
          element={
            <ErrorBoundary>
              <AIProofPage />
            </ErrorBoundary>
          }
        />
      </Routes>

      {/* ── Global Error Banner (map page only) ─────────────────────────── */}
      {lastError && !loading && activePage === "map" && (
        <div style={{
          position: "fixed", bottom: 80, left: "50%", transform: "translateX(-50%)",
          background: "rgba(196,64,46,0.9)", color: "#fff", borderRadius: 10,
          padding: "8px 18px", fontSize: 12, zIndex: 2000, pointerEvents: "none",
          backdropFilter: "blur(12px)", border: "1px solid rgba(255,92,43,0.4)",
          maxWidth: 400, textAlign: "center",
        }}>
          ⚠️ {lastError}
        </div>
      )}
    </>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppShell />
    </BrowserRouter>
  );
}
