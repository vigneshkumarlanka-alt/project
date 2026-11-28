import { useState, useEffect, useCallback, useRef } from "react";
import { api, fetchAllDashboardData } from "../api/client";

// ---------------------------------------------------------------------------
// useLiveData — centralized near-real-time data hook for FireSight AI
//
// Responsibilities:
//  • One-time initial load of all dashboard data (fires, villages, shelters…)
//  • Periodic polling of fires + live-status + monitoring data every 30s
//  • Periodic alert polling every 60s
//  • System health polling every 60s
//  • Centralized error tracking — individual components don't decide freshness
//  • Exposes a manual `refresh()` trigger
//
// The backend (not this hook) determines freshness status (LIVE/DELAYED/STALE).
// This hook simply presents what the backend reports.
// ---------------------------------------------------------------------------

const FIRE_POLL_INTERVAL_MS     = 30_000;  // 30 seconds
const STATUS_POLL_INTERVAL_MS   = 30_000;  // 30 seconds
const ALERT_POLL_INTERVAL_MS    = 60_000;  // 60 seconds
const HEALTH_POLL_INTERVAL_MS   = 60_000;  // 60 seconds

export function useLiveData() {
  // ── Core data ─────────────────────────────────────────────────────────────
  const [fires, setFires]                   = useState([]);
  const [predictedSpread, setPredictedSpread] = useState([]);
  const [smokeRiskZones, setSmokeRiskZones] = useState([]);
  const [villages, setVillages]             = useState([]);
  const [shelters, setShelters]             = useState([]);
  const [evacuationRoutes, setEvacuationRoutes] = useState([]);
  const [telemetry, setTelemetry]           = useState(null);

  // ── Live monitoring data ───────────────────────────────────────────────────
  const [liveStatus, setLiveStatus]         = useState(null);
  const [systemHealth, setSystemHealth]     = useState(null);
  const [fireVillages, setFireVillages]     = useState([]);
  const [alerts, setAlerts]                 = useState([]);

  // ── State flags ───────────────────────────────────────────────────────────
  const [loading, setLoading]               = useState(true);
  const [lastError, setLastError]           = useState(null);
  const [lastFetchTime, setLastFetchTime]   = useState(null);

  // Track last alert timestamp to avoid re-showing old alerts
  const lastAlertTimeRef = useRef(null);

  // ── Initial full load ─────────────────────────────────────────────────────
  useEffect(() => {
    let cancelled = false;

    async function initialLoad() {
      try {
        const [dashData, liveStatusData, healthData, villagesData] = await Promise.allSettled([
          fetchAllDashboardData(),
          api.getLiveStatus(),
          api.getSystemHealth(),
          api.getFireVillages(),
        ]);

        if (cancelled) return;

        if (dashData.status === "fulfilled") {
          const d = dashData.value;
          setFires(d.fires || []);
          setPredictedSpread(d.predictedSpread || []);
          setSmokeRiskZones(d.smokeRiskZones || []);
          setVillages(d.villages || []);
          setShelters(d.shelters || []);
          setEvacuationRoutes(d.evacuationRoutes || []);
          if (d.telemetry) setTelemetry(d.telemetry);
        } else {
          setLastError("Could not load initial data");
        }

        if (liveStatusData.status === "fulfilled") setLiveStatus(liveStatusData.value);
        if (healthData.status === "fulfilled")     setSystemHealth(healthData.value);
        if (villagesData.status === "fulfilled")   setFireVillages(villagesData.value || []);
      } catch (err) {
        if (!cancelled) setLastError(err.message);
      } finally {
        if (!cancelled) {
          setLoading(false);
          setLastFetchTime(Date.now());
        }
      }
    }

    initialLoad();
    return () => { cancelled = true; };
  }, []);

  // ── Fire + live-status polling (every 30s) ────────────────────────────────
  useEffect(() => {
    const pollFires = async () => {
      try {
        const [firesData, statusData, villagesData] = await Promise.allSettled([
          api.getFires(),
          api.getLiveStatus(),
          api.getFireVillages(),
        ]);

        if (firesData.status === "fulfilled"   && Array.isArray(firesData.value))
          setFires(firesData.value);
        if (statusData.status === "fulfilled")
          setLiveStatus(statusData.value);
        if (villagesData.status === "fulfilled" && Array.isArray(villagesData.value))
          setFireVillages(villagesData.value);

        // Update telemetry from live status counts
        if (statusData.status === "fulfilled") {
          const s = statusData.value;
          setTelemetry((prev) => ({
            ...prev,
            activeFireCount: s.fire_count ?? prev?.activeFireCount ?? 0,
            lastUpdated: s.age_minutes != null
              ? (s.age_minutes < 1 ? "Just now" : `${Math.round(s.age_minutes)} min ago`)
              : prev?.lastUpdated ?? "--",
          }));
        }

        setLastFetchTime(Date.now());
        setLastError(null);
      } catch (err) {
        setLastError(`Polling error: ${err.message}`);
      }
    };

    const interval = setInterval(pollFires, FIRE_POLL_INTERVAL_MS);
    return () => clearInterval(interval);
  }, []);

  // ── Alert polling (every 60s) ─────────────────────────────────────────────
  useEffect(() => {
    const pollAlerts = async () => {
      try {
        const since = lastAlertTimeRef.current;
        const newAlerts = await api.getAlerts(since);
        if (Array.isArray(newAlerts) && newAlerts.length > 0) {
          // Prepend newest alerts
          setAlerts((prev) => [...newAlerts, ...prev].slice(0, 20));
          lastAlertTimeRef.current = Date.now() / 1000;
        }
      } catch {
        // Alert polling failure is non-critical — silently ignore
      }
    };

    const interval = setInterval(pollAlerts, ALERT_POLL_INTERVAL_MS);
    return () => clearInterval(interval);
  }, []);

  // ── System health polling (every 60s) ─────────────────────────────────────
  useEffect(() => {
    const pollHealth = async () => {
      try {
        const health = await api.getSystemHealth();
        if (health) setSystemHealth(health);
      } catch {
        // Health polling failure is non-critical
      }
    };

    const interval = setInterval(pollHealth, HEALTH_POLL_INTERVAL_MS);
    return () => clearInterval(interval);
  }, []);

  // ── Manual refresh ────────────────────────────────────────────────────────
  const refresh = useCallback(async () => {
    try {
      const [firesData, statusData, villagesData, healthData] = await Promise.allSettled([
        api.getFires(),
        api.getLiveStatus(),
        api.getFireVillages(),
        api.getSystemHealth(),
      ]);

      if (firesData.status === "fulfilled"   && Array.isArray(firesData.value))
        setFires(firesData.value);
      if (statusData.status === "fulfilled")
        setLiveStatus(statusData.value);
      if (villagesData.status === "fulfilled" && Array.isArray(villagesData.value))
        setFireVillages(villagesData.value);
      if (healthData.status === "fulfilled")
        setSystemHealth(healthData.value);

      setLastFetchTime(Date.now());
      setLastError(null);
    } catch (err) {
      setLastError(`Refresh error: ${err.message}`);
    }
  }, []);

  return {
    // Map / dashboard data
    fires,
    predictedSpread,
    smokeRiskZones,
    villages,
    shelters,
    evacuationRoutes,
    telemetry,

    // Live monitoring data
    liveStatus,
    systemHealth,
    fireVillages,
    alerts,

    // State
    loading,
    lastError,
    lastFetchTime,

    // Actions
    refresh,
  };
}
