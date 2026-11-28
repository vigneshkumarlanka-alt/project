import { useEffect, useRef, useMemo, forwardRef, useImperativeHandle, useCallback } from "react";
import {
  MapContainer, TileLayer, Circle, Polyline,
  Popup, Tooltip, Marker, useMap,
} from "react-leaflet";
import L from "leaflet";

// ---------------------------------------------------------------------------
// MapView — the core map component for FireSight AI
//
// Uses react-leaflet (Leaflet) with OpenStreetMap tiles.
// DO NOT change the map library, provider, or tile URL.
//
// Upgraded:
//  - FRP-based fire icon intensity (radius scales with fire radiative power)
//  - CSS heat-shimmer animation via div layers (GPU-accelerated)
//  - Per-fire route rendering (selectedFireRoutes prop)
//  - Route source labeling (OSRM road vs straight-line estimate)
//  - Enriched fire popups (village, FRP, satellite, age)
// ---------------------------------------------------------------------------

const DANGER_COLOR = {
  low:       "#34c759",
  moderate:  "#ffd60a",
  high:      "#ff9f0a",
  "very-high": "#ff5c2b",
  extreme:   "#c4402e",
};

delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png",
  iconUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png",
  shadowUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png",
});

// ── Professional Fire Icon ──────────────────────────────────────────────────
// Intensity is driven by FRP (Fire Radiative Power in MW):
//   0–10 MW   → small (low confidence default)
//   10–50 MW  → medium
//   50–200 MW → large
// Falls back to confidence-based sizing when FRP is unavailable.
function createFireIcon(confidence, frp, isSelected = false) {
  const isHigh = confidence === "high";

  // Core radius: FRP-driven (4–16px range) or confidence-based
  let coreSize;
  if (frp != null) {
    coreSize = Math.min(16, Math.max(8, 8 + Math.sqrt(frp) * 0.8));
  } else {
    coreSize = isHigh ? 14 : 10;
  }

  // Selected fires get a larger presence
  if (isSelected) coreSize = Math.max(coreSize, 16);

  const haloSize  = Math.round(coreSize * 4.2);
  const animSpeed = isHigh ? "1.6s" : "2.2s";
  const glowAlpha = isHigh ? "0.18" : "0.10";

  // Heat shimmer inner ring size
  const shimmerSize = Math.round(coreSize * 2.6);

  // Selection ring: bright white circle drawn outside the halo
  const selectionRing = isSelected
    ? `<div style="position:absolute;inset:-8px;border-radius:50%;border:2.5px solid rgba(255,255,255,0.92);box-shadow:0 0 12px rgba(255,200,100,0.7),0 0 20px rgba(255,120,0,0.4);pointer-events:none;"></div>`
    : "";

  return L.divIcon({
    className: "",
    html: `
      <div style="position:relative;width:${haloSize}px;height:${haloSize}px;display:flex;align-items:center;justify-content:center;pointer-events:none;">

        ${selectionRing}

        <!-- Outer pulse ring (slow expand-fade) -->
        <div style="position:absolute;inset:0;border-radius:50%;
          background:radial-gradient(circle, rgba(255,80,20,${glowAlpha}) 0%, transparent 70%);
          animation:fireHaloExpand ${animSpeed} ease-out infinite;"></div>

        <!-- Secondary pulse (offset timing) -->
        <div style="position:absolute;inset:12%;border-radius:50%;
          background:radial-gradient(circle, rgba(255,110,20,0.22) 0%, transparent 70%);
          animation:fireHaloExpand ${animSpeed} ease-out infinite;animation-delay:${parseFloat(animSpeed)/2}s;"></div>

        <!-- Heat shimmer ring (blurred, slow breathe) -->
        <div style="position:absolute;width:${shimmerSize}px;height:${shimmerSize}px;border-radius:50%;
          background:radial-gradient(circle, rgba(255,140,0,0.35) 0%, rgba(255,60,0,0.15) 50%, transparent 75%);
          filter:blur(2px);
          animation:fireGlowPulse 2.4s ease-in-out infinite;"></div>

        <!-- Luminous thermal core -->
        <div style="position:relative;width:${coreSize * 2}px;height:${coreSize * 2}px;border-radius:50%;
          background:radial-gradient(circle at 35% 30%, #fff8f0 0%, #ffcc44 15%, #ff6a00 45%, #cc3300 80%, #880000 100%);
          box-shadow:0 0 ${coreSize}px rgba(255,100,0,0.9), 0 0 ${coreSize*2}px rgba(255,50,0,0.5)${isSelected ? `, 0 0 ${coreSize*3}px rgba(255,220,100,0.6)` : ""};
          animation:fireCorePulse ${animSpeed} ease-in-out infinite;
          z-index:2;pointer-events:auto;cursor:pointer;"></div>

      </div>
    `,
    iconSize: [haloSize + (isSelected ? 16 : 0), haloSize + (isSelected ? 16 : 0)],
    iconAnchor: [(haloSize + (isSelected ? 16 : 0)) / 2, (haloSize + (isSelected ? 16 : 0)) / 2],
    popupAnchor: [0, -(haloSize + (isSelected ? 16 : 0)) / 2 + 8],
  });
}

// ── Village & Shelter Icons ──────────────────────────────────────────────
function createVillageIcon(dangerRating, isSelected) {
  const col = DANGER_COLOR[dangerRating] || "#888";
  const size = isSelected ? 30 : 24;
  const border = isSelected ? 3 : 2;
  const ring = isSelected
    ? `<div style="position:absolute;inset:-6px;border-radius:50%;border:2px solid ${col};opacity:0.5;animation:contourPulse 1.5s ease-in-out infinite;"></div>`
    : "";
  return L.divIcon({
    className: "",
    html: `
      <div style="position:relative;width:${size + 12}px;height:${size + 12}px;display:flex;align-items:center;justify-content:center;">
        ${ring}
        <div style="width:${size}px;height:${size}px;border-radius:50%;background:var(--icon-bg-dark, rgba(255,255,255,0.90));border:${border}px solid ${col};display:flex;align-items:center;justify-content:center;box-shadow:0 2px 10px rgba(0,0,0,0.18), 0 0 8px ${col}55;backdrop-filter:blur(4px);">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="${col}" stroke="none">
            <path d="M12 2C7 2 3 6 3 11c0 7.5 9 11 9 11s9-3.5 9-11c0-5-4-9-9-9zm0 13a4 4 0 1 1 0-8 4 4 0 0 1 0 8z"/>
          </svg>
        </div>
      </div>
    `,
    iconSize: [size + 12, size + 12],
    iconAnchor: [(size + 12) / 2, (size + 12) / 2],
    popupAnchor: [0, -(size + 12) / 2 - 4],
  });
}

const shelterIcon = L.divIcon({
  className: "",
  html: `
    <div style="width:28px;height:28px;border-radius:8px;background:rgba(255,255,255,0.92);border:2px solid #1a9940;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 10px rgba(0,0,0,0.15),0 0 6px rgba(26,153,64,0.3);backdrop-filter:blur(4px);">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#1a9940" stroke-width="2.2">
        <path d="M12 2l9 4.5V12c0 5-3.6 8.7-9 10.5C6.6 20.7 3 17 3 12V6.5L12 2z"/>
      </svg>
    </div>
  `,
  iconSize: [28, 28],
  iconAnchor: [14, 14],
  popupAnchor: [0, -18],
});

// ── Map Utils ────────────────────────────────────────────────────────────
function InvalidateOnMount() {
  const map = useMap();
  useEffect(() => {
    const t1 = setTimeout(() => map.invalidateSize(), 0);
    const t2 = setTimeout(() => map.invalidateSize(), 300);
    const onResize = () => map.invalidateSize();
    window.addEventListener("resize", onResize);
    return () => { clearTimeout(t1); clearTimeout(t2); window.removeEventListener("resize", onResize); };
  }, [map]);
  return null;
}

function MapRefSetter({ mapRef }) {
  const map = useMap();
  useEffect(() => { mapRef.current = map; }, [map, mapRef]);
  return null;
}

// ── FlyTo controller (exposes flyTo to parent via mapRef) ────────────────
function FlyToController({ flyToRef }) {
  const map = useMap();
  useEffect(() => {
    flyToRef.current = (lat, lng, zoom = 13) => {
      if (lat != null && lng != null) {
        map.flyTo([lat, lng], zoom, { duration: 1.2 });
      }
    };
  }, [map, flyToRef]);
  return null;
}

// ── Cinematic Spread Zone ────────────────────────────────────────────────
function SpreadZone({ zone }) {
  const map = useMap();
  const intensity = zone.probability;

  useEffect(() => {
    const cx = [zone.lat, zone.lng];
    const r = zone.radiusKm * 1000;

    const fieldGlow = L.circle(cx, {
      radius: r * 1.5, color: "transparent", fillColor: "#ff8040",
      fillOpacity: 0.05 + (intensity * 0.1), interactive: false,
    }).addTo(map);

    const boundary = L.circle(cx, {
      radius: r, color: "#ff5c2b", weight: 1.5, dashArray: "8 12",
      fillColor: "#ff8040", fillOpacity: 0.15 + (intensity * 0.2), opacity: 0.8, interactive: false,
    }).addTo(map);

    const thermal = L.circle(cx, {
      radius: r * 0.4, color: "transparent", fillColor: "#e05a20",
      fillOpacity: 0.2 + (intensity * 0.3), interactive: false,
    }).addTo(map);

    const rings = [0.3, 0.6, 0.9].map((scale) =>
      L.circle(cx, { radius: r * scale, color: "#ff5c2b", weight: 1, fill: false, opacity: 0.4, dashArray: "2 6", interactive: false }).addTo(map)
    );

    let t = 0;
    let animFrame;
    const animate = () => {
      t += 0.015;
      const breath = 1 + Math.sin(t) * 0.03;
      boundary.setRadius(r * breath);
      rings.forEach((ring, i) => {
        let phase = (t * 0.2 + (i * 0.33)) % 1;
        ring.setRadius(r * Math.pow(phase, 0.8));
        ring.setStyle({ opacity: 0.6 * (1 - phase) });
      });
      thermal.setStyle({ fillOpacity: (0.2 + (intensity * 0.3)) * (0.8 + Math.sin(t * 2) * 0.2) });
      animFrame = requestAnimationFrame(animate);
    };
    animFrame = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(animFrame);
      fieldGlow.remove(); boundary.remove(); thermal.remove();
      rings.forEach(r => r.remove());
    };
  }, [map, zone, intensity]);

  return (
    <Circle center={[zone.lat, zone.lng]} radius={zone.radiusKm * 1000} pathOptions={{ color: "transparent", fillOpacity: 0 }}>
      <Tooltip direction="top" opacity={0.97} offset={[0, -10]}>
        <div className="text-xs">
          <div style={{ color: "var(--ember)", fontWeight: 600, marginBottom: 4, fontSize: 10, textTransform: "uppercase", letterSpacing: "0.08em" }}>
            🧠 AI Predicted Spread
          </div>
          <div style={{ color: "var(--text-secondary)", marginBottom: 2 }}>
            Probability: <span style={{ color: "var(--text-primary)", fontFamily: "var(--font-mono)", fontWeight: 500 }}>{Math.round(zone.probability * 100)}%</span>
          </div>
          <div style={{ color: "var(--text-secondary)", marginBottom: 6 }}>
            Radius: <span style={{ color: "var(--text-primary)", fontFamily: "var(--font-mono)" }}>{zone.radiusKm.toFixed(1)} km</span>
          </div>
          <div style={{ color: "var(--text-tertiary)", fontSize: 10 }}>
            AttentionConvLSTM L3 · Stage 5
          </div>
        </div>
      </Tooltip>
    </Circle>
  );
}

function FitToData({ fires, villages, shelters, active }) {
  const map = useMap();
  const fitted = useRef(false);
  useEffect(() => {
    if (fitted.current || !active) return;
    const pts = [
      ...fires.map((f) => [f.lat, f.lng]),
      ...villages.map((v) => [v.lat, v.lng]),
      ...shelters.map((s) => [s.lat, s.lng]),
    ];
    if (pts.length) {
      const bounds = L.latLngBounds(pts);
      map.fitBounds(bounds, { padding: [80, 80], maxZoom: 13 });
      fitted.current = true;
    }
  }, [map, fires, villages, shelters, active]);
  return null;
}

// ── FitRouteBounds — auto-fit map when a valid OSRM route is active ──────────
function FitRouteBounds({ routes }) {
  const map = useMap();
  const lastRouteKey = useRef(null);

  useEffect(() => {
    if (!routes || routes.length === 0) return;

    // Only fit to valid OSRM routes with real path geometry
    const validRoutes = routes.filter(
      (r) => r.via_osrm && !r.route_unavailable && r.path && r.path.length >= 2
    );
    if (validRoutes.length === 0) return;

    // Build a unique key to avoid re-fitting for same route
    const routeKey = validRoutes.map((r) => `${r.shelter_id}:${r.path.length}`).join(",");
    if (routeKey === lastRouteKey.current) return;
    lastRouteKey.current = routeKey;

    const allPts = validRoutes.flatMap((r) => r.path);
    if (allPts.length >= 2) {
      const bounds = L.latLngBounds(allPts);
      map.fitBounds(bounds, { padding: [60, 60], maxZoom: 15 });
    }
  }, [map, routes]);

  return null;
}

// ── Fire Popup content (enriched with village, FRP, satellite, forest status) ─
function FirePopupContent({ fire }) {
  const ageStr = fire.data_age_minutes != null
    ? (fire.data_age_minutes < 1 ? "just now"
      : fire.data_age_minutes < 60 ? `${Math.round(fire.data_age_minutes)} min ago`
      : `${(fire.data_age_minutes / 60).toFixed(1)}h ago`)
    : fire.detectedHoursAgo != null ? `${fire.detectedHoursAgo}h ago` : "--";

  const location = [fire.village, fire.district, fire.state]
    .filter((s) => s && s !== "unavailable")
    .join(", ") || null;

  const isForest = fire.forest_status === "forest";

  return (
    <div className="fire-popup">
      <div className="fire-popup-header">
        <span>🔥</span>
        {isForest ? "Satellite Forest Fire Hotspot" : "Satellite Thermal Detection"}
        {fire.source_mode === "demo" && (
          <span style={{ marginLeft: 6, fontSize: 8, color: "var(--smoke)", fontWeight: 700, background: "var(--smoke-dim)", padding: "1px 4px", borderRadius: 3 }}>DEMO</span>
        )}
        {isForest && (
          <span style={{ marginLeft: 4, fontSize: 8, color: "var(--green)", fontWeight: 700, background: "rgba(26,153,64,0.10)", padding: "1px 4px", borderRadius: 3 }}>FOREST</span>
        )}
      </div>
      {location && (
        <div className="fire-popup-row"><span>Location</span><span style={{ textAlign: "right", maxWidth: 140 }}>{location}</span></div>
      )}
      {isForest && fire.forest_region && (
        <div className="fire-popup-row"><span>Forest Zone</span><span style={{ textAlign: "right", maxWidth: 140, color: "var(--green)" }}>{fire.forest_region}</span></div>
      )}
      {isForest && fire.forest_class && (
        <div className="fire-popup-row"><span>Forest Class</span><span>{fire.forest_class}</span></div>
      )}
      <div className="fire-popup-row"><span>Source</span><span>NASA FIRMS · NRT</span></div>
      <div className="fire-popup-row">
        <span>Confidence</span>
        <span style={{ textTransform: "capitalize", color: fire.confidence === "high" ? "var(--ember)" : fire.confidence === "nominal" ? "var(--yellow)" : "var(--text-secondary)" }}>
          {fire.confidence || "--"}
        </span>
      </div>
      <div className="fire-popup-row"><span>Detected</span><span>{ageStr}</span></div>
      {fire.frp != null && (
        <div className="fire-popup-row"><span>FRP</span><span>{fire.frp.toFixed(1)} MW</span></div>
      )}
      {fire.satellite && (
        <div className="fire-popup-row"><span>Satellite</span><span style={{ textAlign: "right", maxWidth: 140 }}>{fire.satellite}</span></div>
      )}
      <div className="fire-popup-row"><span>Lat / Lng</span><span>{fire.lat?.toFixed(4)}, {fire.lng?.toFixed(4)}</span></div>
      <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 8, fontStyle: "italic" }}>
        {isForest
          ? "Potential forest fire — NOT a confirmed wildfire. Click for full details."
          : "Thermal anomaly — not forest-classified. Click for full details."}
      </div>
    </div>
  );
}

// ── Route line style by priority rank ────────────────────────────────────
function routeStyle(index) {
  // Only called for valid OSRM routes — no estimated/fake routes
  const colors = ["#34c759", "#ffd60a", "#ff9f0a", "#ff5c2b", "#c4402e"];
  const color = colors[Math.min(index, colors.length - 1)];
  return {
    color,
    weight: index === 0 ? 4 : 3,
    dashArray: "8 0",   // always solid — no dashed fake routes
    opacity: index === 0 ? 0.95 : 0.75,
  };
}

// ── Main MapView component ────────────────────────────────────────────────
export default function MapView({
  layers, onSelectVillage, selectedVillageId,
  fires, predictedSpread, smokeRiskZones,
  villages, evacuationRoutes, shelters,
  selectedFireRoutes,     // per-fire routes for the currently selected fire
  showAllRoutes,          // if true show global evacuationRoutes, else only selectedFireRoutes
  selectedFireId,         // ID of the currently selected fire (for visual selection ring)
  mapRef, flyToRef, onSelectFire,
}) {
  return (
    <MapContainer
      center={[23.0, 80.0]}
      zoom={5}
      minZoom={2}
      maxZoom={19}
      style={{ height: "100%", width: "100%" }}
      zoomControl={false}
      worldCopyJump={true}
      preferCanvas={true}
    >
      <MapRefSetter mapRef={mapRef} />
      {flyToRef && <FlyToController flyToRef={flyToRef} />}
      <FitToData fires={fires} villages={villages} shelters={shelters} active={true} />
      {/* Auto-fit to valid OSRM route bounds when a route is selected */}
      <FitRouteBounds routes={selectedFireRoutes} />
      <InvalidateOnMount />

      {/* Cinematic Base Map — OpenStreetMap (DO NOT CHANGE PROVIDER) */}
      <TileLayer
        url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        maxZoom={19}
        minZoom={2}
        className="map-tile-layer"
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a>'
      />

      {/* Smoke Risk Overlay */}
      {layers.smoke && smokeRiskZones.map((z) => (
        <Circle
          key={z.id}
          center={[z.lat, z.lng]}
          radius={z.radiusKm * 1000}
          pathOptions={{ color: "var(--smoke)", fillColor: "var(--smoke)", fillOpacity: 0.15, weight: 1.5, dashArray: "4 8", opacity: 0.5 }}
        >
          <Tooltip direction="top" opacity={0.97}>
            <div style={{ fontSize: 11 }}><span style={{ color: "var(--smoke)", fontWeight: 600 }}>Smoke Risk</span> — {z.level}</div>
          </Tooltip>
        </Circle>
      ))}

      {/* Predicted Spread Zones */}
      {layers.spread && predictedSpread.map((p) => <SpreadZone key={p.id} zone={p} />)}

      {/* ── Evacuation Routes ─────────────────────────────────────────────── */}
      {/* Only render REAL OSRM road routes — never draw straight-line fallbacks */}
      {layers.routes && selectedFireRoutes && selectedFireRoutes.length > 0 && (
        selectedFireRoutes.map((r, idx) => {
          // Skip anything that is unavailable, has no path, or is not a real OSRM route
          if (r.route_unavailable || !r.via_osrm || !r.path || r.path.length < 2) return null;
          const style = routeStyle(idx);
          const distLabel = r.distance_km != null ? `${r.distance_km} km` : "--";
          const etaLabel = r.eta_minutes != null ? `~${r.eta_minutes} min` : "";
          return (
            <Polyline
              key={`${r.shelter_id}-${idx}`}
              positions={r.path}
              pathOptions={style}
            >
              <Tooltip sticky direction="top" opacity={0.97}>
                <div style={{ fontSize: 11 }}>
                  <div style={{ color: style.color, fontWeight: 600, marginBottom: 3 }}>
                    🏠 {r.shelter_name}
                  </div>
                  {distLabel}{etaLabel ? ` · ${etaLabel}` : ""}
                  <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2 }}>
                    Source: OSRM · Status: Live routing response
                  </div>
                </div>
              </Tooltip>
            </Polyline>
          );
        })
      )}

      {/* Fallback: show global routes when no fire selected and showAllRoutes is true */}
      {layers.routes && showAllRoutes && (!selectedFireRoutes || selectedFireRoutes.length === 0) && evacuationRoutes.map((r) => (
        <Polyline key={r.id} positions={r.path} pathOptions={{ color: "var(--yellow)", weight: 3.5, dashArray: "8 8", opacity: 0.9 }}>
          <Tooltip sticky direction="top" opacity={0.97}><span style={{ fontSize: 11, color: "var(--yellow)" }}>Evacuation Route</span></Tooltip>
        </Polyline>
      ))}

      {/* Active Fire Markers — enriched popup with animated hotspot visualization */}
      {layers.fires && fires.map((f) => (
        <Marker
          key={f.id}
          position={[f.lat, f.lng]}
          icon={createFireIcon(f.confidence, f.frp, selectedFireId != null && f.id === selectedFireId)}
          eventHandlers={{
            click: () => onSelectFire && onSelectFire(f),
          }}
        >
          <Popup>
            <FirePopupContent fire={f} />
          </Popup>
        </Marker>
      ))}

      {/* Village Markers */}
      {layers.villages && villages.map((v) => {
        const isSelected = v.id === selectedVillageId;
        return (
          <Marker
            key={v.id}
            position={[v.lat, v.lng]}
            icon={createVillageIcon(v.dangerRating, isSelected)}
            eventHandlers={{ click: () => onSelectVillage(v.id) }}
          >
            <Tooltip direction="top" opacity={0.97}>{v.name}</Tooltip>
          </Marker>
        );
      })}

      {/* Shelter Markers */}
      {layers.shelters && shelters.map((s) => (
        <Marker key={s.id} position={[s.lat, s.lng]} icon={shelterIcon}>
          <Popup>
            <div className="fire-popup">
              <div className="fire-popup-header" style={{ color: "var(--green)" }}>
                <span>🛖</span> Shelter Location
                {/* REFERENCE DATA badge is always visible — not conditional */}
                <span style={{
                  marginLeft: 6, fontSize: 8, color: "#ff9f0a", fontWeight: 700,
                  background: "rgba(255,159,10,0.15)", border: "1px solid rgba(255,159,10,0.4)",
                  padding: "1px 5px", borderRadius: 3, letterSpacing: "0.05em",
                }}>REFERENCE DATA</span>
              </div>
              <div className="fire-popup-row"><span>Name</span><span>{s.name}</span></div>
              <div className="fire-popup-row">
                <span>Capacity</span>
                <span style={{ color: "var(--text-tertiary)", fontStyle: "italic" }}>
                  {s.capacity != null ? `~${s.capacity} people` : "Unknown"}
                </span>
              </div>
              <div className="fire-popup-row">
                <span>Availability</span>
                <span style={{ color: "var(--text-tertiary)", fontStyle: "italic" }}>Unknown</span>
              </div>
              <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 6, lineHeight: 1.4, fontStyle: "italic" }}>
                Reference location — capacity, availability, and operational status are not independently verified by FireSight AI.
              </div>
            </div>
          </Popup>
          <Tooltip direction="top" opacity={0.97}>
            <span>{s.name} <span style={{ fontSize: 9, opacity: 0.7 }}>(Reference)</span></span>
          </Tooltip>
        </Marker>
      ))}
    </MapContainer>
  );
}
