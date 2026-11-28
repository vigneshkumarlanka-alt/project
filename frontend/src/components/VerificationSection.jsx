import { useState, useEffect, useRef, useCallback } from "react";
import { api } from "../api/client";

// ---------------------------------------------------------------------------
// VerificationSection — Fire Detection Verification
// Additive section added to IntelligencePage.
// Strictly keyed to fireId. Uses AbortController for stale-request safety.
// Never fabricates evidence. Honest unavailable states where applicable.
// ---------------------------------------------------------------------------

const STATUS_CONFIG = {
  supported:    { icon: "✓", label: "SUPPORTED",     color: "#34c759", bg: "rgba(52,199,89,0.10)",   border: "rgba(52,199,89,0.30)",   desc: "Multiple independent evidence sources corroborate this detection." },
  uncertain:    { icon: "?", label: "UNCERTAIN",     color: "#ff9f0a", bg: "rgba(255,159,10,0.10)",  border: "rgba(255,159,10,0.30)",  desc: "NASA FIRMS detection present with partial corroborating evidence. Independent ground-truth unavailable." },
  not_supported:{ icon: "✕", label: "NOT SUPPORTED", color: "#ff5c2b", bg: "rgba(255,92,43,0.10)",   border: "rgba(255,92,43,0.30)",   desc: "Independent evidence contradicts or does not support this detection." },
  unavailable:  { icon: "⚠", label: "UNAVAILABLE",   color: "#888",    bg: "rgba(136,136,136,0.08)", border: "rgba(136,136,136,0.20)", desc: "Insufficient evidence to determine verification status." },
};

// ── Utility sub-components ───────────────────────────────────────────────────

function VRow({ label, value, mono }) {
  return (
    <div style={{ display:"flex", justifyContent:"space-between", alignItems:"flex-start", padding:"5px 0", borderBottom:"1px solid var(--border)", gap:8 }}>
      <span style={{ fontSize:11, color:"var(--text-tertiary)", flexShrink:0 }}>{label}</span>
      <span style={{ fontSize:12, color:"var(--text-primary)", fontWeight:500, fontFamily: mono ? "JetBrains Mono,monospace" : "inherit", textAlign:"right", wordBreak:"break-all" }}>
        {value ?? <span style={{ color:"var(--text-tertiary)", fontStyle:"italic" }}>unavailable</span>}
      </span>
    </div>
  );
}

function VNote({ children, warn }) {
  return (
    <div style={{ fontSize:10, color: warn ? "#ff9f0a" : "var(--text-tertiary)", lineHeight:1.6, fontStyle:"italic", marginTop:8, padding:"6px 10px", background:"var(--bg-surface2)", borderRadius:6, border:"1px solid var(--border)" }}>
      {children}
    </div>
  );
}

function StatusChip({ text, ok }) {
  const c = ok === true
    ? { color:"#34c759", bg:"rgba(52,199,89,0.1)", brd:"rgba(52,199,89,0.25)" }
    : ok === false
    ? { color:"#ff9f0a", bg:"rgba(255,159,10,0.1)", brd:"rgba(255,159,10,0.25)" }
    : { color:"#888",    bg:"rgba(136,136,136,0.08)", brd:"rgba(136,136,136,0.2)" };
  return <span style={{ fontSize:9, color:c.color, background:c.bg, border:"1px solid "+c.brd, borderRadius:4, padding:"1px 6px", fontWeight:700 }}>{text}</span>;
}

function Section({ title, emoji, badge, defaultOpen, children }) {
  const [open, setOpen] = useState(!!defaultOpen);
  return (
    <div style={{ border:"1px solid var(--border)", borderRadius:12, overflow:"hidden" }}>
      <button onClick={() => setOpen(o => !o)}
        style={{ width:"100%", display:"flex", alignItems:"center", gap:8, padding:"12px 16px", background:"var(--bg-surface2)", border:"none", cursor:"pointer", textAlign:"left" }}>
        <span style={{ fontSize:14 }}>{emoji}</span>
        <span style={{ fontSize:12, fontWeight:700, color:"var(--text-secondary)", textTransform:"uppercase", letterSpacing:"0.07em", flex:1 }}>{title}</span>
        {badge}
        <span style={{ fontSize:11, color:"var(--text-tertiary)", marginLeft:4 }}>{open ? "▲" : "▼"}</span>
      </button>
      {open && <div style={{ padding:"14px 16px", background:"var(--bg-surface)" }}>{children}</div>}
    </div>
  );
}

// ── Interactive evidence map ─────────────────────────────────────────────────

function EvidenceMap({ lat, lng, fireId }) {
  const containerRef = useRef(null);
  const leafletMapRef = useRef(null);

  useEffect(() => {
    if (!containerRef.current || lat == null || lng == null) return;
    let cancelled = false;

    const buildMap = () => {
      if (cancelled || !containerRef.current) return;
      const L = window.L;
      if (!L) return;
      if (leafletMapRef.current) {
        try { leafletMapRef.current.remove(); } catch (_) {}
        leafletMapRef.current = null;
      }
      const map = L.map(containerRef.current, { center:[lat, lng], zoom:13 });
      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        { attribution:"&copy; OpenStreetMap", maxZoom:18 }).addTo(map);

      const icon = L.divIcon({
        className:"",
        html:'<div style="width:18px;height:18px;border-radius:50%;background:#ff5c2b;border:3px solid #fff;box-shadow:0 0 0 3px rgba(255,92,43,.5),0 0 12px rgba(255,92,43,.8);"></div>',
        iconSize:[18,18], iconAnchor:[9,9],
      });
      L.marker([lat, lng], { icon }).addTo(map)
        .bindPopup("<b>FIRMS Detection</b><br/>ID: " + fireId + "<br/>" + lat.toFixed(6) + ", " + lng.toFixed(6));

      L.circle([lat, lng], {
        radius:10000, color:"rgba(255,159,10,0.8)", fillColor:"rgba(255,159,10,0.05)",
        fillOpacity:1, weight:1.5, dashArray:"4 4",
      }).addTo(map).bindTooltip("10 km temporal search radius");

      leafletMapRef.current = map;
    };

    if (window.L) {
      buildMap();
    } else {
      if (!document.getElementById("leaflet-css")) {
        const lnk = document.createElement("link");
        lnk.id = "leaflet-css"; lnk.rel = "stylesheet";
        lnk.href = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css";
        document.head.appendChild(lnk);
      }
      if (!document.getElementById("leaflet-js")) {
        const s = document.createElement("script");
        s.id = "leaflet-js";
        s.src = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js";
        s.onload = buildMap;
        document.head.appendChild(s);
      } else {
        document.getElementById("leaflet-js").addEventListener("load", buildMap, { once:true });
      }
    }
    return () => {
      cancelled = true;
      if (leafletMapRef.current) {
        try { leafletMapRef.current.remove(); } catch (_) {}
        leafletMapRef.current = null;
      }
    };
  }, [lat, lng, fireId]);

  if (lat == null || lng == null)
    return <div style={{ height:200, display:"flex", alignItems:"center", justifyContent:"center", color:"var(--text-tertiary)", fontSize:12, fontStyle:"italic", background:"var(--bg-surface2)", borderRadius:8 }}>Coordinates unavailable</div>;

  return (
    <div>
      <div ref={containerRef} style={{ height:280, borderRadius:8, overflow:"hidden", border:"1px solid var(--border)", background:"#1a1a2e" }} />
      <div style={{ fontSize:9, color:"var(--text-tertiary)", marginTop:5, fontStyle:"italic", display:"flex", justifyContent:"space-between" }}>
        <span>Red dot = FIRMS detection at exact coordinates · Dashed ring = 10 km temporal radius</span>
        <span>© OpenStreetMap</span>
      </div>
    </div>
  );
}

// ── Evidence checklist item ───────────────────────────────────────────────────

function CheckItem({ available, label, detail }) {
  const icon  = available ? "✓" : detail === "Not available" ? "–" : "?";
  const color = available ? "#34c759" : detail === "Not available" ? "#555" : "#ff9f0a";
  return (
    <div style={{ display:"flex", alignItems:"flex-start", gap:10, padding:"6px 0", borderBottom:"1px solid var(--border)" }}>
      <span style={{ fontSize:13, fontWeight:700, color, width:16, flexShrink:0, marginTop:1 }}>{icon}</span>
      <div style={{ flex:1 }}>
        <div style={{ fontSize:12, color:"var(--text-primary)", fontWeight:500 }}>{label}</div>
        {detail && <div style={{ fontSize:10, color:"var(--text-tertiary)", fontStyle:"italic", marginTop:2 }}>{detail}</div>}
      </div>
      <div style={{ marginLeft:"auto", fontSize:11, color, fontWeight:600 }}>
        {available ? "Available" : detail === "Not available" ? "Not available" : "Unavailable"}
      </div>
    </div>
  );
}

// ── Why summary card ─────────────────────────────────────────────────────────

function WhySummary({ whyShown, status }) {
  const cfg = STATUS_CONFIG[status] || STATUS_CONFIG.unavailable;
  return (
    <div style={{ background:"linear-gradient(135deg,rgba(255,92,43,0.06),rgba(255,159,10,0.04))", border:"1px solid rgba(255,92,43,0.20)", borderRadius:14, padding:"18px 20px" }}>
      <div style={{ fontSize:11, fontWeight:700, color:"var(--ember)", textTransform:"uppercase", letterSpacing:"0.08em", marginBottom:14 }}>
        🔍 Why is FireSight showing this fire?
      </div>
      <div style={{ display:"flex", flexDirection:"column", gap:10 }}>
        {(whyShown || []).map(step => (
          <div key={step.step} style={{ display:"flex", gap:12, alignItems:"flex-start" }}>
            <div style={{ width:22, height:22, borderRadius:"50%", background:"rgba(255,92,43,0.15)", border:"1px solid rgba(255,92,43,0.3)", display:"flex", alignItems:"center", justifyContent:"center", fontSize:10, fontWeight:700, color:"var(--ember)", flexShrink:0, marginTop:1 }}>{step.step}</div>
            <div style={{ flex:1 }}>
              <div style={{ fontSize:11, fontWeight:600, color:"var(--text-secondary)", marginBottom:2 }}>{step.label}</div>
              <div style={{ fontSize:11, color: step.step === 5 ? cfg.color : "var(--text-tertiary)", fontWeight: step.step === 5 ? 700 : 400, lineHeight:1.5 }}>{step.detail}</div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Final verification badge ─────────────────────────────────────────────────

function FinalBadge({ status, evidence }) {
  const cfg = STATUS_CONFIG[status] || STATUS_CONFIG.unavailable;
  return (
    <div style={{ background:cfg.bg, border:"2px solid "+cfg.border, borderRadius:14, padding:"18px 20px" }}>
      <div style={{ display:"flex", alignItems:"center", gap:14, marginBottom:14 }}>
        <div style={{ width:44, height:44, borderRadius:"50%", background:cfg.bg, border:"2px solid "+cfg.border, display:"flex", alignItems:"center", justifyContent:"center", fontSize:22, color:cfg.color, fontWeight:700, flexShrink:0 }}>
          {cfg.icon}
        </div>
        <div>
          <div style={{ fontSize:18, fontWeight:800, color:cfg.color }}>{cfg.label}</div>
          <div style={{ fontSize:11, color:"var(--text-tertiary)", marginTop:2, lineHeight:1.4 }}>{cfg.desc}</div>
        </div>
      </div>
      <div style={{ fontSize:10, fontWeight:700, color:"var(--text-tertiary)", textTransform:"uppercase", letterSpacing:"0.06em", marginBottom:8 }}>Evidence items</div>
      {(evidence || []).map((e, i) => (
        <div key={i} style={{ display:"flex", alignItems:"flex-start", gap:8, fontSize:11, color:"var(--text-secondary)", marginBottom:5, lineHeight:1.4 }}>
          <span style={{ color:cfg.color, flexShrink:0, marginTop:1 }}>▸</span>{e}
        </div>
      ))}
      <div style={{ marginTop:12, fontSize:9, color:"var(--text-tertiary)", fontStyle:"italic", lineHeight:1.6, padding:"6px 10px", background:"var(--bg-surface2)", borderRadius:6, border:"1px solid var(--border)" }}>
        ⚠ This verification status is generated from available evidence only. It does NOT constitute official confirmation of a wildfire event. Always follow official government and emergency service guidance.
      </div>
    </div>
  );
}

// ── Main VerificationSection export ─────────────────────────────────────────

export default function VerificationSection({ fireId }) {
  const [data, setData]       = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);
  const [open, setOpen]       = useState(false);
  const abortRef              = useRef(null);
  const reqFireIdRef          = useRef(null);

  // Load verification data — with strict fire_id isolation
  const load = useCallback(() => {
    if (!fireId) return;
    if (abortRef.current) abortRef.current.abort();
    const ctrl = new AbortController();
    abortRef.current    = ctrl;
    reqFireIdRef.current = fireId;
    setLoading(true);
    setError(null);
    setData(null);

    api.getFireVerification(fireId, ctrl.signal)
      .then(result => {
        if (reqFireIdRef.current !== fireId) return; // Stale — discard
        if (result?.fire_id !== fireId) {
          console.warn("[VerificationSection] fire_id mismatch — discarding stale response", result?.fire_id, "≠", fireId);
          return;
        }
        setData(result);
        setLoading(false);
      })
      .catch(err => {
        if (err?.name === "AbortError") return;
        if (reqFireIdRef.current !== fireId) return;
        setError(err?.message || "Verification request failed.");
        setLoading(false);
      });
  }, [fireId]);

  // Reset fully when fire changes — prevents cross-fire contamination
  useEffect(() => {
    setData(null);
    setError(null);
    setLoading(false);
    setOpen(false);
    if (abortRef.current) { abortRef.current.abort(); abortRef.current = null; }
    reqFireIdRef.current = null;
  }, [fireId]);

  // Cleanup on unmount
  useEffect(() => {
    return () => { if (abortRef.current) abortRef.current.abort(); };
  }, []);

  const det    = data?.detection;
  const fCtx   = data?.forest_context;
  const temp   = data?.temporal_evidence;
  const sat    = data?.satellite_evidence;
  const indep  = data?.independent_validation;
  const verif  = data?.verification;
  const chk    = data?.evidence_checklist;
  const why    = data?.why_shown;
  const status = verif?.status || "unavailable";

  return (
    <div
      id={"verification-" + fireId}
      style={{ border:"1px solid rgba(255,92,43,0.25)", borderRadius:16, overflow:"hidden", background:"var(--bg-surface)" }}
    >
      {/* ── Header — always visible ── */}
      <div style={{ padding:"16px 20px", background:"linear-gradient(135deg,rgba(255,92,43,0.08),rgba(255,159,10,0.04))", borderBottom:"1px solid rgba(255,92,43,0.20)", display:"flex", alignItems:"center", gap:10 }}>
        <span style={{ fontSize:18 }}>🔍</span>
        <div style={{ flex:1 }}>
          <div style={{ fontSize:13, fontWeight:800, color:"var(--ember)", textTransform:"uppercase", letterSpacing:"0.07em" }}>
            Fire Detection Verification
          </div>
          <div style={{ fontSize:10, color:"var(--text-tertiary)", marginTop:2 }}>
            Evidence-based analysis for fire ID: <span style={{ fontFamily:"JetBrains Mono,monospace", color:"var(--text-secondary)" }}>{fireId}</span>
          </div>
        </div>
        {!open && !loading && (
          <button
            onClick={() => { setOpen(true); if (!data && !loading) load(); }}
            style={{ padding:"8px 16px", borderRadius:8, background:"var(--ember-dim)", border:"1px solid rgba(255,92,43,0.3)", color:"var(--ember)", fontSize:12, fontWeight:700, cursor:"pointer", display:"flex", alignItems:"center", gap:6 }}
          >
            🔍 Verify This Fire
          </button>
        )}
        {open && (
          <button
            onClick={() => setOpen(false)}
            style={{ padding:"6px 12px", borderRadius:8, background:"var(--bg-surface2)", border:"1px solid var(--border)", color:"var(--text-tertiary)", fontSize:11, cursor:"pointer" }}
          >
            Collapse ▲
          </button>
        )}
      </div>

      {/* ── Body — only when open ── */}
      {open && (
        <div style={{ padding:"16px 20px", display:"flex", flexDirection:"column", gap:14 }}>

          {/* Loading state */}
          {loading && (
            <div style={{ textAlign:"center", padding:"32px 0", color:"var(--text-tertiary)", fontSize:13 }}>
              <div style={{ fontSize:28, marginBottom:8 }}>🔍</div>
              Gathering verification evidence for fire {fireId}…
              <div style={{ fontSize:10, marginTop:6, fontStyle:"italic" }}>
                Checking forest GIS, temporal detections, and independent sources
              </div>
            </div>
          )}

          {/* Error state */}
          {error && !loading && (
            <div style={{ padding:"14px 16px", borderRadius:10, background:"rgba(255,92,43,0.08)", border:"1px solid rgba(255,92,43,0.25)", fontSize:12, color:"var(--ember)" }}>
              Verification failed: {error}
              <button onClick={load} style={{ marginLeft:12, padding:"4px 10px", borderRadius:6, background:"var(--ember-dim)", border:"1px solid rgba(255,92,43,0.3)", color:"var(--ember)", fontSize:11, cursor:"pointer" }}>
                Retry
              </button>
            </div>
          )}

          {/* Main content */}
          {data && !loading && (
            <>
              {/* 1. Why is this fire shown? — always at top, always open */}
              <WhySummary whyShown={why} status={status} />

              {/* 2. Detection details */}
              <Section emoji="🛰" title="Detection Details" defaultOpen={true}>
                <VRow label="Fire ID"            value={det?.fire_id} mono />
                <VRow label="Source"             value={det?.source} />
                <VRow label="Coordinates"        value={det?.latitude != null ? det.latitude.toFixed(6) + ", " + det.longitude.toFixed(6) : null} mono />
                <VRow label="Acquisition time"   value={det?.acquisition_time} />
                <VRow label="Satellite / sensor" value={det?.satellite} />
                <VRow label="Confidence"         value={det?.confidence} />
                {det?.frp_mw != null && <VRow label="Fire Radiative Power" value={det.frp_mw.toFixed(1) + " MW"} mono />}
                <VRow label="Detection status"   value={det?.status} />
                <VNote>{det?.note}</VNote>
              </Section>

              {/* 3. Exact location evidence map */}
              <Section emoji="🗺" title="Exact Location Evidence" defaultOpen={true}
                badge={<StatusChip text="INTERACTIVE MAP" ok={true} />}>
                <div style={{ fontSize:10, color:"var(--text-tertiary)", marginBottom:10, lineHeight:1.5 }}>
                  Map centred on exact FIRMS coordinates ({det?.latitude?.toFixed(6)}, {det?.longitude?.toFixed(6)}). Never defaults to a region centre or district centre.
                </div>
                <EvidenceMap lat={det?.latitude} lng={det?.longitude} fireId={fireId} />
                {sat?.imagery_note && <VNote warn>{sat.imagery_note}</VNote>}
              </Section>

              {/* 4. Forest GIS context */}
              <Section emoji="🌲" title="Forest GIS Context"
                badge={
                  fCtx?.qualified === true  ? <StatusChip text="PASSED"      ok={true}  /> :
                  fCtx?.qualified === false ? <StatusChip text="NOT MATCHED" ok={false} /> :
                                              <StatusChip text="UNKNOWN" />
                }>
                <VRow label="Qualification" value={
                  <span style={{ color: fCtx?.qualified === true ? "#34c759" : fCtx?.qualified === false ? "#ff9f0a" : "#888", fontWeight:600 }}>
                    {fCtx?.qualified === true  ? "YES — Forest-qualified zone" :
                     fCtx?.qualified === false ? "NO — Outside forest polygons" :
                                                "Unavailable"}
                  </span>
                } />
                {fCtx?.forest_class   && <VRow label="Forest class"   value={fCtx.forest_class} />}
                {fCtx?.primary_region && <VRow label="Primary region" value={fCtx.primary_region} />}
                {Array.isArray(fCtx?.all_regions) && fCtx.all_regions.length > 1 &&
                  <VRow label="All matching regions" value={fCtx.all_regions.join(", ")} />
                }
                <VRow label="GIS source"     value={fCtx?.gis_source_label} />
                <VRow label="Filter status"  value={fCtx?.filter_status} />
                {fCtx?.gis_disclaimer && <VNote warn>⚠ {fCtx.gis_disclaimer}</VNote>}
                {fCtx?.note           && <VNote>{fCtx.note}</VNote>}
              </Section>

              {/* 5. Temporal evidence */}
              <Section emoji="⏱" title="Temporal Detection Evidence"
                badge={
                  temp?.status === "available"
                    ? <StatusChip text={temp.nearby_count + " NEARBY"} ok={true} />
                    : <StatusChip text="NONE FOUND" />
                }>
                {temp?.status === "available" ? (
                  <>
                    <div style={{ fontSize:11, color:"var(--text-secondary)", marginBottom:10, lineHeight:1.5 }}>
                      {temp.nearby_count} additional FIRMS detection(s) within 10 km of this fire in the current data window:
                    </div>
                    {(temp.observations || []).map((obs, i) => (
                      <div key={i} style={{ display:"flex", gap:10, alignItems:"flex-start", padding:"7px 10px", marginBottom:5, background:"var(--bg-surface2)", borderRadius:8, border:"1px solid var(--border)" }}>
                        <div style={{ width:28, height:28, borderRadius:"50%", background:"rgba(255,92,43,0.12)", border:"1px solid rgba(255,92,43,0.3)", display:"flex", alignItems:"center", justifyContent:"center", fontSize:12, flexShrink:0 }}>🔥</div>
                        <div style={{ flex:1, minWidth:0 }}>
                          <div style={{ fontSize:11, fontWeight:600, color:"var(--text-primary)" }}>{obs.distance_km} km away · {obs.age_str}</div>
                          <div style={{ fontSize:10, color:"var(--text-tertiary)", fontFamily:"JetBrains Mono,monospace" }}>({obs.lat}, {obs.lng}) · Confidence: {obs.confidence}</div>
                          <div style={{ fontSize:9, color:"var(--text-tertiary)", marginTop:2 }}>{obs.satellite}</div>
                        </div>
                      </div>
                    ))}
                  </>
                ) : (
                  <div style={{ fontSize:12, color:"var(--text-tertiary)", fontStyle:"italic", padding:"10px 0" }}>
                    No additional nearby FIRMS detections in the current data window.
                  </div>
                )}
                <VNote>{temp?.note}</VNote>
              </Section>

              {/* 6. Independent validation */}
              <Section emoji="🏛" title="Independent Validation" badge={<StatusChip text="UNAVAILABLE" />}>
                <div style={{ padding:"12px 14px", borderRadius:10, background:"rgba(136,136,136,0.06)", border:"1px solid rgba(136,136,136,0.18)", fontSize:12, color:"var(--text-secondary)", lineHeight:1.6, marginBottom:10 }}>
                  <div style={{ fontWeight:700, marginBottom:6, color:"var(--text-primary)" }}>INDEPENDENT VALIDATION: NOT AVAILABLE</div>
                  {indep?.reason}
                </div>
                <VNote warn>⚠ {indep?.note}</VNote>
              </Section>

              {/* 7. Evidence breakdown */}
              <Section emoji="📋" title="Evidence Breakdown">
                {Object.entries(chk || {}).map(([k, item]) => (
                  <CheckItem key={k} available={item.available} label={item.label} detail={item.detail} />
                ))}
              </Section>

              {/* 8. Final verification result — always fully visible, not collapsible */}
              <div>
                <div style={{ fontSize:10, fontWeight:700, color:"var(--text-tertiary)", textTransform:"uppercase", letterSpacing:"0.07em", marginBottom:10 }}>
                  Final Verification Result
                </div>
                <FinalBadge status={status} evidence={verif?.evidence} />
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
