import { useEffect, useRef, useState, useCallback } from "react";

// ---------------------------------------------------------------------------
// SmokeRiskVisualization — Premium interactive fire-associated smoke-risk viz
//
// STRICT DATA RULES:
//   * smoke_risk value comes ONLY from the backend (props.smoke)
//   * wind direction and speed come ONLY from props.smoke (backend)
//   * Visual intensity driven ONLY by real risk level
//   * No random risk values ever generated
//   * No fake smoke/fire data
//
// Canvas-based animation with turbulence noise for organic movement.
// ---------------------------------------------------------------------------

// Simple noise function (no external dep)
function hash(n) {
  let x = Math.sin(n) * 43758.5453123;
  return x - Math.floor(x);
}
function noise2D(x, y) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash(ix + iy * 57.0);
  const b = hash(ix + 1 + iy * 57.0);
  const c = hash(ix + (iy + 1) * 57.0);
  const d = hash(ix + 1 + (iy + 1) * 57.0);
  return a + (b - a) * ux + (c - a) * uy + (d - a + a - b - c + d) * ux * uy;
}

const RISK_LEVELS = {
  low:       { label: "LOW",       color: "#4ade80", intensity: 0.25, particleCount: 28,  speedMul: 0.6 },
  moderate:  { label: "MODERATE",  color: "#facc15", intensity: 0.50, particleCount: 55,  speedMul: 0.9 },
  medium:    { label: "MODERATE",  color: "#facc15", intensity: 0.50, particleCount: 55,  speedMul: 0.9 },
  high:      { label: "HIGH",      color: "#f97316", intensity: 0.78, particleCount: 85,  speedMul: 1.2 },
  "very high":{ label: "VERY HIGH",color: "#ef4444", intensity: 1.00, particleCount: 110, speedMul: 1.5 },
};

function getRiskConfig(riskLevel) {
  if (!riskLevel) return RISK_LEVELS.low;
  const key = String(riskLevel).toLowerCase().trim();
  return RISK_LEVELS[key] || RISK_LEVELS.low;
}

const COMPASS_MAP = {
  N: 90, NNE: 67.5, NE: 45, ENE: 22.5,
  E: 0, ESE: -22.5, SE: -45, SSE: -67.5,
  S: -90, SSW: -112.5, SW: -135, WSW: -157.5,
  W: 180, WNW: 157.5, NW: 135, NNW: 112.5,
};

function compassToRad(dir) {
  if (!dir) return -Math.PI / 2;
  const d = String(dir).toUpperCase().trim();
  const deg = COMPASS_MAP[d];
  if (deg == null) return -Math.PI / 2;
  return (deg * Math.PI) / 180;
}

function createParticle(cx, cy, riskCfg, windAngleRad, windKmh) {
  const speedMul = riskCfg.speedMul;
  const baseSpeed = (0.3 + Math.random() * 0.7) * speedMul;
  const windSpeed = windKmh != null ? Math.min(windKmh, 80) / 80 : 0.3;
  const windInfluence = 0.5 + windSpeed * 0.5;
  const spread = (Math.random() - 0.5) * Math.PI * 0.6;
  const driftAngle = windAngleRad + spread;
  return {
    x: cx + (Math.random() - 0.5) * 18,
    y: cy + (Math.random() - 0.5) * 8,
    vx: Math.cos(driftAngle) * baseSpeed * windInfluence * 0.8,
    vy: -(0.3 + Math.random() * 0.5) * baseSpeed + Math.sin(driftAngle) * baseSpeed * windInfluence * 0.4,
    life: 0,
    maxLife: 120 + Math.random() * 180,
    radius: 6 + Math.random() * 18 * riskCfg.intensity,
    noiseOffsetX: Math.random() * 100,
    noiseOffsetY: Math.random() * 100,
    turbulenceScale: 0.003 + Math.random() * 0.004,
    layer: Math.floor(Math.random() * 3),
    drift: 0.8 + Math.random() * 0.4,
  };
}

function createEmber(cx, cy) {
  const angle = -Math.PI / 2 + (Math.random() - 0.5) * 1.0;
  const speed = 1.0 + Math.random() * 2.5;
  return {
    x: cx + (Math.random() - 0.5) * 12,
    y: cy,
    vx: Math.cos(angle) * speed,
    vy: Math.sin(angle) * speed,
    life: 0,
    maxLife: 40 + Math.random() * 60,
    radius: 1 + Math.random() * 2,
  };
}

export default function SmokeRiskVisualization({ smoke }) {
  const canvasRef = useRef(null);
  const animRef   = useRef(null);
  const stateRef  = useRef({ running: false, particles: [], embers: [], t: 0 });
  const [playing, setPlaying] = useState(false);
  const [hasStarted, setHasStarted] = useState(false);

  const riskLevel  = smoke?.risk_level || "low";
  const riskCfg    = getRiskConfig(riskLevel);
  const windDir    = smoke?.wind_direction || null;
  const windKmh    = smoke?.wind_speed_kmh ?? null;
  const windAngle  = compassToRad(windDir);
  const riskProxy  = riskCfg.intensity;

  const drawFrame = useCallback((canvas, state) => {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const cx = W / 2;
    const cy = H - 60;
    ctx.clearRect(0, 0, W, H);

    const skyGrad = ctx.createLinearGradient(0, 0, 0, H);
    const alpha = 0.04 + riskProxy * 0.08;
    skyGrad.addColorStop(0, `rgba(30, 15, 8, ${alpha * 2})`);
    skyGrad.addColorStop(1, "rgba(8, 4, 2, 0)");
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, W, H);

    const t = state.t;

    if (state.running) {
      const targetCount = riskCfg.particleCount;
      const spawnRate = Math.max(1, Math.floor(targetCount / 40));
      for (let i = 0; i < spawnRate; i++) {
        if (state.particles.length < targetCount) {
          state.particles.push(createParticle(cx, cy, riskCfg, windAngle, windKmh));
        }
      }
      if (Math.random() < 0.15 * riskProxy * 2) {
        state.embers.push(createEmber(cx, cy));
      }
    }

    state.particles = state.particles.filter(p => p.life < p.maxLife);
    for (const p of state.particles) {
      p.life += 1;
      const lifeRatio = p.life / p.maxLife;
      const nx = noise2D(p.noiseOffsetX + t * p.turbulenceScale, p.noiseOffsetY) - 0.5;
      const ny = noise2D(p.noiseOffsetX, p.noiseOffsetY + t * p.turbulenceScale) - 0.5;
      p.x += p.vx + nx * 0.8 * p.drift;
      p.y += p.vy + ny * 0.6 * p.drift;
      p.vx *= 0.993;
      p.vy *= 0.990;
      const growRadius = p.radius * (1 + lifeRatio * 1.8);
      let opacity;
      if (lifeRatio < 0.15) opacity = lifeRatio / 0.15;
      else if (lifeRatio > 0.7) opacity = (1 - lifeRatio) / 0.3;
      else opacity = 1.0;
      opacity *= 0.28 * riskCfg.intensity;
      if (p.layer === 1) opacity *= 0.85;
      if (p.layer === 2) opacity *= 0.65;
      const smokeColor = p.layer === 0
        ? `rgba(80,75,70,${opacity})`
        : p.layer === 1 ? `rgba(110,105,100,${opacity * 0.8})`
        : `rgba(140,138,135,${opacity * 0.55})`;
      const grad = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, growRadius);
      grad.addColorStop(0, smokeColor);
      grad.addColorStop(1, "rgba(100,95,90,0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(p.x, p.y, growRadius, 0, Math.PI * 2);
      ctx.fill();
    }

    state.embers = state.embers.filter(e => e.life < e.maxLife);
    for (const e of state.embers) {
      e.life += 1;
      e.x += e.vx;
      e.y += e.vy;
      e.vy += 0.04;
      e.vx *= 0.98;
      const ratio = 1 - e.life / e.maxLife;
      const emberAlpha = ratio * ratio * 0.9;
      ctx.beginPath();
      ctx.arc(e.x, e.y, e.radius, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(255, ${160 + Math.floor(Math.random() * 60)}, 30, ${emberAlpha})`;
      ctx.fill();
    }

    // Fire halo
    const haloR = 32 + Math.sin(t * 0.08) * 4;
    const haloGrad = ctx.createRadialGradient(cx, cy, 0, cx, cy, haloR);
    haloGrad.addColorStop(0, `rgba(255,100,0,${0.08 + riskProxy * 0.06})`);
    haloGrad.addColorStop(1, "rgba(255,60,0,0)");
    ctx.fillStyle = haloGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, haloR, 0, Math.PI * 2);
    ctx.fill();

    // Flame layers
    const flameLayers = [
      { r: 18, c0: "rgba(255,230,80,1)", c1: "rgba(255,100,0,0.7)", c2: "rgba(180,20,0,0)", yOff: 2 },
      { r: 13, c0: "rgba(255,255,180,1)", c1: "rgba(255,160,0,0.9)", c2: "rgba(200,40,0,0)", yOff: 4 },
      { r:  8, c0: "rgba(255,255,255,0.9)", c1: "rgba(255,220,100,0.8)", c2: "rgba(255,80,0,0)", yOff: 6 },
    ];
    for (const { r, c0, c1, c2, yOff } of flameLayers) {
      const pulse = Math.sin(t * 0.12 + yOff) * 2;
      const fg = ctx.createRadialGradient(cx, cy - yOff + pulse, 0, cx, cy, r + pulse);
      fg.addColorStop(0, c0);
      fg.addColorStop(0.55, c1);
      fg.addColorStop(1, c2);
      ctx.fillStyle = fg;
      ctx.beginPath();
      ctx.arc(cx, cy - yOff + pulse * 0.5, r + pulse, 0, Math.PI * 2);
      ctx.fill();
    }

    // Core glow
    const coreR = 6 + Math.sin(t * 0.2) * 1.5;
    const coreGrad = ctx.createRadialGradient(cx, cy - 4, 0, cx, cy, coreR);
    coreGrad.addColorStop(0, "rgba(255,255,240,1)");
    coreGrad.addColorStop(0.4, "rgba(255,220,80,0.9)");
    coreGrad.addColorStop(1, "rgba(255,80,0,0)");
    ctx.fillStyle = coreGrad;
    ctx.beginPath();
    ctx.arc(cx, cy - 4, coreR, 0, Math.PI * 2);
    ctx.fill();

    // Wind direction indicator
    if (windDir && windKmh != null) {
      const arrowX = W - 52;
      const arrowY = H - 52;
      const aLen = 22;
      const ax = arrowX + Math.cos(windAngle) * aLen;
      const ay = arrowY - Math.sin(windAngle) * aLen;
      ctx.strokeStyle = "rgba(150,180,220,0.55)";
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(arrowX, arrowY);
      ctx.lineTo(ax, ay);
      ctx.stroke();
      ctx.setLineDash([]);
      const headAngle = Math.atan2(arrowY - ay, ax - arrowX);
      ctx.fillStyle = "rgba(150,180,220,0.55)";
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - 7 * Math.cos(headAngle - 0.4), ay + 7 * Math.sin(headAngle - 0.4));
      ctx.lineTo(ax - 7 * Math.cos(headAngle + 0.4), ay + 7 * Math.sin(headAngle + 0.4));
      ctx.closePath();
      ctx.fill();
      ctx.font = "9px -apple-system, sans-serif";
      ctx.fillStyle = "rgba(150,180,220,0.7)";
      ctx.textAlign = "center";
      ctx.fillText("WIND", arrowX, arrowY + 18);
      ctx.fillText(windDir, arrowX, arrowY + 28);
      ctx.textAlign = "left";
    }

    if (state.running) state.t += 1;
  }, [riskProxy, riskCfg, windAngle, windDir, windKmh]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const state = stateRef.current;
    const loop = () => {
      drawFrame(canvas, state);
      animRef.current = requestAnimationFrame(loop);
    };
    animRef.current = requestAnimationFrame(loop);
    return () => { if (animRef.current) cancelAnimationFrame(animRef.current); };
  }, [drawFrame]);

  const handleStart = () => { stateRef.current.running = true; setPlaying(true); setHasStarted(true); };
  const handlePause = () => { stateRef.current.running = false; setPlaying(false); };
  const handleReset = () => {
    stateRef.current.running = false;
    stateRef.current.particles = [];
    stateRef.current.embers = [];
    stateRef.current.t = 0;
    setPlaying(false);
    setHasStarted(false);
  };

  const factors = [];
  if (smoke?.aqi_index != null) factors.push({ icon: "💨", label: "Air Quality Index", value: `AQI ${smoke.aqi_index} — ${smoke.aqi_label || ""}` });
  if (windKmh != null)          factors.push({ icon: "🌬", label: "Wind Speed", value: `${windKmh} km/h` });
  if (windDir)                  factors.push({ icon: "🧭", label: "Wind Direction", value: windDir });
  if (smoke?.pm2_5 != null)     factors.push({ icon: "🔬", label: "PM2.5", value: `${smoke.pm2_5.toFixed(1)} μg/m³` });
  if (smoke?.pm10 != null)      factors.push({ icon: "🔬", label: "PM10", value: `${smoke.pm10.toFixed(1)} μg/m³` });

  const sourceLabel = smoke?.source === "openweather_aqi"
    ? "OpenWeather Air Quality"
    : smoke?.source === "weather_proxy"
    ? "Weather proxy (wind + humidity)"
    : smoke?.source || "backend";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <div style={{ flex: 1, minWidth: 200 }}>
          <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-tertiary)", letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 3 }}>
            Fire-Associated Smoke-Risk Visualization
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", fontStyle: "italic", lineHeight: 1.4 }}>
            Animated risk proxy based on fire and environmental conditions.
            This is not confirmed smoke detection or validated atmospheric dispersion modelling.
          </div>
        </div>
        <div style={{
          display: "inline-flex", alignItems: "center", gap: 8,
          padding: "6px 14px", borderRadius: 8, flexShrink: 0,
          background: `${riskCfg.color}18`,
          border: `1px solid ${riskCfg.color}45`,
        }}>
          <div style={{ width: 8, height: 8, borderRadius: "50%", background: riskCfg.color, boxShadow: `0 0 8px ${riskCfg.color}` }} />
          <span style={{ fontSize: 13, fontWeight: 800, color: riskCfg.color, letterSpacing: "0.04em" }}>
            {riskCfg.label}
          </span>
        </div>
      </div>

      <div style={{
        position: "relative", borderRadius: 14, overflow: "hidden",
        border: `1px solid ${riskCfg.color}25`,
        background: "linear-gradient(160deg, #0a0705 0%, #12100e 50%, #0a0705 100%)",
      }}>
        <canvas ref={canvasRef} width={560} height={220} style={{ width: "100%", height: "auto", display: "block" }} />
        <div style={{
          position: "absolute", bottom: 8, left: 10, zIndex: 10,
          background: "rgba(0,0,0,0.55)", color: "rgba(255,255,255,0.55)",
          borderRadius: 5, padding: "2px 8px", fontSize: 9, backdropFilter: "blur(4px)", pointerEvents: "none",
        }}>
          Source: {sourceLabel}
        </div>
        {!hasStarted && (
          <div style={{
            position: "absolute", inset: 0, display: "flex",
            flexDirection: "column", alignItems: "center", justifyContent: "center",
            background: "rgba(10,7,5,0.50)", backdropFilter: "blur(2px)", gap: 8, pointerEvents: "none",
          }}>
            <div style={{ fontSize: 11, color: "rgba(255,255,255,0.6)", letterSpacing: "0.06em" }}>
              Press ▶ Start Simulation to animate
            </div>
          </div>
        )}
      </div>

      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {!playing ? (
          <button id="smoke-viz-start" onClick={handleStart} style={{
            display: "flex", alignItems: "center", gap: 6,
            padding: "8px 18px", borderRadius: 8, cursor: "pointer",
            background: "rgba(255,92,43,0.12)", border: "1px solid rgba(255,92,43,0.35)",
            color: "#ff5c2b", fontSize: 12, fontWeight: 700, transition: "all 0.18s",
          }}
            onMouseEnter={e => e.currentTarget.style.background = "rgba(255,92,43,0.22)"}
            onMouseLeave={e => e.currentTarget.style.background = "rgba(255,92,43,0.12)"}
          >▶ {hasStarted ? "Resume" : "Start Simulation"}</button>
        ) : (
          <button id="smoke-viz-pause" onClick={handlePause} style={{
            display: "flex", alignItems: "center", gap: 6,
            padding: "8px 18px", borderRadius: 8, cursor: "pointer",
            background: "rgba(250,204,21,0.10)", border: "1px solid rgba(250,204,21,0.35)",
            color: "#d4a520", fontSize: 12, fontWeight: 700, transition: "all 0.18s",
          }}
            onMouseEnter={e => e.currentTarget.style.background = "rgba(250,204,21,0.20)"}
            onMouseLeave={e => e.currentTarget.style.background = "rgba(250,204,21,0.10)"}
          >⏸ Pause</button>
        )}
        <button id="smoke-viz-reset" onClick={handleReset} style={{
          display: "flex", alignItems: "center", gap: 6,
          padding: "8px 16px", borderRadius: 8, cursor: "pointer",
          background: "var(--bg-surface2)", border: "1px solid var(--border-strong)",
          color: "var(--text-secondary)", fontSize: 12, fontWeight: 600, transition: "all 0.18s",
        }}
          onMouseEnter={e => e.currentTarget.style.background = "var(--bg-glass-hover)"}
          onMouseLeave={e => e.currentTarget.style.background = "var(--bg-surface2)"}
        >↻ Reset</button>
      </div>

      {factors.length > 0 && (
        <div>
          <div style={{ fontSize: 10, fontWeight: 700, color: "var(--text-tertiary)", letterSpacing: "0.07em", textTransform: "uppercase", marginBottom: 8 }}>
            Why is this risk level?
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))", gap: 6 }}>
            {factors.map(({ icon, label, value }) => (
              <div key={label} style={{ background: "var(--bg-surface2)", borderRadius: 8, padding: "8px 10px", border: "1px solid var(--border)" }}>
                <div style={{ display: "flex", alignItems: "center", gap: 5, marginBottom: 3 }}>
                  <span style={{ fontSize: 11 }}>{icon}</span>
                  <span style={{ fontSize: 9, color: "var(--text-tertiary)", textTransform: "uppercase", letterSpacing: "0.05em" }}>{label}</span>
                </div>
                <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-primary)" }}>{value}</div>
              </div>
            ))}
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 8, fontStyle: "italic", lineHeight: 1.5 }}>
            Risk indicators shown above are the only backend fields used to determine risk level.
            No causal atmospheric relationships are inferred by this visualization.
          </div>
        </div>
      )}

      <div style={{
        fontSize: 9, color: "var(--text-tertiary)", lineHeight: 1.6,
        padding: "8px 12px", borderRadius: 8,
        background: "rgba(136,136,136,0.05)", border: "1px solid rgba(136,136,136,0.15)",
      }}>
        <strong style={{ color: "var(--text-secondary)" }}>Scientific Disclosure:</strong>{" "}
        This is a Fire-Associated Smoke-Risk Visualization — an animated proxy based on fire and
        environmental conditions (wind, humidity, AQI). It is <strong>NOT</strong> confirmed smoke
        detection, validated atmospheric dispersion modelling, or a smoke plume forecast.
        Visual animation intensity responds to the actual backend risk value.
        Smoke movement direction reflects reported wind direction only.
      </div>
    </div>
  );
}
