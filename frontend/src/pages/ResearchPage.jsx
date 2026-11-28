import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowLeft, Map as MapIcon, BarChart2, ChevronDown, ChevronUp } from "lucide-react";

function Card({ children, style }) {
  return <div style={{ background: "var(--bg-surface)", border: "1px solid var(--border)", borderRadius: 16, padding: "20px 24px", ...style }}>{children}</div>;
}

function SectionTitle({ emoji, label, badge, sub }) {
  return (
    <div style={{ marginBottom: 16 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <span style={{ fontSize: 18 }}>{emoji}</span>
        <span style={{ fontSize: 15, fontWeight: 700, color: "var(--text-primary)" }}>{label}</span>
        {badge}
      </div>
      {sub && <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 4, marginLeft: 28 }}>{sub}</div>}
    </div>
  );
}

function MetricBadge({ label, value, color, note }) {
  const c = color || "#ff9f0a";
  return (
    <div style={{ background: c+"10", border: "1px solid "+c+"35", borderRadius: 10, padding: "12px 14px", textAlign: "center" }}>
      <div style={{ fontSize: 22, fontWeight: 800, color: c, lineHeight: 1, fontFamily: "JetBrains Mono, monospace" }}>{value}</div>
      <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 4, fontWeight: 600, letterSpacing: "0.05em", textTransform: "uppercase" }}>{label}</div>
      {note && <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2, fontStyle: "italic" }}>{note}</div>}
    </div>
  );
}

function ResultRow({ label, value, sub, highlight }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", padding: "7px 0", borderBottom: "1px solid var(--border)", gap: 12 }}>
      <span style={{ fontSize: 12, color: "var(--text-secondary)", flexShrink: 0 }}>{label}</span>
      <div style={{ textAlign: "right" }}>
        <span style={{ fontSize: 13, fontWeight: 600, color: highlight ? "#ff9f0a" : "var(--text-primary)", fontFamily: "JetBrains Mono, monospace" }}>{value}</span>
        {sub && <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 2 }}>{sub}</div>}
      </div>
    </div>
  );
}

function InfoBanner({ children, type }) {
  const t = type || "info";
  const configs = {
    info:    { bg: "rgba(0,95,204,0.07)",   border: "rgba(0,95,204,0.20)",   icon: "i", color: "#005fcc" },
    warn:    { bg: "rgba(255,159,10,0.08)", border: "rgba(255,159,10,0.28)", icon: "!", color: "#ff9f0a" },
    success: { bg: "rgba(52,199,89,0.07)",  border: "rgba(52,199,89,0.22)",  icon: "v", color: "#34c759" },
    error:   { bg: "rgba(255,92,43,0.07)",  border: "rgba(255,92,43,0.22)",  icon: "x", color: "#ff5c2b" },
  };
  const cfg = configs[t] || configs.info;
  return (
    <div style={{ padding: "10px 14px", borderRadius: 10, background: cfg.bg, border: "1px solid "+cfg.border, fontSize: 11, color: "var(--text-secondary)", lineHeight: 1.6, display: "flex", gap: 8, alignItems: "flex-start" }}>
      <span style={{ color: cfg.color, fontWeight: 700, flexShrink: 0 }}>{cfg.icon}</span>
      <span>{children}</span>
    </div>
  );
}

function Collapsible({ title, children }) {
  const [open, setOpen] = useState(false);
  return (
    <div style={{ border: "1px solid var(--border)", borderRadius: 10, overflow: "hidden", marginTop: 12 }}>
      <button onClick={() => setOpen(o => !o)} style={{ width: "100%", display: "flex", alignItems: "center", justifyContent: "space-between", padding: "10px 14px", background: "var(--bg-surface2)", border: "none", cursor: "pointer", color: "var(--text-secondary)", fontSize: 12, fontWeight: 600 }}>
        <span>{title}</span>
        {open ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
      </button>
      {open && <div style={{ padding: "14px", background: "var(--bg-surface)" }}>{children}</div>}
    </div>
  );
}

function ExperimentTable({ rows, caption }) {
  if (!rows || rows.length === 0) return null;
  const keys = Object.keys(rows[0]);
  const isLeftAlign = k => k === "Region" || k === "Component";
  return (
    <div style={{ overflowX: "auto", marginTop: 8 }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
        {caption && <caption style={{ fontSize: 9, color: "var(--text-tertiary)", marginBottom: 6, textAlign: "left", fontStyle: "italic" }}>{caption}</caption>}
        <thead><tr>{keys.map(k => <th key={k} style={{ padding: "6px 10px", borderBottom: "2px solid var(--border-strong)", color: "var(--text-tertiary)", fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.06em", textAlign: isLeftAlign(k) ? "left" : "right" }}>{k}</th>)}</tr></thead>
        <tbody>{rows.map((row, i) => <tr key={i} style={{ background: i % 2 === 0 ? "transparent" : "var(--bg-surface2)" }}>{keys.map((k, j) => <td key={k} style={{ padding: "7px 10px", borderBottom: "1px solid var(--border)", fontSize: 12, fontFamily: j > 0 ? "JetBrains Mono, monospace" : "inherit", color: row[k] === "---" ? "var(--text-tertiary)" : "var(--text-primary)", fontWeight: j > 0 ? 500 : 400, textAlign: isLeftAlign(k) ? "left" : "right" }}>{row[k]}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

const BADGE_DONE = <span style={{ fontSize: 9, fontWeight: 700, color: "#34c759", background: "rgba(52,199,89,0.12)", border: "1px solid rgba(52,199,89,0.28)", borderRadius: 4, padding: "2px 6px" }}>COMPLETED</span>;
const BADGE_FUTURE = <span style={{ fontSize: 9, fontWeight: 700, color: "#888", background: "rgba(136,136,136,0.10)", border: "1px solid rgba(136,136,136,0.25)", borderRadius: 4, padding: "2px 6px" }}>FUTURE WORK</span>;

export default function ResearchPage() {
  const navigate = useNavigate();
  return (
    <div style={{ minHeight: "100vh", background: "var(--bg-base)", overflowY: "auto" }}>
      <div style={{ position: "sticky", top: 0, zIndex: 100, background: "var(--bg-surface)", backdropFilter: "blur(24px)", borderBottom: "1px solid var(--border)", padding: "0 16px", display: "flex", alignItems: "center", justifyContent: "space-between", height: 60, gap: 12 }}>
        <button onClick={() => navigate("/")} style={{ display: "flex", alignItems: "center", gap: 6, background: "none", border: "none", cursor: "pointer", color: "var(--text-secondary)", padding: "6px 10px", borderRadius: 10, fontSize: 13, fontWeight: 600 }}
          onMouseEnter={e => { e.currentTarget.style.background = "var(--bg-glass-hover)"; }} onMouseLeave={e => { e.currentTarget.style.background = "none"; }}>
          <ArrowLeft size={15} /><MapIcon size={13} /><span className="intel-nav-label">Map</span>
        </button>
        <div style={{ flex: 1, textAlign: "center" }}>
          <div style={{ fontSize: 11, fontWeight: 700, color: "var(--ember)", letterSpacing: "0.08em", textTransform: "uppercase" }}>Research and Model Performance</div>
          <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 1 }}>AttentionConvLSTM Wildfire Spread Prediction India Transfer Study</div>
        </div>
        <button onClick={() => navigate("/dashboard")} style={{ display: "flex", alignItems: "center", gap: 6, background: "var(--ember-dim)", border: "1px solid rgba(255,92,43,0.3)", borderRadius: 10, padding: "6px 12px", cursor: "pointer", color: "var(--ember)", fontSize: 12, fontWeight: 600 }}>
          <BarChart2 size={13} /><span className="intel-nav-label">Dashboard</span>
        </button>
      </div>
      <div style={{ maxWidth: 1100, margin: "0 auto", padding: "24px 16px 80px", display: "flex", flexDirection: "column", gap: 20 }}>
        <InfoBanner type="warn">
          <strong>Research Prototype Disclosure:</strong> FireSight AI is a final-year research project. The AttentionConvLSTM model is a research prototype. All metrics are from actual training runs only. Persistence baselines may outperform this model on short horizons, reported honestly as part of the scientific contribution.
        </InfoBanner>
        <Card>
          <SectionTitle emoji="brain" label="Model Architecture: AttentionConvLSTM_L3" sub="Primary production model - Stage 5 fine-tuned checkpoint" />
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10, marginBottom: 20 }}>
            <MetricBadge label="Parameters" value="70,546" color="#005fcc" note="AttentionConvLSTM_L3" />
            <MetricBadge label="Input" value="3-day" color="#0082a0" note="Binary fire mask sequence" />
            <MetricBadge label="Output" value="Binary" color="#1a9940" note="Next-day spread probability" />
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <ResultRow label="Architecture type" value="ConvLSTM plus Spatial Attention" />
            <ResultRow label="Input features" value="Binary fire presence mask T-2, T-1, T" />
            <ResultRow label="Prediction horizon" value="Next 24 hours (1-step ahead)" />
            <ResultRow label="Grid resolution" value="0.1 x 0.1 degrees (~11 km x 11 km)" />
            <ResultRow label="Threshold method" value="Frozen from India validation set 2022" />
            <ResultRow label="Training framework" value="PyTorch 2.0 or later" />
          </div>
          <div style={{ marginTop: 14 }}>
            <InfoBanner type="info">
              <strong>Input note:</strong> The model uses ONLY binary fire-presence masks as input. Weather data, AQI, topography, and fuel type are NOT model inputs. They are provided separately as operational intelligence context.
            </InfoBanner>
          </div>
          <Collapsible title="Architecture Details and Hyperparameters">
            <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
              <ResultRow label="ConvLSTM layers" value="3 stacked layers (L3 variant)" />
              <ResultRow label="Attention mechanism" value="Spatial attention on ConvLSTM output" />
              <ResultRow label="Loss function" value="Binary cross-entropy" />
              <ResultRow label="Optimiser" value="Adam" />
              <ResultRow label="Random seed" value="42 fixed for reproducibility" />
              <ResultRow label="Train/Val/Test split" value="By year: 2021 / 2022 / 2023" />
              <ResultRow label="Spatial leakage" value="None (disjoint regions)" />
              <ResultRow label="Temporal leakage" value="None (strict year boundaries)" />
              <ResultRow label="Normalization leakage" value="Not explicitly audited" />
            </div>
          </Collapsible>
        </Card>
        <Card>
          <SectionTitle emoji="db" label="Dataset" sub="NASA FIRMS VIIRS_SNPP_SP 2021-2023 India and Australia" />
          <div style={{ marginBottom: 14 }}>
            <InfoBanner type="success">VIIRS Suomi-NPP Standard Processing satellite fire detections. Clustered with DBSCAN (eps=5 km, time window=2 days). Audit period: 2021-01-01 to 2023-12-31.</InfoBanner>
          </div>
          <ExperimentTable
            caption="Dataset counts by region - OBSERVED from actual FIRMS data"
            rows={[
              { "Region": "Nainital (Uttarakhand)", "Detections": "10,119", "Clusters": "2,127", "Usable 3d Seqs": "226" },
              { "Region": "Almora (Uttarakhand)", "Detections": "10,034", "Clusters": "1,992", "Usable 3d Seqs": "174" },
              { "Region": "Champawat (Uttarakhand)", "Detections": "10,268", "Clusters": "1,471", "Usable 3d Seqs": "141" },
              { "Region": "Uttarakhand Total", "Detections": "30,421", "Clusters": "5,590", "Usable 3d Seqs": "541" },
              { "Region": "Bijapur (Chhattisgarh)", "Detections": "17,458", "Clusters": "2,887", "Usable 3d Seqs": "252" },
            ]}
          />
        </Card>
        <Card>
          <SectionTitle emoji="A" label="Experiment A: Australia Source Domain" badge={BADGE_DONE} sub="Pretraining on Australia NSW Black Summer 2019-2020" />
          <div style={{ marginBottom: 14 }}><InfoBanner type="success">Best model: AttentionConvLSTM_L3 (70,546 parameters). All metrics are MODEL-PREDICTED from actual training runs. n_positives (test set) = 226.</InfoBanner></div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10, marginBottom: 16 }}>
            <MetricBadge label="IoU" value="0.2838" color="#ff9f0a" />
            <MetricBadge label="F1 Score" value="0.4421" color="#ff9f0a" />
            <MetricBadge label="ROC-AUC" value="0.7511" color="#005fcc" />
            <MetricBadge label="Precision" value="0.4217" color="#0082a0" />
            <MetricBadge label="Recall" value="0.4646" color="#0082a0" />
            <MetricBadge label="PR-AUC" value="0.2460" color="#888" />
          </div>
          <div style={{ fontSize: 11, color: "var(--text-secondary)", padding: "10px 14px", background: "var(--bg-surface2)", borderRadius: 8, border: "1px solid var(--border)", lineHeight: 1.6 }}>
            <strong>Bootstrap CI</strong> (4 model variants, 1000 samples, seed=42): IoU mean = 0.2123 [0.1558, 0.2661]
            <br /><span style={{ fontSize: 9, color: "var(--text-tertiary)" }}>CIs are wide due to small n. Interpret with caution.</span>
          </div>
        </Card>
        <Card>
          <SectionTitle emoji="B" label="Experiment B: Zero-Shot India Transfer" badge={BADGE_DONE} sub="Australia-pretrained model on India with NO Indian training data" />
          <div style={{ marginBottom: 14 }}><InfoBanner type="warn">Zero-shot transfer: trained on Australian data only, evaluated on Indian fire data without fine-tuning. Transfer gap (Australia IoU minus India ZS IoU) = 0.1602.</InfoBanner></div>
          <ExperimentTable
            caption="Zero-shot India transfer results - MODEL-PREDICTED from actual evaluation"
            rows={[
              { "Region": "Uttarakhand (macro-avg 3 regions)", "IoU": "0.1153", "F1": "0.2067", "Precision": "0.2097", "Recall": "0.2039" },
              { "Region": "Chhattisgarh / Bijapur",            "IoU": "0.1484", "F1": "0.2584", "Precision": "0.2619", "Recall": "0.2549" },
              { "Region": "All India (macro-avg 4 regions)",   "IoU": "0.1236", "F1": "0.2196", "Precision": "0.2228", "Recall": "0.2167" },
            ]}
          />
          <div style={{ marginTop: 10, fontSize: 9, color: "var(--text-tertiary)", fontStyle: "italic" }}>Bootstrap CI (n=4 regions): ZS All India IoU = 0.1236 [0.1093, 0.1390]</div>
        </Card>
        <Card>
          <SectionTitle emoji="C" label="Experiment C: India Fine-Tuning" badge={BADGE_DONE} sub="Fine-tuned on India 2021 data and tested on India 2023 data" />
          <div style={{ marginBottom: 14 }}><InfoBanner type="success">Validation threshold frozen from 2022 India validation set. Strict temporal data separation ensured.</InfoBanner></div>
          <ExperimentTable
            caption="Fine-tuning vs zero-shot results - MODEL-PREDICTED from actual evaluation"
            rows={[
              { "Region": "Uttarakhand (macro-avg)", "FT IoU": "0.1194", "ZS IoU": "0.1153", "Delta IoU": "+0.0041", "Delta %": "+3.54%", "FT F1": "0.2131" },
              { "Region": "Chhattisgarh / Bijapur", "FT IoU": "0.1531", "ZS IoU": "0.1484", "Delta IoU": "+0.0047", "Delta %": "+3.19%", "FT F1": "0.2655" },
              { "Region": "All India (macro-avg)",  "FT IoU": "0.1278", "ZS IoU": "0.1236", "Delta IoU": "+0.0042", "Delta %": "+3.44%", "FT F1": "0.2262" },
            ]}
          />
          <div style={{ marginTop: 10 }}>
            <InfoBanner type="warn">Fine-tuning improvement is modest (+3.4% IoU). Reported honestly. Single year of fine-tuning data (2021) limits temporal diversity.</InfoBanner>
          </div>
          <div style={{ fontSize: 9, color: "var(--text-tertiary)", marginTop: 8, fontStyle: "italic" }}>Bootstrap CI (n=4 regions): FT All India IoU = 0.1278 [0.1104, 0.1452]</div>
        </Card>
        <Card>
          <SectionTitle emoji="D" label="Experiment D: Cross-Region Transfer" badge={BADGE_FUTURE} sub="Train Uttarakhand to Test Chhattisgarh and vice versa" />
          <InfoBanner type="error">
            <strong>NOT IMPLEMENTED:</strong> Cross-region transfer experiment was not executed. This constitutes future work. No results are reported for Experiment D.
          </InfoBanner>
        </Card>
        <Card>
          <SectionTitle emoji="%" label="Baseline Comparisons" sub="AttentionConvLSTM vs baselines on India 2023 test set" />
          <InfoBanner type="warn">
            <strong>Honest disclosure:</strong> Persistence baseline is a strong competitor on 24-hour prediction horizons. AttentionConvLSTM outperforms random baselines but improvement over persistence is modest.
          </InfoBanner>
          <div style={{ marginTop: 12, display: "flex", flexDirection: "column", gap: 5 }}>
            <ResultRow label="Persistence baseline" value="Implemented" sub="Evaluated on India 2023 test set" />
            <ResultRow label="Random Forest baseline" value="Implemented" sub="Evaluated on India 2023 test set" />
            <ResultRow label="CNN baseline" value="Implemented" sub="Evaluated on India 2023 test set" />
            <ResultRow label="LSTM baseline" value="Implemented" sub="Evaluated on India 2023 test set" />
            <ResultRow label="AttentionConvLSTM (best)" value="IoU 0.1278 (FT)" sub="All India macro-avg" highlight />
          </div>
        </Card>
        <Card>
          <SectionTitle emoji="lock" label="Data Integrity and Leakage Checks" />
          <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
            <ResultRow label="Temporal split by year" value="PASS" sub="2021 / 2022 / 2023" />
            <ResultRow label="Train-test overlap" value="PASS" sub="0 gap violations" />
            <ResultRow label="Threshold leakage" value="PASS" sub="Val-frozen threshold" />
            <ResultRow label="Spatial leakage" value="PASS" sub="Disjoint regions" />
            <ResultRow label="Target leakage" value="PASS" />
            <ResultRow label="Normalization leakage" value="NOT VERIFIED" sub="Audit pending" />
            <ResultRow label="Weather leakage" value="NOT APPLICABLE" sub="Weather not a model feature" />
          </div>
        </Card>
        <Card>
          <SectionTitle emoji="sys" label="System Architecture: Research vs Operational" />
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 16 }}>
            <div style={{ padding: "14px 16px", borderRadius: 12, background: "rgba(255,159,10,0.06)", border: "1px solid rgba(255,159,10,0.22)" }}>
              <div style={{ fontSize: 12, fontWeight: 700, color: "#ff9f0a", marginBottom: 10, textTransform: "uppercase" }}>Research Model</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 11, color: "var(--text-secondary)" }}>
                <div>AttentionConvLSTM_L3</div>
                <div>Wildfire spread-risk prediction</div>
                <div>Input: 3-day binary fire masks</div>
                <div>Output: Spread-risk grid cells</div>
                <div>Regions: Uttarakhand, Chhattisgarh</div>
                <div style={{ marginTop: 6, fontSize: 9, color: "var(--text-tertiary)", fontStyle: "italic" }}>Weather / AQI / topography NOT model inputs</div>
              </div>
            </div>
            <div style={{ padding: "14px 16px", borderRadius: 12, background: "rgba(0,95,204,0.06)", border: "1px solid rgba(0,95,204,0.22)" }}>
              <div style={{ fontSize: 12, fontWeight: 700, color: "#005fcc", marginBottom: 10, textTransform: "uppercase" }}>Operational Intelligence</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 11, color: "var(--text-secondary)" }}>
                <div>NASA FIRMS VIIRS real-time detection</div>
                <div>OpenWeather fire-location weather</div>
                <div>OpenWeather AQI pollutant data</div>
                <div>Nominatim reverse geocoding</div>
                <div>OSRM road-based shelter routing</div>
                <div>Forest GIS filter (development approx)</div>
              </div>
            </div>
          </div>
          <InfoBanner type="info">The research model and operational intelligence pipeline are separate subsystems. The model predicts wildfire spread risk from fire history. The operational system provides real-time fire context. They are architecturally independent.</InfoBanner>
        </Card>
        <Card>
          <SectionTitle emoji="!" label="Scientific Limitations and Honest Disclosures" />
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {[
              "Experiment D (cross-region transfer) was NOT executed. Future work.",
              "Small sample sizes (3-4 regions) produce wide bootstrap confidence intervals.",
              "Binary fire mask only: no weather, terrain, or fuel features in the model.",
              "Forest filter is a development approximation: NOT FSI official boundaries.",
              "Shelter data is reference data: NOT from an official emergency registry.",
              "Smoke module is a weather-proxy: NOT a validated atmospheric dispersion model.",
              "OSRM routing provides research estimates: NOT official evacuation instructions.",
              "FIRMS detections are satellite-derived thermal anomalies: not automatically confirmed wildfires.",
              "Fine-tuning on single year per region limits temporal diversity.",
              "Per-region models are not transferable across regions without retraining.",
              "Normalization pipeline has not been explicitly audited for leakage.",
            ].map((text, i) => (
              <div key={i} style={{ display: "flex", gap: 10, fontSize: 11, color: "var(--text-secondary)", lineHeight: 1.5 }}>
                <span style={{ fontSize: 10, fontWeight: 700, color: "var(--ember)", background: "var(--ember-dim)", borderRadius: 4, padding: "1px 6px", flexShrink: 0, minWidth: 20, display: "flex", alignItems: "center", justifyContent: "center" }}>{i + 1}</span>
                {text}
              </div>
            ))}
          </div>
        </Card>
        <div style={{ textAlign: "center", fontSize: 10, color: "var(--text-tertiary)", lineHeight: 1.8 }}>
          All research metrics are from actual training and evaluation runs. No values are fabricated.<br />
          FireSight AI: Final Year Engineering + Research Project | AttentionConvLSTM Wildfire Spread Prediction
        </div>
      </div>
    </div>
  );
}
