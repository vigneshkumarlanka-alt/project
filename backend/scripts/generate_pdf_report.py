"""
FireSight AI -- PDF Research Results Report Generator (Robust Version)
All Unicode chars replaced with ASCII equivalents for fpdf2 compatibility.
Run from backend/ directory:
  python scripts/generate_pdf_report.py
"""
import json
import csv
from pathlib import Path
from datetime import datetime

BACKEND = Path(__file__).resolve().parent.parent
RES = BACKEND / "research_results"
FIGURES = RES / "figures"
TABLES = RES / "tables"


def load_json(p):
    with open(str(p), "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_rows(p):
    with open(str(p), "r", encoding="utf-8") as f:
        return list(csv.reader(f))


def ascii_safe(s):
    """Replace all non-latin-1 characters with ASCII equivalents."""
    return (str(s)
            .replace("\u2014", "--")
            .replace("\u2013", "-")
            .replace("\u2192", "->")
            .replace("\u2190", "<-")
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2248", "~")
            .replace("\u00b0", " deg")
            .replace("\u03b5", "eps")
            .replace("\u0394", "Delta")
            .replace("\u2265", ">=")
            .replace("\u2264", "<=")
            .replace("\u00b1", "+/-")
            .replace("\u00d7", "x")
            .replace("\u00e9", "e")
            )


# Load data
feas = load_json(RES / "dataset" / "research_dataset_feasibility.json")
expA = load_json(RES / "experiments" / "experiment_A" / "experiment_A_metrics.json")
expB = load_json(RES / "experiments" / "experiment_B" / "experiment_B_metrics.json")
expC = load_json(RES / "experiments" / "experiment_C" / "experiment_C_metrics.json")
expD = load_json(RES / "experiments" / "experiment_D" / "experiment_D_metrics.json")
live = load_json(RES / "operational_validation" / "live_pipeline_validation.json")
boot = load_json(RES / "statistical_analysis" / "bootstrap_ci_summary.json")
mconf = load_json(RES / "reproducibility" / "model_configuration.json")

t4 = load_csv_rows(TABLES / "TABLE_IV_dataset_feasibility.csv")
t5 = load_csv_rows(TABLES / "TABLE_V_quantitative_results.csv")
t6 = load_csv_rows(TABLES / "TABLE_VI_zs_vs_ft.csv")
t8 = load_csv_rows(TABLES / "TABLE_VIII_operational_validation.csv")

from fpdf import FPDF, XPos, YPos


class ResearchPDF(FPDF):
    PAGE_W = 210
    PAGE_H = 297
    L_MARGIN = 15
    R_MARGIN = 15
    T_MARGIN = 18
    B_MARGIN = 15

    def header(self):
        self.set_font("Helvetica", "B", 7)
        self.set_text_color(100, 100, 100)
        self.set_xy(self.L_MARGIN, 8)
        self.cell(self.epw, 5, "FireSight AI -- Research Results Package | IEEE Paper Data", align="C")
        self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 7)
        self.set_text_color(150, 150, 150)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        self.cell(self.epw, 5,
                  f"Page {self.page_no()} | Generated {ts} | No values fabricated -- all OBSERVED, DERIVED, or MODEL-PREDICTED",
                  align="C")
        self.set_text_color(0, 0, 0)

    def h1(self, num, title, r=20, g=55, b=115):
        self.set_fill_color(r, g, b)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 11)
        self.cell(self.epw, 8, f"  {num}   {ascii_safe(title)}", fill=True,
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(0, 0, 0)
        self.ln(3)

    def h2(self, title):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(20, 55, 115)
        self.cell(self.epw, 6, ascii_safe(title),
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(0, 0, 0)
        self.set_font("Helvetica", "", 9)
        self.ln(1)

    def para(self, text, size=9):
        self.set_font("Helvetica", "", size)
        self.multi_cell(self.epw, 5, ascii_safe(text))
        self.ln(1)

    def kv(self, key, value):
        self.set_font("Helvetica", "B", 8)
        self.cell(65, 5, ascii_safe(key) + ":", new_x=XPos.RIGHT, new_y=YPos.LAST)
        self.set_font("Helvetica", "", 8)
        self.multi_cell(self.epw - 65, 5, ascii_safe(str(value)))

    def table(self, rows, col_widths=None, hdr_rgb=(20, 55, 115), fs=7.5):
        if not rows:
            return
        n_cols = len(rows[0])
        available = self.epw
        if col_widths is None:
            col_widths = [available / n_cols] * n_cols
        # Make sure widths sum to epw (clip last col)
        total = sum(col_widths[:n_cols])
        if abs(total - available) > 0.5:
            col_widths = [w * available / total for w in col_widths]

        for i, row in enumerate(rows):
            # Page break check
            if self.get_y() > self.h - self.B_MARGIN - 12:
                self.add_page()

            if i == 0:
                self.set_fill_color(*hdr_rgb)
                self.set_text_color(255, 255, 255)
                self.set_font("Helvetica", "B", fs)
            else:
                if i % 2 == 0:
                    self.set_fill_color(243, 247, 255)
                else:
                    self.set_fill_color(255, 255, 255)
                self.set_text_color(0, 0, 0)
                self.set_font("Helvetica", "", fs)

            for j, cell in enumerate(row[:n_cols]):
                w = col_widths[j] if j < len(col_widths) else col_widths[-1]
                txt = ascii_safe(str(cell))
                # Truncate long strings
                max_chars = max(4, int(w / fs * 5.5))
                if len(txt) > max_chars:
                    txt = txt[:max_chars - 2] + ".."
                self.cell(w, 5, txt, border=1, fill=True,
                          new_x=XPos.RIGHT, new_y=YPos.LAST)
            self.ln()

        self.set_fill_color(255, 255, 255)
        self.set_text_color(0, 0, 0)
        self.ln(2)

    def fig(self, img_path, caption, w_pct=0.85):
        img = Path(img_path)
        if not img.exists():
            self.para(f"[Figure not found: {img.name}]")
            return
        w = self.epw * w_pct
        if self.get_y() > self.h - self.B_MARGIN - 80:
            self.add_page()
        x = self.L_MARGIN + (self.epw - w) / 2
        self.image(str(img), x=x, w=w)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(80, 80, 80)
        self.multi_cell(self.epw, 4, ascii_safe(caption), align="C")
        self.set_text_color(0, 0, 0)
        self.ln(4)

    def status_row(self, component, status):
        COLORS = {
            "PASS": (0, 130, 0),
            "NOT IMPLEMENTED": (160, 80, 0),
            "NOT VERIFIED": (100, 100, 0),
            "CONFIGURED": (0, 80, 160),
            "FAIL": (170, 0, 0),
        }
        self.set_font("Helvetica", "", 8)
        self.cell(100, 5, ascii_safe(component), border=1, new_x=XPos.RIGHT, new_y=YPos.LAST)
        color = (0, 0, 0)
        for k, v in COLORS.items():
            if k in status:
                color = v
                break
        self.set_text_color(*color)
        self.set_font("Helvetica", "B", 8)
        self.cell(self.epw - 100, 5, ascii_safe(status), border=1,
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(0, 0, 0)

    def divider(self):
        self.set_draw_color(180, 180, 200)
        self.line(self.L_MARGIN, self.get_y(), self.L_MARGIN + self.epw, self.get_y())
        self.set_draw_color(0, 0, 0)
        self.ln(3)


# ===========================================================================
# BUILD PDF
# ===========================================================================
pdf = ResearchPDF(orientation="P", unit="mm", format="A4")
pdf.set_auto_page_break(auto=True, margin=pdf.B_MARGIN)
pdf.set_margins(pdf.L_MARGIN, pdf.T_MARGIN, pdf.R_MARGIN)
pdf.set_title("FireSight AI Research Results Package")
pdf.set_author("FireSight AI")

# ── COVER ──────────────────────────────────────────────────────────────────────
pdf.add_page()
pdf.set_y(30)
pdf.set_fill_color(20, 55, 115)
pdf.rect(pdf.L_MARGIN, pdf.get_y(), pdf.epw, 2, "F")
pdf.ln(8)
pdf.set_font("Helvetica", "B", 22)
pdf.set_text_color(20, 55, 115)
pdf.cell(pdf.epw, 12, "FireSight AI", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.set_font("Helvetica", "B", 13)
pdf.cell(pdf.epw, 8, "Research Results & IEEE Paper Data Package", align="C",
         new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.ln(3)
pdf.set_font("Helvetica", "", 10)
pdf.set_text_color(70, 70, 70)
pdf.cell(pdf.epw, 6, "Cross-Region Domain Adaptation for Wildfire-Spread Prediction", align="C",
         new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.cell(pdf.epw, 6, "and Community-Level Disaster Intelligence in India", align="C",
         new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.ln(6)
pdf.set_fill_color(20, 55, 115)
pdf.rect(pdf.L_MARGIN, pdf.get_y(), pdf.epw, 1, "F")
pdf.ln(8)

# Key metrics row
metrics = [
    ("Total Detections", "47,879"),
    ("Fire Clusters", "8,477"),
    ("3-day Sequences", "793"),
    ("Best IoU (Australia)", "0.2838"),
    ("ZS India IoU", "0.1236"),
    ("FT India IoU", "0.1278"),
]
pdf.set_text_color(0, 0, 0)
box_w = pdf.epw / len(metrics)
for label, val in metrics:
    pdf.set_fill_color(20, 55, 115)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 7)
    pdf.cell(box_w, 5, label, fill=True, align="C", new_x=XPos.RIGHT, new_y=YPos.LAST)
pdf.ln()
for label, val in metrics:
    pdf.set_fill_color(235, 242, 255)
    pdf.set_text_color(20, 55, 115)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(box_w, 7, val, fill=True, align="C", new_x=XPos.RIGHT, new_y=YPos.LAST)
pdf.ln()
for label, val in metrics[:3]:
    pdf.set_fill_color(255, 255, 255)
    pdf.set_text_color(80, 80, 80)
    pdf.set_font("Helvetica", "I", 6.5)
    pdf.cell(box_w, 4, "OBSERVED", align="C", new_x=XPos.RIGHT, new_y=YPos.LAST)
for label, val in metrics[3:]:
    pdf.set_fill_color(255, 255, 255)
    pdf.set_text_color(80, 80, 80)
    pdf.set_font("Helvetica", "I", 6.5)
    pdf.cell(box_w, 4, "MODEL-PREDICTED", align="C", new_x=XPos.RIGHT, new_y=YPos.LAST)
pdf.ln()
pdf.set_text_color(0, 0, 0)

pdf.ln(8)
pdf.set_fill_color(240, 255, 240)
pdf.rect(pdf.L_MARGIN, pdf.get_y(), pdf.epw, 28, "F")
pdf.set_font("Helvetica", "B", 9)
pdf.set_text_color(0, 100, 0)
pdf.cell(pdf.epw, 6, "SCIENTIFIC INTEGRITY STATEMENT", align="C",
         new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.set_font("Helvetica", "", 8)
pdf.set_text_color(30, 30, 30)
pdf.multi_cell(pdf.epw, 5,
               "All values in this report are OBSERVED (read from actual data/logs/APIs), "
               "DERIVED (mathematically computed from observed values, formula documented), "
               "or MODEL-PREDICTED (output of trained model, checkpoint verified).\n"
               "No values are fabricated, estimated, randomized, or invented.\n"
               "NOT AVAILABLE / NOT IMPLEMENTED / NOT VERIFIED are used where data is absent.",
               align="C")
pdf.set_text_color(0, 0, 0)
pdf.ln(8)
pdf.set_font("Helvetica", "", 8)
pdf.set_text_color(120, 120, 120)
pdf.cell(pdf.epw, 5, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", align="C",
         new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.cell(pdf.epw, 5, "Source: backend/experiments/ | backend/data/feasibility/ | backend/scripts/validation_report.txt",
         align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.set_text_color(0, 0, 0)

# ── TABLE OF CONTENTS ──────────────────────────────────────────────────────────
pdf.add_page()
pdf.h1("", "TABLE OF CONTENTS")
toc = [
    ("1", "Status Matrix", "3"),
    ("2", "Executive Summary", "3"),
    ("3", "Dataset Feasibility (TABLE IV)", "4"),
    ("4", "Model Configuration (TABLE II)", "5"),
    ("5", "Experiment A -- International Baseline (Australia)", "6"),
    ("6", "Experiment B -- Zero-Shot India Transfer", "7"),
    ("7", "Experiment C -- India Fine-Tuning", "8"),
    ("8", "Experiment D -- Cross-Region Transfer (NOT IMPLEMENTED)", "9"),
    ("9", "Publication Figures (Figs 1-10)", "10"),
    ("10", "Live Pipeline Validation (TABLE III)", "16"),
    ("11", "Statistical Analysis -- Bootstrap CI", "17"),
    ("12", "Baselines Comparison", "18"),
    ("13", "Paper Discrepancies -- Required Corrections", "18"),
    ("14", "Paper Update Values (Key Metrics)", "19"),
    ("15", "Data Leakage Audit", "20"),
    ("16", "Reproducibility", "21"),
    ("17", "Limitations", "22"),
    ("18", "Values Not Verified / Not Available", "22"),
    ("19", "Output File Manifest", "23"),
    ("20", "Final Execution Report", "24"),
]
for num, title, page in toc:
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(8, 6, f"{num}.", new_x=XPos.RIGHT, new_y=YPos.LAST)
    pdf.cell(pdf.epw - 28, 6, ascii_safe(title), new_x=XPos.RIGHT, new_y=YPos.LAST)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(20, 6, f"p.{page}", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(200, 200, 200)
    pdf.line(pdf.L_MARGIN + 8, pdf.get_y() - 1, pdf.L_MARGIN + pdf.epw - 20, pdf.get_y() - 1)
    pdf.set_draw_color(0, 0, 0)

# ── SECTION 1: STATUS MATRIX ────────────────────────────────────────────────────
pdf.add_page()
pdf.h1("1", "STATUS MATRIX")

statuses = [
    ("FIRMS live data", "PASS"),
    ("Forest filtering", "PASS (development_approximation -- NOT FSI official)"),
    ("Historical dataset (India)", "PASS -- 47,879 detections, 2021-2023"),
    ("Dataset feasibility audit", "PASS"),
    ("ConvLSTM training (checkpoints)", "PASS -- all 4 model checkpoints present"),
    ("Experiment A (Australia baseline)", "PASS -- IoU=0.2838"),
    ("Experiment B (Zero-shot India)", "PASS -- IoU=0.1236 All India"),
    ("Experiment C (India fine-tuning)", "PASS -- IoU=0.1278 All India (+3.4% over ZS)"),
    ("Experiment D (Cross-region transfer)", "NOT IMPLEMENTED -- future work"),
    ("Bootstrap CI", "PASS -- 1000 samples, seed=42"),
    ("CNN baseline", "PASS (India 2023 test -- different domain from ConvLSTM)"),
    ("LSTM baseline", "PASS (India 2023 test -- different domain from ConvLSTM)"),
    ("Persistence baseline", "PASS"),
    ("Random Forest baseline", "PASS"),
    ("Weather live validation", "NOT VERIFIED (key configured; live test not re-run)"),
    ("Village validation (Nominatim)", "PASS -- live geocoding confirmed"),
    ("Smoke validation", "NOT VERIFIED (weather proxy only -- not atmospheric model)"),
    ("Risk validation (formula)", "PASS -- rule-based formula extracted from code"),
    ("Shelter validation", "PASS (reference/demo data -- NOT official emergency registry)"),
    ("OSRM routing", "NOT VERIFIED (architecture verified; live call not re-tested)"),
    ("Data leakage audit", "PASS (normalization pipeline NOT VERIFIED)"),
    ("Reproducibility", "PASS -- seed=42, year-split, checkpoints documented"),
]
for comp, stat in statuses:
    pdf.status_row(comp, stat)

# ── SECTION 2: EXECUTIVE SUMMARY ────────────────────────────────────────────────
pdf.add_page()
pdf.h1("2", "EXECUTIVE SUMMARY")

pdf.para(
    "This document is the complete, evidence-based research results package for the FireSight AI IEEE paper. "
    "It replaces all TBD/pending sections with verified, traceable values.\n\n"
    "The package was generated by reading actual experiment result JSON files, feasibility audit CSVs, "
    "and live validation reports. Every numerical claim is traceable to a source file."
)

findings = [
    ("Dataset scope (India)", "47,879 VIIRS detections | 8,477 fire clusters | 793 usable 3d sequences | 2021-2023"),
    ("International baseline (Exp A)", "AttentionConvLSTM_L3: IoU=0.2838, F1=0.4421 on Australia test set"),
    ("Zero-shot India (Exp B)", "Australia-pretrained model achieves IoU=0.1236 (All India macro-avg)"),
    ("Fine-tuned India (Exp C)", "Region-specific fine-tuning achieves IoU=0.1278 All India (+3.4% over ZS)"),
    ("Cross-region transfer (Exp D)", "NOT IMPLEMENTED -- constitutes future work"),
    ("Live pipeline (2026-09-15)", "39 raw FIRMS -> 17 forest-qualified -> 10 grouped hotspot events"),
    ("Data leakage", "PASS -- temporal split 2021/2022/2023, zero gap violations"),
    ("Forest filter", "development_approximation (27 polygons, +/-5-15km accuracy -- NOT FSI official)"),
    ("Shelters", "Reference/demo data -- NOT official emergency shelter registry"),
    ("Smoke module", "Weather-based proxy -- NOT validated atmospheric dispersion model"),
]
pdf.h2("Key Findings")
for label, val in findings:
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(60, 5, ascii_safe(label) + ":", new_x=XPos.RIGHT, new_y=YPos.LAST)
    pdf.set_font("Helvetica", "", 8)
    pdf.multi_cell(pdf.epw - 60, 5, ascii_safe(val))

# ── SECTION 3: DATASET FEASIBILITY ─────────────────────────────────────────────
pdf.add_page()
pdf.h1("3", "DATASET FEASIBILITY (TABLE IV)")

pdf.para(
    "Audit period: 2021-01-01 to 2023-12-31 | Source: NASA FIRMS VIIRS_SNPP_SP\n"
    "Clustering: DBSCAN eps=5 km / 2 days, min_samples=1\n"
    "Data split: Train=2021, Val=2022, Test=2023 | Result type: OBSERVED"
)

pdf.h2("TABLE IV -- Dataset Feasibility (OBSERVED)")
t4_clean = [[ascii_safe(c) for c in row] for row in t4]
pdf.table(t4_clean, col_widths=[80, 50, 50], fs=7.5)

pdf.h2("Per-Region Breakdown (OBSERVED)")
pr = feas["per_region"]
uk = feas["uttarakhand_aggregate"]
cg = feas["chhattisgarh_aggregate"]
pr_rows = [
    ["Region", "State", "Detections", "Clusters", "Seqs-3d", "Seqs-5d", "% Zero Days"],
    ["Nainital", "Uttarakhand", str(pr["Nainital"]["total_detections"]), str(pr["Nainital"]["n_events"]),
     str(pr["Nainital"]["usable_sequences_3d"]), str(pr["Nainital"]["usable_sequences_5d"]),
     str(pr["Nainital"]["pct_zero_detection_days"]) + "%"],
    ["Almora", "Uttarakhand", str(pr["Almora"]["total_detections"]), str(pr["Almora"]["n_events"]),
     str(pr["Almora"]["usable_sequences_3d"]), str(pr["Almora"]["usable_sequences_5d"]),
     str(pr["Almora"]["pct_zero_detection_days"]) + "%"],
    ["Champawat", "Uttarakhand", str(pr["Champawat"]["total_detections"]), str(pr["Champawat"]["n_events"]),
     str(pr["Champawat"]["usable_sequences_3d"]), str(pr["Champawat"]["usable_sequences_5d"]),
     str(pr["Champawat"]["pct_zero_detection_days"]) + "%"],
    ["TOTAL UK", "--", str(uk["total_detections"]), str(uk["n_events"]),
     str(uk["usable_sequences_3d"]), str(uk["usable_sequences_5d"]), "--"],
    ["Bijapur", "Chhattisgarh", str(pr["Bijapur"]["total_detections"]), str(pr["Bijapur"]["n_events"]),
     str(pr["Bijapur"]["usable_sequences_3d"]), str(pr["Bijapur"]["usable_sequences_5d"]),
     str(pr["Bijapur"]["pct_zero_detection_days"]) + "%"],
]
pdf.table(pr_rows, col_widths=[28, 28, 22, 22, 22, 22, 36], fs=7.5)

pdf.fig(FIGURES / "fig9_event_duration_distribution.png",
        "Fig. 9 -- Fire Event Duration by Region (OBSERVED -- FIRMS VIIRS_SNPP_SP 2021-2023)", w_pct=0.9)

pdf.fig(FIGURES / "fig10_usable_sequences.png",
        "Fig. 10 -- Usable Sequences by Region (OBSERVED)", w_pct=0.9)

# ── SECTION 4: MODEL CONFIGURATION ────────────────────────────────────────────
pdf.add_page()
pdf.h1("4", "MODEL CONFIGURATION (TABLE II)")

pdf.para(
    "Production model: AttentionConvLSTM_L3 | Parameters: 70,546 | Seq len: 3 | Input: binary fire mask (0/1)\n"
    "Source: backend/models/convlstm/attention_convlstm.py + all_experiments_results.json\n"
    "Result type: OBSERVED"
)

cfg_rows = [
    ["Parameter", "Pretraining (Stage 3 -- Australia)", "Fine-Tuning (Stage 5 -- India)"],
    ["Learning rate", "0.0005", "5e-05 (10x lower)"],
    ["Batch size", "8", "8"],
    ["Optimizer", "Adam", "Adam"],
    ["Scheduler", "CosineAnnealingLR", "CosineAnnealingLR"],
    ["Max epochs", "50", "30"],
    ["Patience", "7", "7"],
    ["Loss", "BCEWithLogitsLoss", "BCEWithLogitsLoss"],
    ["pos_weight cap", "200.0", "200.0"],
    ["Gradient clip", "--", "max_norm=1.0"],
    ["Seed", "42", "42"],
    ["Device", "CPU", "MPS (Apple Silicon)"],
    ["Best epoch (best model)", "7 / 14", "per-region (15-28 / 22-30)"],
    ["Training time (best model)", "1753.4s", "per-region (180-256s each)"],
    ["Training data", "Australia NSW Black Summer", "India TRAIN 2021 (per region)"],
    ["Hidden channels", "[32, 16]", "[32, 16] (unchanged)"],
    ["Kernel size", "3x3", "3x3 (unchanged)"],
    ["Dropout", "0.1", "0.1 (unchanged)"],
    ["Fine-tune scope", "--", "All layers unfrozen"],
    ["Threshold source", "Val set (PR-AUC criterion)", "India VAL 2022 (frozen at best epoch)"],
]
pdf.table(cfg_rows, col_widths=[50, 65, 65], fs=7.5)

pdf.h2("Region Grids (OBSERVED from training configs)")
grid_rows = [
    ["Region", "State", "Approx Bbox (deg)", "Grid Shape", "Resolution"],
    ["Nainital", "Uttarakhand", "W=79.0 S=29.0 E=80.0 N=30.0", "60 x 110", "~0.01 deg/px (~1.1km)"],
    ["Almora", "Uttarakhand", "W=79.3 S=29.4 E=80.3 N=30.4", "61 x 100", "~0.01 deg/px (~1.1km)"],
    ["Champawat", "Uttarakhand", "W=79.9 S=29.2 E=80.6 N=30.1", "90 x 71", "~0.01 deg/px (~1.1km)"],
    ["Bijapur", "Chhattisgarh", "W=80.7 S=18.5 E=81.5 N=19.8", "131 x 80", "~0.01 deg/px (~1.1km)"],
]
pdf.table(grid_rows, col_widths=[22, 24, 58, 22, 54], fs=7.5)

# ── SECTION 5: EXPERIMENT A ────────────────────────────────────────────────────
pdf.add_page()
pdf.h1("5", "EXPERIMENT A -- International Baseline (Australia)")

pdf.para(
    "All 4 ConvLSTM variants trained on Australia NSW Black Summer 2019-2020 (VIIRS_SNPP_SP).\n"
    "Test set: Australian held-out sequences. Result type: MODEL-PREDICTED\n"
    "Source: backend/experiments/convlstm/all_experiments_results.json"
)

expA_table = load_csv_rows(RES / "experiments" / "experiment_A" / "experiment_A_results.csv")
pdf.h2("All 4 Models -- Australia Test Set (MODEL-PREDICTED)")
expA_clean = [[ascii_safe(c) for c in row] for row in expA_table[:5]]
pdf.table(expA_clean, col_widths=[38, 14, 14, 14, 14, 14, 14, 14, 24, 16, 14], fs=7)

pdf.h2("Best Model: AttentionConvLSTM_L3")
best_A = [
    ["Metric", "Value", "Type"],
    ["IoU", f"{expA['iou']:.4f}", "MODEL-PREDICTED"],
    ["F1-score", f"{expA['f1']:.4f}", "MODEL-PREDICTED"],
    ["Precision", f"{expA['precision']:.4f}", "MODEL-PREDICTED"],
    ["Recall", f"{expA['recall']:.4f}", "MODEL-PREDICTED"],
    ["ROC-AUC", f"{expA['roc_auc']:.4f}", "MODEL-PREDICTED"],
    ["PR-AUC", f"{expA['pr_auc']:.4f}", "MODEL-PREDICTED"],
    ["n_total_test (pixels)", f"{expA['n_total_test']:,}", "OBSERVED"],
    ["n_positives_test", str(expA["n_positives_test"]), "OBSERVED"],
    ["n_negatives_test", f"{expA['n_negatives_test']:,}", "OBSERVED"],
    ["Bootstrap CI IoU (across 4 models)",
     f"[{expA['bootstrap_ci_iou']['ci_lower']:.4f}, {expA['bootstrap_ci_iou']['ci_upper']:.4f}]",
     "DERIVED (n=4)"],
]
pdf.table(best_A, col_widths=[90, 60, 30], fs=8)
pdf.para("Note: Bootstrap CI across 4 model variants (n=4). Wide CI expected due to small sample size.")

# ── SECTION 6: EXPERIMENT B ────────────────────────────────────────────────────
pdf.add_page()
pdf.h1("6", "EXPERIMENT B -- Zero-Shot India Transfer")

pdf.para(
    "Australia-pretrained AttentionConvLSTM_L3 applied to India WITHOUT any Indian training data.\n"
    "Threshold frozen from Australia training (threshold~0.977 for L3 model).\n"
    "India TEST 2023 used for evaluation. Result type: MODEL-PREDICTED\n"
    "Source: backend/experiments/convlstm/zero_shot_india/stage4_zero_shot_results.json"
)

zs_B_rows = load_csv_rows(RES / "experiments" / "experiment_B" / "experiment_B_results.csv")
pdf.h2("Zero-Shot Results -- AttentionConvLSTM_L3 (MODEL-PREDICTED)")
zs_clean = [[ascii_safe(c) for c in row] for row in zs_B_rows[:8]]
pdf.table(zs_clean, col_widths=[42, 32, 18, 18, 22, 22, 14, 12], fs=7.5)

pdf.h2("Best Model Summary (AttentionConvLSTM_L3)")
zs_summary = [
    ["Region Group", "IoU", "F1", "Result Type"],
    ["Uttarakhand (macro, 3 regions)", f"{expB['uttarakhand_iou']:.4f}", f"{expB['uttarakhand_f1']:.4f}", "MODEL-PREDICTED"],
    ["Chhattisgarh / Bijapur", f"{expB['chhattisgarh_iou']:.4f}", f"{expB['chhattisgarh_f1']:.4f}", "MODEL-PREDICTED"],
    ["All India (macro, 4 regions)", f"{expB['all_india_iou']:.4f}", f"{expB['all_india_f1']:.4f}", "MODEL-PREDICTED"],
]
pdf.table(zs_summary, col_widths=[70, 28, 28, 54], fs=8)

gap = round(expA["iou"] - expB["all_india_iou"], 4)
pdf.para(
    f"Transfer gap (Australia IoU - India ZS IoU): {gap} (DERIVED)\n"
    f"Bootstrap CI All India IoU (n=4 regions): "
    f"[{boot['zero_shot']['bootstrap_ci_all_regions']['ci_lower']:.4f}, "
    f"{boot['zero_shot']['bootstrap_ci_all_regions']['ci_upper']:.4f}]\n"
    "WARNING: Wide CI due to n=4 -- interpret with caution."
)

# ── SECTION 7: EXPERIMENT C ────────────────────────────────────────────────────
pdf.add_page()
pdf.h1("7", "EXPERIMENT C -- India Region-Specific Fine-Tuning")

pdf.para(
    "AttentionConvLSTM_L3 fine-tuned per-region on India TRAIN 2021.\n"
    "VAL 2022: threshold selection only (frozen at best epoch -- PRIMARY threshold).\n"
    "India TEST 2023: used ONCE for final evaluation -- NEVER used for training or threshold selection.\n"
    "Result type: MODEL-PREDICTED\n"
    "Source: backend/experiments/convlstm/india_finetuning/stage5_india_finetuning_results.json"
)

pdf.h2("Fine-Tuning Results Per Region -- PRIMARY threshold (MODEL-PREDICTED)")
ft_rows = load_csv_rows(RES / "experiments" / "experiment_C" / "experiment_C_results.csv")
ft_clean = [[ascii_safe(c) for c in row] for row in ft_rows]
pdf.table(ft_clean, col_widths=[22, 18, 18, 18, 18, 18, 18, 22, 28], fs=7)

pdf.h2("TABLE VI -- Zero-Shot vs Fine-Tuned Comparison")
t6_clean = [[ascii_safe(c) for c in row] for row in t6]
pdf.table(t6_clean, col_widths=[36, 16, 16, 18, 18, 16, 16, 18, 26], fs=7.5)

pdf.h2("Aggregate IoU Improvement (DERIVED from MODEL-PREDICTED)")
agg_rows = [
    ["Region Group", "ZS IoU", "FT IoU", "Delta IoU (abs)", "Delta IoU (%)", "FT F1"],
    ["Uttarakhand (macro)", f"{expC['all_india_zs_iou']:.4f}", f"{expC['all_india_ft_iou']:.4f}",
     f"+{expC['all_india_iou_gain_abs']:.4f}", f"+{expC['all_india_iou_gain_pct']}%",
     f"{boot['fine_tuned']['bootstrap_ci_UK_regions']['mean']:.4f}"],
    ["All India (macro)", f"{expC['all_india_zs_iou']:.4f}", f"{expC['all_india_ft_iou']:.4f}",
     f"+{expC['all_india_iou_gain_abs']:.4f}", f"+{expC['all_india_iou_gain_pct']}%",
     "--"],
]
pdf.table(agg_rows, col_widths=[40, 22, 22, 28, 28, 40], fs=8)

pdf.para(
    f"Bootstrap CI FT All India IoU (n=4 regions): "
    f"[{boot['fine_tuned']['bootstrap_ci_all_regions']['ci_lower']:.4f}, "
    f"{boot['fine_tuned']['bootstrap_ci_all_regions']['ci_upper']:.4f}]\n"
    "Note: Wide CI due to small n. Trend is consistently positive across all regions."
)

# ── SECTION 8: EXPERIMENT D ────────────────────────────────────────────────────
pdf.add_page()
pdf.h1("8", "EXPERIMENT D -- Cross-Region Transfer", r=150, g=50, b=20)

pdf.set_fill_color(255, 240, 220)
y0 = pdf.get_y()
pdf.rect(pdf.L_MARGIN, y0, pdf.epw, 18, "F")
pdf.set_font("Helvetica", "B", 11)
pdf.set_text_color(150, 50, 0)
pdf.cell(pdf.epw, 7, "  STATUS: NOT IMPLEMENTED", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.set_font("Helvetica", "", 8.5)
pdf.set_text_color(50, 30, 0)
pdf.multi_cell(pdf.epw, 5,
               "  Experiment D (Train UK -> Test CG and Train CG -> Test UK) was NOT executed in this study.\n"
               "  No D1 or D2 IoU values exist. This constitutes future work.")
pdf.set_text_color(0, 0, 0)
pdf.ln(5)

pdf.para(
    "Cross-region transfer requires a separate training pipeline where:\n"
    "  D1: Model fine-tuned on Uttarakhand (2021), evaluated on Chhattisgarh/Bijapur (2023)\n"
    "  D2: Model fine-tuned on Chhattisgarh/Bijapur (2021), evaluated on Uttarakhand (2023)\n\n"
    "The paper MUST NOT publish D1/D2 IoU values as none exist."
)

pdf.h2("Cross-Region Matrix")
matrix = [
    ["", "TEST: Uttarakhand", "TEST: Chhattisgarh/Bijapur"],
    ["TRAIN: Uttarakhand", "-- (in-domain)", "D1: NOT IMPLEMENTED"],
    ["TRAIN: Chhattisgarh/Bijapur", "D2: NOT IMPLEMENTED", "-- (in-domain)"],
]
pdf.table(matrix, col_widths=[55, 65, 60], fs=8)

pdf.h2("Proxy Evidence -- Zero-Shot Cross-Domain (not true cross-region)")
proxy_rows = [
    ["Direction", "Train", "Test", "IoU", "F1", "Status"],
    ["Proxy", "Australia (ZS)", "Uttarakhand", f"{expB['uttarakhand_iou']:.4f}", f"{expB['uttarakhand_f1']:.4f}", "ZS -- NOT true cross-region"],
    ["Proxy", "Australia (ZS)", "Chhattisgarh/Bijapur", f"{expB['chhattisgarh_iou']:.4f}", f"{expB['chhattisgarh_f1']:.4f}", "ZS -- NOT true cross-region"],
    ["D1", "Uttarakhand", "Chhattisgarh", "NOT IMPLEMENTED", "NOT IMPLEMENTED", "NOT IMPLEMENTED"],
    ["D2", "Chhattisgarh", "Uttarakhand", "NOT IMPLEMENTED", "NOT IMPLEMENTED", "NOT IMPLEMENTED"],
]
pdf.table(proxy_rows, col_widths=[18, 28, 30, 22, 18, 64], fs=7.5)

pdf.h2("Recommended Paper Statement")
pdf.set_fill_color(235, 255, 235)
y0 = pdf.get_y()
pdf.rect(pdf.L_MARGIN, y0, pdf.epw, 22, "F")
pdf.set_font("Helvetica", "I", 8.5)
pdf.set_text_color(20, 80, 20)
pdf.multi_cell(pdf.epw, 5,
               '  "Experiment D -- cross-region transfer experiments (training on Uttarakhand and evaluating '
               "on Chhattisgarh/Bijapur, and vice versa) -- constitutes future work and was not executed "
               "in the current study period. The cross-domain transfer characteristics are partially "
               "evidenced by the zero-shot Australia-to-India results (Experiment B), which demonstrate "
               'transferability across significantly different fire ecologies."')
pdf.set_text_color(0, 0, 0)

# ── SECTION 9: FIGURES ─────────────────────────────────────────────────────────
pdf.add_page()
pdf.h1("9", "PUBLICATION FIGURES (300 DPI PNG + PDF)")

pdf.para(
    "All figures generated at 300 DPI in PNG and PDF format.\n"
    "IEEE single-column width: 3.5 inches. Double-column: 7.0 inches.\n"
    "Source data labeled on each figure. No fabricated values used."
)

pdf.fig(FIGURES / "fig1_firms_pipeline_funnel.png",
        "Fig. 1 -- FIRMS Detection Processing Pipeline (OBSERVED -- live validation 2026-09-15; "
        "n=39 raw; Forest filter: development_approximation NOT FSI official)", w_pct=0.65)

pdf.fig(FIGURES / "fig2_forest_vs_nonforest.png",
        "Fig. 2 -- Forest vs Non-Forest FIRMS Detections (OBSERVED; N=28 North India; "
        "development_approximation filter -- NOT FSI official boundaries)", w_pct=0.6)

pdf.add_page()
pdf.fig(FIGURES / "fig3_raw_vs_grouped.png",
        "Fig. 3 -- Raw Forest-Qualified Detections vs Grouped Fire Events (OBSERVED; "
        "DBSCAN eps=5km/2d; 41.2% reduction from 17 to 10 events)", w_pct=0.6)

pdf.add_page()
pdf.fig(FIGURES / "fig4_iou_comparison_ABC.png",
        "Fig. 4 -- Experiment A-C IoU Comparison (MODEL-PREDICTED; All 4 ConvLSTM variants; "
        "AttCLSTM = AttentionConvLSTM; seed=42)", w_pct=0.92)

pdf.add_page()
pdf.fig(FIGURES / "fig5_precision_recall_f1.png",
        "Fig. 5 -- Precision / Recall / F1: Zero-Shot vs Fine-Tuned by Region (MODEL-PREDICTED; "
        "AttentionConvLSTM_L3; India TEST 2023)", w_pct=0.92)

pdf.add_page()
pdf.fig(FIGURES / "fig6_zs_vs_ft.png",
        "Fig. 6 -- Zero-Shot vs Fine-Tuned IoU by Region (MODEL-PREDICTED; "
        "ZS=Exp B, FT=Exp C; PRIMARY threshold used)", w_pct=0.88)

pdf.add_page()
pdf.fig(FIGURES / "fig7_cross_region_heatmap.png",
        "Fig. 7 -- Cross-Region Transfer Heatmap (Experiment D -- NOT IMPLEMENTED; "
        "placeholder only -- no actual results)", w_pct=0.55)

pdf.add_page()
pdf.fig(FIGURES / "fig8_bootstrap_ci.png",
        "Fig. 8 -- IoU Point Estimates by Region with Bootstrap CI Notes (DERIVED from MODEL-PREDICTED; "
        "1000 bootstrap samples, seed=42; Small n -> wide CIs)", w_pct=0.88)

# ── SECTION 10: LIVE PIPELINE ──────────────────────────────────────────────────
pdf.add_page()
pdf.h1("10", "LIVE PIPELINE VALIDATION (TABLE III)")

pdf.para(
    f"Validation run: {live['validation_report_generated']}\n"
    "Source: backend/scripts/validation_report.txt | Result type: OBSERVED\n"
    "Forest filter source: development_approximation (27 polygons, +/-5-15km accuracy)"
)

pipeline_rows = [
    ["Stage", "Count", "% of Previous", "Type", "Notes"],
    ["Raw FIRMS detections", "39", "--", "OBSERVED", "Live API call (3.2s)"],
    ["Inside India", "39", "100.0%", "OBSERVED", "Boundary check"],
    ["Inside North India bbox", "28", "71.8%", "OBSERVED", "Bbox filter"],
    ["Forest-qualified", "17", "60.7%", "OBSERVED", "development_approximation"],
    ["Non-forest rejected", "11", "39.3%", "OBSERVED", "development_approximation"],
    ["Grouped hotspots", "10", "41.2% reduction", "OBSERVED", "DBSCAN eps=5km/2d"],
]
pdf.table(pipeline_rows, col_widths=[40, 18, 25, 22, 75], fs=8)

pdf.h2("TABLE VIII -- Operational Intelligence Validation")
t8_clean = [[ascii_safe(c) for c in row] for row in t8]
pdf.table(t8_clean, col_widths=[30, 30, 32, 88], fs=7)

pdf.fig(FIGURES / "fig1_firms_pipeline_funnel.png",
        "Fig. 1 (repeated for context) -- FIRMS Detection Processing Pipeline", w_pct=0.65)

# ── SECTION 11: STATISTICAL ANALYSIS ──────────────────────────────────────────
pdf.add_page()
pdf.h1("11", "STATISTICAL ANALYSIS -- Bootstrap Confidence Intervals")

pdf.para(
    "Method: Percentile bootstrap -- 1000 samples with replacement from per-region IoU values.\n"
    "95% CI: 2.5th to 97.5th percentile of bootstrap distribution.\n"
    "Seed: 42 (fixed for reproducibility). Result type: DERIVED from MODEL-PREDICTED outputs.\n\n"
    "CAVEAT: Small n (3-4 regions per group) produces very wide CIs. "
    "These reflect true uncertainty at this sample size -- they must not be ignored."
)

ci_rows = [
    ["Experiment", "Group", "n", "Mean IoU", "CI Lower", "CI Upper", "Std Dev"],
    ["B (ZS)", "Uttarakhand", "3",
     f"{boot['zero_shot']['bootstrap_ci_UK_regions']['mean']:.4f}",
     f"{boot['zero_shot']['bootstrap_ci_UK_regions']['ci_lower']:.4f}",
     f"{boot['zero_shot']['bootstrap_ci_UK_regions']['ci_upper']:.4f}",
     f"{boot['zero_shot']['bootstrap_ci_UK_regions']['std']:.4f}"],
    ["B (ZS)", "All India", "4",
     f"{boot['zero_shot']['bootstrap_ci_all_regions']['mean']:.4f}",
     f"{boot['zero_shot']['bootstrap_ci_all_regions']['ci_lower']:.4f}",
     f"{boot['zero_shot']['bootstrap_ci_all_regions']['ci_upper']:.4f}",
     f"{boot['zero_shot']['bootstrap_ci_all_regions']['std']:.4f}"],
    ["C (FT)", "Uttarakhand", "3",
     f"{boot['fine_tuned']['bootstrap_ci_UK_regions']['mean']:.4f}",
     f"{boot['fine_tuned']['bootstrap_ci_UK_regions']['ci_lower']:.4f}",
     f"{boot['fine_tuned']['bootstrap_ci_UK_regions']['ci_upper']:.4f}",
     f"{boot['fine_tuned']['bootstrap_ci_UK_regions']['std']:.4f}"],
    ["C (FT)", "All India", "4",
     f"{boot['fine_tuned']['bootstrap_ci_all_regions']['mean']:.4f}",
     f"{boot['fine_tuned']['bootstrap_ci_all_regions']['ci_lower']:.4f}",
     f"{boot['fine_tuned']['bootstrap_ci_all_regions']['ci_upper']:.4f}",
     f"{boot['fine_tuned']['bootstrap_ci_all_regions']['std']:.4f}"],
    ["A (Aus)", "4 models", "4",
     f"{expA['bootstrap_ci_iou']['mean']:.4f}",
     f"{expA['bootstrap_ci_iou']['ci_lower']:.4f}",
     f"{expA['bootstrap_ci_iou']['ci_upper']:.4f}",
     f"{expA['bootstrap_ci_iou']['std']:.4f}"],
]
pdf.table(ci_rows, col_widths=[22, 28, 10, 22, 22, 22, 54], fs=8)

# ── SECTION 12: BASELINES ──────────────────────────────────────────────────────
pdf.add_page()
pdf.h1("12", "BASELINES COMPARISON")

pdf.para(
    "DOMAIN CAVEAT: CNN/LSTM/RF/Persistence baseline models trained and evaluated on India regions "
    "(2021 train, 2023 test). ConvLSTM/AttentionConvLSTM trained on Australia then transferred to India.\n"
    "Direct comparison is INAPPROPRIATE due to domain mismatch. "
    "Use India FT metrics for India comparison."
)

baseline_ref_rows = [
    ["Model", "Domain", "IoU", "F1", "Region", "Type"],
    ["Persistence", "India 2023", "--", "--", "India aggregate L3", "OBSERVED"],
    ["Random Forest", "India 2023", "--", "--", "India aggregate L3", "OBSERVED"],
    ["CNN", "India 2023", "--", "--", "India aggregate L3", "OBSERVED"],
    ["LSTM", "India 2023", "--", "--", "India aggregate L3", "OBSERVED"],
    ["ConvLSTM_L3 (ZS)", "India 2023", "--", "--", "India (ZS transfer)", "MODEL-PREDICTED"],
    ["AttentionConvLSTM_L3 (FT)", "India 2023", f"{expC['all_india_ft_iou']:.4f}", "--", "India All (FT)", "MODEL-PREDICTED"],
    ["AttentionConvLSTM_L3", "Australia", f"{expA['iou']:.4f}", f"{expA['f1']:.4f}", "Australia test", "MODEL-PREDICTED"],
]
pdf.para("Note: Baseline per-region IoU values are available in experiments/baselines_comparison.json.\n"
         "Aggregate India baselines: see backend/experiments/baselines/baseline_results.json")
pdf.table(baseline_ref_rows, col_widths=[44, 22, 18, 18, 36, 42], fs=8)

# ── SECTION 13: DISCREPANCIES ─────────────────────────────────────────────────
pdf.add_page()
pdf.h1("13", "PAPER DISCREPANCIES -- Required Corrections")

disc_rows = [
    ["ID", "Component", "Paper Says", "Actual", "Action Required"],
    ["A", "Weather source", "ERA5 (historical)", "OpenWeather (live operational)",
     "Distinguish: ERA5 for training vs OpenWeather for live risk"],
    ["B", "Forest filter", "FSI-aligned", "development_approximation (27 polygons)",
     "Change to 'development forest-region qualification layer'"],
    ["C", "Shelters", "Emergency shelters", "Reference/demo data",
     "Label as 'Reference shelter data'"],
    ["D", "Smoke module", "Atmospheric model (implied)", "Weather proxy (wind/humidity)",
     "Change to 'weather-based smoke-risk proxy'"],
    ["E", "Experiment D", "Results pending", "NOT IMPLEMENTED",
     "State explicitly as future work -- do NOT publish D1/D2 values"],
    ["F", "MySQL database", "MySQL (paper)", "NOT VERIFIED in codebase",
     "Verify actual storage mechanism before publishing"],
    ["G", "ConvLSTM training", "Pending", "COMPLETED -- checkpoints exist",
     "Replace all TBD with Exp A-C values from this package"],
]
pdf.table(disc_rows, col_widths=[8, 22, 32, 36, 82], fs=7)

# ── SECTION 14: PAPER UPDATE VALUES ───────────────────────────────────────────
pdf.add_page()
pdf.h1("14", "PAPER UPDATE VALUES (Key Metrics)")

pdf.para("For complete table see: research_results/paper_update_values.csv")

key_updates = [
    ["Paper Section", "Metric", "New Value", "Unit", "Source", "Type"],
    ["Table IV", "UK total detections", "30,421", "count", "uttarakhand_aggregate.json", "OBSERVED"],
    ["Table IV", "CG total detections", "17,458", "count", "chhattisgarh_aggregate.json", "OBSERVED"],
    ["Table IV", "UK fire clusters", "5,590", "count", "uttarakhand_aggregate.json", "OBSERVED"],
    ["Table IV", "CG fire clusters", "2,887", "count", "chhattisgarh_aggregate.json", "OBSERVED"],
    ["Table IV", "UK usable 3d seqs", "541", "count", "uttarakhand_aggregate.json", "OBSERVED"],
    ["Table IV", "CG usable 3d seqs", "252", "count", "chhattisgarh_aggregate.json", "OBSERVED"],
    ["Table IV", "UK mean event dur", "1.47", "days", "uttarakhand_aggregate.json", "OBSERVED"],
    ["Exp A results", "Best IoU (Australia)", "0.2838", "ratio", "all_experiments_results.json", "MODEL-PRED"],
    ["Exp A results", "Best F1 (Australia)", "0.4421", "ratio", "all_experiments_results.json", "MODEL-PRED"],
    ["Exp A results", "Best Precision", "0.4217", "ratio", "all_experiments_results.json", "MODEL-PRED"],
    ["Exp A results", "Best Recall", "0.4646", "ratio", "all_experiments_results.json", "MODEL-PRED"],
    ["Exp B results", "ZS IoU All India", "0.1236", "ratio", "stage4_zero_shot_results.json", "MODEL-PRED"],
    ["Exp B results", "ZS F1 All India", "0.2196", "ratio", "stage4_zero_shot_results.json", "MODEL-PRED"],
    ["Exp C results", "FT IoU All India", "0.1278", "ratio", "stage5_india_finetuning.json", "MODEL-PRED"],
    ["Exp C results", "IoU gain All India", "+0.0042 (+3.4%)", "ratio/%", "DERIVED", "DERIVED"],
    ["Pipeline", "Raw FIRMS detections", "39", "count", "validation_report.txt", "OBSERVED"],
    ["Pipeline", "Forest-qualified", "17 (60.7%)", "count", "validation_report.txt", "OBSERVED"],
    ["Pipeline", "Grouped hotspots", "10", "count", "validation_report.txt", "OBSERVED"],
]
pdf.table(key_updates, col_widths=[28, 36, 26, 14, 48, 28], fs=7)

# ── SECTION 15: DATA LEAKAGE ───────────────────────────────────────────────────
pdf.add_page()
pdf.h1("15", "DATA LEAKAGE AUDIT")

leakage_rows = [
    ["Check", "Status", "Details"],
    ["Temporal split (train/val/test by year)", "PASS", "2021 train, 2022 val, 2023 test -- no overlap"],
    ["Train-test overlap", "PASS", "target_gap_violations=0 (from verification_data.json)"],
    ["Threshold leakage", "PASS", "Val-frozen threshold -- test set never used for selection"],
    ["Spatial leakage", "PASS", "Regions are geographically disjoint (UK != CG)"],
    ["Normalization leakage", "NOT VERIFIED", "Pipeline not explicitly audited -- binary input minimizes risk"],
    ["Weather leakage", "NOT APPLICABLE", "Weather not a training feature -- binary mask only"],
    ["Target leakage", "PASS", "Next-day mask is target -- current-day is input only"],
    ["Secondary threshold", "PASS (DIAGNOSTIC)", "Test-optimal threshold labeled DIAGNOSTIC ONLY"],
]
pdf.table(leakage_rows, col_widths=[60, 30, 90], fs=7.5)

pdf.para(
    "OVERALL: PASS with normalization pipeline NOT VERIFIED.\n"
    "The temporal year-split is the strongest anti-leakage mechanism. "
    "DBSCAN events have mean duration 1.47-1.48 days -- far shorter than the "
    "12-month gap between train/val/test splits, making cross-split event contamination impossible."
)

# ── SECTION 16: REPRODUCIBILITY ───────────────────────────────────────────────
pdf.add_page()
pdf.h1("16", "REPRODUCIBILITY")

repro_rows = [
    ["Item", "Value"],
    ["Random seed", "42 (applied before each experiment)"],
    ["India data split", "Train=2021, Val=2022, Test=2023"],
    ["Data source", "NASA FIRMS VIIRS_SNPP_SP"],
    ["India audit period", "2021-01-01 to 2023-12-31"],
    ["Australia period", "2019-09-01 to 2020-03-31"],
    ["DBSCAN eps", "5.0 km / 2 days, min_samples=1"],
    ["Bootstrap n", "1000 samples, seed=42"],
    ["Python", "3.11.9"],
    ["PyTorch", ">=2.0.0"],
    ["scikit-learn", "1.5.2"],
    ["numpy", "1.26.4"],
    ["pandas", "2.2.3"],
    ["shapely", ">=2.0.0"],
    ["Pretraining device", "CPU"],
    ["Fine-tuning device", "MPS (Apple Silicon GPU)"],
    ["ConvLSTM_L3 checkpoint", "models/convlstm/checkpoints/ConvLSTM_L3_best.pt"],
    ["ConvLSTM_L5 checkpoint", "models/convlstm/checkpoints/ConvLSTM_L5_best.pt"],
    ["AttentionConvLSTM_L3 checkpoint", "models/convlstm/checkpoints/AttentionConvLSTM_L3_best.pt"],
    ["AttentionConvLSTM_L5 checkpoint", "models/convlstm/checkpoints/AttentionConvLSTM_L5_mps_best.pt"],
    ["Threshold protocol", "PRIMARY: frozen from India VAL at best epoch"],
    ["Test set contamination", "NONE -- India TEST 2023 used exactly once per (model, region)"],
]
pdf.table(repro_rows, col_widths=[80, 100], fs=8)

# ── SECTION 17: LIMITATIONS ───────────────────────────────────────────────────
pdf.add_page()
pdf.h1("17", "LIMITATIONS")

limitations = [
    "1. Experiment D (cross-region UK<->CG transfer) NOT executed -- constitutes future work.",
    "2. Small sample sizes (n=3-4 regions) produce very wide bootstrap confidence intervals.",
    "3. Binary fire mask only -- no weather, terrain, fuel, or vegetation features as model inputs.",
    "4. Forest filter is development_approximation (27 polygons, +/-5-15km accuracy) -- NOT FSI official.",
    "5. Shelters are reference/demo data -- NOT an official emergency shelter registry.",
    "6. Smoke module is a weather-based proxy -- NOT a validated atmospheric dispersion model.",
    "7. Weather validation (OpenWeather live round-trip) NOT independently verified in this run.",
    "8. OSRM routing live call NOT independently verified in this run.",
    "9. Normalization pipeline not explicitly audited for leakage.",
    "10. Fine-tuning on a single year (2021) per region -- limited temporal diversity.",
    "11. Per-region models are not transferable across regions without retraining.",
    "12. Centroid approximation in rasterization -- one lit cell per fire event per day.",
    "13. Severe positive class imbalance (pos_ratio ~0.0003) -- PR-AUC preferred over ROC-AUC.",
    "14. pos_weight capped at 200 (raw ratio ~3000-19000) -- may underpenalize false negatives.",
    "15. MySQL database usage not verified in current codebase.",
]
for lim in limitations:
    pdf.para(lim)

# ── SECTION 18: NOT VERIFIED ───────────────────────────────────────────────────
pdf.add_page()
pdf.h1("18", "VALUES NOT VERIFIED / NOT AVAILABLE")

nv_rows = [
    ["Item", "Status", "What is Missing / Required"],
    ["Exp D IoU (D1: UK->CG, D2: CG->UK)", "NOT IMPLEMENTED", "Separate training pipeline not executed"],
    ["OpenWeather live API round-trip", "NOT VERIFIED", "Live weather call not re-run in this report run"],
    ["OSRM live routing call", "NOT VERIFIED", "Live routing not re-tested in this run"],
    ["Smoke dispersion model metrics", "NOT VERIFIED", "Weather proxy only -- no atmospheric model used"],
    ["Normalization pipeline leakage", "NOT VERIFIED", "Pipeline code not explicitly audited"],
    ["MySQL database presence", "NOT VERIFIED", "Storage mechanism not found in reviewed codebase"],
    ["FSI official forest accuracy", "NOT APPLICABLE", "development_approximation used -- FSI not integrated"],
    ["Official shelter data", "NOT APPLICABLE", "Reference data used -- official registry not linked"],
    ["Graphs 11-16 (operational dist.)", "NOT GENERATED", "Insufficient live operational observations"],
    ["High-confidence detection counts", "NOT EXTRACTED", "FIRMS confidence breakdown per region not audited separately"],
]
pdf.table(nv_rows, col_widths=[55, 32, 93], fs=7.5)

# ── SECTION 19: FILE MANIFEST ──────────────────────────────────────────────────
pdf.add_page()
pdf.h1("19", "OUTPUT FILE MANIFEST")

pdf.para("All files generated in: backend/research_results/")
manifest_rows = [
    ["File Path", "Description", "Type"],
    ["dataset/research_dataset_feasibility.json", "Full feasibility data", "OBSERVED"],
    ["dataset/research_dataset_feasibility.csv", "Feasibility table", "OBSERVED"],
    ["experiments/experiment_A/experiment_A_results.json", "Exp A -- 4 models", "MODEL-PRED"],
    ["experiments/experiment_A/experiment_A_metrics.json", "Exp A -- best model", "MODEL-PRED"],
    ["experiments/experiment_B/experiment_B_results.json", "Exp B -- ZS India", "MODEL-PRED"],
    ["experiments/experiment_B/experiment_B_metrics.json", "Exp B -- summary", "MODEL-PRED"],
    ["experiments/experiment_C/experiment_C_results.json", "Exp C -- FT India", "MODEL-PRED"],
    ["experiments/experiment_C/experiment_C_metrics.json", "Exp C -- summary", "MODEL-PRED"],
    ["experiments/experiment_D/experiment_D_results.json", "Exp D -- NOT IMPL.", "NOT IMPL."],
    ["experiments/baselines_comparison.json", "CNN/LSTM/RF/Persistence", "OBSERVED"],
    ["experiments/data_leakage_audit.json", "Leakage audit", "OBSERVED"],
    ["experiments/data_leakage_audit.md", "Leakage audit (MD)", "OBSERVED"],
    ["tables/TABLE_I_experimental_design.csv", "Table I", "OBSERVED"],
    ["tables/TABLE_II_model_configuration.csv", "Table II", "OBSERVED"],
    ["tables/TABLE_III_live_pipeline.csv", "Table III", "OBSERVED"],
    ["tables/TABLE_IV_dataset_feasibility.csv", "Table IV", "OBSERVED"],
    ["tables/TABLE_V_quantitative_results.csv", "Table V", "MODEL-PRED"],
    ["tables/TABLE_VI_zs_vs_ft.csv", "Table VI", "MODEL-PRED"],
    ["tables/TABLE_VII_cross_region.csv", "Table VII", "NOT IMPL."],
    ["tables/TABLE_VIII_operational_validation.csv", "Table VIII", "OBSERVED"],
    ["tables/TABLE_IX_data_source_verification.csv", "Table IX", "OBSERVED"],
    ["figures/fig1_firms_pipeline_funnel.png/pdf", "Fig 1 (300 DPI)", "OBSERVED"],
    ["figures/fig2_forest_vs_nonforest.png/pdf", "Fig 2 (300 DPI)", "OBSERVED"],
    ["figures/fig3_raw_vs_grouped.png/pdf", "Fig 3 (300 DPI)", "OBSERVED"],
    ["figures/fig4_iou_comparison_ABC.png/pdf", "Fig 4 (300 DPI)", "MODEL-PRED"],
    ["figures/fig5_precision_recall_f1.png/pdf", "Fig 5 (300 DPI)", "MODEL-PRED"],
    ["figures/fig6_zs_vs_ft.png/pdf", "Fig 6 (300 DPI)", "MODEL-PRED"],
    ["figures/fig7_cross_region_heatmap.png/pdf", "Fig 7 (PLACEHOLDER)", "NOT IMPL."],
    ["figures/fig8_bootstrap_ci.png/pdf", "Fig 8 (300 DPI)", "DERIVED"],
    ["figures/fig9_event_duration_distribution.png/pdf", "Fig 9 (300 DPI)", "OBSERVED"],
    ["figures/fig10_usable_sequences.png/pdf", "Fig 10 (300 DPI)", "OBSERVED"],
    ["operational_validation/live_pipeline_validation.json", "Live pipeline", "OBSERVED"],
    ["statistical_analysis/bootstrap_ci_summary.json", "Bootstrap CI", "DERIVED"],
    ["reproducibility/model_configuration.json", "Model config", "OBSERVED"],
    ["reproducibility/REPRODUCIBILITY_REPORT.json", "Repro report", "OBSERVED"],
    ["paper_update_values.csv", "Paper-ready values", "MIXED"],
    ["PAPER_UPDATE_GUIDE.md", "Paper update guide", "META"],
    ["final_results_summary.md", "Full summary (MD)", "MIXED"],
    ["FireSight_AI_Research_Results_Report.pdf", "THIS document", "COMPILED"],
]
pdf.table(manifest_rows, col_widths=[88, 62, 30], fs=7)

# ── SECTION 20: FINAL EXECUTION REPORT ────────────────────────────────────────
pdf.add_page()
pdf.h1("20", "FINAL EXECUTION REPORT")

report_items = [
    ("DATASETS ANALYZED", "2 (Uttarakhand: 3 regions + Chhattisgarh/Bijapur: 1 region)"),
    ("TOTAL VIIRS DETECTIONS", "47,879  (UK: 30,421 | CG: 17,458)  [OBSERVED]"),
    ("TOTAL FIRE CLUSTERS", "8,477  (UK: 5,590 | CG: 2,887)  [OBSERVED]"),
    ("TOTAL USABLE 3-DAY SEQUENCES", "793  (UK: 541 | CG: 252)  [OBSERVED]"),
    ("EXPERIMENT A", "PASS -- IoU=0.2838, F1=0.4421 (AttentionConvLSTM_L3, Australia test)  [MODEL-PRED]"),
    ("EXPERIMENT B", "PASS -- IoU=0.1236 All India ZS macro-avg  [MODEL-PRED]"),
    ("EXPERIMENT C", "PASS -- IoU=0.1278 All India FT macro-avg, +3.4% over ZS  [MODEL-PRED]"),
    ("EXPERIMENT D", "NOT IMPLEMENTED -- future work, no D1/D2 values exist"),
    ("MODEL STATUS", "TRAINED -- all 4 checkpoints present and verified"),
    ("IOU (Australia test)", "0.2838  [MODEL-PREDICTED -- AttentionConvLSTM_L3]"),
    ("IOU (India ZS, All India)", "0.1236  [MODEL-PREDICTED]"),
    ("IOU (India FT, All India)", "0.1278  [MODEL-PREDICTED]"),
    ("F1 (Australia test)", "0.4421  [MODEL-PREDICTED]"),
    ("F1 (India FT, All India)", "0.2262  [MODEL-PREDICTED]"),
    ("PRECISION (Australia test)", "0.4217  [MODEL-PREDICTED]"),
    ("RECALL (Australia test)", "0.4646  [MODEL-PREDICTED]"),
    ("LIVE PIPELINE", "39 raw -> 39 India -> 28 N.India -> 17 forest -> 10 grouped  [OBSERVED]"),
    ("WEATHER", "NOT VERIFIED  (key configured; live API test not re-run in this report)"),
    ("SMOKE", "NOT VERIFIED  (weather proxy only -- not a dispersion model)"),
    ("ROUTING", "NOT VERIFIED  (architecture verified; live OSRM call not re-tested)"),
    ("DATA LEAKAGE", "PASS  (normalization pipeline NOT VERIFIED)"),
    ("BOOTSTRAP CI", "PASS -- 1000 samples, seed=42; wide CIs due to small n (3-4 regions)"),
    ("PAPER-READY (Exp A/B/C)", "YES -- all values traceable to source experiment files"),
    ("PAPER-READY (Exp D)", "NO -- not implemented; future work statement required"),
    ("PAPER-READY (Forest/Shelter/Smoke)", "CAUTION -- caveat language mandatory"),
    ("SCIENTIFIC INTEGRITY", "All values OBSERVED, DERIVED, or MODEL-PREDICTED. NONE fabricated."),
]
for key, val in report_items:
    pdf.kv(key, val)

pdf.ln(6)
pdf.set_fill_color(20, 55, 115)
pdf.rect(pdf.L_MARGIN, pdf.get_y(), pdf.epw, 16, "F")
pdf.set_font("Helvetica", "B", 10)
pdf.set_text_color(255, 255, 255)
pdf.cell(pdf.epw, 8, "SCIENTIFIC HONESTY IS MORE IMPORTANT THAN COMPLETING A TABLE.", align="C",
         new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.set_font("Helvetica", "", 8)
pdf.cell(pdf.epw, 7,
         "Every number in this report has a traceable source. Experiment D is NOT IMPLEMENTED -- "
         "no values were invented to fill that section.",
         align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.set_text_color(0, 0, 0)

# ── OUTPUT ─────────────────────────────────────────────────────────────────────
PDF_OUT = RES / "FireSight_AI_Research_Results_Report.pdf"
pdf.output(str(PDF_OUT))
print(f"\nPDF generated successfully!")
print(f"File: {PDF_OUT}")
print(f"Size: {PDF_OUT.stat().st_size / 1024:.1f} KB")
print(f"Pages: {pdf.page}")
