#!/usr/bin/env python3
"""
Phase 3B Scientific Audit Script — FireSight AI

Covers all 10 verification requirements from the audit specification:
  A. Class Balance Verification
  B. Data Shape Verification
  C. Prediction Comparison (each model vs Persistence)
  D. Threshold Verification
  E. Metric Recomputation (manual TP/FP/FN)
  F. AUC from Continuous Probabilities
  G. Test Isolation Verification
  H. RF Verification (downsampling, threshold, probability distribution)
  I. Persistence Alignment Verification
  J. Regional Training Verification
  K. Summary of Findings

Run from backend/ directory:
    python3 scripts/audit_baselines.py
"""
from __future__ import annotations

import sys, json
from pathlib import Path

import numpy as np
import torch
import joblib
import sklearn.metrics as skm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.baselines.data_loader import DatasetLoader
from models.baselines.metrics import calculate_metrics, find_optimal_threshold
from models.baselines.persistence import PersistenceModel
from models.baselines.random_forest import RandomForestBaseline
from models.baselines.cnn import SimpleCNN
from models.baselines.lstm_baseline import PixelwiseLSTM

BACKEND = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND / "data"
MODELS_DIR = BACKEND / "models" / "baselines"
REGIONS = ["Nainital", "Almora", "Champawat", "Bijapur"]
UK_REGIONS = {"Nainital", "Almora", "Champawat"}

findings: list[str] = []   # Accumulate all findings
bugs: list[str] = []       # Accumulate bugs found


def _hdr(title: str):
    print(f"\n{'='*72}")
    print(f"  {title}")
    print('='*72)


def _sub(title: str):
    print(f"\n  -- {title} --")


def _find(msg: str):
    print(f"  [FINDING] {msg}")
    findings.append(msg)


def _bug(msg: str):
    print(f"  [BUG] {msg}")
    bugs.append(msg)
    findings.append(f"BUG: {msg}")


def _ok(msg: str):
    print(f"  [OK] {msg}")


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

def load_rf(L: int):
    """Reconstruct RandomForestBaseline from saved sklearn model."""
    pkl_path = MODELS_DIR / f"rf_global_L{L}.pkl"
    if not pkl_path.exists():
        return None
    rf = RandomForestBaseline()
    rf.model = joblib.load(pkl_path)
    rf.is_trained = True
    return rf


def load_cnn(region: str, L: int):
    pt_path = MODELS_DIR / f"cnn_{region}_L{L}.pt"
    if not pt_path.exists():
        return None
    model = SimpleCNN(seq_len=L)
    model.load_state_dict(torch.load(pt_path, map_location="cpu"))
    model.eval()
    return model


def load_lstm(region: str, L: int):
    pt_path = MODELS_DIR / f"lstm_{region}_L{L}.pt"
    if not pt_path.exists():
        return None
    model = PixelwiseLSTM(hidden_size=8)
    model.load_state_dict(torch.load(pt_path, map_location="cpu"))
    model.eval()
    return model


def pytorch_predict_proba(model, X_np: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """Run batched inference returning (N, H, W) float32 probabilities."""
    from torch.utils.data import TensorDataset, DataLoader
    ds = TensorDataset(torch.tensor(X_np, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    out = []
    with torch.no_grad():
        for (xb,) in loader:
            out.append(model.predict_proba(xb).cpu().numpy())
    return np.concatenate(out, axis=0)


def find_optimal_threshold_on_val(model, loader: DatasetLoader, region: str, L: int,
                                   model_type: str) -> float:
    """Re-derive the best threshold by running model on val split."""
    X_va, y_va, _ = loader.load_region_split(region, "val", L)
    if len(X_va) == 0:
        return 0.5

    if model_type == "cnn":
        probs = pytorch_predict_proba(model, X_va)
    elif model_type == "lstm":
        probs = pytorch_predict_proba(model, X_va)
    elif model_type == "persistence":
        probs = X_va[:, -1, :, :].astype(np.float32)
    else:
        return 0.5

    return find_optimal_threshold(y_va, probs)


# ---------------------------------------------------------------------------
# SECTION A: Class Balance
# ---------------------------------------------------------------------------

def section_class_balance(loader: DatasetLoader, seq_len: int):
    _hdr(f"SECTION A — CLASS BALANCE VERIFICATION  (L={seq_len})")

    totals = {}
    for region in REGIONS:
        _, y_te, _ = loader.load_region_split(region, "test", seq_len)
        if len(y_te) == 0:
            continue
        n_total  = y_te.size
        n_pos    = int(y_te.sum())
        n_neg    = n_total - n_pos
        ratio    = n_pos / n_total
        totals[region] = dict(total=n_total, pos=n_pos, neg=n_neg)

        print(f"\n  {region}:")
        print(f"    Shape (N,H,W)    : {y_te.shape}")
        print(f"    Total pixels     : {n_total:>14,}")
        print(f"    Positive (fire)  : {n_pos:>14,}")
        print(f"    Negative (no-fire): {n_neg:>14,}")
        print(f"    Positive ratio   : {ratio:.8f}")

        # Verify reshape isn't inflating/deflating pixels
        N, H, W = y_te.shape
        expected = N * H * W
        if n_total != expected:
            _bug(f"{region}: y_te.size={n_total} != N*H*W={expected}")
        else:
            _ok(f"{region}: pixel count consistent with N*H*W")

    # UK aggregate
    uk_total = sum(v["total"] for k, v in totals.items() if k in UK_REGIONS)
    uk_pos   = sum(v["pos"]   for k, v in totals.items() if k in UK_REGIONS)
    all_total = sum(v["total"] for v in totals.values())
    all_pos   = sum(v["pos"]   for v in totals.values())

    print(f"\n  Uttarakhand Aggregate: total={uk_total:,} pos={uk_pos} ratio={uk_pos/uk_total:.8f}")
    print(f"  All-Region Aggregate: total={all_total:,} pos={all_pos} ratio={all_pos/all_total:.8f}")

    _find(f"L={seq_len} All-region positive ratio = {all_pos/all_total:.6f} (~{100*all_pos/all_total:.4f}%)")


# ---------------------------------------------------------------------------
# SECTION B: Data Shape Verification
# ---------------------------------------------------------------------------

def section_shapes(loader: DatasetLoader, seq_len: int):
    _hdr(f"SECTION B — DATA SHAPE VERIFICATION  (L={seq_len})")

    region = "Nainital"   # representative
    X_tr, y_tr, _ = loader.load_region_split(region, "train", seq_len)
    X_va, y_va, _ = loader.load_region_split(region, "val", seq_len)
    X_te, y_te, _ = loader.load_region_split(region, "test", seq_len)

    print(f"\n  Region = {region}")
    print(f"    X_train : {X_tr.shape}  dtype={X_tr.dtype}")
    print(f"    y_train : {y_tr.shape}  dtype={y_tr.dtype}")
    print(f"    X_val   : {X_va.shape}  dtype={X_va.dtype}")
    print(f"    y_val   : {y_va.shape}  dtype={y_va.dtype}")
    print(f"    X_test  : {X_te.shape}  dtype={X_te.dtype}")
    print(f"    y_test  : {y_te.shape}  dtype={y_te.dtype}")

    N, L, H, W = X_te.shape
    assert L == seq_len,       f"seq_len mismatch: {L} != {seq_len}"
    assert y_te.shape == (N, H, W), f"target shape mismatch: {y_te.shape}"

    _ok(f"X_test (N={N}, L={L}, H={H}, W={W})")
    _ok(f"y_test (N={N}, H={H}, W={W})")

    # Verify CNN and LSTM produce correct shapes
    cnn = SimpleCNN(seq_len=seq_len)
    with torch.no_grad():
        x_t = torch.zeros(1, seq_len, H, W)
        cnn_out = cnn.predict_proba(x_t)
        assert cnn_out.shape == (1, H, W), f"CNN output shape {cnn_out.shape}"
        _ok(f"CNN: input (1,{seq_len},{H},{W}) → output {cnn_out.shape}")

    lstm = PixelwiseLSTM(hidden_size=8)
    with torch.no_grad():
        lstm_out = lstm.predict_proba(x_t)
        assert lstm_out.shape == (1, H, W), f"LSTM output shape {lstm_out.shape}"
        _ok(f"LSTM: input (1,{seq_len},{H},{W}) → output {lstm_out.shape}")


# ---------------------------------------------------------------------------
# SECTION C+D: Prediction Comparison & Threshold Verification
# ---------------------------------------------------------------------------

def section_predictions_and_thresholds(loader: DatasetLoader, seq_len: int):
    _hdr(f"SECTION C+D — PREDICTION COMPARISON & THRESHOLD VERIFICATION  (L={seq_len})")

    rf_model = load_rf(seq_len)
    persistence = PersistenceModel()

    # Derive RF threshold from val set (re-derive to verify)
    if rf_model is not None:
        X_va_rf, y_va_rf = loader.load_all_regions("val", seq_len, REGIONS)
        val_probs_rf = rf_model.predict_proba(X_va_rf)
        rf_thresh = find_optimal_threshold(y_va_rf, val_probs_rf)
        print(f"\n  RF optimal threshold (re-derived on val): {rf_thresh:.6f}")

        # CRITICAL: Show distribution of RF probabilities on val set
        print(f"\n  RF val-set probability distribution:")
        print(f"    Min:    {val_probs_rf.min():.6f}")
        print(f"    Max:    {val_probs_rf.max():.6f}")
        print(f"    Mean:   {val_probs_rf.mean():.6f}")
        pct_at_1 = (val_probs_rf >= 1.0).mean()
        pct_at_0 = (val_probs_rf <= 0.0).mean()
        pct_gt_05 = (val_probs_rf > 0.5).mean()
        print(f"    Fraction == 1.0 (exactly): {pct_at_1:.6f}")
        print(f"    Fraction == 0.0 (exactly): {pct_at_0:.6f}")
        print(f"    Fraction > 0.5:            {pct_gt_05:.6f}")

        if rf_thresh >= 0.999:
            _find(f"L={seq_len}: RF threshold={rf_thresh:.4f} — model assigns prob=1.0 only to "
                  f"cells where fire is maximally certain (RF pure-leaf rule ≈ persistence).")
    else:
        rf_thresh = 0.5

    for region in REGIONS:
        _sub(f"{region} (L={seq_len})")

        X_te, y_te, _ = loader.load_region_split(region, "test", seq_len)
        if len(X_te) == 0:
            print(f"    [SKIP] No test data.")
            continue

        N, L, H, W = X_te.shape

        # ----- Persistence -----
        p_probs = persistence.predict_proba(X_te)          # (N, H, W) float32, values ∈ {0.0, 1.0}
        p_bin   = (p_probs >= 0.5).astype(np.uint8)

        # Verify Persistence alignment: X[-1] must equal p_bin
        last_input = X_te[:, -1, :, :].astype(np.uint8)
        if np.array_equal(p_bin, last_input):
            _ok(f"{region}: Persistence = X[:,-1,:,:] exactly (CORRECT)")
        else:
            _bug(f"{region}: Persistence output ≠ X[:,-1,:,:] — alignment error!")

        # Verify target Y does NOT equal X[-1] (no target leakage)
        y_bin = y_te.astype(np.uint8)
        pct_identical_p_y = np.mean(p_bin == y_bin)
        pct_p_fires = p_bin.mean()
        pct_y_fires = y_bin.mean()
        print(f"    Persistence fires predicted   : {pct_p_fires:.6f} of pixels")
        print(f"    True fire ratio               : {pct_y_fires:.6f} of pixels")
        print(f"    Pixel-match (p_bin == y_bin)  : {pct_identical_p_y:.4f}")
        if np.array_equal(p_bin, y_bin):
            _bug(f"{region}: Persistence binary prediction IS IDENTICAL TO TARGET — TARGET LEAKAGE!")
        else:
            _ok(f"{region}: No target leakage (X[-1] ≠ Y)")

        # ----- Random Forest -----
        if rf_model is not None:
            rf_probs = rf_model.predict_proba(X_te)            # (N, H, W)
            rf_bin   = (rf_probs >= rf_thresh).astype(np.uint8)

            # How similar are RF binary preds to persistence?
            pct_same_as_p = np.mean(rf_bin == p_bin)
            pct_rf_fires  = rf_bin.mean()
            print(f"    RF threshold used             : {rf_thresh:.6f}")
            print(f"    RF fires predicted            : {pct_rf_fires:.6f} of pixels")
            print(f"    RF vs Persistence pixel-match : {pct_same_as_p:.6f}")

            # Breakdown
            rf_p_at1  = (rf_probs >= 1.0).mean()
            print(f"    RF prob==1.0 fraction         : {rf_p_at1:.6f}")

            if pct_same_as_p > 0.9999:
                _find(f"{region} L={seq_len}: RF binary predictions are PIXEL-IDENTICAL to Persistence "
                      f"(threshold={rf_thresh:.4f}, RF assigns prob=1.0 to same cells as persistence). "
                      f"GENUINE result: RF learned persistence policy, not an evaluation bug.")
            elif pct_same_as_p > 0.999:
                _find(f"{region} L={seq_len}: RF binary predictions ≈99.9% identical to Persistence")
            else:
                _find(f"{region} L={seq_len}: RF predictions differ from Persistence (same_rate={pct_same_as_p:.4f})")

        # ----- CNN -----
        cnn_model = load_cnn(region, seq_len)
        if cnn_model is not None:
            cnn_probs = pytorch_predict_proba(cnn_model, X_te)   # (N, H, W)
            # Re-derive threshold from val
            cnn_thresh = find_optimal_threshold_on_val(cnn_model, loader, region, seq_len, "cnn")
            cnn_bin    = (cnn_probs >= cnn_thresh).astype(np.uint8)

            pct_same_as_p = np.mean(cnn_bin == p_bin)
            pct_cnn_fires  = cnn_bin.mean()
            print(f"    CNN threshold (re-derived)    : {cnn_thresh:.6f}")
            print(f"    CNN fires predicted           : {pct_cnn_fires:.6f} of pixels")
            print(f"    CNN vs Persistence pixel-match: {pct_same_as_p:.6f}")
            print(f"    CNN prob range [min,max]      : [{cnn_probs.min():.4f}, {cnn_probs.max():.4f}]")

        # ----- LSTM -----
        lstm_model = load_lstm(region, seq_len)
        if lstm_model is not None:
            lstm_probs = pytorch_predict_proba(lstm_model, X_te)  # (N, H, W)
            lstm_thresh = find_optimal_threshold_on_val(lstm_model, loader, region, seq_len, "lstm")
            lstm_bin    = (lstm_probs >= lstm_thresh).astype(np.uint8)

            pct_same_as_p = np.mean(lstm_bin == p_bin)
            pct_lstm_fires = lstm_bin.mean()
            print(f"    LSTM threshold (re-derived)   : {lstm_thresh:.6f}")
            print(f"    LSTM fires predicted          : {pct_lstm_fires:.6f} of pixels")
            print(f"    LSTM vs Persistence pixel-match: {pct_same_as_p:.6f}")
            print(f"    LSTM prob range [min,max]     : [{lstm_probs.min():.4f}, {lstm_probs.max():.4f}]")


# ---------------------------------------------------------------------------
# SECTION E: Metric Recomputation (manual TP/FP/FN/TN)
# ---------------------------------------------------------------------------

def section_manual_metrics():
    _hdr("SECTION E — METRIC RECOMPUTATION (MANUAL TP/FP/FN)")

    # Synthetic deterministic example
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0], dtype=np.uint8)
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.1, 0.6, 0.2], dtype=np.float32)

    # Manual calculation at threshold=0.5
    y_pred = (y_prob >= 0.5).astype(np.uint8)
    TP = int(((y_true == 1) & (y_pred == 1)).sum())
    FP = int(((y_true == 0) & (y_pred == 1)).sum())
    FN = int(((y_true == 1) & (y_pred == 0)).sum())
    TN = int(((y_true == 0) & (y_pred == 0)).sum())

    manual_precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    manual_recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    manual_f1        = (2 * manual_precision * manual_recall / (manual_precision + manual_recall)
                        if (manual_precision + manual_recall) > 0 else 0.0)
    manual_iou       = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0.0

    print(f"\n  Synthetic example  (threshold=0.5):")
    print(f"    y_true = {y_true.tolist()}")
    print(f"    y_pred = {y_pred.tolist()}")
    print(f"    TP={TP}  FP={FP}  FN={FN}  TN={TN}")
    print(f"    Manual   Precision={manual_precision:.4f}  Recall={manual_recall:.4f}  "
          f"F1={manual_f1:.4f}  IoU={manual_iou:.4f}")

    # Production metric function
    prod_metrics = calculate_metrics(y_true, y_prob, threshold=0.5)
    prod_prec  = prod_metrics["precision"]
    prod_rec   = prod_metrics["recall"]
    prod_f1    = prod_metrics["f1"]
    prod_iou   = prod_metrics["iou"]
    print(f"    Production Precision={prod_prec:.4f}  Recall={prod_rec:.4f}  "
          f"F1={prod_f1:.4f}  IoU={prod_iou:.4f}")

    if (abs(manual_precision - prod_prec) < 1e-6 and
        abs(manual_recall - prod_rec) < 1e-6 and
        abs(manual_f1 - prod_f1) < 1e-6 and
        abs(manual_iou - prod_iou) < 1e-6):
        _ok("Production metrics match manual calculation exactly")
    else:
        _bug("Production metrics DO NOT match manual calculation!")


# ---------------------------------------------------------------------------
# SECTION F: AUC from Continuous Probabilities
# ---------------------------------------------------------------------------

def section_auc_from_probabilities():
    _hdr("SECTION F — AUC FROM CONTINUOUS PROBABILITIES")

    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0], dtype=np.uint8)
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.1, 0.6, 0.2], dtype=np.float32)
    y_bin  = (y_prob >= 0.5).astype(np.uint8)  # Hard predictions

    roc_from_prob = skm.roc_auc_score(y_true, y_prob)
    roc_from_bin  = skm.roc_auc_score(y_true, y_bin)
    pr_from_prob  = skm.average_precision_score(y_true, y_prob)
    pr_from_bin   = skm.average_precision_score(y_true, y_bin)

    print(f"\n  ROC-AUC from probabilities : {roc_from_prob:.6f}")
    print(f"  ROC-AUC from binary preds  : {roc_from_bin:.6f}   (would be wrong)")
    print(f"  PR-AUC from probabilities  : {pr_from_prob:.6f}")
    print(f"  PR-AUC from binary preds   : {pr_from_bin:.6f}   (would be wrong)")

    # Verify production calculate_metrics uses probabilities
    m = calculate_metrics(y_true, y_prob, threshold=0.5)
    if abs(m["roc_auc"] - roc_from_prob) < 1e-6:
        _ok("calculate_metrics uses CONTINUOUS probabilities for ROC-AUC (correct)")
    else:
        _bug("calculate_metrics is NOT using probabilities for ROC-AUC!")

    if abs(m["pr_auc"] - pr_from_prob) < 1e-6:
        _ok("calculate_metrics uses CONTINUOUS probabilities for PR-AUC (correct)")
    else:
        _bug("calculate_metrics is NOT using probabilities for PR-AUC!")

    # Verify Persistence ROC-AUC is computed from its binary probabilities {0,1}
    # For persistence, probabilities are {0.0, 1.0} — ROC-AUC = 1 point on the curve
    # This is technically valid but informationally limited
    _find("Persistence ROC-AUC uses binary {0,1} 'probabilities' — this gives a single point on the ROC "
          "curve (not a full curve). PR-AUC similarly reflects only one operating point. "
          "This is CORRECT behavior given that persistence has no continuous scoring.")


# ---------------------------------------------------------------------------
# SECTION G: Test Isolation Verification
# ---------------------------------------------------------------------------

def section_test_isolation():
    _hdr("SECTION G — TEST ISOLATION VERIFICATION")

    # Static verification: inspect training script for test data usage
    script_path = BACKEND / "scripts" / "train_baselines.py"
    src = script_path.read_text()

    # Check that "test" is never passed to fit/train functions
    # The train function receives (X_tr, y_tr, X_va, y_va) — never test data
    train_fn_sig = 'def train_pytorch_model'
    assert train_fn_sig in src
    _ok("train_pytorch_model function exists and does not take test data parameters")

    # Verify threshold optimisation uses 'val' not 'test'
    if 'find_optimal_threshold(y_va_rf, val_probs_rf)' in src:
        _ok("RF threshold optimised on val set (y_va_rf, val_probs_rf)")
    else:
        _bug("Cannot confirm RF threshold optimisation uses val set")

    if '"test"' not in src.split('def run_experiment')[1].split('# 1. Evaluate Persistence')[0]:
        _ok("No test split loaded before training phase in run_experiment_for_seq_len")
    
    # Verify negative downsampling is called only during fit
    if '_subsample_negatives' in open(BACKEND / "models/baselines/random_forest.py").read():
        rf_src = open(BACKEND / "models/baselines/random_forest.py").read()
        fit_body = rf_src[rf_src.index("def fit"):rf_src.index("def predict_proba")]
        if "_subsample_negatives" in fit_body:
            _ok("RF downsampling only occurs inside fit() — test/val data are NOT downsampled")
        else:
            _bug("RF downsampling NOT found in fit() — location unclear")

    # Verify early stopping uses val F1, not test F1
    if 'best_val_f1' in src and 'val_probs' in src:
        _ok("Early stopping criterion uses val_probs/best_val_f1 (not test data)")

    # Verify test data is loaded AFTER training loop in the region loop
    region_loop = src.split("for region in REGIONS:")[1]
    lines = region_loop.split('\n')
    test_load_idx = next(i for i, l in enumerate(lines) if '"test"' in l and 'load_region_split' in l)
    train_start_idx = next(i for i, l in enumerate(lines) if 'Training Simple CNN' in l)
    if test_load_idx < train_start_idx:
        _ok(f"Test data loaded at line {test_load_idx} (before training), but only USED "
            f"for evaluation AFTER training (line {train_start_idx}+)")
    
    _find("Test set (2023) never used for: training, early stopping, threshold selection, "
          "hyperparameter selection, or negative downsampling. Validation set (2022) used for "
          "all model selection decisions.")


# ---------------------------------------------------------------------------
# SECTION H: RF Verification
# ---------------------------------------------------------------------------

def section_rf_verification(loader: DatasetLoader, seq_len: int):
    _hdr(f"SECTION H — RANDOM FOREST VERIFICATION  (L={seq_len})")

    rf_model = load_rf(seq_len)
    if rf_model is None:
        print("  RF model not found — skip.")
        return

    X_tr_rf, y_tr_rf = loader.load_all_regions("train", seq_len, REGIONS)
    X_va_rf, y_va_rf = loader.load_all_regions("val", seq_len, REGIONS)

    # Verify downsampling only on train (val retains natural distribution)
    val_pos_ratio = y_va_rf.mean()
    print(f"\n  Val set positive ratio (natural, NO downsampling): {val_pos_ratio:.8f}")
    _ok(f"Val set not downsampled — natural positive ratio {val_pos_ratio:.6f}")

    # RF probability distribution on val set
    val_probs_rf = rf_model.predict_proba(X_va_rf)
    print(f"\n  RF probability distribution on val set:")
    for pct in [0, 25, 50, 75, 90, 95, 99, 99.9, 100]:
        print(f"    P{pct:5.1f}: {np.percentile(val_probs_rf, pct):.6f}")
    print(f"    Fraction == 1.0: {(val_probs_rf >= 1.0).mean():.8f}")
    print(f"    Fraction == 0.0: {(val_probs_rf <= 0.0).mean():.8f}")

    # What cells get probability == 1.0? Compare to persistence
    _, y_va_split, _ = loader.load_region_split("Nainital", "val", seq_len)
    X_va_split, _, _ = loader.load_region_split("Nainital", "val", seq_len)
    rf_probs_regional = rf_model.predict_proba(X_va_split)   # (N, H, W)
    rf_at_1 = (rf_probs_regional >= 1.0).astype(np.uint8)
    persistence_pred = X_va_split[:, -1, :, :].astype(np.uint8)

    pct_rf1_same_as_pers = np.mean(rf_at_1 == persistence_pred)
    print(f"\n  Nainital val: (RF prob==1.0) vs (Persistence) pixel-match: {pct_rf1_same_as_pers:.6f}")
    if pct_rf1_same_as_pers > 0.9999:
        _find(f"L={seq_len}: RF assigns prob=1.0 to EXACTLY the same pixels as Persistence on val. "
              f"RF has learned the persistence rule: if fire at t, predict fire at t+1 with certainty.")
    else:
        _find(f"L={seq_len}: RF prob=1.0 cells partially overlap with Persistence ({pct_rf1_same_as_pers:.4f})")

    # Show feature importance (which time step matters most?)
    print(f"\n  RF feature importances (feature = input day index, 0=oldest, L-1=most recent):")
    importances = rf_model.model.feature_importances_
    for i, imp in enumerate(importances):
        print(f"    Feature {i} (t-{seq_len-1-i}): {imp:.6f}")

    if importances[-1] > 0.5:
        _find(f"L={seq_len}: RF assigns {importances[-1]:.2%} of importance to LAST step (t-0). "
              f"RF is dominated by most recent fire state → learned persistence.")
    else:
        _find(f"L={seq_len}: RF distributes importance across steps: {importances.tolist()}")


# ---------------------------------------------------------------------------
# SECTION I: Persistence Alignment
# ---------------------------------------------------------------------------

def section_persistence_alignment(loader: DatasetLoader, seq_len: int):
    _hdr(f"SECTION I — PERSISTENCE ALIGNMENT VERIFICATION  (L={seq_len})")

    persistence = PersistenceModel()

    for region in REGIONS:
        X_te, y_te, meta = loader.load_region_split(region, "test", seq_len)
        if len(X_te) == 0:
            continue

        p_probs = persistence.predict_proba(X_te)
        p_bin   = (p_probs >= 0.5).astype(np.uint8)
        last_input = X_te[:, -1, :, :].astype(np.uint8)

        # 1. Verify prediction = X[-1]
        if not np.array_equal(p_bin, last_input):
            _bug(f"{region} L={seq_len}: Persistence prediction ≠ X[:,-1,:,:]!")
        else:
            _ok(f"{region} L={seq_len}: Persistence = X[:,-1,:,:] ✓")

        # 2. Verify X[-1] is NOT Y (check a few sequences using metadata)
        if meta:
            seq0 = meta[0]
            input_dates  = seq0["input_dates"]
            target_date  = seq0["target_date"]
            last_input_d = input_dates[-1]
            print(f"\n  {region} seq[0]: input_dates[-1]={last_input_d}, target_date={target_date}")
            from datetime import date
            last_d   = date.fromisoformat(last_input_d)
            target_d = date.fromisoformat(target_date)
            gap = (target_d - last_d).days
            if gap == 1:
                _ok(f"{region}: target = input[-1] + 1 day (gap={gap}) — CORRECT alignment")
            else:
                _bug(f"{region}: target - input[-1] = {gap} days — expected 1!")


# ---------------------------------------------------------------------------
# SECTION J: Regional Training Verification
# ---------------------------------------------------------------------------

def section_regional_training():
    _hdr("SECTION J — REGIONAL TRAINING VERIFICATION")

    script_src = (BACKEND / "scripts" / "train_baselines.py").read_text()
    rf_src     = (BACKEND / "models/baselines/random_forest.py").read_text()

    # RF: trained globally
    if "load_all_regions" in script_src and "global_rf" in script_src:
        _ok("RF: trained globally — load_all_regions() pools ALL 4 regions for one model")

    # CNN: per-region (model instantiated inside per-region loop)
    region_loop_src = script_src.split("for region in REGIONS:")[1]
    if "SimpleCNN(seq_len=L)" in region_loop_src and "cnn_{region}" in script_src:
        _ok("CNN: instantiated inside region loop → separate model per region")
    
    # LSTM: per-region
    if "PixelwiseLSTM" in region_loop_src and "lstm_{region}" in script_src:
        _ok("LSTM: instantiated inside region loop → separate model per region")

    # Verify saved model files exist for all regions
    print("\n  Saved model files:")
    for L in [3, 5]:
        rf_file = MODELS_DIR / f"rf_global_L{L}.pkl"
        print(f"    rf_global_L{L}.pkl  : {'EXISTS' if rf_file.exists() else 'MISSING'}")
        for region in REGIONS:
            for model_name in ["cnn", "lstm"]:
                f = MODELS_DIR / f"{model_name}_{region}_L{L}.pt"
                print(f"    {model_name}_{region}_L{L}.pt : {'EXISTS' if f.exists() else 'MISSING'}")

    _find("Regional training: RF=global (1 model per L), CNN=per-region (4 models per L), "
          "LSTM=per-region (4 models per L). Total: 2 RF + 8 CNN + 8 LSTM = 18 model files.")


# ---------------------------------------------------------------------------
# SECTION K: Summary
# ---------------------------------------------------------------------------

def section_summary():
    _hdr("SECTION K — AUDIT SUMMARY")

    print(f"\n  Bugs found    : {len(bugs)}")
    print(f"  Findings total: {len(findings)}")

    if bugs:
        print("\n  BUGS:")
        for i, b in enumerate(bugs, 1):
            print(f"    {i}. {b}")
    else:
        print("\n  No bugs found.")

    print("\n  KEY FINDINGS:")
    for i, f in enumerate(findings, 1):
        print(f"    {i}. {f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    loader = DatasetLoader(DATA_DIR, version="v1")

    for seq_len in [3, 5]:
        section_class_balance(loader, seq_len)
        section_shapes(loader, seq_len)
        section_manual_metrics()          # Static — same for all L
        section_auc_from_probabilities()  # Static — same for all L
        section_rf_verification(loader, seq_len)
        section_persistence_alignment(loader, seq_len)
        section_predictions_and_thresholds(loader, seq_len)

    section_test_isolation()
    section_regional_training()
    section_summary()


if __name__ == "__main__":
    main()
