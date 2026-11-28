#!/usr/bin/env python3
"""
Experiment D — Cross-Region Indian Transfer
============================================

Evaluates cross-regional transfer of the AttentionConvLSTM_L3 model
between geographically distinct Indian fire regions.

Research question:
    "How well does a model trained exclusively on one Indian fire region
     generalise to a spatially distinct Indian fire region with different
     vegetation, climate, and fire-season characteristics?"

Two transfer directions:
    D1: SOURCE = Uttarakhand (Nainital + Almora + Champawat combined)
        TARGET = Bijapur (Chhattisgarh)

    D2: SOURCE = Bijapur (Chhattisgarh)
        TARGET = Uttarakhand (Nainital + Almora + Champawat combined)

LEAKAGE CONTROLS (CRITICAL):
    - Threshold derived from SOURCE REGION VAL (2022) at best epoch.
    - TARGET TEST (2023) NEVER used for training, early stopping,
      threshold selection, or model selection.
    - IndiaFireDataset raises RuntimeError if split='test' is accessed
      without _allow_test=True.
    - Test data loaded ONLY in evaluate_on_target() after training is
      complete and threshold is frozen.

SPATIAL DIMENSION NOTE:
    Indian regions have different H x W grids:
        Nainital:  60 x 110
        Almora:    61 x 100
        Champawat: 90 x  71
        Bijapur:   80 x 100 (approx)
    When combining multiple source regions with different spatial dims,
    batch_size=1 is used automatically. PyTorch's default_collate cannot
    stack tensors of different H x W. The AttentionConvLSTM is fully
    convolutional and handles any spatial shape natively; the constraint
    is only in DataLoader batch-stacking (torch.stack).

Data splits:
    TRAIN: 2021 | VAL: 2022 | TEST: 2023

Model:
    AttentionConvLSTM_L3 (seq_len=3)
    Pretrained: Australia NSW Black Summer (2019-2020)
    Fine-tuned: SOURCE REGION TRAIN (2021)
    Threshold:  SOURCE REGION VAL (2022)
    Evaluated:  TARGET REGION TEST (2023)

USAGE:
    cd backend/
    python scripts/phase3c/experiment_d_cross_region.py
"""
from __future__ import annotations

import copy
import csv
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.baselines.metrics import calculate_metrics, find_optimal_threshold

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("firesight.experiment_d")

# ── Paths ─────────────────────────────────────────────────────────────────────
INDIA_DATA_ROOT = ROOT / "data" / "datasets" / "v1"
AUS_CKPT        = ROOT / "models" / "convlstm" / "checkpoints" / "AttentionConvLSTM_L3_best.pt"
OUT_DIR         = ROOT / "experiments" / "convlstm" / "cross_region"
RESULTS_DIR     = ROOT / "research_results" / "experiments" / "experiment_D"
REPORT_DIR      = ROOT / "reports"

# ── Hyperparameters (same as Experiment C / Stage 5) ─────────────────────────
SEQ_LEN           = 3
FT_LR             = 5e-5
FT_WEIGHT_DECAY   = 1e-4
FT_MAX_EPOCHS     = 30
FT_PATIENCE       = 7
FT_POS_WEIGHT_CAP = 200.0
FT_BATCH_SIZE     = 8    # used when all source regions share the same H x W
FT_SEED           = 42
MODEL_ARCH        = {"hidden_channels": [32, 16], "kernel_size": 3, "dropout": 0.1}

UTTARAKHAND_REGIONS = ["Nainital", "Almora", "Champawat"]
BIJAPUR_REGIONS     = ["Bijapur"]


# ── Dataset ───────────────────────────────────────────────────────────────────

class IndiaFireDataset(Dataset):
    """
    Loads one India region NPZ for a specific split.
    split='test' raises RuntimeError unless _allow_test=True.
    """
    def __init__(self, region: str, split: str, seq_len: int,
                 data_root: Path = INDIA_DATA_ROOT, _allow_test: bool = False):
        if split == "test" and not _allow_test:
            raise RuntimeError(
                f"IndiaFireDataset: split='test' blocked for {region}. "
                "Pass _allow_test=True only after training and threshold selection."
            )
        npz_path = Path(data_root) / region / split / f"sequences_L{seq_len}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"NPZ not found: {npz_path}")
        self.region  = region
        self.split   = split
        self.seq_len = seq_len
        with np.load(npz_path, allow_pickle=False) as d:
            self._X = d["X"].astype(np.float32)
            self._y = d["y"].astype(np.float32)
        n, t, h, w = self._X.shape
        logger.info(
            f"[{split.upper():5s}] {region:12s} L{seq_len}: "
            f"N={n:4d} T={t} H={h} W={w} "
            f"fire_cells={int(self._y.sum()):6d} "
            f"pos_ratio={self._y.sum()/max(1,self._y.size):.6f}"
        )

    @property
    def n_fire_cells(self) -> int:  return int(self._y.sum())
    @property
    def n_total_cells(self) -> int: return self._y.size
    @property
    def pos_ratio(self) -> float:   return self.n_fire_cells / max(1, self.n_total_cells)
    @property
    def spatial_shape(self) -> Tuple[int, int]: return self._X.shape[2], self._X.shape[3]
    @property
    def n_sequences(self) -> int:   return len(self._X)

    def __len__(self) -> int: return len(self._X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        X = torch.from_numpy(self._X[idx]).unsqueeze(1)  # [T,1,H,W]
        y = torch.from_numpy(self._y[idx]).unsqueeze(0)  # [1,H,W]
        return X, y


# ── Utilities ─────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        logger.info("CUDA GPU detected")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        logger.info("MPS (Apple Silicon) detected")
        return torch.device("mps")
    logger.info("No GPU — using CPU")
    return torch.device("cpu")


def _safe_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, str):
        return None
    try:
        return float(v)
    except Exception:
        return None


def compute_pos_weight(train_datasets: List[IndiaFireDataset], cap: float = 200.0) -> torch.Tensor:
    """Compute pos_weight from TRAIN only."""
    n_pos = sum(ds.n_fire_cells  for ds in train_datasets)
    n_neg = sum(ds.n_total_cells for ds in train_datasets) - n_pos
    raw   = n_neg / max(1, n_pos)
    capped = min(raw, cap)
    logger.info(
        f"  pos_weight: n_pos={n_pos} n_neg={n_neg} "
        f"raw={raw:.0f} capped={capped:.0f} (cap={cap})"
    )
    return torch.tensor([capped], dtype=torch.float32)


def _collect_predictions(model: nn.Module, loader: DataLoader,
                         device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Inference: model.eval() + no_grad(). Returns flat arrays."""
    model.eval()
    all_true, all_prob = [], []
    with torch.no_grad():
        for X_b, y_b in loader:
            X_b = X_b.to(device)
            logits = model(X_b)
            probs  = torch.sigmoid(logits).cpu().numpy()
            all_true.append(y_b.numpy().ravel())
            all_prob.append(probs.ravel())
    return np.concatenate(all_true), np.concatenate(all_prob)


def load_pretrained(checkpoint: Path, device: torch.device) -> nn.Module:
    model = AttentionConvLSTMModel(
        in_channels=1,
        hidden_channels=MODEL_ARCH["hidden_channels"],
        kernel_size=MODEL_ARCH["kernel_size"],
        dropout=MODEL_ARCH["dropout"],
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)
    n = sum(p.numel() for p in model.parameters())
    logger.info(f"Loaded pretrained: {checkpoint.name} ({n:,} params) -> {device}")
    return model


def make_loader(datasets: List[IndiaFireDataset], split: str) -> Tuple[DataLoader, int]:
    """
    Build a DataLoader from a list of datasets.
    Detects spatial-dim mismatches and uses batch_size=1 when needed.
    Returns (loader, effective_batch_size).
    """
    combined = ConcatDataset(datasets)
    shapes   = [ds.spatial_shape for ds in datasets]
    differ   = len(set(shapes)) > 1
    bs       = 1 if differ else FT_BATCH_SIZE
    if differ:
        logger.info(
            f"  [{split}] Spatial dims differ: {shapes} -> using batch_size=1 "
            "(ConvLSTM is fully convolutional; constraint is only in DataLoader stacking)"
        )
    shuffle = (split == "train")
    loader  = DataLoader(combined, batch_size=bs, shuffle=shuffle,
                         num_workers=0, drop_last=False)
    return loader, bs


# ── Training ──────────────────────────────────────────────────────────────────

def train_on_source(
    model: nn.Module,
    source_regions: List[str],
    exp_name: str,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """
    Fine-tune on SOURCE TRAIN (2021). Threshold from SOURCE VAL (2022).
    TARGET TEST is never loaded here.
    """
    logger.info(f"\n{'='*70}")
    logger.info(f"TRAINING  source={source_regions}  exp={exp_name}")
    logger.info(f"{'='*70}")

    train_datasets = [IndiaFireDataset(r, "train", SEQ_LEN) for r in source_regions]
    val_datasets   = [IndiaFireDataset(r, "val",   SEQ_LEN) for r in source_regions]

    train_loader, _ = make_loader(train_datasets, "train")
    val_loader,   _ = make_loader(val_datasets,   "val")

    logger.info(
        f"  Combined train: {sum(ds.n_sequences for ds in train_datasets)} seqs"
        f" | val: {sum(ds.n_sequences for ds in val_datasets)} seqs"
    )

    # pos_weight from TRAIN only
    pos_weight = compute_pos_weight(train_datasets, cap=FT_POS_WEIGHT_CAP).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")

    model      = model.to(device)
    optimizer  = optim.Adam(model.parameters(), lr=FT_LR, weight_decay=FT_WEIGHT_DECAY)
    sched      = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FT_MAX_EPOCHS, eta_min=FT_LR / 100
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    total_train_seqs  = sum(ds.n_sequences  for ds in train_datasets)
    total_train_fires = sum(ds.n_fire_cells for ds in train_datasets)
    total_train_cells = sum(ds.n_total_cells for ds in train_datasets)

    config = {
        "experiment_name":        exp_name,
        "experiment":             "D",
        "model_class":            "AttentionConvLSTMModel",
        "n_parameters":           n_params,
        "seq_len":                SEQ_LEN,
        "source_regions":         source_regions,
        "stage":                  "experiment_D_cross_region",
        "pretrained_from":        "Australia_Stage3 (AttentionConvLSTM_L3_best.pt)",
        "fine_tuning_strategy":   "full_model",
        "seed":                   FT_SEED,
        "max_epochs":             FT_MAX_EPOCHS,
        "patience":               FT_PATIENCE,
        "lr":                     FT_LR,
        "weight_decay":           FT_WEIGHT_DECAY,
        "pos_weight_cap":         FT_POS_WEIGHT_CAP,
        "pos_weight_actual":      float(pos_weight.item()),
        "optimizer":              "Adam",
        "scheduler":              "CosineAnnealingLR",
        "early_stopping_metric":  "val_pr_auc",
        "threshold_protocol":     {
            "primary": "val_derived: find_optimal_threshold on SOURCE VAL at best epoch",
            "note":    "Frozen BEFORE target test evaluation. Target test never used.",
        },
        "device":                 str(device),
        "train_split":            "India TRAIN 2021",
        "val_split":              "India VAL 2022 (SOURCE region only)",
        "test_note":              "India TEST 2023 NEVER loaded during training",
        "total_train_sequences":  total_train_seqs,
        "total_train_fire_cells": total_train_fires,
        "train_pos_ratio":        round(total_train_fires / max(1, total_train_cells), 8),
        "model_hidden_channels":  MODEL_ARCH["hidden_channels"],
        "model_kernel_size":      MODEL_ARCH["kernel_size"],
        "model_dropout":          MODEL_ARCH["dropout"],
        "dataset_version":        "v1",
        "spatial_shape_note":     "batch_size=1 used when source regions have different H x W",
    }
    config_path = out_dir / f"{exp_name}_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info(f"Config saved: {config_path}")

    set_seed(FT_SEED)

    best_val_pr_auc    = -1.0
    best_epoch         = -1
    best_state         = None
    best_val_metrics   = {}
    best_val_threshold = 0.5
    epochs_no_improve  = 0
    history: List[Dict] = []
    ckpt_path = out_dir / f"{exp_name}_best.pt"

    t_start = time.time()

    for epoch in range(FT_MAX_EPOCHS):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0
        for X_b, y_b in train_loader:
            X_b = X_b.to(device)
            y_b = y_b.to(device)
            optimizer.zero_grad()
            logits = model(X_b)
            loss   = criterion(logits, y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches  += 1

        sched.step()
        avg_loss   = epoch_loss / max(1, n_batches)
        current_lr = sched.get_last_lr()[0]

        # Val on SOURCE only — target test never touched
        y_true_v, y_prob_v = _collect_predictions(model, val_loader, device)
        val_thresh  = find_optimal_threshold(y_true_v, y_prob_v)
        val_metrics = calculate_metrics(y_true_v, y_prob_v, threshold=val_thresh)

        val_pr_auc = _safe_float(val_metrics.get("pr_auc")) or 0.0
        val_f1     = _safe_float(val_metrics.get("f1"))     or 0.0
        val_iou    = _safe_float(val_metrics.get("iou"))    or 0.0

        history.append({
            "epoch":         epoch + 1,
            "train_loss":    round(avg_loss, 6),
            "lr":            round(current_lr, 8),
            "val_pr_auc":    round(val_pr_auc, 6),
            "val_f1":        round(val_f1, 6),
            "val_iou":       round(val_iou, 6),
            "val_threshold": round(val_thresh, 6),
        })

        logger.info(
            f"  Ep {epoch+1:2d}/{FT_MAX_EPOCHS} | loss={avg_loss:.4f} "
            f"| SRC VAL PR-AUC={val_pr_auc:.4f} F1={val_f1:.4f} IoU={val_iou:.4f} "
            f"| thresh={val_thresh:.4f} | lr={current_lr:.2e}"
        )

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc    = val_pr_auc
            best_epoch         = epoch + 1
            best_state         = copy.deepcopy(model.state_dict())
            best_val_metrics   = dict(val_metrics)
            best_val_threshold = float(val_thresh)  # PRIMARY — frozen here
            epochs_no_improve  = 0
            torch.save(best_state, ckpt_path)
            logger.info(
                f"    NEW BEST val PR-AUC={val_pr_auc:.4f} thresh={val_thresh:.4f}"
                f" -> {ckpt_path.name}"
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= FT_PATIENCE:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    training_time = time.time() - t_start

    result = {
        "best_epoch":         best_epoch,
        "total_epochs":       len(history),
        "training_time_sec":  round(training_time, 1),
        "best_val_pr_auc":    round(best_val_pr_auc, 6),
        "best_val_metrics":   best_val_metrics,
        "best_val_threshold": round(best_val_threshold, 6),
        "history":            history,
        "checkpoint_path":    str(ckpt_path),
        "config_path":        str(config_path),
    }
    res_path = out_dir / f"{exp_name}_train_result.json"
    with open(res_path, "w") as f:
        json.dump(json.loads(json.dumps(result, default=str)), f, indent=2)
    logger.info(f"Train result saved: {res_path}")

    return result


# ── Target evaluation ─────────────────────────────────────────────────────────

def evaluate_on_target(
    model: nn.Module,
    target_regions: List[str],
    val_threshold: float,
    ckpt_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Evaluate on TARGET TEST (2023). Called ONLY after training is done
    and val_threshold is frozen.
    PRIMARY  = val_threshold (frozen from SOURCE VAL)
    SECONDARY = test-optimal threshold (diagnostic only)
    """
    logger.info(f"\n{'='*70}")
    logger.info(f"EVALUATING  target={target_regions}")
    logger.info(f"PRIMARY threshold (SOURCE VAL frozen): {val_threshold:.6f}")
    logger.info("TARGET TEST loaded here for the first time.")
    logger.info(f"{'='*70}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    all_true, all_prob = [], []
    per_region: List[Dict] = []

    for region in target_regions:
        test_ds = IndiaFireDataset(region, "test", SEQ_LEN, _allow_test=True)
        test_loader, _ = make_loader([test_ds], "test")

        y_true_r, y_prob_r = _collect_predictions(model, test_loader, device)
        assert np.all(np.isfinite(y_prob_r)), f"NaN/Inf in predictions for {region}"

        r_prim = calculate_metrics(y_true_r, y_prob_r, threshold=val_threshold)
        logger.info(
            f"  [{region:12s}] PRIMARY: "
            f"IoU={_safe_float(r_prim.get('iou')):.4f} "
            f"F1={_safe_float(r_prim.get('f1')):.4f} "
            f"PR-AUC={_safe_float(r_prim.get('pr_auc')):.4f}"
        )

        per_region.append({
            "region":          region,
            "n_sequences":     test_ds.n_sequences,
            "n_fire_cells":    test_ds.n_fire_cells,
            "n_total_cells":   test_ds.n_total_cells,
            "spatial_shape":   list(test_ds.spatial_shape),
            "primary_metrics": {
                k: _safe_float(r_prim.get(k))
                for k in ["iou", "f1", "precision", "recall", "pr_auc", "roc_auc"]
            },
        })

        all_true.append(y_true_r)
        all_prob.append(y_prob_r)

    y_true_c = np.concatenate(all_true)
    y_prob_c = np.concatenate(all_prob)

    prim  = calculate_metrics(y_true_c, y_prob_c, threshold=val_threshold)
    t_opt = find_optimal_threshold(y_true_c, y_prob_c)
    sec   = calculate_metrics(y_true_c, y_prob_c, threshold=t_opt)

    logger.info(
        f"\n  COMBINED PRIMARY (val_thresh={val_threshold:.4f}): "
        f"IoU={_safe_float(prim.get('iou')):.4f} "
        f"F1={_safe_float(prim.get('f1')):.4f} "
        f"Prec={_safe_float(prim.get('precision')):.4f} "
        f"Rec={_safe_float(prim.get('recall')):.4f} "
        f"PR-AUC={_safe_float(prim.get('pr_auc')):.4f} "
        f"ROC-AUC={_safe_float(prim.get('roc_auc')):.4f}"
    )
    logger.info(
        f"  COMBINED SECONDARY/diag (test_thresh={t_opt:.4f}): "
        f"IoU={_safe_float(sec.get('iou')):.4f} "
        f"F1={_safe_float(sec.get('f1')):.4f}"
    )

    return {
        "target_regions":     target_regions,
        "n_sequences_total":  sum(r["n_sequences"]  for r in per_region),
        "n_fire_cells_total": sum(r["n_fire_cells"] for r in per_region),
        "threshold_protocol": "PRIMARY: frozen from SOURCE VAL (2022) at best epoch",
        "primary_threshold":  round(float(val_threshold), 6),
        "primary_metrics": {
            k: _safe_float(prim.get(k))
            for k in ["iou", "f1", "precision", "recall", "pr_auc", "roc_auc"]
        },
        "secondary_threshold_diagnostic": round(float(t_opt), 6),
        "secondary_metrics_diagnostic": {
            k: _safe_float(sec.get(k))
            for k in ["iou", "f1", "precision", "recall", "pr_auc", "roc_auc"]
        },
        "secondary_note": (
            "DIAGNOSTIC ONLY. Test-optimal threshold post-hoc. "
            "Do NOT use for primary claims."
        ),
        "per_region_results": per_region,
    }


# ── One full direction ─────────────────────────────────────────────────────────

def run_direction(
    exp_name: str,
    source_regions: List[str],
    target_regions: List[str],
    device: torch.device,
) -> Dict[str, Any]:
    logger.info(f"\n{'#'*70}")
    logger.info(f"# {exp_name}")
    logger.info(f"# Source: {source_regions}  ->  Target: {target_regions}")
    logger.info(f"{'#'*70}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model    = load_pretrained(AUS_CKPT, device)
    n_params = sum(p.numel() for p in model.parameters())

    train_result = train_on_source(model, source_regions, exp_name, device, OUT_DIR)

    ckpt_path     = OUT_DIR / f"{exp_name}_best.pt"
    val_threshold = train_result["best_val_threshold"]
    target_eval   = evaluate_on_target(model, target_regions, val_threshold, ckpt_path, device)

    return {
        "experiment_name": exp_name,
        "source_regions":  source_regions,
        "target_regions":  target_regions,
        "n_parameters":    n_params,
        "config": {
            "model":                   "AttentionConvLSTM_L3",
            "seq_len":                 SEQ_LEN,
            "pretrained_from":         "Australia_NSW_BlackSummer",
            "n_parameters":            n_params,
            "hidden_channels":         MODEL_ARCH["hidden_channels"],
            "kernel_size":             MODEL_ARCH["kernel_size"],
            "dropout":                 MODEL_ARCH["dropout"],
            "lr":                      FT_LR,
            "max_epochs":              FT_MAX_EPOCHS,
            "patience":                FT_PATIENCE,
            "pos_weight_cap":          FT_POS_WEIGHT_CAP,
            "batch_size_note":         "batch_size=1 for mixed spatial dims, else 8",
            "seed":                    FT_SEED,
            "optimizer":               "Adam",
            "loss":                    "BCEWithLogitsLoss",
            "checkpoint_selection":    "val_pr_auc",
            "dataset_version":         "v1",
        },
        "training":     train_result,
        "target_eval":  target_eval,
    }


# ── Save results ──────────────────────────────────────────────────────────────

def save_results(d1: Dict, d2: Dict) -> Dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    d1_pm = d1["target_eval"]["primary_metrics"]
    d2_pm = d2["target_eval"]["primary_metrics"]

    results = {
        "experiment":    "D",
        "description":   "Cross-region Indian transfer: Uttarakhand <-> Bijapur",
        "status":        "COMPLETED",
        "result_type":   "MODEL-PREDICTED",
        "generated_at":  time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model":         "AttentionConvLSTM_L3",
        "pretrained_on": "Australia_NSW_BlackSummer",
        "threshold_protocol": {
            "primary":        "frozen from SOURCE VAL (2022) at best epoch",
            "secondary":      "test-optimal (diagnostic only)",
            "leakage_status": "PASS — target test never used for threshold or model selection",
        },
        "D1": {
            "description":       "Train on Uttarakhand (Nainital+Almora+Champawat), Test on Bijapur",
            "source_regions":    d1["source_regions"],
            "target_regions":    d1["target_regions"],
            "source_train":      "India TRAIN 2021",
            "source_val":        "India VAL 2022",
            "target_test":       "India TEST 2023",
            "best_epoch":        d1["training"]["best_epoch"],
            "total_epochs":      d1["training"]["total_epochs"],
            "training_time_sec": d1["training"]["training_time_sec"],
            "primary_threshold": d1["target_eval"]["primary_threshold"],
            "n_test_sequences":  d1["target_eval"]["n_sequences_total"],
            "n_test_fire_cells": d1["target_eval"]["n_fire_cells_total"],
            "iou":               d1_pm.get("iou"),
            "f1":                d1_pm.get("f1"),
            "precision":         d1_pm.get("precision"),
            "recall":            d1_pm.get("recall"),
            "pr_auc":            d1_pm.get("pr_auc"),
            "roc_auc":           d1_pm.get("roc_auc"),
            "checkpoint":        f"experiments/convlstm/cross_region/{d1['experiment_name']}_best.pt",
        },
        "D2": {
            "description":       "Train on Bijapur, Test on Uttarakhand (Nainital+Almora+Champawat)",
            "source_regions":    d2["source_regions"],
            "target_regions":    d2["target_regions"],
            "source_train":      "India TRAIN 2021",
            "source_val":        "India VAL 2022",
            "target_test":       "India TEST 2023",
            "best_epoch":        d2["training"]["best_epoch"],
            "total_epochs":      d2["training"]["total_epochs"],
            "training_time_sec": d2["training"]["training_time_sec"],
            "primary_threshold": d2["target_eval"]["primary_threshold"],
            "n_test_sequences":  d2["target_eval"]["n_sequences_total"],
            "n_test_fire_cells": d2["target_eval"]["n_fire_cells_total"],
            "iou":               d2_pm.get("iou"),
            "f1":                d2_pm.get("f1"),
            "precision":         d2_pm.get("precision"),
            "recall":            d2_pm.get("recall"),
            "pr_auc":            d2_pm.get("pr_auc"),
            "roc_auc":           d2_pm.get("roc_auc"),
            "checkpoint":        f"experiments/convlstm/cross_region/{d2['experiment_name']}_best.pt",
        },
        "comparison_with_ABC": {
            "note":       "A/B/C values from existing experiment JSON files",
            "A_best_iou": 0.283780, "A_best_f1": 0.442100,
            "B_UK_iou":   0.115317, "B_UK_f1":   0.206681,
            "B_CG_iou":   0.148360, "B_CG_f1":   0.258386,
            "C_UK_iou":   0.119401, "C_UK_f1":   0.213101,
            "C_CG_iou":   0.153098, "C_CG_f1":   0.265542,
            "D1_iou":     d1_pm.get("iou"), "D1_f1": d1_pm.get("f1"),
            "D2_iou":     d2_pm.get("iou"), "D2_f1": d2_pm.get("f1"),
        },
    }

    json_path = RESULTS_DIR / "experiment_D_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results JSON: {json_path}")

    csv_path = RESULTS_DIR / "experiment_D_metrics.csv"
    fields = ["experiment","training_domain","test_domain","threshold","best_epoch",
              "n_test_sequences","n_test_fire_cells","iou","f1","precision","recall","pr_auc","roc_auc"]
    rows = [
        {
            "experiment":       "D1_UK_to_Bijapur",
            "training_domain":  "Uttarakhand (Nainital+Almora+Champawat)",
            "test_domain":      "Bijapur",
            "threshold":        d1["target_eval"]["primary_threshold"],
            "best_epoch":       d1["training"]["best_epoch"],
            "n_test_sequences": d1["target_eval"]["n_sequences_total"],
            "n_test_fire_cells":d1["target_eval"]["n_fire_cells_total"],
            "iou":       d1_pm.get("iou"),   "f1":        d1_pm.get("f1"),
            "precision": d1_pm.get("precision"), "recall": d1_pm.get("recall"),
            "pr_auc":    d1_pm.get("pr_auc"),    "roc_auc": d1_pm.get("roc_auc"),
        },
        {
            "experiment":       "D2_Bijapur_to_UK",
            "training_domain":  "Bijapur",
            "test_domain":      "Uttarakhand (Nainital+Almora+Champawat)",
            "threshold":        d2["target_eval"]["primary_threshold"],
            "best_epoch":       d2["training"]["best_epoch"],
            "n_test_sequences": d2["target_eval"]["n_sequences_total"],
            "n_test_fire_cells":d2["target_eval"]["n_fire_cells_total"],
            "iou":       d2_pm.get("iou"),   "f1":        d2_pm.get("f1"),
            "precision": d2_pm.get("precision"), "recall": d2_pm.get("recall"),
            "pr_auc":    d2_pm.get("pr_auc"),    "roc_auc": d2_pm.get("roc_auc"),
        },
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    logger.info(f"Metrics CSV: {csv_path}")

    return results


# ── Report ────────────────────────────────────────────────────────────────────

def generate_report(d1: Dict, d2: Dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "experiment_D_report.md"

    d1_pm = d1["target_eval"]["primary_metrics"]
    d2_pm = d2["target_eval"]["primary_metrics"]
    d1_tr = d1["training"]
    d2_tr = d2["training"]

    def f(v, dec=4): return f"{v:.{dec}f}" if v is not None else "N/A"

    lines = [
        "# Experiment D — Cross-Region Indian Transfer",
        "",
        f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "**Status:** COMPLETED",
        "",
        "---",
        "## 1. Objective",
        "",
        "Evaluate cross-regional transfer capability of AttentionConvLSTM_L3",
        "between two geographically and climatically distinct Indian fire regions.",
        "",
        "- **D1:** Uttarakhand (Nainital + Almora + Champawat) → Bijapur (Chhattisgarh)",
        "- **D2:** Bijapur (Chhattisgarh) → Uttarakhand (Nainital + Almora + Champawat)",
        "",
        "---",
        "## 2. Dataset",
        "",
        "All data from FireSight v1 India dataset (NASA FIRMS VIIRS detections).",
        "",
        "| Region | State | Spatial shape | Split years |",
        "|--------|-------|--------------|-------------|",
        "| Nainital | Uttarakhand | 60 × 110 | 2021 / 2022 / 2023 |",
        "| Almora | Uttarakhand | 61 × 100 | 2021 / 2022 / 2023 |",
        "| Champawat | Uttarakhand | 90 × 71 | 2021 / 2022 / 2023 |",
        "| Bijapur | Chhattisgarh | varies | 2021 / 2022 / 2023 |",
        "",
        "Regions have different spatial dimensions. batch_size=1 was used when",
        "combining multiple source regions. The AttentionConvLSTM is fully",
        "convolutional and handles any H×W natively.",
        "",
        "---",
        "## 3. Temporal Split",
        "",
        "| Split | Year | Purpose |",
        "|-------|------|---------|",
        "| TRAIN | 2021 | Gradient updates |",
        "| VAL | 2022 | Early stopping + threshold selection (SOURCE only) |",
        "| TEST | 2023 | Final evaluation (TARGET region only) |",
        "",
        "---",
        "## 4. Model Configuration",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        "| Model | AttentionConvLSTM_L3 |",
        f"| Parameters | {d1['n_parameters']:,} |",
        f"| Sequence length | {SEQ_LEN} frames |",
        f"| Hidden channels | {MODEL_ARCH['hidden_channels']} |",
        f"| Kernel size | {MODEL_ARCH['kernel_size']} |",
        f"| Dropout | {MODEL_ARCH['dropout']} |",
        "| Optimizer | Adam |",
        f"| Learning rate | {FT_LR} |",
        f"| Weight decay | {FT_WEIGHT_DECAY} |",
        f"| Max epochs | {FT_MAX_EPOCHS} |",
        f"| Patience | {FT_PATIENCE} |",
        f"| Positive weight cap | {FT_POS_WEIGHT_CAP} |",
        "| Batch size | 1 (mixed H×W) or 8 (uniform H×W) |",
        f"| Random seed | {FT_SEED} |",
        "| Pretrained from | Australia NSW Black Summer (Stage 3) |",
        "| Dataset version | v1 |",
        "",
        "---",
        "## 5. Threshold Protocol",
        "",
        "**PRIMARY:** `find_optimal_threshold()` on SOURCE REGION VAL (2022) at best epoch.",
        "Frozen before target test evaluation. Used for all primary metric claims.",
        "",
        "**SECONDARY (diagnostic only):** test-optimal threshold computed post-hoc.",
        "Not used for primary claims. Reported for scientific transparency.",
        "",
        "---",
        "## 6. Leakage Controls",
        "",
        "1. `IndiaFireDataset(split='test')` raises `RuntimeError` unless `_allow_test=True`.",
        "2. PRIMARY threshold derived from SOURCE VAL only.",
        "3. Model selection (early stopping) uses SOURCE VAL PR-AUC.",
        "4. TARGET TEST evaluated exactly once, after training complete.",
        "5. `pos_weight` from SOURCE TRAIN only.",
        "6. TRAIN/VAL/TEST splits are temporally disjoint (2021/2022/2023).",
        "",
        "---",
        "## 7. D1 Results — Uttarakhand → Bijapur",
        "",
        f"- Best epoch (SOURCE VAL): {d1_tr['best_epoch']}",
        f"- Total epochs: {d1_tr['total_epochs']}",
        f"- Training time: {d1_tr['training_time_sec']:.1f} s",
        f"- SOURCE VAL best PR-AUC: {d1_tr['best_val_pr_auc']:.6f}",
        f"- PRIMARY threshold (frozen): {d1['target_eval']['primary_threshold']:.6f}",
        f"- Test sequences: {d1['target_eval']['n_sequences_total']}",
        f"- Test fire cells: {d1['target_eval']['n_fire_cells_total']}",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| IoU | {f(d1_pm.get('iou'))} |",
        f"| F1 | {f(d1_pm.get('f1'))} |",
        f"| Precision | {f(d1_pm.get('precision'))} |",
        f"| Recall | {f(d1_pm.get('recall'))} |",
        f"| PR-AUC | {f(d1_pm.get('pr_auc'))} |",
        f"| ROC-AUC | {f(d1_pm.get('roc_auc'))} |",
        "",
        "---",
        "## 8. D2 Results — Bijapur → Uttarakhand",
        "",
        f"- Best epoch (SOURCE VAL): {d2_tr['best_epoch']}",
        f"- Total epochs: {d2_tr['total_epochs']}",
        f"- Training time: {d2_tr['training_time_sec']:.1f} s",
        f"- SOURCE VAL best PR-AUC: {d2_tr['best_val_pr_auc']:.6f}",
        f"- PRIMARY threshold (frozen): {d2['target_eval']['primary_threshold']:.6f}",
        f"- Test sequences: {d2['target_eval']['n_sequences_total']}",
        f"- Test fire cells: {d2['target_eval']['n_fire_cells_total']}",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| IoU | {f(d2_pm.get('iou'))} |",
        f"| F1 | {f(d2_pm.get('f1'))} |",
        f"| Precision | {f(d2_pm.get('precision'))} |",
        f"| Recall | {f(d2_pm.get('recall'))} |",
        f"| PR-AUC | {f(d2_pm.get('pr_auc'))} |",
        f"| ROC-AUC | {f(d2_pm.get('roc_auc'))} |",
        "",
        "---",
        "## 9. Cross-Experiment Comparison",
        "",
        "| Experiment | Training Domain | Test Domain | IoU | F1 | PR-AUC | ROC-AUC |",
        "|------------|----------------|-------------|-----|----|--------|---------|",
        "| A (best) | Australia NSW | Australia NSW | 0.2838 | 0.4421 | 0.2460 | 0.7511 |",
        "| B UK | Australia NSW | Uttarakhand | 0.1153 | 0.2067 | 0.0605 | 0.5945 |",
        "| B CG | Australia NSW | Bijapur | 0.1484 | 0.2584 | 0.1266 | 0.6347 |",
        "| C UK | Aus+UK | Uttarakhand | 0.1194 | 0.2131 | 0.0635 | 0.6664 |",
        "| C CG | Aus+CG | Bijapur | 0.1531 | 0.2655 | 0.1317 | N/A |",
        f"| **D1 (UK→CG)** | Uttarakhand | Bijapur | **{f(d1_pm.get('iou'))}** | **{f(d1_pm.get('f1'))}** | {f(d1_pm.get('pr_auc'))} | {f(d1_pm.get('roc_auc'))} |",
        f"| **D2 (CG→UK)** | Bijapur | Uttarakhand | **{f(d2_pm.get('iou'))}** | **{f(d2_pm.get('f1'))}** | {f(d2_pm.get('pr_auc'))} | {f(d2_pm.get('roc_auc'))} |",
        "",
        "---",
        "## 10. Limitations",
        "",
        "1. PRIMARY threshold is from SOURCE VAL. In operational cross-region transfer",
        "   the optimal threshold for the target domain may differ.",
        "2. Uttarakhand source combines 3 districts (different H×W); Bijapur is 1.",
        "   This asymmetry limits direct D1/D2 comparability.",
        "3. Binary fire masks do not encode spatial resolution differences between",
        "   Himalayan foothills and Deccan plateau forest types.",
        "",
        "---",
        "## 11. Reproducibility",
        "",
        f"- Seed: {FT_SEED}",
        "- Pretrained checkpoint: models/convlstm/checkpoints/AttentionConvLSTM_L3_best.pt",
        "- D1 checkpoint: experiments/convlstm/cross_region/D1_UK_to_Bijapur_best.pt",
        "- D2 checkpoint: experiments/convlstm/cross_region/D2_Bijapur_to_UK_best.pt",
        "- Results: research_results/experiments/experiment_D/",
        "",
        "*Generated by scripts/phase3c/experiment_d_cross_region.py*",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"Report saved: {path}")


# ── Figures ───────────────────────────────────────────────────────────────────

def generate_figures(results: Dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        FIGS = ROOT / "research_results" / "figures"
        FIGS.mkdir(parents=True, exist_ok=True)

        labels = [
            "A\n(Aus→Aus)", "B\n(Aus→UK)", "B\n(Aus→CG)",
            "C\n(Aus+UK→UK)", "C\n(Aus+CG→CG)", "D1\n(UK→CG)", "D2\n(CG→UK)",
        ]
        colors = ["#4C96D7","#FF8C42","#FF8C42","#59C3C3","#59C3C3","#E84855","#E84855"]

        for metric_key, ylabel, title_suffix, fig_file in [
            ("iou",  "IoU (Intersection over Union)", "IoU",  "experiment_ABCD_iou_comparison.png"),
            ("f1",   "F1 Score",                       "F1",   "experiment_ABCD_f1_comparison.png"),
        ]:
            ref_vals = {
                "iou": [0.28378, 0.115317, 0.14836, 0.119401, 0.153098],
                "f1":  [0.44211, 0.206681, 0.258386, 0.213101, 0.265542],
            }
            vals = ref_vals[metric_key] + [
                results["D1"].get(metric_key),
                results["D2"].get(metric_key),
            ]

            fig, ax = plt.subplots(figsize=(13, 7))
            bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=0.8, width=0.6)
            for bar, val in zip(bars, vals):
                if val is not None:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                            f"{val:.4f}", ha="center", va="bottom", fontsize=10,
                            fontweight="bold", color="#333")

            for x in [0.5, 2.5, 4.5]:
                ax.axvline(x=x, color="#bbb", linestyle="--", linewidth=0.9, alpha=0.7)

            valid = [v for v in vals if v is not None]
            ymax  = max(valid) * 1.20 if valid else 0.5
            for gx, glabel, gcol in [
                (0.0, "Exp A", "#4C96D7"), (1.5, "Exp B", "#FF8C42"),
                (3.5, "Exp C", "#59C3C3"), (5.5, "Exp D", "#E84855"),
            ]:
                ax.text(gx, ymax * 0.96, glabel, fontsize=9, color=gcol,
                        ha="center", fontweight="bold")

            ax.set_xlabel("Experiment (Training Domain → Test Domain)", fontsize=12, labelpad=10)
            ax.set_ylabel(ylabel, fontsize=12, labelpad=10)
            ax.set_title(
                f"FireSight AI — ConvLSTM Cross-Domain Transfer {title_suffix} Comparison\n"
                "Experiments A / B / C / D  |  Primary threshold: frozen from source val set",
                fontsize=13, fontweight="bold", pad=14,
            )
            ax.set_ylim(0, ymax)
            ax.grid(axis="y", alpha=0.25, linestyle="--")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            legend = [
                mpatches.Patch(color="#4C96D7", label="A — International baseline"),
                mpatches.Patch(color="#FF8C42", label="B — Zero-shot transfer"),
                mpatches.Patch(color="#59C3C3", label="C — Region-specific fine-tuning"),
                mpatches.Patch(color="#E84855", label="D — Cross-region Indian transfer"),
            ]
            ax.legend(handles=legend, loc="upper right", fontsize=9, framealpha=0.85)
            plt.tight_layout()
            fig_path = FIGS / fig_file
            plt.savefig(fig_path, dpi=300, bbox_inches="tight")
            logger.info(f"Figure saved: {fig_path}")
            plt.close()

    except ImportError:
        logger.warning("matplotlib not installed — skipping figures")
    except Exception as exc:
        logger.error(f"Figure generation failed: {exc}", exc_info=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    logger.info("=" * 70)
    logger.info("FireSight AI — Experiment D: Cross-Region Indian Transfer")
    logger.info("=" * 70)
    logger.info(f"AUS checkpoint : {AUS_CKPT}")
    logger.info(f"India data root: {INDIA_DATA_ROOT}")
    logger.info(f"Output dir     : {OUT_DIR}")
    logger.info(f"Results dir    : {RESULTS_DIR}")

    # Validate all required files
    if not AUS_CKPT.exists():
        logger.error(f"Missing checkpoint: {AUS_CKPT}")
        sys.exit(1)
    for region in UTTARAKHAND_REGIONS + BIJAPUR_REGIONS:
        for split in ["train", "val", "test"]:
            npz = INDIA_DATA_ROOT / region / split / f"sequences_L{SEQ_LEN}.npz"
            if not npz.exists():
                logger.error(f"Missing NPZ: {npz}")
                sys.exit(1)
    logger.info("All required files verified.")

    device = detect_device()

    # D1: Uttarakhand -> Bijapur
    d1 = run_direction(
        exp_name       = "D1_UK_to_Bijapur",
        source_regions = UTTARAKHAND_REGIONS,
        target_regions = BIJAPUR_REGIONS,
        device         = device,
    )

    # D2: Bijapur -> Uttarakhand
    d2 = run_direction(
        exp_name       = "D2_Bijapur_to_UK",
        source_regions = BIJAPUR_REGIONS,
        target_regions = UTTARAKHAND_REGIONS,
        device         = device,
    )

    results = save_results(d1, d2)
    generate_report(d1, d2)
    generate_figures(results)

    d1_pm = d1["target_eval"]["primary_metrics"]
    d2_pm = d2["target_eval"]["primary_metrics"]

    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENT D COMPLETE")
    logger.info("=" * 70)
    logger.info(
        f"D1 UK->CG: IoU={d1_pm.get('iou'):.4f} F1={d1_pm.get('f1'):.4f} "
        f"PR-AUC={d1_pm.get('pr_auc'):.4f} ROC-AUC={d1_pm.get('roc_auc'):.4f}"
    )
    logger.info(
        f"D2 CG->UK: IoU={d2_pm.get('iou'):.4f} F1={d2_pm.get('f1'):.4f} "
        f"PR-AUC={d2_pm.get('pr_auc'):.4f} ROC-AUC={d2_pm.get('roc_auc'):.4f}"
    )
    logger.info(f"  JSON   : {RESULTS_DIR}/experiment_D_results.json")
    logger.info(f"  CSV    : {RESULTS_DIR}/experiment_D_metrics.csv")
    logger.info(f"  Report : {REPORT_DIR}/experiment_D_report.md")
    logger.info(f"  D1 ckpt: {OUT_DIR}/D1_UK_to_Bijapur_best.pt")
    logger.info(f"  D2 ckpt: {OUT_DIR}/D2_Bijapur_to_UK_best.pt")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
