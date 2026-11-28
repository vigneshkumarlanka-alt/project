#!/usr/bin/env python3
"""
Phase 3C Stage 5 — India Fine-Tuning / Region-Specific Adaptation
==================================================================

Fine-tunes all four Australia-pretrained ConvLSTM-family models on each of
the four India pilot regions. 16 fine-tuning runs total (4 models × 4 regions).

Research question (Stage 5 component):
  "How much can region-specific adaptation improve the zero-shot transfer
   performance of a spatiotemporal wildfire-spread model?"

THRESHOLD PROTOCOL (approved correction):
  PRIMARY threshold: derived from India VAL (2022) predictions at the best epoch.
    -> Used for all final binary metrics: IoU, F1, Precision, Recall.
    -> Never informed by test labels.
  SECONDARY threshold: test-optimal (diagnostic only, clearly labelled).
    -> NOT used for primary claims.
    -> Reported for scientific transparency only.

DATA PROTOCOL:
  India TRAIN (2021): gradient updates only
  India VAL   (2022): early stopping, model selection, threshold selection
  India TEST  (2023): final evaluation exactly once, read-only, after training
                      The TEST split is NEVER loaded during the training loop.

ARTIFACTS:
  experiments/convlstm/india_finetuning/
    {Model}_{Region}_india_ft_config.json
    {Model}_{Region}_india_ft_best.pt
    {Model}_{Region}_india_ft_train_result.json
    {Model}_{Region}_india_ft_result.json
    stage5_india_finetuning_results.json

  reports/phase3c/
    stage5_india_finetuning_report.md

USAGE:
    cd backend/
    python3 scripts/phase3c/stage5_india_finetuning.py
"""
from __future__ import annotations

import copy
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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from models.convlstm.convlstm import ConvLSTMModel
from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.baselines.metrics import calculate_metrics, find_optimal_threshold

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("firesight.scripts.phase3c.stage5")

# ─── Paths ────────────────────────────────────────────────────────────────────
CKPT_DIR       = Path("models/convlstm/checkpoints")
INDIA_DATA_ROOT = Path("data/datasets/v1")
OUT_DIR         = Path("experiments/convlstm/india_finetuning")
REPORT_DIR      = Path("reports/phase3c")
STAGE4_RESULTS  = Path("experiments/convlstm/zero_shot_india/stage4_zero_shot_results.json")

# ─── Fine-tuning hyperparameters (approved plan) ──────────────────────────────
FT_LR          = 5e-5        # 10× lower than Australia Stage 3 (5e-4)
FT_WEIGHT_DECAY = 1e-4       # unchanged from Stage 3
FT_MAX_EPOCHS  = 30          # reduced from 50 (India TRAIN is ~4× smaller per region)
FT_PATIENCE    = 7           # unchanged from Stage 3
FT_POS_WEIGHT_CAP = 200.0   # unchanged; India raw ratio 1700-2700 still hits cap
FT_BATCH_SIZE  = 8           # unchanged from Stage 3
FT_SEED        = 42          # fixed seed for reproducibility
MODEL_ARCH     = {"hidden_channels": [32, 16], "kernel_size": 3, "dropout": 0.1}

# ─── Experiment registry ──────────────────────────────────────────────────────
EXPERIMENTS: List[Dict[str, Any]] = [
    {
        "name":        "ConvLSTM_L3",
        "model_class": ConvLSTMModel,
        "seq_len":     3,
        "checkpoint":  CKPT_DIR / "ConvLSTM_L3_best.pt",
        "australia_test": {"iou": 0.1355, "f1": 0.2386, "pr_auc": 0.0883, "roc_auc": 0.7290},
    },
    {
        "name":        "ConvLSTM_L5",
        "model_class": ConvLSTMModel,
        "seq_len":     5,
        "checkpoint":  CKPT_DIR / "ConvLSTM_L5_best.pt",
        "australia_test": {"iou": 0.2169, "f1": 0.3565, "pr_auc": 0.1794, "roc_auc": 0.7799},
    },
    {
        "name":        "AttentionConvLSTM_L3",
        "model_class": AttentionConvLSTMModel,
        "seq_len":     3,
        "checkpoint":  CKPT_DIR / "AttentionConvLSTM_L3_best.pt",
        "australia_test": {"iou": 0.2838, "f1": 0.4421, "pr_auc": 0.2460, "roc_auc": 0.7511},
    },
    {
        "name":        "AttentionConvLSTM_L5",
        "model_class": AttentionConvLSTMModel,
        "seq_len":     5,
        "checkpoint":  CKPT_DIR / "AttentionConvLSTM_L5_mps_best.pt",
        "australia_test": {"iou": 0.2131, "f1": 0.3513, "pr_auc": 0.2200, "roc_auc": 0.7648},
    },
]

# ─── India regions ────────────────────────────────────────────────────────────
INDIA_REGIONS: List[Dict[str, str]] = [
    {"name": "Nainital",   "group": "Uttarakhand"},
    {"name": "Almora",     "group": "Uttarakhand"},
    {"name": "Champawat",  "group": "Uttarakhand"},
    {"name": "Bijapur",    "group": "Chhattisgarh_Bijapur"},
]


# ─── Dataset ──────────────────────────────────────────────────────────────────

class IndiaFireDataset(Dataset):
    """
    Loads one India region NPZ for a specific split.

    SPLIT GUARD: passing split='test' to this class raises RuntimeError
    unless explicitly bypassed with _allow_test=True.  The guard prevents
    accidental test-set access during training or validation loops.

    NPZ layout: X [N, T, H, W] uint8, y [N, H, W] uint8
    Returns:    X [T, 1, H, W] float32, y [1, H, W] float32
    """

    def __init__(
        self,
        region: str,
        split: str,
        seq_len: int,
        data_root: Path = INDIA_DATA_ROOT,
        _allow_test: bool = False,
    ) -> None:
        if split == "test" and not _allow_test:
            raise RuntimeError(
                "IndiaFireDataset: split='test' is blocked during training. "
                "Pass _allow_test=True only for final post-training evaluation."
            )
        npz_path = Path(data_root) / region / split / f"sequences_L{seq_len}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"India NPZ not found: {npz_path}")

        self.region = region
        self.split  = split
        self.seq_len = seq_len

        with np.load(npz_path, allow_pickle=False) as d:
            self._X = d["X"].astype(np.float32)   # [N, T, H, W]
            self._y = d["y"].astype(np.float32)   # [N, H, W]

        n, t, h, w = self._X.shape
        logger.info(
            f"[{split.upper()}] {region} L{seq_len}: N={n} T={t} H={h} W={w} "
            f"fire_cells={int(self._y.sum())} pos_ratio={self._y.sum()/max(1,self._y.size):.6f}"
        )

    # ── Properties needed for pos_weight computation ────────────────────────
    @property
    def n_fire_cells(self) -> int:
        return int(self._y.sum())

    @property
    def n_total_cells(self) -> int:
        return self._y.size

    @property
    def pos_ratio(self) -> float:
        return self.n_fire_cells / max(1, self.n_total_cells)

    @property
    def spatial_shape(self) -> Tuple[int, int]:
        return self._X.shape[2], self._X.shape[3]

    @property
    def n_sequences(self) -> int:
        return len(self._X)

    def __len__(self) -> int:
        return len(self._X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        X = torch.from_numpy(self._X[idx]).unsqueeze(1)   # [T, 1, H, W]
        y = torch.from_numpy(self._y[idx]).unsqueeze(0)   # [1, H, W]
        return X, y


# ─── Utilities ────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def detect_device() -> torch.device:
    if torch.backends.mps.is_available():
        logger.info("MPS (Apple Silicon GPU) detected")
        return torch.device("mps")
    logger.warning("MPS not available — falling back to CPU")
    return torch.device("cpu")


def _safe_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, str):
        return None
    return float(v)


def _fmt(v: Any, dec: int = 4) -> str:
    if v is None:
        return "N/A"
    return f"{v:.{dec}f}"


def compute_india_pos_weight(ds: IndiaFireDataset, cap: float = 200.0) -> torch.Tensor:
    n_pos = ds.n_fire_cells
    n_neg = ds.n_total_cells - n_pos
    raw   = n_neg / max(1, n_pos)
    capped = min(raw, cap)
    logger.info(
        f"  pos_weight: n_pos={n_pos} n_neg={n_neg} raw={raw:.0f} capped={capped:.0f} (cap={cap})"
    )
    return torch.tensor([capped], dtype=torch.float32)


def _collect_predictions_no_grad(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inference-only: model.eval() + torch.no_grad(). Returns flat arrays."""
    model.eval()
    all_true, all_prob = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            probs  = torch.sigmoid(logits).cpu().numpy()
            all_true.append(y_batch.numpy().ravel())
            all_prob.append(probs.ravel())
    return np.concatenate(all_true), np.concatenate(all_prob)


def load_pretrained(
    model_class: type,
    checkpoint: Path,
    device: torch.device,
) -> nn.Module:
    """Load Australia pretrained checkpoint — weights_only=True for safety.

    Always loads to CPU first, then moves to target device. Loading directly
    to MPS via map_location can leave parameters on CPU after load_state_dict
    in some PyTorch/MPS version combinations.
    """
    model = model_class(
        in_channels=1,
        hidden_channels=MODEL_ARCH["hidden_channels"],
        kernel_size=MODEL_ARCH["kernel_size"],
        dropout=MODEL_ARCH["dropout"],
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)   # move cleanly after state dict is loaded on CPU
    logger.info(f"Loaded pretrained checkpoint: {checkpoint.name} -> {device}")
    return model


# ─── MPS smoke test ───────────────────────────────────────────────────────────

def run_smoke_test(device: torch.device) -> None:
    logger.info("Running MPS smoke test...")
    model = AttentionConvLSTMModel(
        in_channels=1,
        hidden_channels=MODEL_ARCH["hidden_channels"],
        kernel_size=MODEL_ARCH["kernel_size"],
        dropout=MODEL_ARCH["dropout"],
    ).to(device)
    # Use a small India-like spatial shape
    X = torch.zeros(1, 3, 1, 60, 110, device=device)
    y = torch.zeros(1, 1, 60, 110, device=device)
    pw = torch.tensor([200.0], device=device)
    logits = model(X)
    loss = nn.BCEWithLogitsLoss(pos_weight=pw)(logits, y)
    opt = optim.Adam(model.parameters(), lr=FT_LR)
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()
    del model
    logger.info(f"Smoke test PASSED on {device}")


# ─── Fine-tuning ──────────────────────────────────────────────────────────────

def finetune_region(
    model: nn.Module,
    region: str,
    seq_len: int,
    exp_name: str,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """
    Fine-tune a pretrained model on one India region.

    Data used:
        India TRAIN (2021) — gradient updates
        India VAL   (2022) — early stopping, model selection, threshold selection

    Returns a dict containing:
        best_epoch, total_epochs, training_time_sec, best_val_pr_auc,
        best_val_metrics, best_val_threshold (PRIMARY threshold),
        history, checkpoint_path, config_path
    """
    # ── Datasets & loaders (TEST never loaded here) ────────────────────────
    train_ds = IndiaFireDataset(region, "train", seq_len)
    val_ds   = IndiaFireDataset(region, "val",   seq_len)
    # Verify test is NOT loaded: IndiaFireDataset("test") without _allow_test would raise.

    train_loader = DataLoader(train_ds, batch_size=FT_BATCH_SIZE, shuffle=True,
                              num_workers=0, drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=FT_BATCH_SIZE, shuffle=False,
                              num_workers=0, drop_last=False)

    # ── pos_weight from TRAIN only ─────────────────────────────────────────
    pos_weight = compute_india_pos_weight(train_ds, cap=FT_POS_WEIGHT_CAP).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=FT_LR, weight_decay=FT_WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FT_MAX_EPOCHS, eta_min=FT_LR / 100
    )

    # ── Save config before training ────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "experiment_name":      exp_name,
        "model_class":          type(model).__name__,
        "n_parameters":         sum(p.numel() for p in model.parameters()),
        "region":               region,
        "seq_len":              seq_len,
        "stage":                "5_india_finetuning",
        "pretrained_from":      "Australia_Stage3",
        "fine_tuning_strategy": "full_model",
        "seed":                 FT_SEED,
        "max_epochs":           FT_MAX_EPOCHS,
        "patience":             FT_PATIENCE,
        "lr":                   FT_LR,
        "weight_decay":         FT_WEIGHT_DECAY,
        "pos_weight_cap":       FT_POS_WEIGHT_CAP,
        "pos_weight_actual":    float(pos_weight.item()),
        "optimizer":            "Adam",
        "scheduler":            "CosineAnnealingLR",
        "early_stopping_metric":"val_pr_auc",
        "threshold_protocol": {
            "primary":   "val_derived (find_optimal_threshold on VAL at best epoch)",
            "secondary": "test_optimal (diagnostic only, not used for primary claims)",
        },
        "device":               str(device),
        "train_split":          "India TRAIN 2021",
        "val_split":            "India VAL 2022",
        "test_split":           "India TEST 2023 — evaluated once after training",
        "train_n_sequences":    train_ds.n_sequences,
        "val_n_sequences":      val_ds.n_sequences,
        "train_n_fire_cells":   train_ds.n_fire_cells,
        "train_pos_ratio":      round(train_ds.pos_ratio, 8),
    }
    config_path = out_dir / f"{exp_name}_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info(f"Config saved: {config_path}")

    # ── Training loop ──────────────────────────────────────────────────────
    set_seed(FT_SEED)

    best_val_pr_auc   = -1.0
    best_epoch        = -1
    best_state        = None
    best_val_metrics  = {}
    best_val_threshold = 0.5   # will be updated when best checkpoint is saved
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    ckpt_path = out_dir / f"{exp_name}_best.pt"

    t_start = time.time()

    for epoch in range(FT_MAX_EPOCHS):
        # Training step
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

        scheduler.step()
        avg_loss   = epoch_loss / max(1, n_batches)
        current_lr = scheduler.get_last_lr()[0]

        # Validation step (no gradients)
        y_true_val, y_prob_val = _collect_predictions_no_grad(model, val_loader, device)
        val_thresh  = find_optimal_threshold(y_true_val, y_prob_val)
        val_metrics = calculate_metrics(y_true_val, y_prob_val, threshold=val_thresh)

        val_pr_auc = _safe_float(val_metrics.get("pr_auc")) or 0.0
        val_f1     = _safe_float(val_metrics.get("f1"))     or 0.0
        val_iou    = _safe_float(val_metrics.get("iou"))    or 0.0

        ep = {
            "epoch":        epoch + 1,
            "train_loss":   round(avg_loss, 6),
            "lr":           round(current_lr, 8),
            "val_pr_auc":   round(val_pr_auc, 6),
            "val_f1":       round(val_f1, 6),
            "val_iou":      round(val_iou, 6),
            "val_threshold":round(val_thresh, 6),
        }
        history.append(ep)

        logger.info(
            f"  Ep {epoch+1:2d}/{FT_MAX_EPOCHS} | loss={avg_loss:.4f} "
            f"| val PR-AUC={val_pr_auc:.4f} F1={val_f1:.4f} IoU={val_iou:.4f} "
            f"| thresh={val_thresh:.4f} | lr={current_lr:.2e}"
        )

        # Early stopping on val PR-AUC
        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc    = val_pr_auc
            best_epoch         = epoch + 1
            best_state         = copy.deepcopy(model.state_dict())
            best_val_metrics   = dict(val_metrics)
            best_val_threshold = float(val_thresh)   # ← PRIMARY threshold frozen here
            epochs_no_improve  = 0
            torch.save(best_state, ckpt_path)
            logger.info(f"    ✓ New best (val PR-AUC={val_pr_auc:.4f}, thresh={val_thresh:.4f}) → {ckpt_path.name}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= FT_PATIENCE:
                logger.info(f"  Early stopping at epoch {epoch+1} (patience={FT_PATIENCE})")
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    training_time_sec = time.time() - t_start

    result = {
        "best_epoch":          best_epoch,
        "total_epochs":        len(history),
        "training_time_sec":   round(training_time_sec, 1),
        "best_val_pr_auc":     round(best_val_pr_auc, 6),
        "best_val_metrics":    best_val_metrics,
        "best_val_threshold":  round(best_val_threshold, 6),  # PRIMARY threshold
        "history":             history,
        "checkpoint_path":     str(ckpt_path),
        "config_path":         str(config_path),
    }

    result_path = out_dir / f"{exp_name}_train_result.json"
    with open(result_path, "w") as f:
        json.dump(json.loads(json.dumps(result, default=str)), f, indent=2)
    logger.info(f"  Train result saved: {result_path}")

    return result


# ─── Test evaluation (called once, after all training/selection is done) ──────

def evaluate_test_region(
    model: nn.Module,
    region: str,
    seq_len: int,
    device: torch.device,
    val_threshold: float,
    ckpt_path: Path,
) -> Dict[str, Any]:
    """
    Evaluate on India TEST (2023) exactly once after training is complete.

    PRIMARY metrics:   computed with val_threshold (frozen from best VAL epoch)
    SECONDARY metrics: computed with test-optimal threshold (diagnostic only)

    The model is reloaded from ckpt_path to guarantee checkpoint integrity.
    """
    # Reload best checkpoint (validates checkpoint is intact)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)   # move to target device after CPU load
    model.eval()

    # TEST data loaded here (and only here), after training is fully done
    test_ds = IndiaFireDataset(region, "test", seq_len, _allow_test=True)
    test_loader = DataLoader(test_ds, batch_size=FT_BATCH_SIZE, shuffle=False,
                             num_workers=0, drop_last=False)

    with torch.no_grad():
        y_true, y_prob = _collect_predictions_no_grad(model, test_loader, device)

    assert np.all(np.isfinite(y_prob)), "NaN/Inf in test predictions!"

    # PRIMARY: frozen validation-derived threshold
    primary_metrics = calculate_metrics(y_true, y_prob, threshold=val_threshold)

    # SECONDARY: test-optimal (diagnostic only — clearly labelled, never used for primary claims)
    test_opt_thresh   = find_optimal_threshold(y_true, y_prob)
    secondary_metrics = calculate_metrics(y_true, y_prob, threshold=test_opt_thresh)

    logger.info(
        f"  TEST [{region}] PRIMARY (val_thresh={val_threshold:.4f}): "
        f"IoU={_safe_float(primary_metrics.get('iou')):.4f} "
        f"F1={_safe_float(primary_metrics.get('f1')):.4f} "
        f"PR-AUC={_safe_float(primary_metrics.get('pr_auc')):.4f} "
        f"ROC-AUC={_safe_float(primary_metrics.get('roc_auc')):.4f}"
    )
    logger.info(
        f"  TEST [{region}] SECONDARY/diagnostic (test_thresh={test_opt_thresh:.4f}): "
        f"IoU={_safe_float(secondary_metrics.get('iou')):.4f} "
        f"F1={_safe_float(secondary_metrics.get('f1')):.4f}"
    )

    return {
        "region":              region,
        "seq_len":             seq_len,
        "n_sequences":         test_ds.n_sequences,
        "spatial_shape":       list(test_ds.spatial_shape),
        "n_fire_cells":        test_ds.n_fire_cells,
        "n_total_cells":       test_ds.n_total_cells,
        "pos_ratio":           round(test_ds.pos_ratio, 8),
        # PRIMARY — these are the definitive results
        "threshold_protocol":  "PRIMARY: frozen from India VAL at best epoch",
        "primary_threshold":   round(float(val_threshold), 6),
        "primary_metrics": {
            k: _safe_float(primary_metrics.get(k))
            for k in ["iou", "f1", "precision", "recall", "pr_auc", "roc_auc"]
        },
        # SECONDARY — diagnostic only
        "secondary_threshold_diagnostic": round(float(test_opt_thresh), 6),
        "secondary_metrics_diagnostic": {
            k: _safe_float(secondary_metrics.get(k))
            for k in ["iou", "f1", "precision", "recall", "pr_auc", "roc_auc"]
        },
        "secondary_note": (
            "DIAGNOSTIC ONLY. Test-optimal threshold is computed post-hoc for "
            "scientific transparency. Do NOT use for primary IoU/F1/Precision/Recall claims."
        ),
    }


# ─── Aggregation ──────────────────────────────────────────────────────────────

def macro_avg(metrics_list: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [m[key] for m in metrics_list if m.get(key) is not None]
    return round(float(np.mean(vals)), 6) if vals else None


def compute_delta(
    ft_val: Optional[float],
    zs_val: Optional[float],
) -> Optional[float]:
    if ft_val is None or zs_val is None:
        return None
    return round(ft_val - zs_val, 6)


def compute_relative_improvement(
    ft_val: Optional[float],
    zs_val: Optional[float],
) -> Optional[float]:
    if ft_val is None or zs_val is None or abs(zs_val) < 1e-9:
        return None
    return round((ft_val - zs_val) / abs(zs_val) * 100.0, 2)


# ─── Load Stage 4 zero-shot baseline ──────────────────────────────────────────

def load_stage4_baseline() -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Returns: {model_name: {region_name: {metric: value}}}
    """
    with open(STAGE4_RESULTS) as f:
        s4 = json.load(f)
    baseline: Dict[str, Dict[str, Dict[str, float]]] = {}
    for r in s4:
        model_name = r["model_name"]
        baseline[model_name] = {}
        for rr in r["region_results"]:
            baseline[model_name][rr["region"]] = rr["metrics"]
    return baseline


# ─── Report ───────────────────────────────────────────────────────────────────

def generate_report(
    all_results: List[Dict[str, Any]],
    stage4_baseline: Dict[str, Dict[str, Dict]],
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Phase 3C Stage 5 — India Fine-Tuning Report",
        "",
        f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "**Stage**: 5 of N — Region-Specific Adaptation",
        "",
        "---",
        "",
        "## 1. Objective",
        "",
        "Quantify how much region-specific fine-tuning on India TRAIN (2021) improves",
        "zero-shot transfer performance (Stage 4) when evaluated on India TEST (2023).",
        "",
        "---",
        "",
        "## 2. Critical Scientific Statement",
        "",
        "> **India TEST (2023) was used ONLY for final evaluation.**",
        "> It was never used for training, early stopping, model selection,",
        "> threshold selection, normalization fitting, or any other form of model fitting.",
        "",
        "### Threshold Protocol",
        "",
        "| Label | Source | Use |",
        "|---|---|---|",
        "| **PRIMARY (frozen val threshold)** | India VAL (2022) predictions at best epoch | **All final binary metrics** |",
        "| SECONDARY (test-optimal, diagnostic) | India TEST (2023) predictions | Diagnostic only — never used for primary claims |",
        "",
        "---",
        "",
        "## 3. Fine-Tuning Configuration",
        "",
        "| Parameter | Value | vs Stage 3 |",
        "|---|---|---|",
        f"| Learning rate | {FT_LR} | 10× lower (Stage 3: 5e-4) |",
        f"| Weight decay | {FT_WEIGHT_DECAY} | unchanged |",
        f"| pos_weight cap | {FT_POS_WEIGHT_CAP} | unchanged |",
        f"| Batch size | {FT_BATCH_SIZE} | unchanged |",
        f"| Max epochs | {FT_MAX_EPOCHS} | reduced from 50 |",
        f"| Patience | {FT_PATIENCE} | unchanged |",
        "| Loss | BCEWithLogitsLoss | unchanged |",
        "| Optimizer | Adam | unchanged |",
        "| Scheduler | CosineAnnealingLR | unchanged |",
        "| Gradient clip | max_norm=1.0 | unchanged |",
        f"| Seed | {FT_SEED} | unchanged |",
        "| Fine-tuning scope | Full model (all layers) | — |",
        "",
        "---",
        "",
        "## 4. Results by Model and Region",
        "",
        "### PRIMARY metrics (frozen VAL threshold)",
        "",
    ]

    METRIC_KEYS = ["iou", "f1", "pr_auc", "roc_auc"]

    for r in all_results:
        model_name = r["model_name"]
        seq_len    = r["seq_len"]
        lines += [
            f"#### {model_name} L{seq_len}",
            "",
            "| Region | Val Thresh | IoU | F1 | PR-AUC | ROC-AUC | Best Ep | Train (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rr in r["region_results"]:
            pm  = rr["primary_metrics"]
            tr  = rr["train_result"]
            lines.append(
                f"| {rr['region']} "
                f"| {rr['primary_threshold']:.4f} "
                f"| {_fmt(pm['iou'])} "
                f"| {_fmt(pm['f1'])} "
                f"| {_fmt(pm['pr_auc'])} "
                f"| {_fmt(pm['roc_auc'])} "
                f"| {tr['best_epoch']}/{tr['total_epochs']} "
                f"| {tr['training_time_sec']:.0f} |"
            )
        lines.append("")

    # Comparison table
    lines += [
        "---",
        "",
        "## 5. Zero-Shot vs Fine-Tuned Comparison",
        "",
        "Δ = Fine-Tuned (PRIMARY) − Zero-Shot",
        "",
        "| Model | Region | ZS IoU | FT IoU | Δ IoU | ZS PR-AUC | FT PR-AUC | Δ PR-AUC | Rel. Δ IoU |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in all_results:
        model_name = r["model_name"]
        zs_model = stage4_baseline.get(model_name, {})
        for rr in r["region_results"]:
            region = rr["region"]
            ft_pm  = rr["primary_metrics"]
            zs_m   = zs_model.get(region, {})
            delta_iou   = compute_delta(ft_pm.get("iou"), _safe_float(zs_m.get("iou")))
            delta_pr    = compute_delta(ft_pm.get("pr_auc"), _safe_float(zs_m.get("pr_auc")))
            rel_iou     = compute_relative_improvement(ft_pm.get("iou"), _safe_float(zs_m.get("iou")))
            lines.append(
                f"| {model_name} "
                f"| {region} "
                f"| {_fmt(_safe_float(zs_m.get('iou')))} "
                f"| {_fmt(ft_pm.get('iou'))} "
                f"| {_fmt(delta_iou)} "
                f"| {_fmt(_safe_float(zs_m.get('pr_auc')))} "
                f"| {_fmt(ft_pm.get('pr_auc'))} "
                f"| {_fmt(delta_pr)} "
                f"| {_fmt(rel_iou, dec=1)}% |"
            )

    lines += [
        "",
        "---",
        "",
        "## 6. Uttarakhand Aggregate (Macro-Average)",
        "",
        "| Model | ZS IoU | FT IoU | Δ IoU | ZS PR-AUC | FT PR-AUC | Δ PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    uk_regions = ["Nainital", "Almora", "Champawat"]
    for r in all_results:
        model_name = r["model_name"]
        zs_model   = stage4_baseline.get(model_name, {})
        ft_uk_iou  = macro_avg(
            [rr["primary_metrics"] for rr in r["region_results"] if rr["region"] in uk_regions], "iou"
        )
        ft_uk_pr   = macro_avg(
            [rr["primary_metrics"] for rr in r["region_results"] if rr["region"] in uk_regions], "pr_auc"
        )
        zs_uk_iou  = macro_avg(
            [dict(**zs_model.get(reg, {})) for reg in uk_regions], "iou"
        )
        zs_uk_pr   = macro_avg(
            [dict(**zs_model.get(reg, {})) for reg in uk_regions], "pr_auc"
        )
        lines.append(
            f"| {model_name} "
            f"| {_fmt(zs_uk_iou)} "
            f"| {_fmt(ft_uk_iou)} "
            f"| {_fmt(compute_delta(ft_uk_iou, zs_uk_iou))} "
            f"| {_fmt(zs_uk_pr)} "
            f"| {_fmt(ft_uk_pr)} "
            f"| {_fmt(compute_delta(ft_uk_pr, zs_uk_pr))} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 7. All-India Aggregate (Macro-Average)",
        "",
        "| Model | ZS IoU | FT IoU | Δ IoU | Rel. Δ | ZS PR-AUC | FT PR-AUC | Δ PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    all_region_names = [rd["name"] for rd in INDIA_REGIONS]
    for r in all_results:
        model_name = r["model_name"]
        zs_model   = stage4_baseline.get(model_name, {})
        ft_all_iou = macro_avg([rr["primary_metrics"] for rr in r["region_results"]], "iou")
        ft_all_pr  = macro_avg([rr["primary_metrics"] for rr in r["region_results"]], "pr_auc")
        zs_all_iou = macro_avg([dict(**zs_model.get(reg, {})) for reg in all_region_names], "iou")
        zs_all_pr  = macro_avg([dict(**zs_model.get(reg, {})) for reg in all_region_names], "pr_auc")
        lines.append(
            f"| {model_name} "
            f"| {_fmt(zs_all_iou)} "
            f"| {_fmt(ft_all_iou)} "
            f"| {_fmt(compute_delta(ft_all_iou, zs_all_iou))} "
            f"| {_fmt(compute_relative_improvement(ft_all_iou, zs_all_iou), dec=1)}% "
            f"| {_fmt(zs_all_pr)} "
            f"| {_fmt(ft_all_pr)} "
            f"| {_fmt(compute_delta(ft_all_pr, zs_all_pr))} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 8. Limitations",
        "",
        "1. Fine-tuning on a single year (2021) per region — limited temporal diversity.",
        "2. Centroid approximation retained from Phase 3A — spatial extent underestimated.",
        "3. Binary fire mask only — no weather, terrain, or fuel features.",
        "4. Per-region models are not transferable across regions.",
        "5. VAL threshold derived from 2022 data applied to 2023 — climate variability not accounted for.",
        "",
        "---",
        "",
        "## 9. Reproducibility",
        "",
        f"- Seed: {FT_SEED} (applied before each fine-tuning run)",
        "- All four Australia checkpoints unchanged from Stage 3",
        "- India TEST (2023) evaluated exactly once per (model, region) pair",
        "- PRIMARY threshold frozen from best-val-epoch VAL predictions",
        "- SECONDARY diagnostic threshold computed post-hoc from test predictions",
        "- MPS device used for all training and evaluation",
        "",
        "---",
        "",
        "## 10. Stage 3 → Stage 4 → Stage 5 Summary",
        "",
        "| Stage | Description | Best IoU (India) |",
        "|---|---|---|",
        "| Stage 3 | Australia pretraining | N/A (in-domain: 0.2838) |",
        "| Stage 4 | Zero-shot transfer → India | 0.1236 (AttentionConvLSTM L3) |",
        "| Stage 5 | India fine-tuning | see tables above |",
    ]

    report_path = REPORT_DIR / "stage5_india_finetuning_report.md"
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Report saved: {report_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("=" * 70)
    logger.info("Phase 3C Stage 5 — India Fine-Tuning")
    logger.info("=" * 70)

    # Device
    device = detect_device()
    logger.info(f"PyTorch {torch.__version__} | Device: {device}")
    logger.info(f"MPS built: {torch.backends.mps.is_built()} | available: {torch.backends.mps.is_available()}")

    # MPS smoke test
    run_smoke_test(device)

    # Verify output directory is clean (Stage 3 / Stage 4 untouched)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Load Stage 4 zero-shot baseline for comparison
    stage4_baseline = load_stage4_baseline()
    logger.info(f"Loaded Stage 4 baseline for {list(stage4_baseline.keys())}")

    all_results: List[Dict[str, Any]] = []

    for exp in EXPERIMENTS:
        model_name = exp["name"]
        seq_len    = exp["seq_len"]

        logger.info(f"\n{'='*70}")
        logger.info(f"MODEL: {model_name}  seq_len=L{seq_len}")
        logger.info(f"{'='*70}")

        region_results: List[Dict[str, Any]] = []

        for region_def in INDIA_REGIONS:
            region   = region_def["name"]
            exp_name = f"{model_name}_{region}_india_ft"

            logger.info(f"\n--- {model_name} | {region} ---")

            # Load fresh pretrained model for each region
            model = load_pretrained(exp["model_class"], exp["checkpoint"], device)

            # Fine-tune on India TRAIN, early-stop on India VAL
            train_result = finetune_region(
                model    = model,
                region   = region,
                seq_len  = seq_len,
                exp_name = exp_name,
                device   = device,
                out_dir  = OUT_DIR,
            )

            # Frozen PRIMARY threshold from best VAL epoch
            val_threshold = train_result["best_val_threshold"]
            ckpt_path     = Path(train_result["checkpoint_path"])

            # Evaluate TEST once — after ALL training/selection decisions are made
            test_result = evaluate_test_region(
                model         = model,
                region        = region,
                seq_len       = seq_len,
                device        = device,
                val_threshold = val_threshold,
                ckpt_path     = ckpt_path,
            )
            test_result["train_result"] = {
                "best_epoch":          train_result["best_epoch"],
                "total_epochs":        train_result["total_epochs"],
                "training_time_sec":   train_result["training_time_sec"],
                "best_val_pr_auc":     train_result["best_val_pr_auc"],
                "best_val_threshold":  train_result["best_val_threshold"],
            }

            # Per-region result JSON
            result_path = OUT_DIR / f"{exp_name}_result.json"
            with open(result_path, "w") as f:
                json.dump(
                    json.loads(json.dumps(test_result, default=str)),
                    f, indent=2
                )
            logger.info(f"  Saved: {result_path}")

            region_results.append(test_result)

        # Stage 4 zero-shot baseline for this model
        zs_model = stage4_baseline.get(model_name, {})

        model_result = {
            "model_name":          model_name,
            "seq_len":             seq_len,
            "n_parameters":        sum(p.numel() for p in
                                       load_pretrained(exp["model_class"], exp["checkpoint"],
                                                       torch.device("cpu")).parameters()),
            "pretrained_checkpoint": str(exp["checkpoint"]),
            "australia_test_metrics": exp["australia_test"],
            "device_used":         str(device),
            "region_results":      region_results,
            "aggregates": {
                "Uttarakhand": {
                    "regions": ["Nainital", "Almora", "Champawat"],
                    "ft_macro": {
                        k: macro_avg([rr["primary_metrics"] for rr in region_results
                                      if rr["region"] in ["Nainital","Almora","Champawat"]], k)
                        for k in ["iou","f1","pr_auc","roc_auc"]
                    },
                    "zs_macro": {
                        k: macro_avg([{k: _safe_float(zs_model.get(r,{}).get(k))}
                                      for r in ["Nainital","Almora","Champawat"]], k)
                        for k in ["iou","f1","pr_auc","roc_auc"]
                    },
                },
                "All_India": {
                    "regions": [rd["name"] for rd in INDIA_REGIONS],
                    "ft_macro": {
                        k: macro_avg([rr["primary_metrics"] for rr in region_results], k)
                        for k in ["iou","f1","pr_auc","roc_auc"]
                    },
                    "zs_macro": {
                        k: macro_avg([{k: _safe_float(zs_model.get(r,{}).get(k))}
                                      for r in [rd["name"] for rd in INDIA_REGIONS]], k)
                        for k in ["iou","f1","pr_auc","roc_auc"]
                    },
                },
            },
        }
        all_results.append(model_result)

    # Combined JSON
    combined_path = OUT_DIR / "stage5_india_finetuning_results.json"
    with open(combined_path, "w") as f:
        json.dump(json.loads(json.dumps(all_results, default=str)), f, indent=2)
    logger.info(f"\nCombined results: {combined_path}")

    # Report
    generate_report(all_results, stage4_baseline)

    # Print summary
    print("\n" + "=" * 80)
    print("STAGE 5 SUMMARY — India Fine-Tuning (PRIMARY: val-derived threshold)")
    print("=" * 80)
    print(f"{'Model':<26} {'Region':<12} {'ZS IoU':>8} {'FT IoU':>8} {'Δ IoU':>8} {'ZS PR':>8} {'FT PR':>8}")
    print("-" * 80)
    for r in all_results:
        zs_m = stage4_baseline.get(r["model_name"], {})
        for rr in r["region_results"]:
            region = rr["region"]
            zs_iou = _safe_float(zs_m.get(region, {}).get("iou"))
            zs_pr  = _safe_float(zs_m.get(region, {}).get("pr_auc"))
            ft_iou = rr["primary_metrics"].get("iou")
            ft_pr  = rr["primary_metrics"].get("pr_auc")
            print(
                f"{r['model_name']:<26} {region:<12} "
                f"{_fmt(zs_iou):>8} {_fmt(ft_iou):>8} {_fmt(compute_delta(ft_iou, zs_iou)):>8} "
                f"{_fmt(zs_pr):>8} {_fmt(ft_pr):>8}"
            )
    print("=" * 80)
    print("[OK] Phase 3C Stage 5 COMPLETE")


if __name__ == "__main__":
    main()
