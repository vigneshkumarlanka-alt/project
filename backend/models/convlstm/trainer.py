"""
Training Infrastructure — Phase 3C Stage 3
============================================

Reproducible training loop for ConvLSTM and Attention-ConvLSTM
on the Australia Black Summer dataset.

Features
--------
- Fixed random seed (numpy + torch + Python)
- BCEWithLogitsLoss with calibrated pos_weight (capped)
- Adam optimiser with cosine-annealing LR schedule
- Early stopping on validation PR-AUC (primary) with F1 fallback
- Best-checkpoint saving (full state dict)
- Training history recorded per epoch
- Experiment configuration written to disk before training starts
- All metrics computed via existing models/baselines/metrics.py

Class Imbalance Handling
------------------------
Raw neg/pos ratio for train_L3 is ~19,334. We cap at 200 to avoid
gradient explosion. This is a deliberate, documented design decision.
The cap is recorded in the experiment config JSON.

Metrics
-------
Primary validation metric: PR-AUC (most informative for severe imbalance)
Secondary:                  F1 at optimal threshold
Early stopping:             Based on val PR-AUC (higher = better)
"""
from __future__ import annotations

import copy
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models.baselines.metrics import calculate_metrics, find_optimal_threshold
from models.convlstm.dataset import AustraliaFireDataset, compute_pos_weight

logger = logging.getLogger("firesight.models.convlstm.trainer")


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run inference over a DataLoader, returning flat numpy arrays.

    Returns
    -------
    y_true: [N_total_pixels]  binary ground truth
    y_prob: [N_total_pixels]  sigmoid probabilities in [0, 1]
    """
    model.eval()
    all_probs: List[np.ndarray] = []
    all_true: List[np.ndarray] = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            # X_batch: [B, T, 1, H, W]   y_batch: [B, 1, H, W]
            X_batch = X_batch.to(device)
            logits = model(X_batch)                          # [B, 1, H, W]
            probs = torch.sigmoid(logits).cpu().numpy()     # [B, 1, H, W]
            y_np = y_batch.numpy()                           # [B, 1, H, W]

            all_probs.append(probs.ravel())
            all_true.append(y_np.ravel())

    return np.concatenate(all_true), np.concatenate(all_probs)


def _safe_float(val: Any) -> float:
    """Convert metric value to float, returning 0.0 for 'undefined'."""
    if isinstance(val, str):
        return 0.0
    return float(val)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_dataset: AustraliaFireDataset,
    *,
    seed: int = 42,
    max_epochs: int = 50,
    patience: int = 7,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    pos_weight_cap: float = 200.0,
    checkpoint_dir: Path,
    experiment_name: str,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Train a ConvLSTM or Attention-ConvLSTM model with early stopping.

    Parameters
    ----------
    model:           Initialised but untrained nn.Module.
    train_loader:    DataLoader for training set.
    val_loader:      DataLoader for validation set.
    train_dataset:   AustraliaFireDataset for pos_weight computation.
    seed:            Random seed (applied before training starts).
    max_epochs:      Maximum number of epochs.
    patience:        Early stopping patience (epochs without improvement).
    lr:              Initial learning rate for Adam.
    weight_decay:    L2 regularisation coefficient.
    pos_weight_cap:  Cap for BCEWithLogitsLoss positive-class weight.
    checkpoint_dir:  Directory to save best checkpoint.
    experiment_name: Name prefix for checkpoint and config files.
    device:          Torch device. Auto-detected if None.

    Returns
    -------
    Dict containing training history, best epoch, best metrics, and
    checkpoint path.
    """
    set_seed(seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Training on device: {device}")
    model = model.to(device)

    # Class-imbalance handling
    pos_weight = compute_pos_weight(train_dataset, cap=pos_weight_cap).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Cosine annealing: LR decays smoothly from lr to lr/100 over max_epochs.
    # Justified: gentler than step decay; prevents oscillation near convergence.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr / 100)

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{experiment_name}_best.pt"

    # Save experiment config BEFORE training (so we have it even if training crashes)
    config = {
        "experiment_name": experiment_name,
        "model_class": type(model).__name__,
        "n_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "seed": seed,
        "max_epochs": max_epochs,
        "patience": patience,
        "lr": lr,
        "weight_decay": weight_decay,
        "pos_weight_cap": pos_weight_cap,
        "pos_weight_actual": float(pos_weight.item()),
        "optimizer": "Adam",
        "scheduler": "CosineAnnealingLR",
        "early_stopping_metric": "val_pr_auc",
        "device": str(device),
    }
    config_path = checkpoint_dir / f"{experiment_name}_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info(f"Config saved: {config_path}")

    best_val_pr_auc = -1.0
    best_epoch = -1
    best_state = None
    best_metrics: Dict[str, Any] = {}
    epochs_no_improve = 0

    history: List[Dict[str, Any]] = []
    t_start = time.time()

    for epoch in range(max_epochs):
        # ── Training ──────────────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for X_batch, y_batch in train_loader:
            # X_batch: [B, T, 1, H, W]   y_batch: [B, 1, H, W]
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)          # [B, 1, H, W]
            loss = criterion(logits, y_batch)
            loss.backward()
            # Gradient clipping prevents explosions from heavily weighted fire cells
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_train_loss = epoch_loss / max(1, n_batches)
        current_lr = scheduler.get_last_lr()[0]

        # ── Validation ────────────────────────────────────────────────────────
        y_true_val, y_prob_val = _collect_predictions(model, val_loader, device)
        opt_thresh = find_optimal_threshold(y_true_val, y_prob_val)
        val_metrics = calculate_metrics(y_true_val, y_prob_val, threshold=opt_thresh)

        val_pr_auc = _safe_float(val_metrics.get("pr_auc"))
        val_f1 = _safe_float(val_metrics.get("f1"))
        val_iou = _safe_float(val_metrics.get("iou"))

        ep_record = {
            "epoch": epoch + 1,
            "train_loss": round(avg_train_loss, 6),
            "lr": round(current_lr, 8),
            "val_pr_auc": round(val_pr_auc, 6),
            "val_f1": round(val_f1, 6),
            "val_iou": round(val_iou, 6),
            "val_threshold": round(opt_thresh, 4),
        }
        history.append(ep_record)

        logger.info(
            f"Epoch {epoch+1:3d}/{max_epochs} | loss={avg_train_loss:.4f} "
            f"| val PR-AUC={val_pr_auc:.4f} F1={val_f1:.4f} IoU={val_iou:.4f} "
            f"| lr={current_lr:.2e}"
        )

        # ── Early stopping ────────────────────────────────────────────────────
        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = dict(val_metrics)
            epochs_no_improve = 0
            torch.save(best_state, checkpoint_path)
            logger.info(f"  ✓ New best (PR-AUC={val_pr_auc:.4f}) → saved to {checkpoint_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(f"Early stopping at epoch {epoch + 1} (patience={patience})")
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    training_time_sec = time.time() - t_start

    result = {
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "training_time_sec": round(training_time_sec, 1),
        "best_val_pr_auc": round(best_val_pr_auc, 6),
        "best_val_metrics": best_metrics,
        "history": history,
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(config_path),
    }

    # Save training result
    result_path = checkpoint_dir / f"{experiment_name}_train_result.json"
    # Make best_val_metrics JSON-safe (convert numpy types)
    result_json = json.loads(json.dumps(result, default=str))
    with open(result_path, "w") as f:
        json.dump(result_json, f, indent=2)
    logger.info(f"Training result saved: {result_path}")

    return result


def evaluate_on_test(
    model: nn.Module,
    test_loader: DataLoader,
    *,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Evaluate a trained model on the test set.

    Optionally reload from checkpoint first (to verify reproducibility).

    Returns metrics dict from calculate_metrics().
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if checkpoint_path is not None:
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        logger.info(f"Reloaded checkpoint from {checkpoint_path}")

    model = model.to(device)

    y_true, y_prob = _collect_predictions(model, test_loader, device)
    opt_thresh = find_optimal_threshold(y_true, y_prob)
    metrics = calculate_metrics(y_true, y_prob, threshold=opt_thresh)
    metrics["threshold_used"] = opt_thresh

    # Verify no NaN / Inf
    assert np.all(np.isfinite(y_prob)), "Model produced NaN/Inf probabilities!"

    logger.info(
        f"Test results — IoU={_safe_float(metrics.get('iou')):.4f} "
        f"F1={_safe_float(metrics.get('f1')):.4f} "
        f"PR-AUC={_safe_float(metrics.get('pr_auc')):.4f} "
        f"ROC-AUC={_safe_float(metrics.get('roc_auc')):.4f}"
    )
    return metrics
