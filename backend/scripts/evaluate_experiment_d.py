#!/usr/bin/env python3
"""
Experiment D — Cross-Region Transfer Test Evaluation
=====================================================

Evaluates the trained D1 (UK->Bijapur) and D2 (Bijapur->UK) checkpoints
on their respective TARGET region TEST sets (India 2023).

This script produces the missing test-evaluation artifacts for Experiment D.

Protocol:
    - Threshold: val-derived (frozen before test evaluation, from train_result JSON)
    - Test set: India TEST 2023 (year-based split, never touched during training)
    - Metrics: IoU, F1, Precision, Recall, PR-AUC, ROC-AUC
    - No test set influences threshold selection or checkpoint selection

Usage:
    cd backend/
    python scripts/evaluate_experiment_d.py

Output:
    experiments/convlstm/cross_region/D1_UK_to_Bijapur_test_result.json
    experiments/convlstm/cross_region/D2_Bijapur_to_UK_test_result.json
    experiments/convlstm/cross_region/experiment_D_summary.json
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("firesight.eval_experiment_d")

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
try:
    import torch
    logger.info("PyTorch version: %s", torch.__version__)
except ImportError:
    logger.error("PyTorch not available - cannot load checkpoints")
    sys.exit(1)

from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.baselines.metrics import calculate_metrics, find_optimal_threshold

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CROSS_REGION_DIR = BACKEND_DIR / "experiments" / "convlstm" / "cross_region"
DATASET_DIR = BACKEND_DIR / "data" / "datasets" / "v1"

UK_REGIONS = ["Nainital", "Almora", "Champawat"]
BIJAPUR_REGIONS = ["Bijapur"]
SEQ_LEN = 3  # Both D1 and D2 use L=3


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_attention_convlstm(checkpoint_path: Path, device: torch.device) -> AttentionConvLSTMModel:
    """Load AttentionConvLSTM from checkpoint."""
    model = AttentionConvLSTMModel(
        in_channels=1,
        hidden_channels=[32, 16],
        kernel_size=3,
        dropout=0.1,
    )
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    # Handle both raw state_dict and wrapped checkpoint formats
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Loaded checkpoint: %s (%d params)", checkpoint_path.name, n_params)
    return model, n_params


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_test_sequences(region: str, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Load test sequences for a region from the v1 dataset.

    Returns:
        X: (N, L, H, W) float32
        y: (N, H, W) float32
    """
    npz_path = DATASET_DIR / region / "test" / f"sequences_L{seq_len}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Test sequences not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)  # (N, L, H, W)
        y = data["y"].astype(np.float32)  # (N, H, W)

    logger.info(
        "Loaded %s test: X=%s y=%s pos_cells=%d total_cells=%d",
        region, X.shape, y.shape, int(y.sum()), y.size,
    )
    return X, y


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_inference(
    model: AttentionConvLSTMModel,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 4,
) -> np.ndarray:
    """
    Run inference on X, return predicted probabilities.

    Args:
        X: (N, L, H, W) float32
        device: torch device
        batch_size: batch size for inference

    Returns:
        probs: (N, H, W) float32
    """
    N = X.shape[0]
    all_probs = []

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x_batch = torch.from_numpy(X[start:end]).to(device)  # (B, L, H, W)
        # Add channel dimension: (B, L, H, W) -> (B, L, 1, H, W)
        x_batch = x_batch.unsqueeze(2)
        logits = model(x_batch)  # (B, 1, H, W)
        probs = torch.sigmoid(logits).squeeze(1)  # (B, H, W)
        all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_probs, axis=0)  # (N, H, W)


# ---------------------------------------------------------------------------
# Evaluation for one experiment
# ---------------------------------------------------------------------------

def evaluate_experiment(
    experiment_name: str,
    checkpoint_path: Path,
    config_path: Path,
    train_result_path: Path,
    target_regions: list[str],
    device: torch.device,
    description: str,
) -> dict:
    """
    Load model, load target-region test data, compute metrics with val-frozen threshold.

    Protocol:
      - PRIMARY metrics use the val-derived threshold frozen before any test data is accessed.
      - SECONDARY metrics use a test-optimal threshold (diagnostic only, NOT for manuscript claims).
    """
    logger.info("=" * 60)
    logger.info("Evaluating: %s", experiment_name)
    logger.info("Checkpoint: %s", checkpoint_path)
    logger.info("Target regions: %s", target_regions)

    # Load config
    with open(config_path) as f:
        config = json.load(f)

    # Load training result (for val-frozen threshold)
    with open(train_result_path) as f:
        train_result = json.load(f)

    val_threshold = train_result.get("best_val_threshold")
    if val_threshold is None:
        logger.warning("No best_val_threshold found; defaulting to 0.5")
        val_threshold = 0.5
    logger.info("Val-frozen threshold: %.6f", val_threshold)

    # Load model
    model, n_params = load_attention_convlstm(checkpoint_path, device)

    region_results = []
    all_y_true = []
    all_y_pred_prob = []

    for region in target_regions:
        logger.info("--- Region: %s ---", region)

        try:
            X, y = load_test_sequences(region, SEQ_LEN)
        except FileNotFoundError as e:
            logger.error("Skipping %s: %s", region, e)
            region_results.append({
                "region": region,
                "status": "SKIPPED",
                "reason": str(e),
            })
            continue

        # Run inference
        probs = run_inference(model, X, device)  # (N, H, W)

        # Collect for aggregate
        all_y_true.append(y)
        all_y_pred_prob.append(probs)

        # PRIMARY metrics: val-frozen threshold
        primary_metrics = calculate_metrics(y, probs, threshold=val_threshold)

        # SECONDARY (diagnostic): test-optimal threshold, computed after test
        if y.sum() > 0:
            test_opt_threshold = float(find_optimal_threshold(y, probs))
            secondary_metrics = calculate_metrics(y, probs, threshold=test_opt_threshold)
        else:
            test_opt_threshold = float(val_threshold)
            secondary_metrics = primary_metrics.copy()

        n_total = int(y.size)
        n_positives = int(y.sum())

        region_result = {
            "region": region,
            "seq_len": SEQ_LEN,
            "n_sequences": len(X),
            "spatial_shape": [int(X.shape[2]), int(X.shape[3])],
            "n_fire_cells": n_positives,
            "n_total_cells": n_total,
            "pos_ratio": round(n_positives / n_total, 8) if n_total > 0 else 0.0,
            "threshold_protocol": "PRIMARY: val-derived threshold frozen before test evaluation",
            "primary_threshold": float(val_threshold),
            "primary_metrics": {
                k: round(float(v), 8) if isinstance(v, (int, float)) else v
                for k, v in primary_metrics.items()
                if k not in {"n_total", "n_positives", "n_negatives", "pos_ratio"}
            },
            "secondary_threshold_diagnostic": test_opt_threshold,
            "secondary_metrics_diagnostic": {
                k: round(float(v), 8) if isinstance(v, (int, float)) else v
                for k, v in secondary_metrics.items()
                if k not in {"n_total", "n_positives", "n_negatives", "pos_ratio"}
            },
            "secondary_note": (
                "DIAGNOSTIC ONLY. Test-optimal threshold computed post-hoc for scientific "
                "transparency. Do NOT use for primary IoU/F1/Precision/Recall claims."
            ),
            "pred_prob_mean": float(np.mean(probs)),
            "pred_prob_max": float(np.max(probs)),
            "pred_above_threshold": int((probs >= val_threshold).sum()),
        }
        region_results.append(region_result)

        iou = primary_metrics.get("iou", -1)
        f1 = primary_metrics.get("f1", -1)
        logger.info("  PRIMARY IoU=%.4f  F1=%.4f  threshold=%.6f", iou, f1, val_threshold)

    # Macro-average over target regions
    valid_ious = [
        r["primary_metrics"]["iou"]
        for r in region_results
        if "primary_metrics" in r and isinstance(r["primary_metrics"].get("iou"), float)
    ]
    macro_avg_iou = float(np.mean(valid_ious)) if valid_ious else None

    # Pooled aggregate (concatenate all arrays)
    aggregates = {}
    if all_y_true:
        y_all = np.concatenate([r.flatten() for r in all_y_true])
        p_all = np.concatenate([r.flatten() for r in all_y_pred_prob])
        agg_metrics = calculate_metrics(y_all, p_all, threshold=val_threshold)

        aggregates["target_pooled"] = {
            "description": "Pooled across all target regions (concatenated arrays, pixel-weighted)",
            "n_regions": len([r for r in region_results if "primary_metrics" in r]),
            "pooled_metrics": {
                k: round(float(v), 8) if isinstance(v, (int, float)) else v
                for k, v in agg_metrics.items()
                if k not in {"n_total", "n_positives", "n_negatives", "pos_ratio"}
            },
            "macro_avg_iou": round(macro_avg_iou, 8) if macro_avg_iou is not None else None,
            "note": (
                "Pooled metrics weight regions by pixel count. "
                "Macro-avg weights regions equally. Use macro-avg for cross-region comparisons."
            ),
        }

    result = {
        "experiment_name": experiment_name,
        "description": description,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path),
        "config": str(config_path),
        "val_threshold_source": "best_val_threshold from train_result JSON (val-derived, frozen)",
        "primary_threshold": float(val_threshold),
        "seq_len": SEQ_LEN,
        "test_split": "India TEST 2023 (year-based, untouched during training)",
        "n_parameters": n_params,
        "device_used": str(device),
        "target_regions": target_regions,
        "region_results": region_results,
        "aggregates": aggregates,
        "threshold_note": (
            "Threshold is val-derived and frozen before any test data was accessed. "
            "The secondary test-optimal threshold is shown for transparency only and must "
            "NOT be used for primary metric claims."
        ),
        "data_note": (
            "Test data: India TEST 2023 (year-based split, year=2023). "
            "Target is the rasterized binary fire mask for day T+1. "
            "Positive cells represent centroid-approximated VIIRS FIRMS detections."
        ),
        "cross_region_note": (
            "This is a cross-region zero-shot evaluation: the model was trained on source "
            "regions only and evaluated on a geographically distinct target region. "
            "Performance reflects domain transfer capability, not in-distribution accuracy."
        ),
    }

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device = torch.device("cpu")
    logger.info("Using device: %s", device)

    experiments = [
        {
            "name": "D1_UK_to_Bijapur",
            "description": (
                "Uttarakhand (UK) trained model cross-region transferred to Chhattisgarh/Bijapur. "
                "Source train: Nainital+Almora+Champawat 2021. "
                "Source val: UK VAL 2022. "
                "Target test: Bijapur TEST 2023."
            ),
            "checkpoint": CROSS_REGION_DIR / "D1_UK_to_Bijapur_best.pt",
            "config": CROSS_REGION_DIR / "D1_UK_to_Bijapur_config.json",
            "train_result": CROSS_REGION_DIR / "D1_UK_to_Bijapur_train_result.json",
            "target_regions": BIJAPUR_REGIONS,
            "output": CROSS_REGION_DIR / "D1_UK_to_Bijapur_test_result.json",
        },
        {
            "name": "D2_Bijapur_to_UK",
            "description": (
                "Chhattisgarh/Bijapur trained model cross-region transferred to Uttarakhand. "
                "Source train: Bijapur 2021. "
                "Source val: Bijapur VAL 2022. "
                "Target test: Nainital+Almora+Champawat TEST 2023."
            ),
            "checkpoint": CROSS_REGION_DIR / "D2_Bijapur_to_UK_best.pt",
            "config": CROSS_REGION_DIR / "D2_Bijapur_to_UK_config.json",
            "train_result": CROSS_REGION_DIR / "D2_Bijapur_to_UK_train_result.json",
            "target_regions": UK_REGIONS,
            "output": CROSS_REGION_DIR / "D2_Bijapur_to_UK_test_result.json",
        },
    ]

    all_results = []

    for exp in experiments:
        # Verify all required files exist before starting
        missing = []
        for key in ("checkpoint", "config", "train_result"):
            if not exp[key].exists():
                missing.append(f"{key}: {exp[key]}")
        if missing:
            logger.error("MISSING FILES for %s:\n  %s", exp["name"], "\n  ".join(missing))
            sys.exit(1)

        result = evaluate_experiment(
            experiment_name=exp["name"],
            checkpoint_path=exp["checkpoint"],
            config_path=exp["config"],
            train_result_path=exp["train_result"],
            target_regions=exp["target_regions"],
            device=device,
            description=exp["description"],
        )
        all_results.append(result)

        # Save individual result
        out_path = exp["output"]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info("Saved: %s", out_path)

    # Build and save summary
    summary = {
        "script": "scripts/evaluate_experiment_d.py",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "experiments": [],
    }

    for r in all_results:
        exp_s = {
            "name": r["experiment_name"],
            "description": r["description"],
            "val_threshold": r["primary_threshold"],
            "target_regions": r["target_regions"],
            "region_summaries": [],
            "macro_avg_iou": None,
        }
        valid_ious = []
        for rr in r.get("region_results", []):
            if "primary_metrics" in rr:
                iou = rr["primary_metrics"].get("iou")
                f1 = rr["primary_metrics"].get("f1")
                pr_auc = rr["primary_metrics"].get("pr_auc")
                exp_s["region_summaries"].append({
                    "region": rr["region"],
                    "iou": iou,
                    "f1": f1,
                    "pr_auc": pr_auc,
                    "n_fire_cells": rr.get("n_fire_cells"),
                    "n_sequences": rr.get("n_sequences"),
                })
                if isinstance(iou, float):
                    valid_ious.append(iou)
        if valid_ious:
            exp_s["macro_avg_iou"] = round(float(np.mean(valid_ious)), 6)
        summary["experiments"].append(exp_s)

    summary_path = CROSS_REGION_DIR / "experiment_D_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info("Saved summary: %s", summary_path)

    # Console summary
    print("\n" + "=" * 64)
    print("EXPERIMENT D - TEST EVALUATION RESULTS (VAL-FROZEN THRESHOLD)")
    print("=" * 64)
    for exp_s in summary["experiments"]:
        print(f"\n{exp_s['name']}:")
        print(f"  Threshold: {exp_s['val_threshold']:.6f} (frozen from source VAL)")
        for rs in exp_s["region_summaries"]:
            iou = rs.get("iou")
            f1 = rs.get("f1")
            print(f"  {rs['region']:15s} IoU={iou:.4f}  F1={f1:.4f}  n_fire={rs.get('n_fire_cells', '?')}")
        macro = exp_s.get("macro_avg_iou")
        if macro is not None:
            print(f"  Macro-avg IoU: {macro:.4f}")

    print("\n" + "=" * 64)
    print("IMPORTANT: PRIMARY metrics use val-frozen thresholds.")
    print("See individual *_test_result.json for secondary diagnostic metrics.")
    print("=" * 64)


if __name__ == "__main__":
    main()
