#!/usr/bin/env python3
"""
Phase 3C Stage 3 — ConvLSTM & Attention-ConvLSTM Australia Pretraining Script
===============================================================================

Experiments
-----------
  A-L3 : ConvLSTM          on Australia train_L3 / val_L3 / test_L3
  A-L5 : ConvLSTM          on Australia train_L5 / val_L5 / test_L5
  B-L3 : Attention-ConvLSTM on Australia train_L3 / val_L3 / test_L3
  B-L5 : Attention-ConvLSTM on Australia train_L5 / val_L5 / test_L5

USAGE
-----
  cd backend/
  python3 scripts/train_australia_convlstm.py [--seq-len 3 5] [--max-epochs 50]

DOES NOT
--------
- Contact NASA FIRMS API
- Modify India datasets
- Start Phase 3C Stage 4 (zero-shot transfer)
- Fabricate metrics
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.convlstm.convlstm import ConvLSTMModel
from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.convlstm.dataset import make_dataloaders
from models.convlstm.trainer import set_seed, train, evaluate_on_test

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("firesight.scripts.train_australia_convlstm")


# ─── Architecture configuration ───────────────────────────────────────────────
# Kept small enough for CPU training while still being meaningful for research.
# Two-layer ConvLSTM with decreasing channel width.
HIDDEN_CHANNELS = [32, 16]
KERNEL_SIZE = 3
DROPOUT = 0.1

# ─── Training configuration ───────────────────────────────────────────────────
BATCH_SIZE = 8          # 8 sequences × 128×128 × float32 ≈ 67 MB per batch (CPU)
LR = 5e-4
WEIGHT_DECAY = 1e-4
POS_WEIGHT_CAP = 200.0  # Justified: raw ratio ~19k causes gradient instability
PATIENCE = 7            # Epochs without val PR-AUC improvement before stopping
SEED = 42


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 3C Stage 3 — Australia ConvLSTM Training")
    p.add_argument("--seq-len", nargs="+", type=int, default=[3, 5],
                   help="Sequence lengths to train (default: 3 5)")
    p.add_argument("--max-epochs", type=int, default=50,
                   help="Maximum training epochs per experiment (default: 50)")
    p.add_argument("--data-dir", type=Path,
                   default=Path("data/datasets/international/v1"),
                   help="Path to international dataset v1 directory")
    p.add_argument("--ckpt-dir", type=Path,
                   default=Path("models/convlstm/checkpoints"),
                   help="Directory for checkpoints and configs")
    p.add_argument("--exp-dir", type=Path,
                   default=Path("experiments/convlstm"),
                   help="Directory for experiment results JSON")
    p.add_argument("--rep-dir", type=Path,
                   default=Path("reports/phase3c"),
                   help="Directory for final reports")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--patience", type=int, default=PATIENCE)
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


def run_experiment(
    model_class,
    model_name: str,
    seq_len: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Run a single training experiment and return full results."""
    exp_name = f"{model_name}_L{seq_len}"
    logger.info(f"\n{'='*70}")
    logger.info(f"EXPERIMENT: {exp_name}")
    logger.info(f"{'='*70}")

    set_seed(args.seed)

    # Data
    loaders = make_dataloaders(
        data_dir=args.data_dir,
        seq_len=seq_len,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=False,
    )
    train_ds = loaders["train_dataset"]
    val_ds = loaders["val_dataset"]
    test_ds = loaders["test_dataset"]

    # Log dataset stats
    logger.info(
        f"Dataset: train={len(train_ds)} seqs, val={len(val_ds)}, test={len(test_ds)} "
        f"| fire_cells train={train_ds.n_fire_cells} val={val_ds.n_fire_cells} test={test_ds.n_fire_cells}"
    )

    # Model
    model = model_class(
        in_channels=1,
        hidden_channels=HIDDEN_CHANNELS,
        kernel_size=KERNEL_SIZE,
        dropout=DROPOUT,
    )
    n_params = model.count_parameters()
    logger.info(f"Model: {type(model).__name__} | Parameters: {n_params:,}")

    # Train
    train_result = train(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        train_dataset=train_ds,
        seed=args.seed,
        max_epochs=args.max_epochs,
        patience=args.patience,
        lr=args.lr,
        weight_decay=WEIGHT_DECAY,
        pos_weight_cap=POS_WEIGHT_CAP,
        checkpoint_dir=args.ckpt_dir,
        experiment_name=exp_name,
        device=device,
    )

    # Evaluate on TEST set (reload best checkpoint)
    ckpt_path = Path(train_result["checkpoint_path"])
    test_metrics = evaluate_on_test(
        model=model,
        test_loader=loaders["test"],
        device=device,
        checkpoint_path=ckpt_path,
    )

    # Compile full result
    result = {
        "experiment_name": exp_name,
        "model_class": type(model).__name__,
        "model_name": model_name,
        "seq_len": seq_len,
        "n_parameters": n_params,
        "architecture": {
            "hidden_channels": HIDDEN_CHANNELS,
            "kernel_size": KERNEL_SIZE,
            "dropout": DROPOUT,
        },
        "training": {
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": WEIGHT_DECAY,
            "pos_weight_cap": POS_WEIGHT_CAP,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "optimizer": "Adam",
            "scheduler": "CosineAnnealingLR",
            "seed": args.seed,
        },
        "dataset": {
            "region": "Australia_NSW_BlackSummer",
            "source": "NASA FIRMS VIIRS_SNPP_SP",
            "period": "2019-09-01 to 2020-03-31",
            "train_n": len(train_ds),
            "val_n": len(val_ds),
            "test_n": len(test_ds),
            "train_fire_cells": train_ds.n_fire_cells,
            "train_pos_ratio": round(train_ds.pos_ratio, 8),
        },
        "train_result": {
            "best_epoch": train_result["best_epoch"],
            "total_epochs": train_result["total_epochs"],
            "training_time_sec": train_result["training_time_sec"],
            "best_val_pr_auc": train_result["best_val_pr_auc"],
        },
        "val_metrics": train_result["best_val_metrics"],
        "test_metrics": test_metrics,
        "checkpoint_path": str(ckpt_path),
        "history": train_result["history"],
    }

    # Save individual experiment result
    args.exp_dir.mkdir(parents=True, exist_ok=True)
    exp_path = args.exp_dir / f"{exp_name}_result.json"
    with open(exp_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info(f"Experiment result saved: {exp_path}")

    return result


def _fmt(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def generate_report(all_results: List[Dict[str, Any]], rep_dir: Path) -> None:
    """Write the Australia pretraining report."""
    rep_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Phase 3C Stage 3 — Australia ConvLSTM Pretraining Report",
        "",
        f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        "**Region**: Australia_NSW_BlackSummer  ",
        "**Source**: NASA FIRMS VIIRS_SNPP_SP  ",
        "**Period**: 2019-09-01 → 2020-03-31  ",
        "",
        "---",
        "",
        "## Architecture",
        "",
        f"| Property | Value |",
        f"|---|---|",
        f"| Hidden channels | {HIDDEN_CHANNELS} |",
        f"| Kernel size | {KERNEL_SIZE} × {KERNEL_SIZE} |",
        f"| Dropout | {DROPOUT} |",
        f"| Input channels | 1 (binary fire mask) |",
        f"| Output | [B, 1, 128, 128] logits |",
        "",
        "### ConvLSTM Cell Equations",
        "",
        "```",
        "i_t = σ(W_xi * X_t + W_hi * H_{t-1} + b_i)   (input gate)",
        "f_t = σ(W_xf * X_t + W_hf * H_{t-1} + b_f)   (forget gate)",
        "g_t = tanh(W_xg * X_t + W_hg * H_{t-1} + b_g) (cell gate)",
        "o_t = σ(W_xo * X_t + W_ho * H_{t-1} + b_o)   (output gate)",
        "C_t = f_t ⊙ C_{t-1} + i_t ⊙ g_t",
        "H_t = o_t ⊙ tanh(C_t)",
        "```",
        "",
        "### Attention Mechanism (Attention-ConvLSTM)",
        "",
        "- **Dimension**: Temporal (over hidden states H_1..H_T from last ConvLSTM layer)",
        "- **Score**: 1×1 Conv2d maps C_h → 1 scalar per pixel per time step",
        "- **Weights**: softmax over T at each pixel",
        "- **Context**: weighted sum Σ α_t * H_t → [B, C_h, H, W]",
        "- **Fusion**: concat(context, H_T) → 3×3 Conv2d+BN+ReLU → C_h → head",
        "",
        "---",
        "",
        "## Training Configuration",
        "",
        f"| Parameter | Value |",
        f"|---|---|",
        f"| Batch size | {BATCH_SIZE} |",
        f"| Learning rate | {LR} |",
        f"| Weight decay | {WEIGHT_DECAY} |",
        f"| Optimizer | Adam |",
        f"| Scheduler | CosineAnnealingLR |",
        f"| Max epochs | (per run, with early stopping) |",
        f"| Early stopping patience | {PATIENCE} epochs |",
        f"| Early stopping metric | val PR-AUC |",
        f"| pos_weight cap | {POS_WEIGHT_CAP} (raw ratio ~19k — capped to prevent instability) |",
        f"| Seed | {SEED} |",
        "",
        "---",
        "",
        "## Class Imbalance",
        "",
        "| Split | Fire cells | Total cells | Pos ratio | Raw pos_weight | Applied weight |",
        "|---|---|---|---|---|---|",
    ]

    for r in all_results:
        ds = r["dataset"]
        n_total = ds["train_n"] * 128 * 128
        raw_w = (n_total - ds["train_fire_cells"]) / max(1, ds["train_fire_cells"])
        applied = min(raw_w, POS_WEIGHT_CAP)
        lines.append(
            f"| {r['experiment_name']} train | {ds['train_fire_cells']} | {n_total:,} "
            f"| {ds['train_pos_ratio']:.6f} | {raw_w:.0f} | {applied:.0f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Results Summary",
        "",
        "### Validation Results (Best Epoch)",
        "",
        "| Experiment | Params | Best Epoch | Val PR-AUC | Val F1 | Val IoU |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for r in all_results:
        vm = r.get("val_metrics", {})
        lines.append(
            f"| {r['experiment_name']} | {r['n_parameters']:,} "
            f"| {r['train_result']['best_epoch']} "
            f"| {_fmt(vm.get('pr_auc'))} "
            f"| {_fmt(vm.get('f1'))} "
            f"| {_fmt(vm.get('iou'))} |"
        )

    lines += [
        "",
        "### Test Results",
        "",
        "| Experiment | IoU | F1 | Precision | Recall | PR-AUC | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for r in all_results:
        tm = r.get("test_metrics", {})
        lines.append(
            f"| {r['experiment_name']} "
            f"| {_fmt(tm.get('iou'))} "
            f"| {_fmt(tm.get('f1'))} "
            f"| {_fmt(tm.get('precision'))} "
            f"| {_fmt(tm.get('recall'))} "
            f"| {_fmt(tm.get('pr_auc'))} "
            f"| {_fmt(tm.get('roc_auc'))} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Training Details",
        "",
    ]

    for r in all_results:
        tr = r["train_result"]
        lines += [
            f"### {r['experiment_name']}",
            "",
            f"- Model class: `{r['model_class']}`",
            f"- Parameters: {r['n_parameters']:,}",
            f"- Best epoch: {tr['best_epoch']} / {tr['total_epochs']}",
            f"- Training time: {tr['training_time_sec']:.1f}s",
            f"- Checkpoint: `{r['checkpoint_path']}`",
            "",
        ]

    lines += [
        "---",
        "",
        "## Checkpoints",
        "",
    ]
    for r in all_results:
        lines.append(f"- `{r['checkpoint_path']}`")

    lines += [
        "",
        "---",
        "",
        "## Limitations",
        "",
        "1. **Centroid approximation**: One lit cell per fire event per day. Spatial fire extent is underrepresented.",
        "2. **Val split thin**: January 2020 only (~214 usable L3, ~234 L5 sequences). PR-AUC on val is indicative but not robust.",
        "3. **CPU training**: No GPU; training times reflect CPU-only execution.",
        "4. **Capped pos_weight**: Raw imbalance ratio ~19k → capped at 200. May underweight rare fire cells.",
        "5. **Single feature**: Binary fire mask only. No FRP, weather, or topography inputs.",
        "",
        "---",
        "",
        "## Reproducibility",
        "",
        f"- Seed: {SEED}",
        "- All random states seeded before each experiment",
        "- Deterministic patch layout (Phase 3C Stage 2)",
        "- No data augmentation",
        "- Checkpoint reloaded and re-evaluated on test set to confirm reproducibility",
    ]

    report_text = "\n".join(lines)
    report_path = rep_dir / "australia_pretraining_report.md"
    with open(report_path, "w") as f:
        f.write(report_text)
    logger.info(f"Report saved: {report_path}")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device} | PyTorch: {torch.__version__}")

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.exp_dir.mkdir(parents=True, exist_ok=True)

    experiments = [
        (ConvLSTMModel,         "ConvLSTM"),
        (AttentionConvLSTMModel, "AttentionConvLSTM"),
    ]

    all_results = []

    for model_class, model_name in experiments:
        for seq_len in args.seq_len:
            result = run_experiment(model_class, model_name, seq_len, args, device)
            all_results.append(result)

    # Save combined results
    args.exp_dir.mkdir(parents=True, exist_ok=True)
    combined_path = args.exp_dir / "all_experiments_results.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"All results saved: {combined_path}")

    generate_report(all_results, args.rep_dir)

    # Print summary table
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    print(f"{'Experiment':<25} {'Params':>10} {'Best Ep':>8} {'Test IoU':>10} {'Test F1':>10} {'Test PR-AUC':>12} {'Test ROC-AUC':>13}")
    print("-"*80)
    for r in all_results:
        tm = r["test_metrics"]
        print(
            f"{r['experiment_name']:<25} "
            f"{r['n_parameters']:>10,} "
            f"{r['train_result']['best_epoch']:>8} "
            f"{_fmt(tm.get('iou')):>10} "
            f"{_fmt(tm.get('f1')):>10} "
            f"{_fmt(tm.get('pr_auc')):>12} "
            f"{_fmt(tm.get('roc_auc')):>13}"
        )
    print("="*80)


if __name__ == "__main__":
    main()
