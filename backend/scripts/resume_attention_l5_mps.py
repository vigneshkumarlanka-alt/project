#!/usr/bin/env python3
"""
Phase 3C Stage 3 — Resume: AttentionConvLSTM L5 on MPS (Apple Silicon GPU)
===========================================================================
Runs ONLY the missing AttentionConvLSTM L5 experiment using MPS.

- Does NOT overwrite existing CPU checkpoints/results.
- Saves outputs with _mps suffix.
- After completion, generates combined all_experiments_results.json
  and australia_pretraining_report.md.

USAGE:
    cd backend/
    python3 scripts/resume_attention_l5_mps.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.convlstm.dataset import make_dataloaders, compute_pos_weight
from models.convlstm.trainer import evaluate_on_test, set_seed, train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("firesight.scripts.resume_attention_l5_mps")

# Identical hyperparameters to the original 3 completed experiments
HIDDEN_CHANNELS = [32, 16]
KERNEL_SIZE = 3
DROPOUT = 0.1
BATCH_SIZE = 8
LR = 5e-4
WEIGHT_DECAY = 1e-4
POS_WEIGHT_CAP = 200.0
PATIENCE = 7
SEED = 42
MAX_EPOCHS = 50

DATA_DIR = Path("data/datasets/international/v1")
CKPT_DIR = Path("models/convlstm/checkpoints")
EXP_DIR = Path("experiments/convlstm")
REP_DIR = Path("reports/phase3c")

# MPS suffix to avoid overwriting existing CPU artifacts
DEVICE_SUFFIX = "_mps"


def _fmt(val) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def detect_device() -> torch.device:
    if torch.backends.mps.is_available():
        logger.info("MPS (Apple Silicon GPU) detected and available")
        return torch.device("mps")
    logger.warning("MPS not available - falling back to CPU")
    return torch.device("cpu")


def run_mps_smoke_test(device: torch.device) -> bool:
    """Run forward/backward pass smoke test on the target device."""
    logger.info("Running MPS smoke test...")
    try:
        model = AttentionConvLSTMModel(
            in_channels=1, hidden_channels=HIDDEN_CHANNELS,
            kernel_size=KERNEL_SIZE, dropout=DROPOUT
        ).to(device)
        X = torch.randn(1, 5, 1, 32, 32).to(device)
        y = torch.zeros(1, 1, 32, 32).to(device)
        logits = model(X)
        pw = torch.tensor([200.0]).to(device)
        loss = nn.BCEWithLogitsLoss(pos_weight=pw)(logits, y)
        opt = optim.Adam(model.parameters(), lr=1e-3)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        logger.info(f"MPS smoke test PASSED on {device}")
        return True
    except Exception as e:
        logger.error(f"MPS smoke test FAILED: {e}")
        return False


def generate_report(all_results, rep_dir: Path) -> None:
    rep_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 3C Stage 3 - Australia ConvLSTM Pretraining Report",
        "",
        f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "**Region**: Australia_NSW_BlackSummer",
        "**Source**: NASA FIRMS VIIRS_SNPP_SP",
        "**Period**: 2019-09-01 to 2020-03-31",
        "",
        "---",
        "",
        "## Architecture",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Hidden channels | {HIDDEN_CHANNELS} |",
        f"| Kernel size | {KERNEL_SIZE} x {KERNEL_SIZE} |",
        f"| Dropout | {DROPOUT} |",
        "| Input channels | 1 (binary fire mask) |",
        "| Output | [B, 1, 128, 128] logits |",
        "",
        "---",
        "",
        "## Training Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Batch size | {BATCH_SIZE} |",
        f"| Learning rate | {LR} |",
        f"| Weight decay | {WEIGHT_DECAY} |",
        "| Optimizer | Adam |",
        "| Scheduler | CosineAnnealingLR |",
        f"| Early stopping patience | {PATIENCE} |",
        "| Early stopping metric | val PR-AUC |",
        f"| pos_weight cap | {POS_WEIGHT_CAP} |",
        f"| Seed | {SEED} |",
        "",
        "---",
        "",
        "## Results Summary",
        "",
        "### Validation Results (Best Epoch)",
        "",
        "| Experiment | Device | Params | Best Epoch | Val PR-AUC | Val F1 | Val IoU |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for r in all_results:
        vm = r.get("val_metrics", {})
        dev = r.get("device_used", "cpu")
        lines.append(
            f"| {r['experiment_name']} | {dev} | {r['n_parameters']:,} "
            f"| {r['train_result']['best_epoch']} "
            f"| {_fmt(vm.get('pr_auc'))} "
            f"| {_fmt(vm.get('f1'))} "
            f"| {_fmt(vm.get('iou'))} |"
        )

    lines += [
        "",
        "### Test Results",
        "",
        "| Experiment | Device | IoU | F1 | Precision | Recall | PR-AUC | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for r in all_results:
        tm = r.get("test_metrics", {})
        dev = r.get("device_used", "cpu")
        lines.append(
            f"| {r['experiment_name']} | {dev} "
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
        dev = r.get("device_used", "cpu")
        lines += [
            f"### {r['experiment_name']} (Device: {dev})",
            "",
            f"- Model class: {r['model_class']}",
            f"- Parameters: {r['n_parameters']:,}",
            f"- Best epoch: {tr['best_epoch']} / {tr['total_epochs']}",
            f"- Training time: {tr['training_time_sec']:.1f}s",
            f"- Checkpoint: {r['checkpoint_path']}",
            "",
        ]

    lines += [
        "---",
        "",
        "## Checkpoints",
        "",
    ]
    for r in all_results:
        lines.append(f"- {r['checkpoint_path']} (device: {r.get('device_used', 'cpu')})")

    lines += [
        "",
        "---",
        "",
        "## Device Notes",
        "",
        "- ConvLSTM L3, ConvLSTM L5, AttentionConvLSTM L3: trained on CPU",
        "- AttentionConvLSTM L5: trained on MPS (Apple Silicon GPU)",
        "- All experiments use identical hyperparameters and random seed for comparability",
        "",
        "---",
        "",
        "## Limitations",
        "",
        "1. Centroid approximation: One lit cell per fire event per day.",
        "2. Val split thin: January 2020 only.",
        "3. CPU training for first 3 experiments; MPS for AttentionConvLSTM L5.",
        "4. Capped pos_weight at 200 (raw ratio ~19k).",
        "5. Single feature: binary fire mask only.",
        "",
        "---",
        "",
        "## Reproducibility",
        "",
        f"- Seed: {SEED}",
        "- All random states seeded before each experiment",
        "- Deterministic patch layout (Phase 3C Stage 2)",
        "- No data augmentation",
        "- Checkpoint reloaded for test evaluation",
    ]

    report_path = rep_dir / "australia_pretraining_report.md"
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Report saved: {report_path}")


def main():
    # ── Device detection ──────────────────────────────────────────────────────
    device = detect_device()
    logger.info(f"PyTorch: {torch.__version__} | Device: {device}")

    # ── Smoke test ────────────────────────────────────────────────────────────
    smoke_ok = run_mps_smoke_test(device)
    if not smoke_ok:
        logger.error("Smoke test failed. Aborting.")
        sys.exit(1)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    # ── Experiment name with device suffix ────────────────────────────────────
    exp_name = f"AttentionConvLSTM_L5{DEVICE_SUFFIX}"
    logger.info(f"Experiment: {exp_name}")

    set_seed(SEED)

    loaders = make_dataloaders(
        data_dir=DATA_DIR,
        seq_len=5,
        batch_size=BATCH_SIZE,
        num_workers=0,
        pin_memory=False,
    )
    train_ds = loaders["train_dataset"]
    val_ds = loaders["val_dataset"]
    test_ds = loaders["test_dataset"]

    logger.info(
        f"Dataset: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)} "
        f"| fire_cells_train={train_ds.n_fire_cells}"
    )

    model = AttentionConvLSTMModel(
        in_channels=1,
        hidden_channels=HIDDEN_CHANNELS,
        kernel_size=KERNEL_SIZE,
        dropout=DROPOUT,
    )
    n_params = model.count_parameters()
    logger.info(f"Parameters: {n_params:,}")

    # Start fresh (interrupted CPU checkpoint cannot be safely resumed on MPS)
    logger.info("Starting from scratch on MPS (safe: no valid train_result.json exists)")

    train_result = train(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        train_dataset=train_ds,
        seed=SEED,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        pos_weight_cap=POS_WEIGHT_CAP,
        checkpoint_dir=CKPT_DIR,
        experiment_name=exp_name,
        device=device,
    )

    ckpt_path = Path(train_result["checkpoint_path"])
    test_metrics = evaluate_on_test(
        model=model,
        test_loader=loaders["test"],
        device=device,
        checkpoint_path=ckpt_path,
    )

    result = {
        "experiment_name": "AttentionConvLSTM_L5",  # canonical name for comparison
        "experiment_run_name": exp_name,
        "model_class": "AttentionConvLSTMModel",
        "model_name": "AttentionConvLSTM",
        "seq_len": 5,
        "device_used": str(device),
        "n_parameters": n_params,
        "architecture": {
            "hidden_channels": HIDDEN_CHANNELS,
            "kernel_size": KERNEL_SIZE,
            "dropout": DROPOUT,
        },
        "training": {
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "pos_weight_cap": POS_WEIGHT_CAP,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "optimizer": "Adam",
            "scheduler": "CosineAnnealingLR",
            "seed": SEED,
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

    # Save individual result
    exp_path = EXP_DIR / f"{exp_name}_result.json"
    with open(exp_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info(f"AttentionConvLSTM_L5_mps result saved: {exp_path}")

    # ── Load the 3 completed CPU results ──────────────────────────────────────
    completed_files = [
        EXP_DIR / "ConvLSTM_L3_result.json",
        EXP_DIR / "ConvLSTM_L5_result.json",
        EXP_DIR / "AttentionConvLSTM_L3_result.json",
    ]

    all_results = []
    for p in completed_files:
        with open(p) as f:
            r = json.load(f)
        r.setdefault("device_used", "cpu")
        all_results.append(r)
        logger.info(f"Loaded: {p.name}")
    all_results.append(result)

    # ── Save combined results ─────────────────────────────────────────────────
    combined_path = EXP_DIR / "all_experiments_results.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"Combined results: {combined_path}")

    # ── Generate report ───────────────────────────────────────────────────────
    generate_report(all_results, REP_DIR)

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 85)
    print("EXPERIMENT SUMMARY - ALL 4 EXPERIMENTS")
    print("=" * 85)
    print(f"{'Experiment':<25} {'Device':<6} {'Params':>10} {'BestEp':>7} {'TestIoU':>9} {'TestF1':>9} {'TestPR-AUC':>11} {'ROC-AUC':>9}")
    print("-" * 85)
    for r in all_results:
        tm = r["test_metrics"]
        dev = r.get("device_used", "cpu")
        print(
            f"{r['experiment_name']:<25} "
            f"{dev:<6} "
            f"{r['n_parameters']:>10,} "
            f"{r['train_result']['best_epoch']:>7} "
            f"{_fmt(tm.get('iou')):>9} "
            f"{_fmt(tm.get('f1')):>9} "
            f"{_fmt(tm.get('pr_auc')):>11} "
            f"{_fmt(tm.get('roc_auc')):>9}"
        )
    print("=" * 85)
    print("\n[OK] Phase 3C Stage 3 - ALL 4 experiments COMPLETE")
    print("Next: Phase 3C Stage 4 - Zero-shot transfer to India.")


if __name__ == "__main__":
    main()
