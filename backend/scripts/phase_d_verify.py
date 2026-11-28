#!/usr/bin/env python3
"""
Phase D: Verification and Reproducibility Check
================================================
Independently re-evaluates D1 and D2 using the exact same checkpoints and
val-frozen thresholds as the original runs. Compares against stored results.

Outputs:
  experiments/convlstm/cross_region/D1_verify_result.json
  experiments/convlstm/cross_region/D2_verify_result.json
  experiments/convlstm/cross_region/experiment_D_verify_summary.json

Does NOT overwrite any original result JSON.
"""
from __future__ import annotations
import json, sys, hashlib, logging, os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.baselines.metrics import calculate_metrics, find_optimal_threshold

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("phase_d_verify")

CR = BACKEND / "experiments" / "convlstm" / "cross_region"
DATA = BACKEND / "data" / "datasets" / "v1"
SEQ_LEN = 3


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(ckpt: Path, device: torch.device):
    model = AttentionConvLSTMModel(
        in_channels=1, hidden_channels=[32, 16], kernel_size=3, dropout=0.1
    )
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    return model, n


def load_split(region: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    p = DATA / region / split / f"sequences_L{SEQ_LEN}.npz"
    with np.load(p, allow_pickle=False) as d:
        return d["X"].astype(np.float32), d["y"].astype(np.float32)


@torch.no_grad()
def infer(model, X: np.ndarray, device: torch.device, batch=8) -> np.ndarray:
    probs = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i+batch]).unsqueeze(2).to(device)
        probs.append(torch.sigmoid(model(xb)).squeeze(1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def region_result(region, y, probs, frozen_thresh):
    """Compute primary (frozen) and secondary (test-opt diagnostic) metrics."""
    y_flat = y.flatten()
    p_flat = probs.flatten()

    pm = calculate_metrics(y_flat, p_flat, threshold=frozen_thresh)
    y_bin = (p_flat >= frozen_thresh).astype(np.int32)
    tp = int(((y_bin == 1) & (y_flat == 1)).sum())
    fp = int(((y_bin == 1) & (y_flat == 0)).sum())
    fn = int(((y_bin == 0) & (y_flat == 1)).sum())

    if y_flat.sum() > 0:
        test_thresh = float(find_optimal_threshold(y_flat, p_flat))
        sm = calculate_metrics(y_flat, p_flat, threshold=test_thresh)
    else:
        test_thresh = float(frozen_thresh)
        sm = pm.copy()

    return {
        "region": region,
        "n_sequences": len(X := y),  # placeholder overwritten below
        "n_fire_cells": int(y_flat.sum()),
        "n_total_cells": int(y_flat.size),
        "pos_ratio": round(float(y_flat.sum()) / y_flat.size, 8),
        "frozen_threshold": frozen_thresh,
        "primary_metrics": {
            k: round(float(v), 8)
            for k, v in pm.items()
            if k not in {"n_total", "n_positives", "n_negatives", "pos_ratio"}
        },
        "confusion": {"TP": tp, "FP": fp, "FN": fn},
        "secondary_threshold_diagnostic": test_thresh,
        "secondary_metrics_diagnostic": {
            k: round(float(v), 8)
            for k, v in sm.items()
            if k not in {"n_total", "n_positives", "n_negatives", "pos_ratio"}
        },
        "pred_prob_mean": round(float(p_flat.mean()), 6),
        "pred_prob_max": round(float(p_flat.max()), 6),
        "pred_above_threshold": int((p_flat >= frozen_thresh).sum()),
    }


def run_experiment(
    name: str,
    ckpt_path: Path,
    train_result_path: Path,
    target_regions: list[str],
    device: torch.device,
    description: str,
    original_result_path: Path,
) -> dict:
    log.info("=" * 60)
    log.info("Verifying: %s", name)

    # Load checkpoint
    ckpt_hash = md5(ckpt_path)
    model, n_params = load_model(ckpt_path, device)
    log.info("  Checkpoint: %s  params=%d  md5=%s", ckpt_path.name, n_params, ckpt_hash)

    # Load val-frozen threshold from train result
    tr = json.loads(train_result_path.read_text())
    frozen_thresh = float(tr["best_val_threshold"])
    best_epoch = tr["best_epoch"]
    total_epochs = tr["total_epochs"]
    log.info("  Val-frozen threshold: %.6f  (best_epoch=%d/%d)", frozen_thresh, best_epoch, total_epochs)

    # Load original result for comparison
    orig = json.loads(original_result_path.read_text())
    orig_thresh = orig["primary_threshold"]
    assert abs(orig_thresh - frozen_thresh) < 1e-9, (
        f"Threshold mismatch: original={orig_thresh} vs train={frozen_thresh}"
    )
    log.info("  Threshold cross-check: PASS (%.6f == %.6f)", orig_thresh, frozen_thresh)

    region_results = []
    all_y, all_p = [], []

    for region in target_regions:
        X, y = load_split(region, "test")
        probs = infer(model, X, device)
        log.info(
            "  [%s] n_seq=%d n_fire=%d n_total=%d",
            region, len(X), int(y.sum()), y.size,
        )

        rr = region_result(region, y, probs, frozen_thresh)
        rr["n_sequences"] = len(X)  # fix placeholder
        region_results.append(rr)
        all_y.append(y.flatten())
        all_p.append(probs.flatten())

        log.info(
            "  [%s] IoU=%.5f F1=%.5f precision=%.5f recall=%.5f PR-AUC=%.5f",
            region,
            rr["primary_metrics"]["iou"],
            rr["primary_metrics"]["f1"],
            rr["primary_metrics"]["precision"],
            rr["primary_metrics"]["recall"],
            rr["primary_metrics"]["pr_auc"],
        )

    # Macro averages
    macro = {}
    for k in ["iou", "f1", "precision", "recall", "pr_auc", "roc_auc"]:
        vals = [r["primary_metrics"].get(k) for r in region_results if r["primary_metrics"].get(k) is not None]
        macro[k] = round(float(np.mean(vals)), 8) if vals else None

    # Pooled
    y_all = np.concatenate(all_y)
    p_all = np.concatenate(all_p)
    pooled_m = calculate_metrics(y_all, p_all, threshold=frozen_thresh)
    pooled = {
        k: round(float(v), 8)
        for k, v in pooled_m.items()
        if k not in {"n_total", "n_positives", "n_negatives", "pos_ratio"}
    }
    pooled["n_total"] = int(y_all.size)
    pooled["n_fire_cells"] = int(y_all.sum())

    # Compare against original stored per-region metrics
    comparison = []
    orig_regions = {r["region"]: r for r in orig.get("region_results", [])}
    for rr in region_results:
        orig_r = orig_regions.get(rr["region"], {})
        orig_iou = orig_r.get("primary_metrics", {}).get("iou")
        new_iou = rr["primary_metrics"]["iou"]
        diff = abs(new_iou - orig_iou) if orig_iou is not None else None
        match = diff < 1e-5 if diff is not None else None
        comparison.append({
            "region": rr["region"],
            "original_iou": orig_iou,
            "verified_iou": new_iou,
            "delta": round(diff, 8) if diff is not None else None,
            "reproducible": match,
        })
        status = "PASS" if match else ("FAIL" if match is not None else "N/A")
        log.info("  Reproducibility [%s]: orig_IoU=%s verify_IoU=%.5f delta=%s -> %s",
                 rr["region"], orig_iou, new_iou,
                 f"{diff:.2e}" if diff is not None else "?", status)

    result = {
        "verification_run": True,
        "experiment_name": name,
        "description": description,
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt_path),
        "checkpoint_md5": ckpt_hash,
        "n_parameters": n_params,
        "frozen_threshold": frozen_thresh,
        "threshold_source": f"{train_result_path.name} -> best_val_threshold",
        "best_epoch": best_epoch,
        "total_epochs": total_epochs,
        "seq_len": SEQ_LEN,
        "device": str(device),
        "target_regions": target_regions,
        "region_results": region_results,
        "macro_avg": macro,
        "pooled": pooled,
        "reproducibility_check": comparison,
        "all_reproducible": all(c["reproducible"] for c in comparison if c["reproducible"] is not None),
    }
    return result


def main():
    device = torch.device("cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    experiments = [
        {
            "name": "D1_UK_to_Bijapur_VERIFY",
            "description": "Reproducibility verification of D1 (UK->Bijapur). Uses identical checkpoint and frozen threshold as original.",
            "ckpt": CR / "D1_UK_to_Bijapur_best.pt",
            "train_result": CR / "D1_UK_to_Bijapur_train_result.json",
            "original_result": CR / "D1_UK_to_Bijapur_test_result.json",
            "target_regions": ["Bijapur"],
            "output": CR / "D1_verify_result.json",
        },
        {
            "name": "D2_Bijapur_to_UK_VERIFY",
            "description": "Reproducibility verification of D2 (Bijapur->UK). Uses identical checkpoint and frozen threshold as original.",
            "ckpt": CR / "D2_Bijapur_to_UK_best.pt",
            "train_result": CR / "D2_Bijapur_to_UK_train_result.json",
            "original_result": CR / "D2_Bijapur_to_UK_test_result.json",
            "target_regions": ["Nainital", "Almora", "Champawat"],
            "output": CR / "D2_verify_result.json",
        },
    ]

    all_results = []
    for exp in experiments:
        r = run_experiment(
            name=exp["name"],
            ckpt_path=exp["ckpt"],
            train_result_path=exp["train_result"],
            target_regions=exp["target_regions"],
            device=device,
            description=exp["description"],
            original_result_path=exp["original_result"],
        )
        all_results.append(r)
        with open(exp["output"], "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2, ensure_ascii=False)
        log.info("Saved: %s", exp["output"])

    # Summary
    summary = {
        "script": "scripts/phase_d_verify.py",
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "experiments": [],
    }
    for r in all_results:
        summary["experiments"].append({
            "name": r["experiment_name"],
            "checkpoint_md5": r["checkpoint_md5"],
            "frozen_threshold": r["frozen_threshold"],
            "best_epoch": r["best_epoch"],
            "total_epochs": r["total_epochs"],
            "target_regions": r["target_regions"],
            "macro_avg_iou": r["macro_avg"]["iou"],
            "macro_avg_f1": r["macro_avg"]["f1"],
            "per_region_iou": {rr["region"]: rr["primary_metrics"]["iou"] for rr in r["region_results"]},
            "per_region_f1": {rr["region"]: rr["primary_metrics"]["f1"] for rr in r["region_results"]},
            "per_region_confusion": {rr["region"]: rr["confusion"] for rr in r["region_results"]},
            "all_reproducible": r["all_reproducible"],
        })

    out = CR / "experiment_D_verify_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 64)
    print("EXPERIMENT D — VERIFICATION RESULTS")
    print("=" * 64)
    for exp_s in summary["experiments"]:
        print(f"\n{exp_s['name']}:")
        print(f"  Checkpoint MD5 : {exp_s['checkpoint_md5']}")
        print(f"  Frozen threshold: {exp_s['frozen_threshold']:.6f}")
        print(f"  Best epoch      : {exp_s['best_epoch']}/{exp_s['total_epochs']}")
        print(f"  Reproducible    : {exp_s['all_reproducible']}")
        for region, iou in exp_s["per_region_iou"].items():
            f1 = exp_s["per_region_f1"][region]
            conf = exp_s["per_region_confusion"][region]
            print(f"  {region:12s}  IoU={iou:.5f}  F1={f1:.5f}  TP={conf['TP']}  FP={conf['FP']}  FN={conf['FN']}")
        print(f"  Macro-avg IoU  : {exp_s['macro_avg_iou']:.5f}")
        print(f"  Macro-avg F1   : {exp_s['macro_avg_f1']:.5f}")
    print("\n" + "=" * 64)
    print("Verification summary saved:", out)


if __name__ == "__main__":
    main()
