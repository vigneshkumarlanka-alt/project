#!/usr/bin/env python3
"""Gather comparison data for Phase D final report."""
import json, numpy as np, sys, torch, sklearn
from collections import defaultdict
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent

print("=== Software Versions ===")
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("sklearn:", sklearn.__version__)
print("numpy:", np.__version__)

# --- Zero-shot (test-optimal) ---
zs = json.load(open(BACKEND / "experiments/convlstm/zero_shot_india/AttentionConvLSTM_L3_india_zero_shot.json"))
zs_all = zs["aggregates"]["All_India"]["macro_avg_metrics"]
zs_uk  = zs["aggregates"]["Uttarakhand"]["macro_avg_metrics"]
zs_bij = zs["aggregates"]["Chhattisgarh_Bijapur"]["macro_avg_metrics"]
print("\n=== Zero-Shot (test-optimal per region) ===")
print("All-India macro IoU:", zs_all["iou"], "F1:", zs_all["f1"])
print("UK macro IoU:", zs_uk["iou"], "F1:", zs_uk["f1"])
print("Bijapur IoU:", zs_bij["iou"], "F1:", zs_bij["f1"])
print("Per-region:")
for rr in zs["region_results"]:
    m = rr["metrics"]
    print(f"  {rr['region']:12s}: IoU={m['iou']:.5f} F1={m['f1']:.5f} thresh={rr['threshold_used']:.6f}")

# --- Zero-shot val-frozen ---
zsvf = json.load(open(BACKEND / "experiments/convlstm/zero_shot_india/AttentionConvLSTM_L3_india_zero_shot_valfrozen.json"))
zsvf_all = zsvf["aggregates"]["All_India"]["macro_avg_metrics_valfrozen"]
zsvf_uk  = zsvf["aggregates"]["Uttarakhand"]["macro_avg_metrics_valfrozen"]
print("\n=== Zero-Shot (val-frozen 0.979) ===")
print("All-India macro IoU:", zsvf_all["iou"], "F1:", zsvf_all["f1"])
print("UK macro IoU:", zsvf_uk["iou"], "F1:", zsvf_uk["f1"])
print("Per-region:")
for rr in zsvf["region_results"]:
    m = rr["metrics_valfrozen"]
    print(f"  {rr['region']:12s}: IoU={m['iou']:.5f}")

# --- Fine-tuning ---
ft_iou = {}
FT_DIR = BACKEND / "experiments/convlstm/india_finetuning"
for region in ["Nainital", "Almora", "Champawat", "Bijapur"]:
    cand = list(FT_DIR.glob(f"*{region}*.json"))
    if cand:
        ft = json.load(open(cand[0]))
        # Find IoU value
        def find_iou(obj):
            if isinstance(obj, dict):
                if "iou" in obj: return obj["iou"]
                for v in obj.values():
                    r = find_iou(v)
                    if r is not None: return r
            elif isinstance(obj, list):
                for v in obj:
                    r = find_iou(v)
                    if r is not None: return r
            return None
        iou = find_iou(ft)
        ft_iou[region] = iou
        print(f"FT {region}: IoU={iou}")
if ft_iou:
    uk_ft = np.mean([ft_iou[r] for r in ["Nainital","Almora","Champawat"] if r in ft_iou])
    all_ft = np.mean([v for v in ft_iou.values() if v is not None])
    print(f"FT UK macro IoU: {uk_ft:.5f}")
    print(f"FT All-India macro IoU: {all_ft:.5f}")

# --- Baselines L=3 ---
bls = json.load(open(BACKEND / "experiments/baselines/baseline_results.json"))
per_region_bls = [e for e in bls if e["region"] not in ("All_Aggregate", "UK_Aggregate")]

print("\n=== Baselines L=3 All-India Macro ===")
by_model = defaultdict(list)
for e in per_region_bls:
    if str(e["L"]) == "3":
        by_model[e["model"]].append(e["metrics"]["iou"])
for m, ious in sorted(by_model.items()):
    print(f"  {m}: macro_IoU={np.mean(ious):.5f}")

print("\n=== Baselines L=3 UK Macro ===")
uk_regions = {"Nainital", "Almora", "Champawat"}
by_model_uk = defaultdict(list)
for e in per_region_bls:
    if str(e["L"]) == "3" and e["region"] in uk_regions:
        by_model_uk[e["model"]].append(e["metrics"]["iou"])
for m, ious in sorted(by_model_uk.items()):
    print(f"  {m}: macro_IoU={np.mean(ious):.5f}")

print("\n=== Baselines L=3 Bijapur ===")
for e in per_region_bls:
    if str(e["L"]) == "3" and e["region"] == "Bijapur":
        m2 = e["metrics"]
        print(f"  {e['model']}: IoU={m2['iou']:.5f} F1={m2['f1']:.5f} thresh={e['threshold']:.6f}")
