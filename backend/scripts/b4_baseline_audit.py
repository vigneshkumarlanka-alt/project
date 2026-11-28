#!/usr/bin/env python3
"""Baseline audit script for Phase B4."""
import json, numpy as np
from pathlib import Path
from collections import defaultdict

entries = json.load(open('experiments/baselines/baseline_results.json'))
per_region = [e for e in entries if e.get('region') not in ('All_Aggregate', 'UK_Aggregate')]
aggregates = [e for e in entries if e.get('region') in ('All_Aggregate', 'UK_Aggregate')]

print('Per-region entries:', len(per_region))
print('Aggregate entries:', len(aggregates))

by_model_L = defaultdict(list)
for e in per_region:
    key = (e['model'], e['L'])
    by_model_L[key].append((e['region'], e['metrics']['iou'], e['metrics']['f1'],
                             e['metrics'].get('pr_auc'), e['metrics'].get('roc_auc')))

print()
print('=== Macro-avg from per-region, L=3 (4 India regions) ===')
for (model, L), vals in sorted(by_model_L.items()):
    if L == 3 or str(L) == '3':
        regions = [v[0] for v in vals]
        ious = np.mean([v[1] for v in vals])
        f1s = np.mean([v[2] for v in vals])
        pr = np.mean([v[3] for v in vals if v[3] is not None])
        roc = np.mean([v[4] for v in vals if v[4] is not None])
        print(f'  {model:<20} macro_IoU={ious:.6f} macro_F1={f1s:.6f} macro_PR={pr:.6f} macro_ROC={roc:.6f}')
        print(f'  {"":20} regions={regions}')

print()
print('=== Stored aggregate entries ===')
for e in aggregates:
    m = e['metrics']
    print(f"  {e['model']:<15} {e['region']:<15} L={e['L']} IoU={m['iou']:.6f} F1={m['f1']:.6f} PR={m.get('pr_auc','?')} ROC={m.get('roc_auc','?')}")

# Per-region L=3 raw check
print()
print('=== Per-region L=3 raw (confirm identical test data) ===')
for e in per_region:
    if (e['L'] == 3 or str(e['L']) == '3') and e['model'] in ('Persistence', 'CNN'):
        m = e['metrics']
        print(f"  {e['model']:<15} {e['region']:<12} n_total={m['n_total']} n_positives={m['n_positives']} IoU={m['iou']:.5f} F1={m['f1']:.5f}")
