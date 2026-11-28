#!/usr/bin/env python3
"""Audit every numeric claim in firesight_ieee.tex against frozen registry."""
checks = [
    ("Australia IoU",           0.2838, 0.28378),
    ("Australia F1",            0.4421, 0.44211),
    ("Australia precision",     0.4217, 0.42169),
    ("Australia recall",        0.4646, 0.46460),
    ("Australia ROC-AUC",       0.7511, 0.75107),
    ("Australia PR-AUC",        0.2460, 0.24604),
    ("ZS All-India macro IoU",  0.1236, 0.123578),
    ("ZS All-India F1",         0.2196, 0.219607),
    ("ZS All-India precision",  0.2228, 0.222786),
    ("ZS All-India recall",     0.2167, 0.216655),
    ("ZS UK macro IoU",         0.1153, 0.115317),
    ("ZS Bijapur IoU",          0.1484, 0.148360),
    ("ZS Nainital IoU",         0.1108, 0.110849),
    ("ZS Almora IoU",           0.1077, 0.107692),
    ("ZS Champawat IoU",        0.1274, 0.127410),
    ("FT All-India macro IoU",  0.1278, 0.127825),
    ("FT All-India F1",         0.2262, 0.226211),
    ("FT Nainital IoU",         0.1111, 0.111111),
    ("FT Almora IoU",           0.1097, 0.109720),
    ("FT Champawat IoU",        0.1374, 0.137370),
    ("FT Bijapur IoU",          0.1531, 0.153100),
    ("D1 IoU",                  0.1636, 0.163569),
    ("D1 F1",                   0.2812, 0.281150),
    ("D1 PR-AUC",               0.1348, 0.134763),
    ("D2 UK macro IoU",         0.1189, 0.119627),  # MS uses 0.1189 -- NEEDS FIX
    ("D2 UK macro F1",          0.2125, 0.213531),  # MS uses 0.2125 -- NEEDS FIX
    ("D2 UK macro PR-AUC",      0.0628, 0.064046),
    ("D2 UK macro ROC-AUC",     0.6627, 0.663573),
    ("Persistence All-India",   0.1422, 0.142224),
    ("RF All-India",            0.1422, 0.142224),
    ("LSTM All-India",          0.1422, 0.142224),
    ("CNN All-India",           0.1411, 0.141066),
    ("FT gain delta",           0.0042, 0.127825-0.123578),
    ("Transfer gap",            0.1602, 0.283784-0.123578),
    ("FT relative gain pct",    3.44,   (0.127825-0.123578)/0.123578*100),
    ("Gap/FT ratio",            37.7,   0.160206/0.004247),
    ("D1 D2 IoU boot n=1",      None,   None),  # bootstrap n=1 correct, no change
]

print("=== Manuscript Number Audit vs Frozen Registry ===")
print(f"{'Item':<30} {'Manuscript':>10} {'Registry':>10} {'Delta':>8}  Status")
needs_fix = []
for item in checks:
    if item[1] is None:
        continue
    desc, ms, correct = item
    delta = abs(ms - correct)
    tol = 0.002 if desc.endswith("pct") else 0.0015
    ok = delta < tol
    status = "OK" if ok else "NEEDS FIX"
    if not ok:
        needs_fix.append((desc, ms, correct))
    print(f"{desc:<30} {ms:10.4f} {correct:10.6f} {delta:8.4f}  {status}")

print()
print(f"Items needing correction: {len(needs_fix)}")
for d, ms, correct in needs_fix:
    print(f"  {d}: change {ms} -> {correct:.4f}")
