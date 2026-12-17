"""v52 (2026-12-04, Colab T4): BN bias multiplier 32 vs 16 on learning rate x1.5, fresh seeds 210-219, paired.
Copied from the Colab output. Columns: run validation (its own head = graded v3 head, adaptive TTA), then head_eval
on the same weights with adaptive TTA: no kNN, v45's head (own both bank, no hub, temperature 0.2).
Pooled with v51 (seeds 200-203, lrnet = b32, v3net = b16; noknn there only at tta 1, so pooled for 'val' only)."""
import numpy as np

RAW = """
b32_s210 76.32 75.54 76.18
b16_s210 76.38 75.24 76.2
b32_s211 76.44 75.02 76.26
b16_s211 76.2 75.0 75.94
b32_s212 76.36 75.4 76.28
b16_s212 77.14 75.4 76.8
b32_s213 76.7 75.28 76.76
b16_s213 76.8 75.42 76.22
b32_s214 76.16 75.24 76.1
b16_s214 76.22 74.74 75.9
b32_s215 75.94 75.36 75.96
b16_s215 76.62 75.12 75.96
b32_s216 76.5 75.38 75.86
b16_s216 76.74 74.92 76.36
b32_s217 76.1 74.6 75.62
b16_s217 76.92 75.52 77.0
b32_s218 76.86 75.14 76.54
b16_s218 76.68 75.82 76.6
b32_s219 76.5 75.46 76.5
b16_s219 76.94 75.2 76.12
"""
rows = {l.split()[0]: np.array(l.split()[1:], float) for l in RAW.strip().splitlines()}
b32 = np.array([rows[f'b32_s{s}'] for s in range(210, 220)])
b16 = np.array([rows[f'b16_s{s}'] for s in range(210, 220)])
V51 = dict(b32=[76.44, 76.64, 76.52, 76.64], b16=[76.34, 76.16, 75.86, 75.72])  # v51 lrnet / v3net, seeds 200-203


def show(label, d):
    d = np.asarray(d)
    print(f'{label:40s} {d.mean():+.2f} (se {d.std(ddof=1) / np.sqrt(len(d)):.2f}), {int((d > 0).sum())}/{len(d)} positive')


for i, what in enumerate(('graded (v3 head)', 'no kNN', "v45's head (no hub, T 0.2)")):
    print(f'{what:28s} b32 {b32[:, i].mean():.2f}  b16 {b16[:, i].mean():.2f}')
    show(f'  16 - 32, {what}', b16[:, i] - b32[:, i])
show('  kNN gain 16 - 32 (graded - no kNN)', (b16[:, 0] - b16[:, 1]) - (b32[:, 0] - b32[:, 1]))
pooled = np.concatenate([b16[:, 0] - b32[:, 0], np.subtract(V51['b16'], V51['b32'])])
show('16 - 32 graded, v52 + v51 (14 seeds)', pooled)
