"""v53 (2026-12-04, Colab T4): non-kNN ideas on the v3 recipe, fresh seeds 220-225, paired against base.
Copied from the Colab output. Columns: run validation (graded v3 head, adaptive TTA), head_eval 'noknn' on the
same weights (adaptive TTA, no kNN), benchmark time of the run in seconds (Colab, same session).
Seed-0 base run (not paired): 76.74%, no kNN 74.94%, 28.62 s.
Variants: ols05 = online label smoothing 0.5, se8 = squeeze-excite gate (reduction 8) on each residual branch,
tr3 = translate 3 px, recal10 = BN statistics re-estimated on 10 plain batches after the last step,
lowfast = longer low-resolution stages ([20, 0.25], [24, 0.65])."""
import numpy as np

RAW = """
base_s220 77.02 75.84 28.10
ols05_s220 76.02 74.96 29.21
se8_s220 76.52 75.56 32.35
tr3_s220 76.42 75.74 29.57
recal10_s220 77.1 75.98 30.17
lowfast_s220 76.08 74.64 27.08
base_s221 76.16 75.26 29.77
ols05_s221 76.06 74.5 29.86
se8_s221 76.56 75.36 31.91
tr3_s221 76.32 74.92 29.73
recal10_s221 76.4 75.24 30.12
lowfast_s221 76.18 74.98 26.93
base_s222 76.94 75.2 29.72
ols05_s222 76.06 74.44 29.69
se8_s222 76.4 75.56 31.97
tr3_s222 76.56 74.92 29.75
recal10_s222 76.8 75.2 30.01
lowfast_s222 75.6 75.14 26.97
base_s223 76.66 74.8 29.94
ols05_s223 76.42 75.22 30.00
se8_s223 77.36 75.58 32.23
tr3_s223 76.18 74.92 29.70
recal10_s223 76.52 74.86 30.08
lowfast_s223 76.7 75.12 26.90
base_s224 76.84 75.16 29.94
ols05_s224 76.12 74.62 29.99
se8_s224 76.74 75.64 32.30
tr3_s224 77.0 75.84 29.74
recal10_s224 76.52 75.2 30.18
lowfast_s224 76.48 74.82 26.92
base_s225 76.44 75.08 29.88
ols05_s225 76.98 75.28 29.95
se8_s225 76.82 75.62 32.22
tr3_s225 76.88 75.68 29.94
recal10_s225 76.54 75.28 30.30
lowfast_s225 76.34 75.44 27.23
"""
rows = {l.split()[0]: np.array(l.split()[1:], float) for l in RAW.strip().splitlines()}
SEEDS = range(220, 226)
VARIANTS = ('ols05', 'se8', 'tr3', 'recal10', 'lowfast')
base = np.array([rows[f'base_s{s}'] for s in SEEDS])


def show(label, d):
    d = np.asarray(d)
    print(f'{label:34s} {d.mean():+.2f} (se {d.std(ddof=1) / np.sqrt(len(d)):.2f}), {int((d > 0).sum())}/{len(d)} positive')


print(f'base: graded {base[:, 0].mean():.2f}  no kNN {base[:, 1].mean():.2f}  time {base[:, 2].mean():.2f} s')
for v in VARIANTS:
    x = np.array([rows[f'{v}_s{s}'] for s in SEEDS])
    print(f'{v}: graded {x[:, 0].mean():.2f}  no kNN {x[:, 1].mean():.2f}  time {x[:, 2].mean():.2f} s')
    show(f'  {v} - base, graded', x[:, 0] - base[:, 0])
    show(f'  {v} - base, no kNN', x[:, 1] - base[:, 1])
    show(f'  {v} - base, time (s)', x[:, 2] - base[:, 2])
    show(f'  {v} - base, J = A - T/9', (x[:, 0] - x[:, 2] / 9) - (base[:, 0] - base[:, 2] / 9))
