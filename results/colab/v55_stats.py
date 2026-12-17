"""v55 (2026-12-04, Colab T4): 8 extra maps between blocks 2 and 3. rbf8 = Gaussian RBF on the unit
sphere, exp((cos(v, c) - 1) / 0.5), to 8 learned centres, at every position of block 2's 256-map output, then BN;
conv8 = control, 1x1 conv + BN + GELU, the same parameter count. Block 3 then reads 264 maps. v3 recipe, fresh seeds
240-247, paired. Copied from the Colab output. Columns: run validation (graded v3 head), head_eval 'noknn' on the same
weights, benchmark seconds (Colab, same session). Seed-0 base (not paired): 75.92%, no kNN 75.12%, 33.50 s - the
same accuracies as v54's seed-0 base, which ran earlier in the same Colab runtime (v53's, on another VM, was 76.74%)."""
import numpy as np

RAW = """
base_s240 76.78 75.2 31.48
conv8_s240 76.34 75.12 33.67
rbf8_s240 76.76 75.2 35.69
base_s241 76.76 75.76 31.96
conv8_s241 76.94 75.56 33.31
rbf8_s241 76.42 75.46 35.79
base_s242 76.36 75.32 31.98
conv8_s242 76.78 75.22 32.93
rbf8_s242 76.92 75.12 35.97
base_s243 76.68 75.64 31.69
conv8_s243 76.64 75.28 33.34
rbf8_s243 76.68 75.64 35.66
base_s244 76.78 75.42 31.74
conv8_s244 76.34 75.24 33.08
rbf8_s244 76.62 74.52 36.07
base_s245 76.8 75.44 31.62
conv8_s245 76.78 75.7 33.19
rbf8_s245 76.12 75.1 35.92
base_s246 76.96 75.32 31.93
conv8_s246 76.4 75.22 33.14
rbf8_s246 76.92 75.36 36.00
base_s247 76.38 75.38 31.94
conv8_s247 76.54 75.4 33.15
rbf8_s247 76.88 74.9 36.17
"""
rows = {l.split()[0]: np.array(l.split()[1:], float) for l in RAW.strip().splitlines()}
SEEDS = range(240, 248)
get = {v: np.array([rows[f'{v}_s{s}'] for s in SEEDS]) for v in ('base', 'conv8', 'rbf8')}


def show(label, d):
    print(f'{label:30s} {d.mean():+.2f} (se {d.std(ddof=1) / np.sqrt(len(d)):.2f}), {int((d > 0).sum())}/{len(d)} positive')


for v, x in get.items():
    print(f'{v}: graded {x[:, 0].mean():.2f}  no kNN {x[:, 1].mean():.2f}  time {x[:, 2].mean():.2f} s')
for a, b in (('conv8', 'base'), ('rbf8', 'base'), ('rbf8', 'conv8')):
    for i, what in enumerate(('graded', 'no kNN', 'time (s)')):
        show(f'{a} - {b}, {what}', get[a][:, i] - get[b][:, i])
