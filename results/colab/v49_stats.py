"""v49 (Colab): the combined candidate (temperature 0.2) on fresh seeds 190-199, head_eval on each network's own bank:
re-measure of the augmented-half vote weight (v48: 0.5 +0.13, 10/10), its neighbours, and the new signed power
normalization of the features (head_power). Read from the Colab output; 'own' equalled the run's score on all
11 networks. Seed 0 (the v47/v48 network, 77.12%) is left out. Colab seconds per run 31.2-33.0."""
import numpy as np

cols = ['run', 'noknn', 't03', 'aug05', 'aug035', 'aug075', 'aug05_t025', 'pow05', 'pow075', 'aug05_pow05', 'aug05_k7']
data = np.array([
    (76.34, 75.20, 76.52, 76.28, 76.42, 76.34, 76.50, 76.34, 76.34, 76.60, 76.30),
    (76.66, 75.20, 76.64, 76.76, 76.72, 76.70, 76.54, 76.44, 76.66, 76.60, 76.94),
    (76.76, 75.44, 76.70, 76.82, 76.74, 76.76, 76.74, 76.50, 76.86, 76.60, 76.70),
    (76.00, 75.06, 76.36, 76.22, 76.42, 76.14, 76.34, 76.06, 76.36, 76.14, 76.26),
    (76.56, 75.12, 76.58, 76.58, 76.48, 76.52, 76.60, 76.28, 76.70, 76.22, 76.72),
    (76.68, 75.42, 77.14, 77.18, 77.32, 77.02, 77.22, 76.30, 76.56, 76.20, 76.94),
    (76.58, 75.36, 76.60, 76.40, 76.46, 76.60, 76.40, 76.28, 76.38, 76.18, 76.80),
    (76.40, 75.02, 76.90, 76.60, 76.86, 76.48, 76.86, 76.22, 76.38, 76.30, 76.70),
    (77.10, 75.24, 77.10, 77.22, 77.26, 77.12, 77.14, 76.56, 77.00, 76.72, 77.04),
    (76.36, 75.22, 76.50, 76.56, 76.66, 76.34, 76.62, 76.22, 76.60, 76.02, 76.32)])
d = dict(zip(cols, data.T))
# v48 (seeds 180-189) for pooling: run, temperature 0.3, aug weight 0.5
v48_run = np.array([76.22, 75.78, 76.74, 76.42, 76.78, 76.20, 75.78, 76.50, 76.42, 76.18])
v48_t03 = np.array([76.32, 75.94, 76.66, 76.40, 76.48, 76.48, 76.10, 76.56, 76.52, 76.38])
v48_aug = np.array([76.28, 75.84, 76.82, 76.56, 76.82, 76.30, 75.98, 76.82, 76.66, 76.28])


def show(label, diff):
    se = diff.std(ddof=1) / len(diff) ** .5
    print(f"{label}: {diff.mean():+.3f} (se {se:.3f}) pos {(diff > 0).sum()} neg {(diff < 0).sum()}")


print('means:', {c: round(float(v), 2) for c, v in zip(cols, data.mean(0))}, 'sd run', round(d['run'].std(ddof=1), 2))
print('kNN gain:', round((d['run'] - d['noknn']).mean(), 2))
for c in cols[2:]:
    show(f'{c} - run', d[c] - d['run'])
show('aug05 - t03', d['aug05'] - d['t03'])
show('aug035 - t03', d['aug035'] - d['t03'])
print('pooled with v48 (20 networks):')
show('  aug05 - run', np.r_[v48_aug - v48_run, d['aug05'] - d['run']])
show('  t03 - run', np.r_[v48_t03 - v48_run, d['t03'] - d['run']])
show('  aug05 - t03', np.r_[v48_aug - v48_t03, d['aug05'] - d['t03']])
