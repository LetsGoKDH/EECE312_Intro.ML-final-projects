"""v48 (Colab): the combined candidate (learning rate x1.5, BN bias LR factor 16, 'both' bank, hub 0.5 against every 8th
bank point, temperature 0.2) on fresh seeds 180-189; head_eval refits each network's own bank. Read from the Colab output.
'own' (the refit with unchanged settings) equalled the run's score on all 11 networks. Seed 0 (77.12%, the v47 network)
is left out. Colab seconds per run 32.07-32.57."""
import numpy as np

cols = ['run', 'noknn', 't03', 't04', 'aug05', 't03_aug05', 't03_aug025', 't03_hub03', 't03_hub07', 't03_k7', 't03_mix25']
data = np.array([
    (76.22, 75.28, 76.32, 76.24, 76.28, 76.02, 75.80, 76.56, 76.18, 76.72, 76.48),
    (75.78, 74.86, 75.94, 75.80, 75.84, 75.86, 75.56, 75.92, 75.72, 76.04, 75.78),
    (76.74, 75.40, 76.66, 76.50, 76.82, 76.42, 76.38, 76.48, 76.64, 76.50, 76.46),
    (76.42, 74.78, 76.40, 76.56, 76.56, 76.46, 76.28, 76.68, 76.16, 76.48, 76.48),
    (76.78, 75.20, 76.48, 76.48, 76.82, 76.56, 76.52, 76.50, 76.78, 76.76, 76.58),
    (76.20, 74.70, 76.48, 76.30, 76.30, 76.22, 75.92, 76.08, 76.20, 76.32, 76.36),
    (75.78, 74.42, 76.10, 76.08, 75.98, 76.18, 76.06, 75.94, 76.16, 75.84, 76.10),
    (76.50, 75.36, 76.56, 76.36, 76.82, 76.46, 76.44, 76.58, 76.70, 76.68, 76.64),
    (76.42, 75.06, 76.52, 76.56, 76.66, 76.38, 76.08, 76.50, 76.46, 76.62, 76.48),
    (76.18, 74.78, 76.38, 76.32, 76.28, 76.12, 75.82, 76.18, 76.14, 76.20, 76.38)])
d = dict(zip(cols, data.T))


def show(label, diff):
    se = diff.std(ddof=1) / len(diff) ** .5
    print(f"{label}: {diff.mean():+.3f} (se {se:.3f}) pos {(diff > 0).sum()} neg {(diff < 0).sum()}")


print('means:', {c: round(v, 2) for c, v in zip(cols, data.mean(0))}, 'sd run', round(d['run'].std(ddof=1), 2))
print('kNN gain:', round((d['run'] - d['noknn']).mean(), 2))
for c in ('t03', 't04', 'aug05'):
    show(f'{c} - run (T 0.2)', d[c] - d['run'])
for c in cols[5:]:
    show(f'{c} - t03', d[c] - d['t03'])
