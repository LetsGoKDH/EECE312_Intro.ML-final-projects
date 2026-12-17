"""v44 (Colab, candidate settings: learning rate x1.5, head_pass 'both', no hub): heads refitted on each run's own
'both' bank (head_keep_bank / head_own_bank), seeds 140-149, read from the Colab output (seed 0 left out: the network of
v38-v43). 'own' refits the run's own head and equals the run's score on all 11 networks. Fit seconds are per head on the
90,000-point bank (45,000 for plain0 and aug0), Colab, typical."""
import numpy as np

cols = ['own', 'plain0', 'aug0', 'hub05', 'hub03', 'hub05_r2', 'hub05_r4', 'hub05_r8', 'hub05_k10', 'hub05_t03']
a = np.array([(75.82, 75.90, 75.70, 76.14, 76.02, 75.98, 76.10, 76.04, 76.18, 76.14),
              (75.92, 75.96, 75.54, 76.32, 76.18, 76.16, 76.34, 76.08, 76.30, 76.20),
              (75.94, 76.00, 75.80, 76.24, 76.10, 76.12, 76.10, 76.14, 76.22, 76.50),
              (76.46, 75.98, 76.22, 76.68, 76.54, 76.88, 76.76, 76.76, 76.68, 76.96),
              (75.60, 75.86, 75.28, 75.80, 75.88, 75.66, 75.94, 75.76, 75.86, 76.22),
              (76.40, 76.30, 76.08, 76.74, 76.58, 76.54, 76.64, 76.78, 76.74, 76.66),
              (75.92, 75.94, 76.08, 76.32, 76.38, 76.28, 76.22, 76.44, 76.20, 76.52),
              (76.58, 76.38, 76.06, 76.64, 76.66, 76.86, 76.76, 76.72, 76.68, 76.40),
              (75.92, 75.84, 75.80, 76.18, 76.08, 75.96, 76.36, 76.26, 75.84, 76.16),
              (75.94, 76.08, 75.82, 76.12, 76.30, 76.14, 76.22, 76.46, 76.26, 76.30)])
fit_seconds = dict(own=0.125, plain0=0.077, aug0=0.076, hub05=1.24, hub05_r2=0.70, hub05_r4=0.44, hub05_r8=0.29)
predict_seconds = dict(own=0.59, plain0=0.49, aug0=0.49, hub05=0.60)  # 5,000 validation images
run_seconds = np.array([31.15, 32.76, 31.66, 32.25, 31.92, 32.32, 32.03, 32.14, 32.10, 32.15])
c = {name: a[:, i] for i, name in enumerate(cols)}


def se(d):
    return d.std(ddof=1) / len(d) ** .5


for label, x, y in (("'both' - plain", 'own', 'plain0'), ("last epoch's views only ('free') - plain", 'aug0', 'plain0'),
                    ("'both' + hub 0.5 - 'both'", 'hub05', 'own'), ('hub 0.3 - hub 0.5', 'hub03', 'hub05'),
                    ('hub vs every 2nd point - all', 'hub05_r2', 'hub05'), ('every 4th - all', 'hub05_r4', 'hub05'),
                    ('every 8th - all', 'hub05_r8', 'hub05'), ("every 4th - 'both' without hub", 'hub05_r4', 'own'),
                    ("every 8th - 'both' without hub", 'hub05_r8', 'own'), ('hub + 10 neighbours - 5', 'hub05_k10', 'hub05'),
                    ('hub + temperature 0.3 - 0.2', 'hub05_t03', 'hub05'), ("hub + temperature 0.3 - 'both'", 'hub05_t03', 'own')):
    d = c[x] - c[y]
    print(f"{label}: {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()} neg {(d < 0).sum()}")
print('means:', {n: round(float(v.mean()), 2) for n, v in c.items()})
print('fit seconds:', fit_seconds, 'run seconds', round(run_seconds.mean(), 2), '(v41 32.06, v42 with hub 33.17)')
