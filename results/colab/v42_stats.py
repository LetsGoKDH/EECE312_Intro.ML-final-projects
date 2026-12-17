"""v42 (Colab, candidate settings: learning rate x1.5, head_pass 'both', plus kNN hubness reduction head_hub 0.5): seeds
128-137, read from the Colab output (seed 0 left out: the network already used in v38-v41).
Columns: run (the run's own head: 'both' bank + hub 0.5), plain bank without hub (the current final head), mirrored bank
without hub, mirrored + hub 0.5 / 0.3 / 0.75, and with hub 0.5 on the mirrored bank: 10 neighbours, temperature 0.3,
mix 3."""
import numpy as np

cols = ['run', 'plain0', 'fb0', 'fb_hub', 'fb_hub03', 'fb_hub075', 'fb_k10', 'fb_t03', 'fb_mix3']
a = np.array([(76.04, 75.54, 75.70, 76.10, 75.86, 75.94, 76.24, 76.02, 76.06),
              (76.50, 76.10, 76.00, 76.22, 76.30, 76.10, 76.22, 76.46, 76.18),
              (76.18, 75.98, 76.22, 76.30, 76.46, 76.22, 76.36, 76.58, 76.42),
              (76.32, 76.28, 76.56, 76.34, 76.30, 76.26, 76.48, 76.32, 76.14),
              (76.44, 76.14, 76.26, 76.30, 76.22, 76.10, 76.60, 76.50, 76.44),
              (76.18, 75.90, 76.06, 76.46, 76.44, 76.30, 76.38, 76.48, 76.68),
              (76.54, 76.38, 76.50, 76.58, 76.66, 76.60, 76.92, 76.68, 76.64),
              (76.00, 75.74, 76.02, 76.20, 76.22, 75.84, 76.12, 76.18, 76.24),
              (76.34, 76.52, 76.56, 76.48, 76.76, 76.34, 76.72, 76.48, 76.62),
              (76.16, 75.54, 76.22, 76.32, 76.26, 76.14, 76.38, 76.46, 76.42)])
# Colab seconds per run (whole timed run) and the cumulative training time printed after epoch 12
seconds = np.array([32.59, 33.12, 33.37, 33.03, 33.20, 33.15, 33.50, 33.10, 33.21, 33.41])
v41_seconds = np.array([31.87, 32.54, 31.77, 32.04, 32.13, 31.95, 32.02, 32.17])
c = {name: a[:, i] for i, name in enumerate(cols)}


def se(d):
    return d.std(ddof=1) / len(d) ** .5


for label, x, y in (('run (both + hub) - current head (plain, no hub)', 'run', 'plain0'),
                    ('mirrored + hub 0.5 - mirrored', 'fb_hub', 'fb0'), ('run - mirrored + hub 0.5', 'run', 'fb_hub'),
                    ('mirrored + hub 0.3 - hub 0.5', 'fb_hub03', 'fb_hub'),
                    ('mirrored + hub 0.75 - hub 0.5', 'fb_hub075', 'fb_hub'),
                    ('hub 0.5 + 10 neighbours - 5', 'fb_k10', 'fb_hub'),
                    ('hub 0.5 + temperature 0.3 - 0.2', 'fb_t03', 'fb_hub'), ('hub 0.5 + mix 3 - 2', 'fb_mix3', 'fb_hub')):
    d = c[x] - c[y]
    print(f"{label}: {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()} neg {(d < 0).sum()}")
print('means:', {n: round(float(v.mean()), 2) for n, v in c.items()})
print(f'Colab run seconds: v42 {seconds.mean():.2f} (sd {seconds.std(ddof=1):.2f}), v41 (no hub) {v41_seconds.mean():.2f} '
      f'(sd {v41_seconds.std(ddof=1):.2f}), difference {seconds.mean() - v41_seconds.mean():+.2f}')
