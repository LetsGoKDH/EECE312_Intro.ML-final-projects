"""v41 (Colab, candidate settings: learning rate x1.5, head_pass 'both'): kNN hubness reduction and TTA re-tuning on
seeds 120-127, read from the Colab output (seed 0 left out: the network already used in v38-v39).
Columns: keep (run's own 'both' head), plain bank, plain + hub 0.25 / 0.5 / 1, mirrored bank, mirrored + hub 0.5,
own head with flip TTA for all / shifts for half / both for all."""
import numpy as np

cols = ['keep', 'plain', 'hub025', 'hub05', 'hub1', 'fb', 'fb_hub05', 'flip10', 'shift05', 'full']
a = np.array([(76.20, 76.12, 76.16, 75.98, 76.16, 76.34, 76.42, 76.16, 76.18, 76.14),
              (76.36, 76.44, 76.46, 76.52, 76.48, 76.44, 76.86, 76.36, 76.38, 76.38),
              (75.70, 76.02, 76.18, 76.42, 75.96, 76.16, 76.64, 75.70, 75.74, 75.70),
              (75.78, 75.88, 76.42, 76.30, 76.52, 75.92, 76.90, 75.78, 75.82, 75.82),
              (76.32, 76.20, 76.36, 76.28, 76.12, 76.34, 76.44, 76.34, 76.32, 76.34),
              (75.72, 75.64, 76.16, 76.22, 75.54, 75.94, 76.40, 75.70, 75.82, 75.74),
              (76.12, 75.50, 75.52, 75.78, 75.94, 76.10, 76.18, 76.12, 76.12, 76.12),
              (76.06, 76.06, 76.08, 76.26, 76.26, 76.04, 76.50, 76.06, 76.04, 76.02)])
seconds = dict(keep=0.59, plain=0.49, hub05=0.50, fb=0.59, fb_hub05=0.61, flip10=0.70, shift05=0.74, full=1.23)
c = {name: a[:, i] for i, name in enumerate(cols)}


def se(d):
    return d.std(ddof=1) / len(d) ** .5


for label, x, y in (('plain + hub 0.25 - plain', 'hub025', 'plain'), ('plain + hub 0.5 - plain', 'hub05', 'plain'),
                    ('plain + hub 1 - plain', 'hub1', 'plain'), ('mirrored + hub 0.5 - mirrored', 'fb_hub05', 'fb'),
                    ('mirrored + hub 0.5 - own both head', 'fb_hub05', 'keep'),
                    ('flip TTA for all - own', 'flip10', 'keep'), ('shifts for half - own', 'shift05', 'keep'),
                    ('full TTA - own', 'full', 'keep')):
    d = c[x] - c[y]
    print(f"{label}: {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()} neg {(d < 0).sum()}")
print('means:', {n: round(float(v.mean()), 2) for n, v in c.items()})
print('Colab prediction seconds for 5,000 validation images (typical):', seconds)
