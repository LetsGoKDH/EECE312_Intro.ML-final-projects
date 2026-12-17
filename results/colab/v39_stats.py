"""v39 (Colab, learning rate x1.5, head_pass 'both'): kNN settings re-tuned on the mirrored bank, seeds 102-109, read from
the Colab output (seed 0 left out: the same network as in v38)."""
import numpy as np

cols = ['both', 'plain', 'noknn', 'fb_k5', 'fb_k3', 'fb_k7', 'fb_k10', 'fb_t015', 'fb_t03', 'fb_mix15', 'fb_mix3']
a = np.array([(76.18, 76.00, 75.06, 76.02, 75.78, 76.04, 75.78, 75.94, 76.00, 76.16, 76.04),
              (76.22, 76.38, 75.30, 76.62, 76.70, 76.46, 76.40, 76.16, 76.74, 76.40, 76.70),
              (76.00, 75.86, 75.10, 76.08, 76.18, 76.08, 76.18, 75.90, 76.08, 76.20, 76.14),
              (76.58, 76.56, 75.52, 76.78, 76.58, 76.72, 76.68, 76.08, 76.34, 76.54, 76.56),
              (76.28, 76.04, 75.02, 76.24, 76.06, 76.08, 76.26, 76.00, 76.22, 76.12, 76.30),
              (76.38, 76.52, 75.18, 76.60, 76.60, 76.64, 76.46, 76.28, 76.46, 76.56, 76.64),
              (76.26, 76.30, 75.34, 76.28, 76.26, 76.20, 76.16, 75.98, 76.02, 76.22, 76.30),
              (75.92, 75.90, 74.94, 76.00, 75.98, 76.24, 75.98, 75.92, 75.80, 75.94, 75.90)])
c = {name: a[:, i] for i, name in enumerate(cols)}


def se(d):
    return d.std(ddof=1) / len(d) ** .5


for name in cols:
    d = c[name] - c['plain']
    print(f"{name:>9}: {c[name].mean():.2f}  vs plain {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()} neg {(d < 0).sum()}")
d = c['both'] - c['fb_k5']
print(f"both - mirrored k5: {d.mean():+.3f} (se {se(d):.3f})")
# pooled with v38 (11 networks): both - plain +2.14 total, mirrored - plain +1.84 total
both = np.concatenate([[0.3, 0.26, 0.1, -0.04, 0.4, -0.12, -0.1, 0.1, 0.58, 0.3, 0.36], c['both'] - c['plain']])
mirr = np.concatenate([[0.28, 0.28, 0.1, -0.12, 0.24, 0.02, 0.12, -0.12, 0.4, 0.34, 0.3], c['fb_k5'] - c['plain']])
for label, d in (('both - plain', both), ('mirrored - plain', mirr), ('both - mirrored', both - mirr)):
    print(f"v38+v39 ({len(d)} networks) {label}: {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()} neg {(d < 0).sum()}")
