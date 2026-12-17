"""v38 (Colab, learning rate x1.5): head_pass 'both' on seeds 0 and 92-101, read from the Colab output.
Per network: (run's own score = 'both' bank, head_eval plain bank, mirrored bank, no kNN)."""
import numpy as np

rows = np.array([(76.18, 75.88, 76.16, 75.28),  # seed 0 (same network as v36's base: plain 75.88 both times)
                 (76.24, 75.98, 76.26, 74.68), (75.96, 75.86, 75.96, 75.04), (76.06, 76.10, 75.98, 75.20),
                 (76.96, 76.56, 76.80, 76.00), (75.98, 76.10, 76.12, 75.40), (75.84, 75.94, 76.06, 75.24),
                 (76.30, 76.20, 76.08, 75.26), (76.04, 75.46, 75.86, 75.04), (76.04, 75.74, 76.08, 75.14),
                 (76.04, 75.68, 75.98, 74.82)])


def se(d):
    return d.std(ddof=1) / len(d) ** .5


print(f"both {rows[:, 0].mean():.2f}  plain {rows[:, 1].mean():.2f}  mirrored {rows[:, 2].mean():.2f}  "
      f"no kNN {rows[:, 3].mean():.2f}")
for label, d in (('both - plain', rows[:, 0] - rows[:, 1]), ('mirrored - plain', rows[:, 2] - rows[:, 1]),
                 ('both - mirrored', rows[:, 0] - rows[:, 2])):
    print(f"{label}: {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()} neg {(d < 0).sum()} {np.round(d, 2).tolist()}")
# Colab time per run (12 epochs, seeds 92-101): 31.0-32.8 s, as v36's plain-bank runs (31.8-32.0 s)
