"""v35 (Colab) learning rate x1 vs x1.5 on seeds 70-79, pooled with v34 (seeds 60-65) and z3 (Kaggle, seeds 0-2).
Values read from the Colab output: (val, noknn, old_knn)."""
import numpy as np

x1 = np.array([(75.78, 75.36, 75.44), (76.04, 74.76, 75.06), (75.66, 74.56, 75.12), (75.70, 75.04, 75.32),
               (75.28, 74.92, 74.90), (76.00, 74.90, 75.46), (75.62, 75.34, 75.30), (75.68, 74.76, 75.04),
               (75.88, 75.02, 74.96), (75.82, 75.04, 75.30)])
x15 = np.array([(76.20, 75.66, 75.78), (76.38, 75.58, 75.90), (76.10, 75.00, 75.30), (76.36, 74.94, 75.12),
                (75.30, 75.04, 75.04), (76.04, 75.32, 75.84), (76.30, 75.52, 75.82), (75.46, 74.80, 75.08),
                (75.66, 74.60, 75.02), (75.82, 75.20, 75.20)])
x225 = np.array([(75.76, 74.46, 75.34), (75.42, 74.58, 75.16), (75.64, 74.84, 75.20)])  # seeds 70-72


def se(d):
    return d.std(ddof=1) / len(d) ** .5


for name, col in (('val', 0), ('noknn', 1), ('old_knn', 2)):
    d = x15[:, col] - x1[:, col]
    print(f"v35 {name}: x1 {x1[:, col].mean():.2f}+-{x1[:, col].std(ddof=1):.2f}  x1.5 {x15[:, col].mean():.2f}"
          f"+-{x15[:, col].std(ddof=1):.2f}  diff {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()}/10 {np.round(d, 2).tolist()}")
d225 = x225[:, 0] - x1[:3, 0]
print(f"x2.25 (seeds 70-72): {x225[:, 0].mean():.2f}, vs x1 {d225.mean():+.2f} {np.round(d225, 2).tolist()}, no failures")
v34 = np.array([76.76 - 75.16, 76.62 - 76.38, 76.44 - 76.00, 76.10 - 74.94, 76.52 - 76.04, 75.40 - 76.24])
z3 = np.array([76.10 - 75.86, 75.98 - 75.60, 76.14 - 75.74])
v35 = x15[:, 0] - x1[:, 0]
for name, d in (('v34+v35 (Colab, 16 seeds)', np.concatenate([v34, v35])),
                ('v34+v35+z3 (19 seeds)', np.concatenate([v34, v35, z3]))):
    print(f"{name}: {d.mean():+.3f} (se {se(d):.3f}, t {d.mean() / se(d):.2f}) pos {(d > 0).sum()}/{len(d)}, "
          f"median {np.median(d):+.2f}")
nk = np.concatenate([x15[:, 1] - x1[:, 1]])
print(f"network alone (noknn) x1.5-x1 v35: {nk.mean():+.3f}; kNN gain x1 {np.mean(x1[:, 0] - x1[:, 1]):+.2f}, "
      f"x1.5 {np.mean(x15[:, 0] - x15[:, 1]):+.2f}; new-old head x1 {np.mean(x1[:, 0] - x1[:, 2]):+.2f}, "
      f"x1.5 {np.mean(x15[:, 0] - x15[:, 2]):+.2f}")
