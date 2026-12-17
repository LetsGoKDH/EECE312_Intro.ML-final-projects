"""v34 (Colab) learning-rate check; values read from the Colab output. Per seed 60-65 and LR scale:
(validation accuracy of the run, head_eval: no kNN, old kNN head)."""
import numpy as np

data = {  # scale: [(val, noknn, old_knn) for seeds 60..65]
    1.0: [(75.16, 75.26, 75.04), (76.38, 75.60, 75.70), (76.00, 75.10, 75.46), (74.94, 74.36, 74.52),
          (76.04, 75.24, 75.52), (76.24, 75.38, 75.82)],
    1.25: [(75.96, 75.34, 75.64), (75.60, 75.30, 75.42), (75.70, 75.04, 75.38), (75.68, 74.72, 75.20),
           (76.00, 75.24, 75.30), (75.58, 75.02, 75.28)],
    1.5: [(76.76, 75.28, 75.56), (76.62, 75.44, 76.24), (76.44, 75.52, 75.78), (76.10, 75.26, 75.36),
          (76.52, 75.94, 75.84), (75.40, 74.84, 74.92)],
    1.75: [(75.80, 74.98, 75.36), (76.30, 75.52, 75.80), (75.20, 74.40, 74.32), (75.88, 74.72, 75.14),
           (76.16, 75.48, 75.58), (75.82, 74.96, 74.86)],
}
data = {k: np.array(v) for k, v in data.items()}


def se(d):
    return d.std(ddof=1) / len(d) ** .5


for scale, rows in data.items():
    d = rows[:, 0] - data[1.0][:, 0]
    print(f"x{scale}: val {rows[:, 0].mean():.2f}+-{rows[:, 0].std(ddof=1):.2f}  vs x1 {d.mean():+.2f} (se {se(d):.2f}) "
          f"{np.round(d, 2).tolist()} | no kNN {rows[:, 1].mean():.2f} | old kNN {rows[:, 2].mean():.2f} | "
          f"kNN gain {np.mean(rows[:, 0] - rows[:, 1]):+.2f} | new-old head {np.mean(rows[:, 0] - rows[:, 2]):+.2f}")
allr = np.concatenate(list(data.values()))
print(f"all 24 models: new head - old head {np.mean(allr[:, 0] - allr[:, 2]):+.3f} (se {se(allr[:, 0] - allr[:, 2]):.3f}), "
      f"positive {(allr[:, 0] > allr[:, 2]).sum()}/24; new head - no kNN {np.mean(allr[:, 0] - allr[:, 1]):+.3f}")
# z3 (Kaggle) seeds 0-2: x1 75.86 75.60 75.74, x1.5 76.10 75.98 76.14
z3 = np.array([76.10 - 75.86, 75.98 - 75.60, 76.14 - 75.74])
pooled = np.concatenate([data[1.5][:, 0] - data[1.0][:, 0], z3])
print(f"x1.5 - x1 pooled with z3 (9 seeds): {pooled.mean():+.3f} (se {se(pooled):.3f}), positive {(pooled > 0).sum()}/9")
