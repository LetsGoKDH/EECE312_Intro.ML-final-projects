"""v36 (Colab, learning rate x1.5): epoch frontier on seeds 80-83 and the mirrored kNN bank, read from the Colab output.
Per epoch count: (val, head_eval ref, flipbank, noknn) for seeds 80..83."""
import numpy as np

data = {
    10: [(75.40, 75.40, 75.88, 74.98), (75.06, 75.06, 75.34, 74.50), (75.28, 75.28, 75.70, 74.80), (75.52, 75.56, 75.86, 74.52)],
    11: [(76.06, 76.06, 76.14, 75.44), (76.28, 76.32, 76.56, 75.36), (76.04, 76.10, 76.14, 74.80), (75.50, 75.54, 75.72, 74.60)],
    12: [(75.88, 75.88, 75.62, 74.96), (75.92, 75.94, 76.12, 75.10), (76.00, 76.00, 76.50, 75.10), (76.40, 76.40, 76.62, 75.28)],
    13: [(76.06, 76.06, 76.30, 75.18), (76.14, 76.14, 76.18, 75.52), (75.32, 75.32, 75.74, 74.74), (76.32, 76.32, 76.42, 75.48)],
    14: [(76.74, 76.72, 76.84, 75.72), (76.48, 76.46, 76.62, 75.42), (76.38, 76.36, 76.48, 75.84), (76.22, 76.20, 76.14, 75.74)],
    16: [(77.26, 77.26, 77.46, 76.62), (76.32, 76.36, 76.74, 75.68), (76.88, 76.86, 77.26, 75.98), (76.96, 76.98, 76.96, 76.28)],
}
colab_time = {10: 26.8, 11: 29.3, 12: 31.9, 13: 34.2, 14: 36.4, 16: 41.6}  # mean of the runs read off the screen
base = (75.84, 75.88, 76.16, 75.28)  # seed 0, 12 epochs
data = {k: np.array(v) for k, v in data.items()}


def se(d):
    return d.std(ddof=1) / len(d) ** .5


print('epochs  colab_s  val            no kNN   flipbank-ref')
for e, rows in data.items():
    d = rows[:, 2] - rows[:, 1]
    print(f"{e:>6}  {colab_time[e]:6.1f}  {rows[:, 0].mean():.2f}+-{rows[:, 0].std(ddof=1):.2f}  {rows[:, 3].mean():.2f}    "
          f"{d.mean():+.2f} {np.round(d, 2).tolist()}")
allr = np.concatenate(list(data.values()) + [np.array([base])])
d = allr[:, 2] - allr[:, 1]
print(f"flipbank - ref over {len(d)} models: {d.mean():+.3f} (se {se(d):.3f}), positive {(d > 0).sum()}, negative {(d < 0).sum()}")
e = np.array(list(data))
m = np.array([rows[:, 0].mean() for rows in data.values()])
slope = np.polyfit(e, m, 1)[0]
print(f"linear fit: {slope:+.3f} %p per epoch, {slope / np.polyfit(e, [colab_time[k] for k in e], 1)[0]:.3f} %p per Colab second")
# v35 (seeds 70-79) x1.5 at 12 epochs: 75.96 mean, for reference
