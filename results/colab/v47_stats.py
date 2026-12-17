"""v47 (Colab): on the combined candidate (learning rate x1.5, BN bias LR factor 16, 'both', hub 0.5 against every 8th
bank point), fresh seeds 170-177: BN bias factor 5.33; learning rate x2 with the bias step held (factor 12); learning
rate x2 with weight decay x0.75 and factor 12 (lr x wd and the bias step both held, only the raw conv step grows).
Each cell: (run's own score, same network without kNN), read from the Colab output. Seed 0 with the candidate: 77.12%
(no kNN 75.30)."""
import numpy as np

cols = ['ref', 'b5', 'lr2', 'lr2_wd']
run = np.array([(76.40, 76.16, 76.56, 75.82), (76.56, 77.04, 76.88, 76.36), (76.16, 76.40, 76.92, 76.16),
                (76.56, 77.44, 77.36, 76.52), (76.64, 77.00, 76.14, 76.36), (77.00, 76.04, 75.92, 76.56),
                (75.86, 77.08, 76.02, 75.96), (76.70, 76.58, 76.74, 76.74)])
noknn = np.array([(74.84, 74.80, 75.14, 74.90), (75.34, 75.46, 74.66, 74.98), (75.16, 74.50, 75.48, 75.24),
                  (75.58, 75.40, 74.80, 75.24), (75.42, 74.92, 75.20, 75.06), (75.58, 74.60, 74.76, 74.84),
                  (75.16, 75.48, 74.76, 74.92), (75.52, 74.88, 74.98, 75.34)])


def se(d):
    return d.std(ddof=1) / len(d) ** .5


def show(label, d):
    print(f"{label}: {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()} neg {(d < 0).sum()}")


for i, name in enumerate(cols[1:], 1):
    show(f'{name} - ref, with kNN', run[:, i] - run[:, 0])
    show(f'{name} - ref, network only', noknn[:, i] - noknn[:, 0])
print('means with kNN:', dict(zip(cols, run.mean(0).round(2))), 'network only:', dict(zip(cols, noknn.mean(0).round(2))))
print('sd with kNN:', dict(zip(cols, run.std(0, ddof=1).round(2))))
print('kNN gain:', dict(zip(cols, (run - noknn).mean(0).round(2))))
