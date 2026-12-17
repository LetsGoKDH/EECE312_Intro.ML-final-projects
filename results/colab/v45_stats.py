"""v45 (Colab, candidate settings: learning rate x1.5, head_pass 'both', no hub): BatchNorm bias LR factor 32 (now) /
21.33 (the bias step of learning rate x1 with 32) / 16 / 10.67 on fresh seeds 150-157, read from the Colab output.
Each cell: (run's own score, same network without kNN)."""
import numpy as np

cols = ['b32', 'b21', 'b16', 'b11']
run = np.array([(75.70, 76.40, 75.92, 75.96), (75.86, 77.00, 76.46, 76.54), (76.02, 76.18, 76.38, 76.76),
                (76.24, 76.42, 76.62, 76.62), (76.06, 76.36, 76.62, 76.12), (75.98, 76.02, 76.52, 76.46),
                (75.88, 76.60, 76.16, 76.30), (76.34, 76.28, 75.96, 76.56)])
noknn = np.array([(74.88, 75.12, 74.80, 74.98), (75.14, 75.98, 75.26, 75.64), (75.44, 74.84, 74.88, 75.32),
                  (75.48, 75.06, 75.66, 75.20), (75.00, 75.20, 75.34, 75.20), (74.80, 74.88, 75.22, 75.42),
                  (75.14, 75.34, 74.98, 75.00), (75.06, 75.40, 75.40, 75.36)])
v43 = dict(b16=np.array([0.02, 0.22, 0.04, 0.06, 0.66, 0.32]))  # v43: factor 16 - 32 with kNN, seeds 128-133


def se(d):
    return d.std(ddof=1) / len(d) ** .5


def show(label, d):
    print(f"{label}: {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()} neg {(d < 0).sum()}")


for i, name in enumerate(cols[1:], 1):
    show(f'{name} - b32, with kNN', run[:, i] - run[:, 0])
    show(f'{name} - b32, network only', noknn[:, i] - noknn[:, 0])
lower = run[:, 1:].mean(1) - run[:, 0]
show('mean of 21 / 16 / 11 - b32, with kNN', lower)
show('mean of 21 / 16 / 11 - b32, network only', noknn[:, 1:].mean(1) - noknn[:, 0])
show('16 - 32 with kNN, v43 + v45 (14 seeds)', np.concatenate([v43['b16'], run[:, 2] - run[:, 0]]))
print('means with kNN:', dict(zip(cols, run.mean(0).round(2))), 'network only:', dict(zip(cols, noknn.mean(0).round(2))))
print('kNN gain:', dict(zip(cols, (run - noknn).mean(0).round(2))))
