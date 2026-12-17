"""v43 (Colab, candidate settings: learning rate x1.5, head_pass 'both', no hub): step size of the parts with no
BatchNorm after them. bias_lr_scale (BatchNorm bias LR factor, now 32) 16 / 64, head_lr_scale (classifier LR factor,
now 1) 0.5 / 2. Seeds 128-133, read from the Colab output; each row: (run's own score, same network without kNN).
The ref networks are the v42 networks of the same seeds (same runtime, same seed, head_hub does not touch training), so
v42's scores on them give 'both' with and without hub, and plain vs 'both', on the same weights."""
import numpy as np

cols = ['ref', 'bias16', 'bias64', 'head05', 'head2']
run = np.array([(75.86, 75.88, 75.74, 76.42, 76.36), (76.32, 76.54, 75.62, 76.08, 75.94),
                (76.12, 76.16, 76.30, 76.06, 75.58), (76.54, 76.60, 75.66, 76.10, 76.10),
                (76.16, 76.82, 76.24, 76.12, 75.96), (76.06, 76.38, 75.50, 75.96, 76.08)])
noknn = np.array([(74.94, 75.30, 74.64, 75.38, 74.96), (75.06, 75.50, 75.12, 75.02, 74.50),
                  (75.46, 75.20, 75.32, 75.04, 75.24), (75.44, 75.28, 74.82, 75.32, 75.32),
                  (75.52, 75.54, 75.04, 75.16, 75.28), (75.52, 75.94, 74.54, 75.24, 75.32)])
v42_hub = np.array([76.04, 76.50, 76.18, 76.32, 76.44, 76.18])  # v42 run: 'both' + hub 0.5, seeds 128-133
v42_plain = np.array([75.54, 76.10, 75.98, 76.28, 76.14, 75.90])  # v42 head_eval plain0: the current final head


def se(d):
    return d.std(ddof=1) / len(d) ** .5


def show(label, d):
    print(f"{label}: {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()} neg {(d < 0).sum()}")


for i, name in enumerate(cols[1:], 1):
    show(f'{name} - ref, with kNN', run[:, i] - run[:, 0])
    show(f'{name} - ref, network only', noknn[:, i] - noknn[:, 0])
print('means with kNN:', dict(zip(cols, run.mean(0).round(2))), 'network only:', dict(zip(cols, noknn.mean(0).round(2))))
print('kNN gain:', dict(zip(cols, (run - noknn).mean(0).round(2))))
show("same weights: 'both' + hub 0.5 - 'both'", v42_hub - run[:, 0])
show("same weights: 'both' - plain", run[:, 0] - v42_plain)
