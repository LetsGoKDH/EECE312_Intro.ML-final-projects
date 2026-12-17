"""v54 (2026-12-04, Colab T4): the kNN bank compressed into per-class k-means prototypes.
Same weights per network (v3 recipe, fresh seeds 230-237 + seed 0): CNN alone, the graded kNN refitted on its own
bank (90,000 = last epoch's augmented features + one plain pass), and prototype heads p{K}_w{mix}: K spherical k-means
centroids per class on that bank, a class scores by its most similar centroid, mixed with weight 0.5 / 1 / 2.
Copied from the Colab output. Per row: name, run validation, benchmark seconds, then per head: validation accuracy,
seconds to predict the 5,000 validation images, seconds to fit the head (both x100 in the printout)."""
import numpy as np

HEADS = ['noknn', 'knn'] + [f'p{k}_w{w}' for k in (1, 4, 16, 64) for w in ('05', '1', '2')]
RAW = """
base 75.92 29.93 75.12 36.78 0.01 75.92 55.35 27.28 74.92 36.89 18.71 74.82 36.67 7.26 74.78 36.76 7.32 74.84 38.55 12.1 74.86 37.72 13.58 74.78 38.29 12.58 74.78 37.62 13.84 74.9 38.32 13.49 75.04 37.89 13.47 75.54 38.49 18.11 75.7 38.72 17.99 75.58 38.92 18.47
base_s230 76.28 30.53 75.46 39.7 0.01 76.28 60.46 30.09 75.6 39.38 7.52 75.54 40.58 9.38 75.54 40.17 7.76 75.9 40.74 13.52 75.8 41.56 13.94 75.54 41.38 14.95 75.48 40.92 14.98 75.48 41 15.48 75.42 41.35 15.39 76.14 42.15 20.53 76.06 42.19 20.94 76.18 42.09 20.49
base_s231 76.18 32.67 74.74 41.9 0.02 76.18 61.44 31.01 74.94 38.47 7.45 75.04 38.92 7.18 74.96 39.33 7.73 74.9 39.94 13.43 74.94 39.8 12.98 74.68 40.24 13.29 75.16 40.31 14.43 74.74 40.24 14.41 74.68 40.33 14.78 75.42 39.95 19.2 75.66 40.63 19.34 75.58 40.28 19.3
base_s232 76.5 31.69 75.2 39.48 0.02 76.5 61.11 30.11 75.06 41.47 7.38 74.84 43.08 9.47 74.72 42.25 8.62 75.26 43.38 14.41 75.06 43.63 15.19 74.76 43.26 14.28 75.38 40.84 14.7 75.4 40.94 15.09 75.26 40.54 14.58 75.54 41.21 19.39 75.72 41.1 20.22 75.58 40.94 20.1
base_s233 76.94 31.94 75.16 39.29 0.02 76.94 59.54 29.45 75.24 39.08 7.33 75.34 39.26 7.33 75.36 39.25 7.52 75.58 39.96 13.03 75.56 39.73 12.7 75.56 39.8 13.22 75.8 42.14 14.37 75.88 43.52 15.27 75.74 43.08 15.94 76.18 44.18 20.89 76.3 43.51 21.25 76.28 40.69 21.75
base_s234 76.22 32.01 75.18 40.57 0.01 76.22 59.91 29.71 75.16 39.33 7.19 75 39.2 7.47 75 39.43 7.44 75.14 41.21 13.28 75.32 40.96 13.52 75.28 40.33 13.09 75.28 41.16 15.11 75.18 40.54 14.57 74.98 40.86 15.04 75.6 42.35 19.84 75.66 41.06 19.71 75.78 41.52 19.64
base_s235 76.42 31.90 74.66 41.84 0.02 76.42 60.52 31.24 74.68 39.01 7.99 74.56 39.31 7.32 74.46 39.48 7.29 75.06 39.66 13.01 74.74 39.79 13.14 74.72 40.21 13.13 75.18 40.57 14.2 75.34 40.41 14.34 74.98 40.75 14.51 75.28 41.2 19.31 75.5 41.54 19.59 75.28 41.13 19.58
base_s236 76.84 31.94 75.44 39.85 0.01 76.84 62.84 29.64 75.46 41.72 8.53 75.62 42.57 8.21 75.56 42.25 8.27 75.62 43.26 14.34 75.62 41.13 14.26 75.38 40.65 13.21 75.6 40.15 14.54 75.72 40.4 14.58 75.72 40.13 14.58 75.7 41.14 19.55 75.96 41.68 19.56 76.24 41.02 19.83
base_s237 76.36 31.69 75.3 39.03 0.02 76.36 59.61 29.57 75.48 39.15 7.49 75.36 38.97 7.31 75.16 39.5 7.48 75.72 39.88 12.84 75.48 40.57 13.03 75.4 42.45 13.28 75.82 43.31 16.52 75.82 43.25 15.47 75.62 43.22 15.63 75.92 44.34 21.24 76.2 41.5 20.81 76.12 41.13 20.12
"""
rows = {}
for line in RAW.strip().splitlines():
    name, val, seconds, *rest = line.split()
    acc, pred, fit = (np.array(rest[i::3], float) for i in range(3))
    assert len(acc) == len(HEADS) and float(val) == acc[HEADS.index('knn')], name  # knn refit = the run's own head
    rows[name] = dict(acc=acc, pred=pred / 100, fit=fit / 100)
seeds = [f'base_s{s}' for s in range(230, 238)]
acc = np.array([rows[n]['acc'] for n in seeds])
pred = np.array([rows[n]['pred'] for n in seeds + ['base']])
fit = np.array([rows[n]['fit'] for n in seeds + ['base']])
noknn, knn = acc[:, 0], acc[:, 1]


def se(d):
    return d.std(ddof=1) / np.sqrt(len(d))


print(f'{"head":9s} {"acc":>6s} {"- CNN":>13s} {"- kNN":>13s} {"share of kNN gain":>18s} {"fit s":>6s} {"search s":>8s}')
for i, head in enumerate(HEADS):
    gain, lost = acc[:, i] - noknn, acc[:, i] - knn
    share = gain.mean() / (knn - noknn).mean()
    search = (pred[:, i] - pred[:, 0]).mean() * 2  # 10,000 test images = twice the validation set
    print(f'{head:9s} {acc[:, i].mean():6.2f} {gain.mean():+6.2f} ({se(gain):.2f}) {lost.mean():+6.2f} ({se(lost):.2f}) '
          f'{share:17.0%} {fit[:, i].mean():6.2f} {search:8.2f}')
best = {k: max((f'p{k}_w{w}' for w in ('05', '1', '2')), key=lambda h: acc[:, HEADS.index(h)].mean()) for k in (1, 4, 16, 64)}
print('best mix per K (chosen on these same seeds, so a little in the prototypes\' favour):', best)
d = acc[:, HEADS.index(best[4])] - acc[:, HEADS.index(best[1])]
print(f'4 vs 1 prototype(s), best mixes: {d.mean():+.2f} (se {se(d):.2f}), {int((d > 0).sum())}/8 positive')
d = acc[:, HEADS.index(best[64])] - acc[:, HEADS.index(best[16])]
print(f'64 vs 16: {d.mean():+.2f} (se {se(d):.2f}), {int((d > 0).sum())}/8 positive')
cost_knn = fit[:, 1].mean() + (pred[:, 1] - pred[:, 0]).mean() * 2
cost_p64 = fit[:, HEADS.index(best[64])].mean() + (pred[:, HEADS.index(best[64])] - pred[:, 0]).mean() * 2
print(f'head cost beyond the shared feature pass: kNN {cost_knn:.2f} s, best 64 prototypes {cost_p64:.2f} s; '
      f'J (9 s = 1%p) change of swapping kNN for it: '
      f'{(acc[:, HEADS.index(best[64])] - knn).mean() + (cost_knn - cost_p64) / 9:+.2f}')
