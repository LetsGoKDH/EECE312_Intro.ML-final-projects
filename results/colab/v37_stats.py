"""v37 (Colab): learning rate x weight decay 2x2 on seeds 84-91, read from the Colab output.
Per seed: (val, noknn) for lr1_wd1, lr1.5_wd1, lr1_wd1.5, lr1.5_wd0.67."""
import numpy as np

names = ['lr1_wd1', 'lr1.5_wd1', 'lr1_wd1.5', 'lr1.5_wd0.67']
rows = {84: [(75.76, 75.14), (76.36, 75.50), (75.76, 75.20), (75.70, 75.10)],
        85: [(75.52, 74.76), (76.62, 75.62), (75.88, 75.24), (75.42, 74.56)],
        86: [(75.70, 74.78), (76.40, 75.38), (75.72, 75.12), (76.10, 75.06)],
        87: [(75.66, 75.02), (76.06, 74.98), (75.82, 75.08), (76.22, 75.02)],
        88: [(76.38, 75.30), (75.90, 75.14), (76.10, 75.24), (76.24, 75.34)],
        89: [(75.72, 75.26), (75.82, 74.80), (76.38, 75.78), (75.80, 75.18)],
        90: [(75.96, 75.16), (76.40, 74.98), (75.86, 75.40), (75.86, 75.00)],
        91: [(75.58, 74.78), (76.28, 75.46), (76.14, 75.02), (75.58, 75.00)]}
a = np.array(list(rows.values()))  # seed x condition x (val, noknn)


def se(d):
    return d.std(ddof=1) / len(d) ** .5


for col, what in ((0, 'with kNN (submitted)'), (1, 'network alone (no kNN)')):
    print(what)
    for i, name in enumerate(names):
        d = a[:, i, col] - a[:, 0, col]
        print(f"  {name:>13}: {a[:, i, col].mean():.2f}+-{a[:, i, col].std(ddof=1):.2f}" +
              (f"  vs base {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()}/8" if i else ''))
    # factorial: main effects of raising lr x1.5 (holding product? no) -- the two contrasts the hypothesis names
    same_product_hi = a[:, 2, col] - a[:, 1, col]  # lr1 wd1.5 vs lr1.5 wd1 (product 1.5 both)
    same_product_lo = a[:, 3, col] - a[:, 0, col]  # lr1.5 wd0.67 vs base (product 1 both)
    product = (a[:, 1, col] + a[:, 2, col]) / 2 - (a[:, 0, col] + a[:, 3, col]) / 2  # product 1.5 vs 1
    raw_lr = (a[:, 1, col] + a[:, 3, col]) / 2 - (a[:, 0, col] + a[:, 2, col]) / 2  # lr 1.5 vs 1, product balanced
    for label, d in (('same product 1.5: lr1/wd1.5 - lr1.5/wd1', same_product_hi),
                     ('same product 1: lr1.5/wd0.67 - lr1/wd1', same_product_lo),
                     ('effect of product (1.5 vs 1)', product), ('effect of raw lr (1.5 vs 1) at equal product', raw_lr)):
        print(f"  {label}: {d.mean():+.3f} (se {se(d):.3f})")
# learning rate x1.5 (weight decay x1) vs x1, all paired seeds so far: v34 (60-65), v35 (70-79), z3 Kaggle (0-2), v37 (84-91)
v34 = [1.60, 0.24, 0.44, 1.16, 0.48, -0.84]
v35 = [0.42, 0.34, 0.44, 0.66, 0.02, 0.04, 0.68, -0.22, -0.22, 0.00]
z3 = [0.24, 0.38, 0.40]
pooled = np.array(v34 + v35 + z3 + list(a[:, 1, 0] - a[:, 0, 0]))
print(f"lr x1.5 - x1 pooled over {len(pooled)} seeds: {pooled.mean():+.3f} (se {se(pooled):.3f}), "
      f"positive {(pooled > 0).sum()}, negative {(pooled < 0).sum()}, median {np.median(pooled):+.2f}")
gain = a[:, :, 0] - a[:, :, 1]
print('kNN gain (val - noknn) per condition:', {n: round(float(g), 2) for n, g in zip(names, gain.mean(0))})
