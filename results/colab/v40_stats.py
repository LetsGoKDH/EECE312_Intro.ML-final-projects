"""v40 (Colab): current final settings ('cur': learning rate x1, plain kNN bank) against the candidate ('new': learning
rate x1.5 + head_pass 'both') on fresh seeds 110-119, read from the Colab output.
Per seed: (cur val, cur head_eval plain, new val, new head_eval plain, cur Colab s, new Colab s)."""
import numpy as np

a = np.array([(75.38, 75.30, 76.88, 76.60, 30.74, 32.47), (75.92, 75.92, 76.34, 76.08, 31.82, 31.87),
              (75.48, 75.50, 76.28, 75.96, 31.99, 32.06), (75.50, 75.52, 75.96, 75.66, 31.70, 32.10),
              (75.78, 75.82, 76.48, 76.20, 32.04, 32.20), (75.40, 75.40, 76.26, 76.04, 31.64, 31.94),
              (75.42, 75.42, 76.28, 76.06, 31.96, 32.21), (75.94, 75.94, 76.02, 76.10, 31.93, np.nan),
              (75.04, 75.04, 75.56, 75.28, 31.85, 32.07), (75.84, 75.80, 75.88, 75.82, 32.04, 31.92)])


def se(d):
    return d.std(ddof=1) / len(d) ** .5


cur, new = a[:, 0], a[:, 2]
print(f"cur {cur.mean():.2f}+-{cur.std(ddof=1):.2f}   new {new.mean():.2f}+-{new.std(ddof=1):.2f}")
for label, d in (('new - cur (total)', new - cur), ('learning rate part (new plain - cur)', a[:, 3] - cur),
                 ('both-bank part (new - new plain)', new - a[:, 3])):
    print(f"{label}: {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()}/10 {np.round(d, 2).tolist()}")
t = a[1:, 5] - a[1:, 4]  # seed 110's cur run came first in the session (30.74 s), left out
print(f"Colab time new - cur (seeds 111-119, where read): {np.nanmean(t):+.2f} s")
