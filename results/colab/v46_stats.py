"""v46 (Colab): direct paired check on fresh seeds 160-169. cur = current final_cells.py settings (learning rate x1,
plain bank, no hub); new = learning rate x1.5 + BN bias LR factor 16 + 'both' bank + hub 0.5 against every 8th bank
point. head_eval on each new network (own bank refits): no hub, plain bank without hub, temperature 0.3 with hub.
Read from the Colab output; 'own' equalled the run's score on all 21 networks."""
import numpy as np

cur = np.array([75.26, 76.22, 76.26, 75.54, 76.10, 75.98, 75.90, 75.50, 75.36, 75.78])
cur_seconds = np.array([30.95, 31.56, 31.64, 32.18, 31.58, 31.93, 31.72, 31.89, 31.83, 31.78])
# new: run (both + hub), no hub (both), plain bank without hub, temperature 0.3 with hub
new = np.array([(76.14, 76.04, 75.82, 76.38), (76.60, 76.08, 76.24, 76.14), (76.78, 76.64, 76.34, 77.18),
                (76.66, 76.40, 76.38, 76.76), (76.82, 76.56, 76.44, 76.96), (76.18, 75.82, 75.84, 76.48),
                (76.44, 75.94, 75.90, 76.36), (76.52, 76.34, 76.28, 76.86), (76.48, 75.98, 76.08, 76.62),
                (76.62, 76.50, 76.26, 76.60)])
new_seconds = np.array([32.71, 32.45, 32.10, 31.97, 32.45, 32.03, 32.41, 32.16, 32.48, 32.14])
run, nohub, plain, t03 = new.T


def se(d):
    return d.std(ddof=1) / len(d) ** .5


def show(label, d):
    print(f"{label}: {d.mean():+.3f} (se {se(d):.3f}) pos {(d > 0).sum()} neg {(d < 0).sum()}")


print(f'cur {cur.mean():.2f} +- {cur.std(ddof=1):.2f}, new {run.mean():.2f} +- {run.std(ddof=1):.2f}')
show('new - cur', run - cur)
show('  training part (new network, current head) - cur', plain - cur)
show("  'both' part", nohub - plain)
show('  hub part', run - nohub)
show('temperature 0.3 - 0.2 (with hub)', t03 - run)
print(f'Colab seconds: cur {cur_seconds.mean():.2f}, new {new_seconds.mean():.2f}, '
      f'difference {(new_seconds - cur_seconds).mean():+.2f} (seed 160 first-run effect included; without it '
      f'{(new_seconds - cur_seconds)[1:].mean():+.2f})')
