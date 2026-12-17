"""v56 (2026-12-04, Colab T4): three more ideas. v3 recipe, fresh seeds
250-257 (+ seed 0), paired by seed.
  split  second classifier on max - mean of the last map, starting at 0 (pool_split); the kNN keeps max + mean
  b2x    block 2's first conv makes 160 maps on the 15x15 map, a 1x1 conv widens them to 256 after the pool
  lr45   the 32-px stage starts at 45% instead of 50% of the steps;  b2x45 = both (2 x 2 with base)
Every network also had its kNN bank rebuilt without retraining (head_eval 'head_views'): the last epoch's augmented
features + one plain pass over the same images that is never mirrored ('same' = the graded bank in another order),
mirrored by a coin per image ('random'), mirrored exactly when the last epoch did not mirror the image ('opposite' =
the idea), always mirrored ('mirrored'), or both passes ('all', 135,000 points, one more forward pass).
Copied from the Colab output. Per row: name, the run's own validation accuracy, benchmark seconds, then validation
accuracy without kNN and under the five banks. The column sums printed by colab/check_views.py guard the copy."""
import numpy as np

COLUMNS = ['own', 'seconds', 'noknn', 'same', 'random', 'opposite', 'mirrored', 'all']
RAW = """
base 76.82 26.74 75.4 77.12 76.48 76.74 76.82 76.7
base_s250 75.94 26.40 74.82 76.1 76.14 76.1 76.2 75.98
split_s250 76.92 27.10 75.34 76.68 76.46 76.7 76.6 76.8
b2x_s250 75.64 26.86 74.08 75.46 75.78 75.62 75.42 75.32
lr45_s250 76.22 28.44 74.64 76.06 76.32 76.54 76.58 76.34
b2x45_s250 76.06 28.09 74.0 75.94 75.34 75.72 75.26 75.76
base_s251 76.9 28.16 75.24 76.74 76.46 76.68 76.6 76.82
split_s251 76.54 28.66 75.08 76.6 76.48 76.54 76.76 76.92
b2x_s251 75.52 27.72 74.36 75.2 75.32 75.2 75.34 75.48
lr45_s251 76.38 29.42 75.66 76.58 76.58 76.32 76.06 76.5
b2x45_s251 76.06 28.55 74.32 76.58 76.28 76.3 75.94 76.54
base_s252 76.5 28.78 75.3 76.56 76.54 76.82 76.68 76.78
split_s252 76.82 28.66 75.6 76.66 76.46 76.84 76.98 76.74
b2x_s252 76.1 28.16 74.48 76.06 76.26 75.9 76.16 75.96
lr45_s252 76.7 29.37 75.38 76.8 76.54 76.56 76.7 76.66
b2x45_s252 76.36 29.03 74.84 76.54 76.5 76.32 76.2 76.28
base_s253 76.72 28.63 75.5 76.8 76.7 76.64 76.58 76.68
split_s253 76.66 29.04 75.7 76.62 76.6 76.68 77.02 77.04
b2x_s253 76.4 27.84 75.22 76.32 76.26 76.44 76.42 76.46
lr45_s253 76.3 29.47 75.46 76.4 76.54 76.88 76.46 76.46
b2x45_s253 76.16 28.59 74.86 75.84 75.68 76.1 76.18 76.08
base_s254 76.54 28.57 75.28 76.62 76.52 77.0 76.76 76.84
split_s254 76.3 28.59 75.72 76.34 76.34 76.1 75.94 76.06
b2x_s254 76.4 27.86 75.08 76.46 76.22 76.44 76.24 76.26
lr45_s254 77.04 29.26 75.66 76.86 77.02 77.04 76.76 77.14
b2x45_s254 76.24 28.58 74.62 76.34 76.28 76.22 76.26 76.4
base_s255 76.14 28.53 74.9 76.2 76.26 76.02 75.78 76.12
split_s255 76.06 28.55 75.76 75.86 76.2 76.32 76.2 76.26
b2x_s255 76.2 27.75 74.6 76.12 76.14 75.96 76.16 76.12
lr45_s255 75.96 29.33 75.24 76.16 76.44 76.5 76.0 76.18
b2x45_s255 76.5 28.53 74.62 76.34 76.48 76.56 76.36 75.96
base_s256 76.2 28.68 74.84 76.08 75.8 75.98 75.92 76.02
split_s256 76.18 28.84 74.96 76.0 76.16 76.22 76.02 75.78
b2x_s256 75.8 27.93 73.84 75.8 75.62 75.86 75.44 75.78
lr45_s256 76.36 29.55 74.86 76.18 76.36 76.18 76.2 75.92
b2x45_s256 75.7 28.57 74.6 75.58 75.76 75.76 75.68 76.22
base_s257 76.5 28.81 75.32 76.56 76.48 76.5 76.42 76.42
split_s257 76.4 28.76 75.28 76.44 76.36 76.42 76.42 76.52
b2x_s257 75.82 28.05 74.22 75.76 75.72 76.14 75.44 76.12
lr45_s257 76.44 29.40 75.2 76.06 76.38 76.14 76.14 76.28
b2x45_s257 76.2 28.66 74.5 76.02 75.98 76.28 76.28 76.34
"""
rows = {line.split()[0]: dict(zip(COLUMNS, map(float, line.split()[1:]))) for line in RAW.strip().splitlines()}
table = np.array([[r[c] for c in COLUMNS] for r in rows.values()])
# sums over the 41 rows as printed in the Colab session (benchmark seconds there are unrounded, hence the looser bound)
printed = dict(own=3128.7, seconds=1166.5, noknn=3074.38, same=3127.44, random=3126.24, opposite=3129.28, mirrored=3125.38)
printed['all'] = 3129.04
for column, total in printed.items():
    assert abs(table[:, COLUMNS.index(column)].sum() - total) < (0.25 if column == 'seconds' else 0.015), column
SEEDS = range(250, 258)


def arm(name, column):
    return np.array([rows[f'{name}_s{seed}'][column] for seed in SEEDS])


def line(label, d, unit=''):
    return f'{label:34s} {d.mean():+6.2f}{unit} (se {d.std(ddof=1) / np.sqrt(len(d)):.2f}), {int((d > 0).sum())}/{len(d)} positive'


print('means over 8 seeds:  ' + '   '.join(f'{name} {arm(name, "own").mean():.2f}% / no kNN {arm(name, "noknn").mean():.2f}% / '
                                            f'{arm(name, "seconds").mean():.2f} s' for name in ('base', 'split', 'b2x', 'lr45', 'b2x45')))
print('\neach arm - base, paired by seed (graded = the run itself; seconds: seed 250 ran before the session slowed down,')
print('so the median is the safer number)')
for name in ('split', 'b2x', 'lr45', 'b2x45'):
    seconds = arm(name, 'seconds') - arm('base', 'seconds')
    print(line(f'{name:6s} graded', arm(name, 'own') - arm('base', 'own')))
    print(line(f'{name:6s} without kNN', arm(name, 'noknn') - arm('base', 'noknn')))
    print(f'{name:6s} seconds                     {seconds.mean():+6.2f} mean, {np.median(seconds):+.2f} median, per seed {np.round(seconds, 2).tolist()}')
print('\n2 x 2 (structure x start of the 32-px stage), one value per seed:')
for column, label in (('own', 'graded'), ('noknn', 'without kNN'), ('seconds', 'seconds')):
    base, b2x, lr45, both = (arm(name, column) for name in ('base', 'b2x', 'lr45', 'b2x45'))
    print(line(f'45% - 50%, mean of both nets, {label}', ((lr45 - base) + (both - b2x)) / 2))
    print(line(f'b2x - plain, mean of both starts, {label}', ((b2x - base) + (both - lr45)) / 2))
    print(line(f'interaction (b2x changes 45%), {label}', (both - b2x) - (lr45 - base)))
print('\nkNN bank, same weights. Each variant - "same":')
for names, label in ((list(rows), 'all 41 networks'), ([n for n in rows if n.startswith('base')], 'the 9 networks of the v3 structure')):
    pick = np.array([[rows[n][c] for c in COLUMNS] for n in names])
    same = pick[:, COLUMNS.index('same')]
    print(f' {label}: without kNN {pick[:, 2].mean():.2f}%, same {same.mean():.2f}%')
    for column in ('own', 'random', 'opposite', 'mirrored', 'all'):
        print('  ' + line(column if column != 'own' else 'own (same bank, other row order)', pick[:, COLUMNS.index(column)] - same))
    order = pick[:, 0] - same
    print(f'  row order alone moves one network by sd {order.std(ddof=1):.2f} (largest {np.abs(order).max():.2f})')
    print('  ' + line('opposite - random (the pairing)', pick[:, COLUMNS.index('opposite')] - pick[:, COLUMNS.index('random')]))
