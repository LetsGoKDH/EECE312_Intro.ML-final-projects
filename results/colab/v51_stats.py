"""v51 (2026-12-04, Colab T4): which v3 change makes v3 gain more from mirror averaging. Numbers copied from the
Colab output. Per model: run validation (its own head = v3 head, adaptive TTA), then head_eval refits on the same
weights: noknn, v2head (plain bank, no hub, T 0.2), v2head + augmented bank ('both'), v2head + hub 0.5,
v2head + T 0.3, v3head; each with tta 0 (original only) and tta 1 (original + mirror); then v2head and v3head with
tta 2 (the graded adaptive TTA). Networks: v2net (LR 1.465, BN bias 32), lrnet (LR 2.1975, bias 32),
v3net (LR 2.1975, bias 16 = graded v3); seeds 200-203, base = v3net seed 0."""
import numpy as np

COLS = ('val noknn_t0 noknn_t1 v2head_t0 v2head_t1 both_t0 both_t1 hub_t0 hub_t1 t03_t0 t03_t1 '
        'v3head_t0 v3head_t1 v2head_t2 v3head_t2').split()
RAW = """
base 76.72 73.48 74.74 74.3 75.72 74.22 75.96 74.36 75.92 73.76 75.5 73.9 75.8 76.48 76.72
v2net_s200 75.36 72.58 74.14 73.36 74.68 73.16 75.06 73.6 75.02 73.06 74.5 73.12 74.84 75.52 75.36
lrnet_s200 76.44 73.62 74.52 74.36 75.5 74.66 75.26 74.48 75.98 73.76 75.42 74.02 75.92 76.16 76.44
v3net_s200 76.34 73.46 74.92 74.12 75.78 74.12 75.76 74.56 75.48 73.7 75.52 73.9 75.48 75.92 76.34
v2net_s201 75.56 73.18 74.44 73.4 75.2 73.32 74.84 73.82 75.42 73.1 74.82 73.38 74.84 75.44 75.56
lrnet_s201 76.64 73.38 74.58 74.48 75.46 74.48 75.66 74.66 75.78 74.0 75.3 73.68 75.94 75.92 76.64
v3net_s201 76.16 73.6 74.54 74.54 75.44 74.52 75.58 74.66 75.78 73.86 75.3 73.84 75.42 76.32 76.16
v2net_s202 76.2 73.1 74.34 73.3 75.34 73.64 75.54 73.42 75.58 73.04 75.04 73.32 75.28 75.66 76.2
lrnet_s202 76.52 73.22 74.22 73.94 75.2 73.88 75.66 74.42 75.66 73.56 74.88 73.92 75.52 75.92 76.52
v3net_s202 75.86 73.28 74.84 73.98 75.64 74.08 75.46 74.3 75.82 73.64 75.5 73.86 75.64 75.86 75.86
v2net_s203 75.58 72.76 73.94 73.24 74.88 73.46 75.06 73.54 74.92 72.92 74.86 73.4 75.16 75.38 75.58
lrnet_s203 76.64 73.38 75.06 74.12 75.94 74.12 76.16 74.84 76.08 73.42 75.54 73.94 75.94 76.38 76.64
v3net_s203 75.72 74.08 74.78 74.9 75.56 74.22 75.6 74.88 75.3 74.3 75.34 73.9 75.2 75.88 75.72
"""
rows = {line.split()[0]: dict(zip(COLS, map(float, line.split()[1:]))) for line in RAW.strip().splitlines()}
assert all(len(r) == len(COLS) for r in rows.values())
nets = {net: [rows[f'{net}_s{s}'] for s in range(200, 204)] for net in ('v2net', 'lrnet', 'v3net')}
nets['v3net+base'] = nets['v3net'] + [rows['base']]
HEADS = ('noknn', 'v2head', 'both', 'hub', 't03', 'v3head')


def show(label, values):
    values = np.array(values)
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float('nan')
    print(f'{label:34s} {values.mean():+7.2f} (se {se:.2f})  ' + ' '.join(f'{v:+.2f}' for v in values))


for net, models in nets.items():
    print(f'\n== {net}: original only / +mirror / mirror gain, mean over {len(models)} models')
    show('run validation (v3 head, tta 2)', [m['val'] for m in models])
    for h in HEADS:
        print(f'  {h:8s} t0 {np.mean([m[h + "_t0"] for m in models]):.2f}  t1 {np.mean([m[h + "_t1"] for m in models]):.2f}'
              f'  gain {np.mean([m[h + "_t1"] - m[h + "_t0"] for m in models]):+.2f}')
    show('  v2head tta2', [m['v2head_t2'] for m in models])
    show('  v3head tta2 - v2head tta2', [m['v3head_t2'] - m['v2head_t2'] for m in models])

print('\n== head changes on the same weights (v3net + base, 5 models), difference vs v2head')
for h in HEADS[2:]:
    for t in ('t0', 't1'):
        show(f'{h} {t} - v2head {t}', [m[f'{h}_{t}'] - m[f'v2head_{t}'] for m in nets['v3net+base']])
print('\n== mirror gain by network (v2head and noknn, same head on each)')
for h in ('noknn', 'v2head', 'v3head'):
    for net in ('v2net', 'lrnet', 'v3net+base'):
        show(f'{h} gain, {net}', [m[f'{h}_t1'] - m[f'{h}_t0'] for m in nets[net]])
print('\n== networks paired by seed (200-203), run validation (v3 head, tta 2)')
for a, b in (('lrnet', 'v2net'), ('v3net', 'lrnet'), ('v3net', 'v2net')):
    show(f'{a} - {b}', [x['val'] - y['val'] for x, y in zip(nets[a], nets[b])])
    show(f'{a} - {b}, noknn tta1', [x['noknn_t1'] - y['noknn_t1'] for x, y in zip(nets[a], nets[b])])
    show(f'{a} - {b}, v2head tta2', [x['v2head_t2'] - y['v2head_t2'] for x, y in zip(nets[a], nets[b])])
