"""ext1 (2026-12-05, Kaggle T4): the two extremes of the graded v3 recipe (v53 base: kNN head, CSLS hub, temperature
0.3, adaptive TTA), re-measured with the kNN head on. Nothing retuned: learning rate, weight decay etc. are the
12-epoch values; only the number of epochs and, on the max side, the width change. Fresh seeds 260-266.
  ext1  (introml-sweep)   min side: 64-256-512 at 1-4 epochs x seeds 260-262 (kNN on), 1-3 epochs with head_fit None
                          (timing without the head); max side: 64-256-512 at 16/24/36/48 epochs x seeds 263-264, 72 x 263
  ext1b (introml-sweep-b) 128-384-768 (widths/pairs of configs/y1.json, head_pca [768, True]) at 24/36/48/60, seed 263
  ext1c (introml-sweep-b) 128-384-768 at 48 epochs x seeds 265-266; 160-512-1024 (head_pca [1024, True]) at 30, seed 265
Every session starts with the protected cell's own run (v3 at 12 epochs, seed 0), kept here as base_<session>.
Copied from each session's sweep_results.json. Per row: name, validation accuracy %, benchmark seconds, then head_eval on
the same weights: no kNN, kNN with head_pca [512, True] and [768, True] refitted on the run's own bank ('-' = not
measured: runs without the head have no head_eval; ext1 measured no kNN only). Benchmark seconds are sweep times,
about 3 s above a clean single graded run at 12 epochs (t12: 31.1 s in a sweep, 28.03 s clean)."""
import numpy as np

COLUMNS = ['acc', 'seconds', 'noknn', 'pca512', 'pca768']
RAW = {
    'ext1': """
""",
    'ext1b': """
base_ext1b 77.38 30.48 75.56 77.38 77.38
w128e24_s263 78.94 129.63 78.02 79.08 78.94
w128e36_s263 79.12 188.12 78.50 78.96 79.12
w128e48_s263 79.56 249.28 78.88 79.28 79.56
w128e60_s263 79.42 310.98 79.20 79.44 79.42
""",
    'ext1c': """
""",
}
# column sums as the dump of each sweep_results.json printed them (unrounded seconds, hence the looser bound)
PRINTED = dict(ext1b=dict(acc=394.42, seconds=908.49, noknn=390.16, pca512=394.14, pca768=394.42))
rows = {}
for session, text in RAW.items():
    block = {line.split()[0]: dict(zip(COLUMNS, (np.nan if v == '-' else float(v) for v in line.split()[1:])))
             for line in text.strip().splitlines()}
    for column, total in PRINTED.get(session, {}).items():
        assert abs(np.nansum([r[column] for r in block.values()]) - total) < (0.03 if column == 'seconds' else 0.015), \
            (session, column)
    rows.update(block)


def parse(name):
    """'n64e16_s263' -> ('64-256-512', 16, 'kNN', 263); 'e2nk_s260' -> ('64-256-512', 2, 'no kNN', 260)."""
    head, seed = name.rsplit('_s', 1)
    net = {'w128': '128-384-768', 'w160': '160-512-1024'}.get(head[:4], '64-256-512')
    epochs = head.removeprefix('n64').removeprefix('w128').removeprefix('w160').removeprefix('e')
    knn = 'no kNN run' if epochs.endswith('nk') else 'kNN'
    return net, int(epochs.removesuffix('nk')), knn, int(seed)


def ms(values):
    values = np.array(values, float)
    values = values[~np.isnan(values)]
    if not len(values):
        return '-'
    return f'{values.mean():.2f}' + (f' ± {values.std(ddof=1):.2f}' if len(values) > 1 else '')


configs = {}
for name, row in rows.items():
    if name.startswith('base_'):
        continue
    net, epochs, knn, seed = parse(name)
    configs.setdefault((net, epochs, knn), []).append((seed, row))

print('sessions\' own runs (v3, 12 epochs, seed 0): ' + ', '.join(
    f"{n[5:]} {r['acc']:.2f}% / {r['seconds']:.2f} s (no kNN {r['noknn']:.2f})" for n, r in rows.items() if n.startswith('base_')))
print(f"\n{'net':13s} {'epochs':>6s} {'head':10s} {'seeds':12s} {'accuracy %':14s} {'no kNN %':14s} {'seconds (mean, range)'}")
for (net, epochs, knn), runs in sorted(configs.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
    seconds = [r['seconds'] for _, r in runs]
    no_knn = [r['acc'] for _, r in runs] if knn != 'kNN' else [r['noknn'] for _, r in runs]
    print(f"{net:13s} {epochs:6d} {knn:10s} {','.join(str(s) for s, _ in runs):12s} "
          f"{ms([r['acc'] for _, r in runs]) if knn == 'kNN' else '-':14s} {ms(no_knn):14s} "
          f"{np.mean(seconds):6.2f} ({min(seconds):.2f}-{max(seconds):.2f})")

print('\nmin side: smallest epoch count whose every seed reaches 50%')
for knn in ('kNN', 'no kNN run'):
    for (net, epochs, kind), runs in sorted(configs.items()):
        if kind == knn and net == '64-256-512' and epochs <= 4:
            accuracies = [r['acc'] for _, r in runs]
            print(f'  {knn:10s} {epochs} epochs: lowest {min(accuracies):.2f}%, '
                  f"{'all' if min(accuracies) >= 50 else 'not all'} >= 50%, {np.mean([r['seconds'] for _, r in runs]):.2f} s")
same = [(rows[f'e{e}nk_s{s}']['acc'], rows[f'e{e}_s{s}']['noknn']) for e in (1, 2, 3) for s in (260, 261, 262)
        if f'e{e}nk_s{s}' in rows and f'e{e}_s{s}' in rows]
if same:  # head_fit only adds work after the last step, so both runs should train the same network
    gap = np.array([a - b for a, b in same])
    print(f'  check: run without the head vs head_eval "no kNN" of the kNN run, same seed: mean {gap.mean():+.2f}, '
          f'largest |gap| {np.abs(gap).max():.2f} over {len(gap)} pairs')

wide = [r for n, r in rows.items() if n.startswith(('w128', 'w160'))]
gap = np.array([r['pca512'] - r['pca768'] for r in wide])
print(f'\nwide nets, kNN on the same bank, head_pca 512 - 768: mean {gap.mean():+.2f} (se {gap.std(ddof=1) / np.sqrt(len(gap)):.2f}), '
      f'{int((gap > 0).sum())}/{len(gap)} positive; own run = pca768 in all {sum(r["acc"] == r["pca768"] for r in wide)} of {len(wide)}')
for net in ('64-256-512', '128-384-768'):
    gains = [(e, np.mean([r['acc'] - r['noknn'] for _, r in runs])) for (n, e, k), runs in sorted(configs.items())
             if n == net and k == 'kNN' and not np.isnan(runs[0][1]['noknn'])]
    print(f'kNN gain over the same network, {net}: ' + ', '.join(f'{e} ep {g:+.2f}' for e, g in gains))
