"""Mean and paired differences of a recorded experiment.

python results/summarize.py bw1                every setting of the sweep and, if any, the other kNN heads
python results/summarize.py bw1 --fresh        without the warm-up runs at the start of the session
python results/summarize.py bw1 --against v4   differences to this head or setting instead of the first one
"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def table(values, against, unit='%p'):
    """values: name -> {run: accuracy in %}. Differences use only the runs that both sides have."""
    reference = values[against if against in values else next(iter(values))]
    for name, by_run in values.items():
        numbers = np.array(list(by_run.values()))
        line = f'  {name:22s} n={len(numbers):<3d} {numbers.mean():6.2f}' + (f' +- {numbers.std(ddof=1):.2f}' if len(numbers) > 1 else '')
        shared = [run for run in by_run if run in reference]
        if by_run is not reference and len(shared) > 1:
            d = np.array([by_run[run] - reference[run] for run in shared])
            line += (f'   diff {d.mean():+.2f} {unit} (se {d.std(ddof=1) / len(d) ** .5:.2f}, '
                     f'{(d > 1e-9).sum()} up / {(d < -1e-9).sum()} down)')
        print(line)


def read(name, sweep):
    with open(HERE / name, newline='', encoding='utf-8') as file:
        return [row for row in csv.DictReader(file) if row['sweep'] == sweep]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sweep')
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--against')
    args = parser.parse_args()
    for platform in ('kaggle', 'colab'):
        runs = [row for row in read('runs.csv', args.sweep)
                if row['platform'] == platform and not row['error'] and not (args.fresh and row['first'] == '1')]
        if not runs:
            continue
        kept, names, accuracy, seconds = {row['run'] for row in runs}, {}, {}, {}
        for row in runs:
            # runs with the same settings are one group, named after the first of them; a repeated seed counts once
            key = row['changed'] if platform == 'kaggle' else row['run'].rsplit('_s', 1)[0]
            name = names.setdefault(key, row['run'].rsplit('_s', 1)[0])
            accuracy.setdefault(name, {}).setdefault(row['seed'], 100 * float(row['val_accuracy']))
            seconds.setdefault(name, {}).setdefault(row['seed'], float(row['seconds']))
        print(f'{args.sweep} on {platform}: validation accuracy')
        table(accuracy, args.against)
        print('seconds')
        table(seconds, args.against, 's')
        heads = {}
        for row in read('heads.csv', args.sweep):
            if row['platform'] == platform and row['run'] in kept:
                heads.setdefault(row['head'], {})[row['run'], row['seed']] = 100 * float(row['val_accuracy'])
        if heads:
            print('the same networks with other heads')
            table(heads, args.against)
