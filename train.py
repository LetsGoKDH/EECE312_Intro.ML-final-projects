"""Train the final recipe, for example: python train.py --seeds 0 1 2"""
import argparse
import json
from pathlib import Path

import numpy as np

import benchmark
import recipe

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data', default='data', help='folder for CIFAR-100, downloaded if missing')
parser.add_argument('--seeds', type=int, nargs='+', default=[0])
parser.add_argument('--epochs', type=int, help='default: 12, from config.json')
args = parser.parse_args()

config = json.loads((Path(__file__).parent / 'config.json').read_text())
if args.epochs:
    config['epochs'] = args.epochs
data = benchmark.load_cifar100(args.data)
rows = []
for seed in args.seeds:
    print(f'seed {seed}')
    _, row = benchmark.run(recipe, config, data, seed)
    rows.append(row)
    print(f"  val {row['val_accuracy']:.2%}  test {row['test_accuracy']:.2%}  {row['seconds']:.2f} s")
if len(rows) > 1:
    for name, unit in (('val_accuracy', 100), ('test_accuracy', 100), ('seconds', 1)):
        values = unit * np.array([row[name] for row in rows])
        print(f'{name:13s} {values.mean():.2f} +- {values.std(ddof=1):.2f}')
