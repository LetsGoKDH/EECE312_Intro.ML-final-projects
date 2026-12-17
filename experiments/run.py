"""Run one experiment: python experiments/run.py experiments/configs/bw1.json

A config holds a `base` setting, the `runs` (each a seed and what it changes) and sometimes `head_eval`: other kNN
settings refitted on every trained network, so those comparisons share the same weights.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments')]
import benchmark
import recipe
import variants


@torch.no_grad()
def refit_heads(model, config, data, heads):
    """Validation accuracy of the trained network with each of the other heads."""
    def loader(name, **options):
        return DataLoader(variants.ImageDataset(*data[name]), config['batch_size'], **options)
    model.eval()
    features, labels = [], []
    hook = model.head.register_forward_hook(lambda module, inputs, out: features.append(inputs[0].detach()))
    with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for images, batch_labels in loader('train', shuffle=True, generator=torch.Generator().manual_seed(0)):
            labels.append(batch_labels.to(variants.DEVICE))
            model(variants.to_model_input(images.to(variants.DEVICE)))
    hook.remove()
    plain = torch.cat(features).float(), torch.cat(labels)
    kept, result = (model.extra_head, model.extra_replace), {}
    for name, changes in heads.items():
        if {'head_views', 'head_flip_bank', 'keep_head'} & changes.keys():
            print(f'  {name}: skipped, this memory is not rebuilt here')
            continue
        if changes.get('head_cols', [0])[0] >= plain[0].shape[1]:
            continue  # this network does not have those columns
        settings = dict(config, **changes)
        if settings.get('head_fit'):
            bank = model.head_bank if changes.get('head_own_bank') else plain
            if changes.get('head_own_bank') == 'aug':
                bank = [part[:len(part) // 2] for part in bank]
            variants.fit_head(model, *bank, settings)
        else:
            model.extra_head = None
        result[name] = benchmark.accuracy(benchmark.predict(variants, model, loader('val'), settings), data['val'][1])
    model.extra_head, model.extra_replace = kept
    return result


def run_spec(spec, data, out=None):
    code = recipe if spec.get('source') == 'final_cells.py' else variants
    rows = []
    for item in [dict(name='base', seed=spec['seed'], set={})] + spec.get('runs', []):
        config = dict(spec['base'], **item.get('set', {}))
        model, row = benchmark.run(code, config, data, item.get('seed', 0), log=lambda line: None)
        row = dict(name=item['name'], **row)
        if code is variants and spec.get('head_eval') and config.get('head_fit'):
            row['heads'] = refit_heads(model, config, data, spec['head_eval'])
        rows.append(row)
        print(f"{row['name']:24s} seed {row['seed']:<5d} val {row['val_accuracy']:.2%}  {row['seconds']:.2f} s  "
              + '  '.join(f'{name} {value:.2%}' for name, value in row.get('heads', {}).items()), flush=True)
        if out:
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(rows, indent=1))  # after every run, so a crash keeps the earlier ones
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config')
    parser.add_argument('--data', default='data')
    args = parser.parse_args()
    spec = json.loads(Path(args.config).read_text())
    run_spec(spec, benchmark.load_cifar100(args.data), ROOT / 'out' / f"{spec['name']}.json")
