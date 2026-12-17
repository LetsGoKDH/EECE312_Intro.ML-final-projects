"""CPU checks on random images, about a minute: python tests/test_recipe.py"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments')]
import benchmark
import recipe
import variants
from run import run_spec

SMALL = dict(amp=False, batch_size=32, epochs=4)
# what recipe.py fixes, written as the options of variants.py
FIXED = dict(model='fast', data='gpu', schedule='linear_step', whiten=True, channels_last=True, lookahead=True,
             prefetch=True, global_pool='maxmean', depths=[3, 3, 3], whiten_eps=1e-2, pad_mode='reflect',
             head_fit='knn', head_pass='both', head_pca=[832, True], head_hub_ref=8, tta=2,
             ms_tap=[1, 0], ms_knn_only=True, head_blocks=[[0, 512, 1.0], [512, 832, 1.0]])
RENAMED = dict(knn_k='head_k', knn_temperature='head_temp', knn_weight='head_mix', knn_hub='head_hub',
               tta_flip_share='tta_flip_keep', tta_shift_share='tta_keep')


def fake_data(**counts):
    rng = np.random.default_rng(0)
    return {name: (rng.integers(0, 256, (count, 32, 32, 3), dtype=np.uint8), rng.integers(0, 100, count))
            for name, count in counts.items()}


def trained(code, config, images, labels):
    code.CONFIG = config
    torch.manual_seed(0)
    model = code.make_model(config)
    optimizer, _ = code.make_optimizer(model, config)
    loader = DataLoader(code.ImageDataset(images, labels, train=True), config['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(0))
    code.fit_preprocessing(model, images, labels, config)
    for _ in range(config['epochs']):
        code.train_one_epoch(model, loader, optimizer, torch.amp.GradScaler('cpu', enabled=False), config)
    model.eval()
    with torch.no_grad():
        return model.state_dict(), code.predict_batch(model, torch.from_numpy(images[:32]), config)


def test_recipe_equals_variants():
    """Results measured with variants.py and the final settings are results of recipe.py."""
    config = dict(json.loads((ROOT / 'config.json').read_text()), **SMALL)
    options = dict(config, **FIXED, **{new: config[old] for old, new in RENAMED.items()},
                   freeze_early=[0, config['stem_bias_epochs'] / config['epochs']])
    images, labels = fake_data(train=96)['train']
    (new, new_scores), (old, old_scores) = trained(recipe, config, images, labels), trained(variants, options, images, labels)
    assert len(new) == len(old) and all(torch.equal(a, b) for a, b in zip(new.values(), old.values()))
    assert torch.equal(new_scores, old_scores)


def test_split():
    train, val = benchmark.split(np.arange(50000) % 100)
    assert len(train) == 45000 and len(val) == 5000 and not set(train) & set(val)
    assert (np.bincount(val % 100) == 50).all()


def test_benchmark():
    config = dict(json.loads((ROOT / 'config.json').read_text()), **SMALL)
    _, row = benchmark.run(recipe, config, fake_data(train=96, val=40, test=40))
    assert len(row['val_curve']) == 4 and 0 < row['seconds'] < 300


def test_experiment():
    spec = json.loads((ROOT / 'experiments/configs/bw1.json').read_text())
    spec['base'].update(SMALL)
    rows = run_spec(dict(spec, runs=spec['runs'][:1]), fake_data(train=96, val=40, test=40))
    assert [row['name'] for row in rows] == ['base', 'base_s1050']
    # the kNN refitted on the run's own memory is the run's own kNN
    assert all(row['heads']['b1'] == row['val_accuracy'] and len(row['heads']) == 6 for row in rows)


if __name__ == '__main__':
    for name, check in list(globals().items()):
        if name.startswith('test_'):
            check()
            print('ok', name)
