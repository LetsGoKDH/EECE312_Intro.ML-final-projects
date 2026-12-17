"""Load CIFAR-100, train one recipe on it and time it.

Timed:     fit_preprocessing, every training epoch (data loading included), the test prediction.
Not timed: building the model, a warm-up of a throw-away model on zeros, the validation after each epoch.
"""
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader


def split(labels, held_out=50, seed=2026):
    """For every class, 50 fixed random images for validation and the rest for training."""
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.permutation(np.flatnonzero(labels == c)) for c in range(100)])
    return ids[:, held_out:].ravel(), ids[:, :held_out].ravel()


def load_cifar100(root):
    from torchvision.datasets import CIFAR100
    train, test = (CIFAR100(root, train=part, download=True) for part in (True, False))
    labels = np.array(train.targets, dtype=np.int64)
    train_ids, val_ids = split(labels)
    return dict(train=(train.data[train_ids], labels[train_ids]),
                val=(train.data[val_ids], labels[val_ids]),
                test=(test.data, np.array(test.targets, dtype=np.int64)))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def predict(recipe, model, loader, config):
    model.eval()
    scores = [recipe.predict_batch(model, images.to(recipe.DEVICE, non_blocking=True), config) for images, _ in loader]
    if not all(torch.isfinite(part).all() for part in scores):
        raise RuntimeError('the prediction contains NaN or Inf')
    return torch.cat([part.argmax(1) for part in scores])


def accuracy(predictions, labels):
    return float((predictions.cpu().numpy() == labels).mean())


def warm_up(recipe, config, data):
    """Lets cuDNN choose its convolution algorithms before the clock starts."""
    size = config['batch_size']
    model = recipe.make_model(config).to(recipe.DEVICE)
    for count in {size, *(len(labels) % size for _, labels in data.values())} - {0}:
        zeros = torch.zeros(count, 3, 32, 32, device=recipe.DEVICE)
        model.train()
        with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
            model(zeros).float().sum().backward()
        model.eval()
        with torch.no_grad():
            recipe.predict_batch(model, zeros, config)


def run(recipe, config, data, seed=0, log=print):
    """Train once. Returns the model and a dict of accuracies and seconds."""
    torch.backends.cudnn.benchmark = True
    recipe.CONFIG = config  # experiments/variants.py picks its data path from this
    seed_all(seed)
    warm_up(recipe, config, data)

    seed_all(seed)
    model = recipe.make_model(config).to(recipe.DEVICE)
    optimizer, scheduler = recipe.make_optimizer(model, config)
    scaler = torch.amp.GradScaler(recipe.DEVICE.type, enabled=config['amp'])
    loaders = {name: DataLoader(recipe.ImageDataset(*part, train=name == 'train'), config['batch_size'],
                                shuffle=name == 'train', generator=torch.Generator().manual_seed(seed),
                                num_workers=config['num_workers'], pin_memory=torch.cuda.is_available())
               for name, part in data.items()}

    start = clock()
    recipe.fit_preprocessing(model, *data['train'], config)
    init_seconds, epoch_seconds, curve = clock() - start, [], []
    for epoch in range(config['epochs']):
        start = clock()
        loss = recipe.train_one_epoch(model, loaders['train'], optimizer, scaler, config)
        if scheduler is not None:
            scheduler.step()
        epoch_seconds.append(clock() - start)
        if not np.isfinite(float(loss)):
            raise RuntimeError('the training loss is NaN or Inf')
        curve.append(accuracy(predict(recipe, model, loaders['val'], config), data['val'][1]))
        log(f'  epoch {epoch + 1:2d}  val {curve[-1]:.2%}  {sum(epoch_seconds):6.2f} s')
    start = clock()
    predictions = predict(recipe, model, loaders['test'], config)
    predict_seconds = clock() - start
    return model, dict(seed=seed, val_accuracy=curve[-1], test_accuracy=accuracy(predictions, data['test'][1]),
                       seconds=init_seconds + sum(epoch_seconds) + predict_seconds, init_seconds=init_seconds,
                       epoch_seconds=epoch_seconds, predict_seconds=predict_seconds, val_curve=curve)
