"""The final recipe: 77.4% on CIFAR-100 validation in 30 seconds on one T4. The settings are in config.json.

The network and training settings started from the "futurebiohackers" entry of the CIFAR-100 speedrun
(github.com/AIDDA-Institute/CIFAR-100-speedrun, MIT), which builds on Keller Jordan's airbench (MIT). See NOTICE.
"""
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ImageDataset(Dataset):
    # raw uint8 images; crop, flip and normalization run on the GPU in train_one_epoch
    def __init__(self, images, labels, train=False):
        self.images, self.labels = torch.from_numpy(images), torch.from_numpy(labels)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], int(self.labels[index])

    def __getitems__(self, indices):
        # the DataLoader calls this once per batch
        index = torch.as_tensor(indices)
        return list(zip(self.images[index].unbind(0), self.labels[index].tolist()))


class Residual(nn.Module):
    def __init__(self, body, act):
        super().__init__()
        self.body, self.act = body, act

    def forward(self, x):
        return self.act(x + self.body(x))

class LeadingLinear(nn.Linear):
    # reads only its first in_features columns; the rest are for the kNN
    def forward(self, x):
        return super().forward(x[:, :self.in_features])

class FastNet(nn.Module):
    # whitening stem, then 3 blocks of [conv, 2x2 max-pool, BN, GELU, residual pair]
    # pairs[block] = [kernel, channels] of the two convs inside the residual
    def __init__(self, widths, pairs, first_kernels, logit_scale, bn_momentum):
        super().__init__()
        self.logit_scale, self.bn_momentum = logit_scale, bn_momentum
        self.whiten = nn.Conv2d(3, 24, 2)  # 12 PCA directions of a 2x2 patch, both signs
        nn.init.zeros_(self.whiten.bias)
        self.whiten.weight.requires_grad_(False)  # filled in fit_preprocessing
        layers, in_channels, ends = [nn.GELU()], 24, []
        for width, pair, kernel in zip(widths, pairs, first_kernels):
            layers += [self.conv(in_channels, width, kernel), nn.MaxPool2d(2), self.norm(width), nn.GELU()]
            body, channels = [], width
            for inner_kernel, out_channels in pair:
                body += [self.conv(channels, out_channels, inner_kernel), self.norm(out_channels), nn.GELU()]
                channels = out_channels
            layers += [Residual(nn.Sequential(*body[:-1]), body[-1])]
            in_channels = width
            ends.append(len(layers))
        self.features = nn.Sequential(*layers)
        self.ends = ends[:2]  # where blocks 1 and 2 end
        self.head = LeadingLinear(in_channels, 100, bias=False)

    @staticmethod
    def conv(in_channels, out_channels, kernel):
        padding = kernel // 2 if kernel % 2 else 'same'
        layer = nn.Conv2d(in_channels, out_channels, kernel, padding=padding, bias=False)
        nn.init.dirac_(layer.weight.data[:in_channels])  # partial Dirac init
        return layer

    def norm(self, channels):
        layer = nn.BatchNorm2d(channels, momentum=self.bn_momentum)
        layer.weight.requires_grad_(False)  # only the bias is trained
        return layer

    def pooled(self, x):
        # max + mean over positions: block 3 (512, the head's input), then blocks 2 and 1 (256 + 64, kNN only)
        x = x.contiguous(memory_format=torch.channels_last)
        first = self.features[:self.ends[0]](self.whiten(x))
        second = self.features[self.ends[0]:self.ends[1]](first)
        last = self.features[self.ends[1]:](second)
        return torch.cat([maps.flatten(2).max(2).values + maps.flatten(2).mean(2)
                          for maps in (last, second.detach(), first.detach())], 1)

    def forward(self, x):
        x = self.pooled(x)
        logits = self.head(x) * self.logit_scale
        knn = getattr(self, 'knn', None)  # set by fit_knn after the last training step
        return logits if knn is None or self.training else logits + knn(x)

def make_model(config):
    # Only random initialization or compilation here. No data fitting or checkpoint loading.
    model = FastNet(config['widths'], config['pairs'], config['first_kernels'], config['logit_scale'],
                    config['bn_momentum'])
    return model.to(memory_format=torch.channels_last)


def random_crop_flip(images, pad):
    # random shift by up to pad pixels (reflect padding) and random flip, uint8 NHWC batch on the GPU
    batch, height, width, _ = images.shape
    device = images.device
    top = torch.randint(0, 2 * pad + 1, (batch, 1, 1), device=device)
    left = torch.randint(0, 2 * pad + 1, (batch, 1, 1), device=device)
    rows = top + torch.arange(height, device=device).view(1, height, 1)
    cols = torch.arange(width, device=device).view(1, 1, width)
    flip = torch.rand(batch, 1, 1, device=device) < 0.5
    cols = left + torch.where(flip, width - 1 - cols, cols)
    # mirror the positions that fall outside the image
    rows = height - 1 - (height - 1 - (rows - pad).abs()).abs()
    cols = width - 1 - (width - 1 - (cols - pad).abs()).abs()
    return images[torch.arange(batch, device=device).view(batch, 1, 1), rows, cols]

def to_model_input(images):
    # uint8 NHWC -> float32 NCHW in [-1, 1]
    return images.permute(0, 3, 1, 2).contiguous().float().div_(127.5).sub_(1.0)

def color_jitter(images, brightness, contrast):
    shape = (len(images), 1, 1, 1)
    shift = (torch.rand(shape, device=images.device) * 2 - 1) * brightness
    scale = (torch.rand(shape, device=images.device) * 2 - 1) * contrast
    return (images + shift) * (scale + 1)

def lr_scale(progress):
    # 0.2 -> 1.0 over the first 23% of training, then linear down to 0.07
    warm = 0.23
    if progress < warm:
        return 0.2 + 0.8 * progress / warm
    return 1.0 - 0.93 * (progress - warm) / (1 - warm)

def make_optimizer(model, config):
    # the LR is set every step in train_one_epoch, so there is no scheduler
    lr, decay, boost = config['learning_rate'], config['weight_decay'], config['bias_lr_scale']
    norm_biases = [m.bias for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    skip = {id(p) for p in norm_biases}
    others = [p for p in model.parameters() if p.requires_grad and id(p) not in skip]
    # BN biases: larger LR, decay divided by the same factor
    groups = [dict(params=norm_biases, lr=lr * boost, weight_decay=decay / boost),
              dict(params=others, lr=lr, weight_decay=decay)]
    optimizer = torch.optim.SGD(groups, momentum=config['momentum'], nesterov=True, fused=DEVICE.type == 'cuda')
    for group in optimizer.param_groups:
        group['peak_lr'] = group['lr']
    optimizer.steps_done = 0
    return optimizer, None

def fit_preprocessing(model, train_images, train_labels, config):
    # PCA whitening filters for the stem, from 2x2 patches of the training images. This call is timed.
    # The training split is sorted by class, so the stride covers all classes.
    images = to_model_input(torch.from_numpy(
        train_images[::config['whiten_stride']][:config['whiten_count']]))
    patches = images.unfold(2, 2, 1).unfold(3, 2, 1).permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
    eigenvalues, eigenvectors = torch.linalg.eigh((patches.T @ patches / len(patches)).double())
    # floor of 1% of the mean eigenvalue, so the weakest directions are not amplified too much
    filters = eigenvectors / (eigenvalues + 1e-2 * eigenvalues.mean()).sqrt()
    filters = filters.T.reshape(-1, 3, 2, 2).float()
    model.whiten.weight.data.copy_(torch.cat([filters, -filters]))

def lookahead_step(model, slow, decay):
    # Lookahead: move the slow copy toward the weights, then continue from the slow copy
    for name, value in model.state_dict().items():
        if value.is_floating_point():
            slow[name].lerp_(value, 1 - decay)
            value.copy_(slow[name])

def train_one_epoch(model, loader, optimizer, scaler, config):
    model.train()
    total_steps = len(loader) * config['epochs']
    if not hasattr(optimizer, 'slow'):
        optimizer.slow = {name: value.clone() for name, value in model.state_dict().items()}
    # last epoch: keep the head's inputs (pooled features of the augmented images) for the kNN memory
    seen, seen_labels = [], []
    last_epoch = optimizer.steps_done + len(loader) == total_steps
    keep = model.head.register_forward_hook(lambda m, inputs, out: seen.append(inputs[0].detach())) if last_epoch else None
    batches = iter(loader)
    batch = next(batches, None)
    while batch is not None:
        images, labels = batch
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        if last_epoch:
            seen_labels.append(labels)
        images = to_model_input(random_crop_flip(images, config['translate']))
        # low_res = [[size, share of all steps], ...]: smaller images in the early steps
        size = next((s for s, share in config['low_res'] if optimizer.steps_done < share * total_steps), 32)
        if size < 32:
            images = nn.functional.interpolate(images, size=size, mode='bilinear', antialias=True)
        images = color_jitter(images, *config['color_jitter'])
        if optimizer.steps_done == config['stem_bias_epochs'] * len(loader):
            model.whiten.bias.requires_grad_(False)  # freeze the stem bias after the first epochs
        scale = lr_scale(optimizer.steps_done / total_steps)
        for group in optimizer.param_groups:
            group['lr'] = group['peak_lr'] * scale
        optimizer.steps_done += 1
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
            logits = model(images)
        loss = nn.functional.cross_entropy(logits.float(), labels, label_smoothing=config['label_smoothing'])
        scaler.scale(loss).backward()
        batch = next(batches, None)  # load the next batch while the GPU is busy
        scaler.step(optimizer)
        scaler.update()
        if optimizer.steps_done % 5 == 0 or optimizer.steps_done == total_steps:
            # the pull toward the slow copy grows over training; the last step ends on the slow copy
            on_schedule = optimizer.steps_done % 5 == 0
            lookahead_step(model, optimizer.slow,
                           0.95 ** 5 * (optimizer.steps_done / total_steps) ** 3 if on_schedule else 1.0)
    if keep is not None:
        keep.remove()
    if optimizer.steps_done == total_steps:
        fit_knn(model, loader, config, seen, seen_labels)
    return loss.detach()

def fit_knn(model, loader, config, seen, seen_labels):
    # kNN on the pooled features of the training images, added to the logits at prediction. Timed.
    # Memory: the last epoch's augmented images (seen) + one pass over the plain training images.
    model.eval()
    features, labels = list(seen), list(seen_labels)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for images, batch_labels in loader:
            labels.append(batch_labels.to(DEVICE, non_blocking=True))
            features.append(model.pooled(to_model_input(images.to(DEVICE, non_blocking=True))))
    model.train()
    features, labels = torch.cat(features).float(), torch.cat(labels)
    mean = features.mean(0)
    centered = features - mean
    # PCA whitening (floor: 1% of the mean eigenvalue), separately for the columns the head reads
    # and for the kNN-only columns; each part is normalized, so the two count equally
    split, projects = model.head.in_features, []
    for part in (centered[:, :split], centered[:, split:]):
        values, vectors = torch.linalg.eigh((part.T @ part / len(part)).double().cpu())
        values, vectors = values.flip(0).float(), vectors.flip(1).float()
        projects.append((vectors / (values + 1e-2 * values.mean()).sqrt()).to(centered.device))

    def embed(z):  # unit vectors, so a dot product is a cosine similarity
        parts = [nn.functional.normalize(part @ project, dim=1)
                 for part, project in zip((z[:, :split], z[:, split:]), projects)]
        return nn.functional.normalize(torch.cat(parts, 1), dim=1).half()
    memory = embed(centered)
    # hubness correction (CSLS, Conneau et al. 2018): lower each memory point's similarity by
    # knn_hub x its mean similarity to its 10 nearest neighbours among every 8th memory point
    step, near = 8, []
    reference = memory[::step]
    for start in range(0, len(memory), 2500):
        similar = memory[start:start + 2500] @ reference.T
        rows = torch.arange(start, start + len(similar), device=memory.device)
        own = rows % step == 0  # not its own neighbour
        similar[own.nonzero()[:, 0], rows[own] // step] = -1
        near.append(similar.topk(10, dim=1).values.float().mean(1))
    hub = config['knn_hub'] * torch.cat(near).half()
    k, temperature = config['knn_k'], config['knn_temperature']

    def votes(x):  # per class: sum of exp(similarity / temperature) over the k nearest
        similar, index = (embed(x.float() - mean) @ memory.T - hub).topk(k, dim=1)
        weights = (similar.float() / temperature).exp()
        return torch.zeros(len(x), 100, device=x.device).scatter_add_(1, labels[index], weights)

    with torch.no_grad():  # scale the votes to the std of the logits
        sample = features[:5000]
        factor = (model.head(sample) * model.logit_scale).std() / votes(sample).std()
    weight = config['knn_weight']
    model.knn = lambda x: weight * factor * votes(x)

def predict_batch(model, images, config):
    # Return class scores, one row per input image. Final prediction is timed.
    if images.dtype == torch.uint8:
        images = to_model_input(images)

    def mirrored(x):
        return 0.5 * (model(x) + model(x.flip(-1)))

    def least_certain(scores, share):  # rows with the smallest gap between the top two scores
        gap = scores.float().topk(2, dim=1).values.diff(dim=1).squeeze(1)
        return gap.argsort(descending=True)[:round(len(scores) * share)]

    # TTA only for uncertain images: flip for the least certain tta_flip_share,
    # then two diagonal 1-pixel shifts (with flips) for the least certain tta_shift_share
    with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        scores = model(images).clone()
        index = least_certain(scores, config['tta_flip_share'])
        scores[index] = (0.5 * (scores[index] + model(images[index].flip(-1)))).to(scores.dtype)
        index = least_certain(scores, config['tta_shift_share'])
        padded = nn.functional.pad(images[index], (1, 1, 1, 1), mode='reflect')
        shifted = 0.5 * scores[index] + 0.25 * (mirrored(padded[:, :, :-2, :-2]) + mirrored(padded[:, :, 2:, 2:]))
        scores[index] = shifted.to(scores.dtype)
    return scores
