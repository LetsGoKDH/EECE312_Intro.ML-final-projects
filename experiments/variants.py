"""Every option that was tried, switched on by the keys of a config (experiments/configs).

recipe.py is this file with the final choices fixed and everything else removed; tests/test_recipe.py checks that the
two train to bit-identical weights. Comments like (v37) name the experiment in experiments/README.md.
"""
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CONFIG = {}  # set by benchmark.run

def tensor_crop_flip(image, pad=4, top=None, left=None, flip=False):
    """One uint8 HWC image -> float32 CHW in [-1, 1] by per-image torch ops: random_crop_flip's zero-padded crop and
    flip, then to_model_input's scaling (the same float32 value for every uint8 value)."""
    x = torch.as_tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
    if top is not None:
        x = nn.functional.pad(x, (pad, pad, pad, pad), mode='constant', value=0.0)[:, top:top + 32, left:left + 32]
        if flip:
            x = torch.flip(x, dims=[-1])
    return (x - 0.5) / 0.5

class ImageDataset(Dataset):
    """Three data paths, selected by CONFIG['data']."""

    def __init__(self, images, labels, train=False):
        self.fast = CONFIG.get('data', 'pil') == 'gpu'
        if self.fast:
            self.images, self.labels = torch.from_numpy(images), torch.from_numpy(labels)
            return
        self.images, self.labels = images, labels
        if CONFIG.get('data') == 'tensor':
            # these GPU-path options act on uint8 batches only; the float batches here would skip them silently
            assert CONFIG.get('pad_mode', 'zeros') == 'zeros' and not any(
                CONFIG.get(key) for key in ('alternating_flip', 'plain_last', 'cutout', 'input_cl'))
            self.train, self.pad, self.transform = train, CONFIG.get('translate', 4), self.tensor_transform
            return
        from torchvision import transforms as T
        augment = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()] if train else []
        self.transform = T.Compose([T.ToPILImage(), *augment, T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])

    def tensor_transform(self, image):
        if not self.train:
            return tensor_crop_flip(image)
        # one random draw per image; the DataLoader seeds them in every worker
        top, left = random.randint(0, 2 * self.pad), random.randint(0, 2 * self.pad)
        return tensor_crop_flip(image, self.pad, top, left, random.random() < 0.5)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if self.fast:
            return self.images[index], int(self.labels[index])
        return self.transform(self.images[index]), int(self.labels[index])

    def __getitems__(self, indices):
        # The DataLoader calls this once per batch: one tensor index instead of one Python call per image.
        if not self.fast:
            return [self[index] for index in indices]
        index = torch.as_tensor(indices)
        # Python-int labels: default collate builds the label tensor about 2x faster than from 0-dim tensors.
        return list(zip(self.images[index].unbind(0), self.labels[index].tolist()))


class PlainCNN(nn.Module):
    """The baseline network: three stages of two 3x3 convs and a max pool, then average pooling and a linear layer."""

    def __init__(self, widths, channels_last=False):
        super().__init__()
        self.channels_last, layers, before = channels_last, [], 3
        for width in widths:
            for channels in (before, width):
                layers += [nn.Conv2d(channels, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
            layers.append(nn.MaxPool2d(2))
            before = width
        self.maps, self.linear = nn.Sequential(*layers), nn.Linear(before, 100)

    def forward(self, x):
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return self.linear(self.maps(x).mean((2, 3)))

class Residual(nn.Module):
    def __init__(self, body, act=None):
        super().__init__()
        self.body, self.act = body, act  # act: applied after the sum instead of at the end of the body

    def forward(self, x):
        body = self.body(x)
        if hasattr(self, 'gate'):  # SkipInit: a learned scalar on the branch, starting at 0 (the block starts as identity)
            body = body * self.gate
        return x + body if self.act is None else self.act(x + body)

class SqueezeExcite(nn.Module):
    """Channel attention (Hu et al. 2018): per image, a gate in (0, 1) for every channel computed from the channel
    means through a small bottleneck; the residual branch's output is multiplied by it before the skip sum."""

    def __init__(self, channels, reduction):
        super().__init__()
        self.down, self.up = nn.Linear(channels, channels // reduction), nn.Linear(channels // reduction, channels)

    def forward(self, x):
        gate = torch.sigmoid(self.up(nn.functional.gelu(self.down(x.mean((2, 3))))))
        return x * gate[:, :, None, None].to(x.dtype)

class ExtraMaps(nn.Module):
    """Appends `count` maps to the input, computed at every position from its channel vector v."""

    def __init__(self, channels, count, kind, norm, act):
        super().__init__()
        self.kind, self.norm, self.act = kind, norm, act
        if kind == 'rbf':  # width fixed: a learned width would take the conv filters' large step size
            self.centres = nn.Parameter(torch.randn(count, channels))
        else:
            self.proj = nn.Conv2d(channels, count, 1, bias=False)

    def forward(self, x):
        if self.kind == 'rbf':
            centres = nn.functional.normalize(self.centres, dim=1)[:, :, None, None]
            cos = nn.functional.conv2d(nn.functional.normalize(x.float(), dim=1), centres)
            new = self.norm(((cos.float() - 1) * 2).exp().to(x.dtype))
        else:
            new = self.act(self.norm(self.proj(x)))
        return torch.cat([x, new], 1)

class WindowMax(torch.autograd.Function):
    """Max over axes 2 and 4 (size 2 each) of a (N, H/2, 2, W/2, 2, C) view."""

    @staticmethod
    def forward(ctx, windows):
        out = windows.amax((2, 4), keepdim=True)
        ctx.save_for_backward(windows, out)
        return out

    @staticmethod
    def backward(ctx, grad):
        windows, out = ctx.saved_tensors
        return torch.where(windows == out, grad, 0)

class ViewMaxPool(nn.Module):
    """2x2 max pooling on a reshaped view of channels_last data."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        n, c, h, w = x.shape
        nhwc = x.permute(0, 2, 3, 1)[:, :h // 2 * 2, :w // 2 * 2]  # a view of the same memory when x is channels_last
        windows = nhwc.unflatten(2, (w // 2, 2)).unflatten(1, (h // 2, 2))
        out = windows.amax((2, 4), keepdim=True) if self.mode == 'amax' else WindowMax.apply(windows)
        return out.squeeze(4).squeeze(2).permute(0, 3, 1, 2)

class Abs(nn.Module):
    def forward(self, x):
        return x.abs()

class LeadingLinear(nn.Linear):
    """A linear layer on its first in_features inputs."""
    def forward(self, x):
        return super().forward(x[:, :self.in_features])

class CosineLinear(LeadingLinear):
    """Cosine classifier (cos_head s): each class scores by the cosine of the angle between its weight row and the
    features, so neither's length matters; the model's logit_scale is then the scale s."""
    def forward(self, x):
        x = x[:, :self.in_features]
        x = nn.functional.normalize(x.float() if x.dtype == torch.float16 else x, dim=1)
        return nn.functional.linear(x.to(self.weight.dtype), nn.functional.normalize(self.weight, dim=1))

class FastNet(nn.Module):
    """airbench-style net: 2x2 whitening stem, then three [conv, pool, BN, GELU, conv, BN, GELU] blocks."""

    def __init__(self, widths, depths, logit_scale, frozen_stem, channels_last=False, residual=False, stem_stride=1,
                 dropout=0.0, activation='gelu', strided=(), pairs=None, first_kernels=(3, 3, 3), global_pool='amax',
                 bn_momentum=0.4, unit_head=False, stem_patch=2, unpooled=(), pool_first=(), pool_impl='torch',
                 stem_keep=None, bn_scale=False, se=None, mid_extra=None, first_mid=None, pool_split=False,
                 stem_abs=False, stem_residual=False, stem_half=False, separable=(), tap=None, tap_detach=False,
                 tap_knn=False, res_nobn=(), avg_pool=(), late_pool=(), pool_ceil=(), extra_res=(), mlp_head=False,
                 tap_split=False, cos_head=False):
        super().__init__()
        self.channels_last, self.logit_scale, self.dropout = channels_last, logit_scale, dropout
        self.global_pool, self.bn_momentum, self.bn_scale = global_pool, bn_momentum, bn_scale
        # stem_keep: whiten only the strongest principal directions of a patch (PCA truncation); None keeps them
        # all.
        self.stem_dims = stem_keep or 3 * stem_patch ** 2
        # stem_stride 2 halves the resolution at once (16x16 instead of 31x31): about a quarter of the conv work.
        stem_out = (1 if stem_abs else 2) * self.stem_dims
        self.whiten = nn.Conv2d(3, stem_out, stem_patch, stride=stem_stride)
        nn.init.zeros_(self.whiten.bias)
        self.whiten.weight.requires_grad_(not frozen_stem)  # whitening filters are set once in fit_preprocessing
        if stem_residual:  # trainable correction added to the fixed filters; its own weight decay pulls it back to 0
            self.whiten_delta = nn.Parameter(torch.zeros_like(self.whiten.weight))
        assert not (stem_half and (stem_abs or stem_residual or not frozen_stem)), 'stem_half needs fixed +/- filters'
        self.stem_half = stem_half
        act = dict(gelu=nn.GELU, relu=nn.ReLU, silu=nn.SiLU, gelu_tanh=lambda: nn.GELU(approximate='tanh'))[activation]
        pool = (lambda: nn.MaxPool2d(2)) if pool_impl == 'torch' else (lambda: ViewMaxPool(pool_impl))
        layers, in_channels, self.block_ends = [Abs() if stem_abs else act()], stem_out, []  # features[:block_ends[i]] = everything through block i
        for block, (width, depth) in enumerate(zip(widths, depths)):
            late = None  # late_pool: this block's pool moves after its residual, which then runs on the 4x larger map
            if mid_extra and block == 2:  # [kind, count]: extra maps between blocks 2 and 3 (see ExtraMaps)
                layers.append(ExtraMaps(in_channels, mid_extra[1], mid_extra[0], self.norm(mid_extra[1]), act()))
                in_channels += mid_extra[1]
            if block in strided:  # stride-2 conv instead of conv + pooling: a quarter of this conv's work
                layers += [self.conv(in_channels, width, stride=2), self.norm(width), act()]
            elif block in pool_first:  # pool before the conv: the conv then runs on a quarter of the positions
                layers += [pool(), self.conv(in_channels, width, first_kernels[block]), self.norm(width), act()]
            elif block in unpooled:  # the map is already small enough here
                layers += [self.conv(in_channels, width, first_kernels[block]), self.norm(width), act()]
            else:  # first_mid[block] m: only m maps on the big map; a 1x1 conv widens them to `width` after the pool
                mid = first_mid[block] if first_mid and first_mid[block] else width
                # avg_pool: 2x2 mean instead of max. pool_ceil: keep the odd last row/column (7x7 -> 4x4, not 3x3)
                block_pool = nn.AvgPool2d(2) if block in avg_pool else \
                    nn.MaxPool2d(2, ceil_mode=True) if block in pool_ceil else pool()
                if block in late_pool:
                    late, block_pool = block_pool, None
                layers += [self.conv(in_channels, mid, first_kernels[block], separable=block in separable)]
                layers += [block_pool] if block_pool is not None else []
                layers += ([self.conv(mid, width, 1)] if mid != width else []) + [self.norm(width), act()]
            for _ in range(2 if block in extra_res else 1):  # extra_res: a second residual unit of the same shape
                later, channels = [], width
                # pairs[block] = [kernel, channels] of each later conv: 1x1 kernels and narrower middles cost far
                # less
                for kernel, out_channels in (pairs[block] if pairs else [[3, width]] * (depth - 1)):
                    if block in res_nobn:  # no BatchNorm after this conv; its own bias (starting at 0) takes the BN's shift
                        later += [self.conv(channels, out_channels, kernel, bias=True), act()]
                    else:
                        later += [self.conv(channels, out_channels, kernel, separable=block in separable),
                                  self.norm(out_channels), act()]
                    channels = out_channels
                if pairs:  # the block's pooled first-conv output is added before the last activation
                    body = later[:-1] + ([SqueezeExcite(channels, se)] if se else [])  # se: channel gate on the branch
                    layers += [Residual(nn.Sequential(*body), later[-1])] if later else []
                else:
                    layers += [Residual(nn.Sequential(*later))] if residual else later
            layers += [late] if late is not None else []
            in_channels = width
            self.block_ends.append(len(layers))
        self.features = nn.Sequential(*layers)
        # tap = block index, or a list of them: those blocks' pooled maps join the classifier (and so the kNN) input
        # in the order given, multi-scale tap_detach: no classifier gradient into the tapped block.
        self.taps = [] if tap is None else list(tap) if isinstance(tap, (list, tuple)) else [tap]
        self.tap_detach = tap_detach or tap_knn
        # tap_split (with tap_knn and 'maxmean'): after those columns come max - mean of the final maps, then of
        # each tapped block, for the kNN head only.
        self.tap_split = tap_split
        assert not tap_split or (tap_knn and global_pool == 'maxmean')
        if tap_knn or cos_head:  # same shape and initial draw either way; only how the weights are read differs
            columns = in_channels if tap_knn else in_channels + sum(widths[block] for block in self.taps)
            self.head = (CosineLinear if cos_head else LeadingLinear)(columns, 100, bias=False)
        else:
            self.head = nn.Linear(in_channels + sum(widths[block] for block in self.taps), 100, bias=False)
        if mlp_head:  # neck between the pooled features and the classifier (and kNN): Linear from identity, BN, act
            linear = nn.Linear(in_channels, in_channels, bias=False)
            nn.init.eye_(linear.weight)
            norm = nn.BatchNorm1d(in_channels, momentum=bn_momentum)
            norm.weight.requires_grad_(bn_scale)
            self.neck = nn.Sequential(linear, norm, act())
        if pool_split:  # second classifier on max - mean (how peaked each map is); starts at 0 = the plain model.
            # skip_init: no random draw, so the run's later random numbers stay those of the plain model
            self.head_diff = nn.utils.skip_init(nn.Linear, in_channels, 100, bias=False)
            nn.init.zeros_(self.head_diff.weight)
        if unit_head:  # Muon recipe: classifier weights start at unit spread; logit_scale is then 1 / width
            self.head.weight.data.div_(self.head.weight.data.std())

    @staticmethod
    def conv(in_channels, out_channels, kernel=3, stride=1, separable=False, bias=False):
        if separable and kernel == 3 and stride == 1:  # depthwise 3x3 then pointwise 1x1 (MobileNet), nothing between
            depth = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
            nn.init.dirac_(depth.weight.data, groups=in_channels)  # identity per channel, like the partial Dirac below
            return nn.Sequential(depth, FastNet.conv(in_channels, out_channels, 1))
        padding = 0 if stride > 1 else kernel // 2 if kernel % 2 else 'same'  # 'same' pads an even kernel unevenly
        layer = nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=padding, bias=bias)
        nn.init.dirac_(layer.weight.data[:in_channels])  # the first filters start as identity (partial Dirac init)
        if bias:
            nn.init.zeros_(layer.bias)
        return layer

    def norm(self, channels):
        layer = nn.BatchNorm2d(channels, momentum=self.bn_momentum)  # few steps in total, so running statistics must move fast
        layer.weight.requires_grad_(self.bn_scale)  # by default the scale stays 1 and only the bias is trained
        return layer

    def forward(self, x):
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        delta = getattr(self, 'whiten_delta', None)
        if self.stem_half:  # filters k and k + half are negatives: convolve with half of them, negate for the rest
            half = self.whiten.out_channels // 2
            z = nn.functional.conv2d(x, self.whiten.weight[:half], None, self.whiten.stride)
            x = torch.cat([z, -z], 1) + self.whiten.bias.view(1, -1, 1, 1)
        else:
            x = self.whiten(x) if delta is None else nn.functional.conv2d(
                x, self.whiten.weight + delta, self.whiten.bias, self.whiten.stride)
        aux = getattr(self, 'aux_head', None)
        if aux is not None and self.training:  # auxiliary classifier on block 2's output (GoogLeNet), training only
            x = self.features[:self.block_ends[1]](x)
            flat = x.flatten(2)
            self.aux_logits = aux(flat.max(2).values + flat.mean(2)) * self.logit_scale
            x = self.features[self.block_ends[1]:](x)
        elif self.taps:
            pooled, peaks, start = {}, {}, 0
            for block in sorted(self.taps):  # one pass through the blocks, pooling each tapped block's maps on the way
                x = self.features[start:self.block_ends[block]](x)
                start = self.block_ends[block]
                flat = (x.detach() if self.tap_detach else x).flatten(2)
                pooled[block] = flat.max(2).values + flat.mean(2)  # max + mean over positions, as the final maps under 'maxmean'
                if self.tap_split:
                    peaks[block] = flat.max(2).values - flat.mean(2)
            x = self.features[start:](x)
            early = torch.cat([pooled[block] for block in self.taps], 1)
        else:
            x = self.features(x)
        if self.global_pool == 'amax':
            x = x.amax((2, 3))
        else:  # 'max': the same value through another operator; 'maxmean': plus the mean over positions
            flat = x.flatten(2)
            top, mean = flat.max(2).values, flat.mean(2) if self.global_pool == 'maxmean' else 0
            x = top + mean
        if self.taps:
            x = torch.cat([x, early.to(x.dtype)], 1)
        if self.tap_split:
            x = torch.cat([x, (top - mean).detach(), *(peaks[block].to(x.dtype) for block in self.taps)], 1)
        neck = getattr(self, 'neck', None)
        if neck is not None:
            x = neck(x)
        if self.dropout:  # randomly silence classifier inputs during training
            x = nn.functional.dropout(x, self.dropout, self.training)
        logits = self.head(x) * self.logit_scale
        if hasattr(self, 'head_diff'):  # pool_split (with 'max'/'maxmean'); the kNN head keeps the 512-d sum x
            logits = logits + self.head_diff(top - mean) * self.logit_scale
        extra = getattr(self, 'extra_head', None)  # classical-ML head fitted on the features after training (fit_head)
        if extra is None or self.training:
            return logits
        return extra(x) if self.extra_replace else logits + extra(x)

# --- airbench94 port (arch='airbench94'): the public MIT entry KellerJordan/cifar10-airbench, legacy/airbench94.py,
# moved into this file's functions for CIFAR-100.

class AirbenchBatchNorm(nn.BatchNorm2d):
    # Original: scale frozen at 1, only the bias trains; eps 1e-12; PyTorch momentum = 1 - airbench momentum.
    def __init__(self, channels, momentum):
        super().__init__(channels, eps=1e-12, momentum=1 - momentum)
        self.weight.requires_grad = False

class AirbenchConvGroup(nn.Module):
    def __init__(self, channels_in, channels_out, bn_momentum):
        super().__init__()
        self.conv1 = nn.Conv2d(channels_in, channels_out, 3, padding='same', bias=False)
        self.pool = nn.MaxPool2d(2)
        self.norm1 = AirbenchBatchNorm(channels_out, bn_momentum)
        self.conv2 = nn.Conv2d(channels_out, channels_out, 3, padding='same', bias=False)
        self.norm2 = AirbenchBatchNorm(channels_out, bn_momentum)
        self.activ = nn.GELU()
        for conv in (self.conv1, self.conv2):  # original Conv.reset_parameters: partial Dirac (identity) init
            nn.init.dirac_(conv.weight.data[:conv.weight.size(1)])

    def forward(self, x):
        x = self.activ(self.norm1(self.pool(self.conv1(x))))
        return self.activ(self.norm2(self.conv2(x)))

class Airbench94Net(nn.Module):
    """2x2 whitening stem (24 ch, frozen weight, trainable bias) + GELU, three ConvGroups, MaxPool(3), Linear x 1/9."""

    def __init__(self, widths=(64, 256, 256), bn_momentum=0.6, scaling_factor=1 / 9, channels_last=False):
        super().__init__()
        self.channels_last, self.logit_scale = channels_last, scaling_factor
        self.whiten = nn.Conv2d(3, 24, 2, padding=0, bias=True)  # patch whitening, set in fit_preprocessing
        nn.init.zeros_(self.whiten.bias)
        self.whiten.weight.requires_grad = False
        self.whiten_act = nn.GELU()
        self.block1 = AirbenchConvGroup(24, widths[0], bn_momentum)
        self.block2 = AirbenchConvGroup(widths[0], widths[1], bn_momentum)
        self.block3 = AirbenchConvGroup(widths[1], widths[2], bn_momentum)
        self.pool = nn.MaxPool2d(3)
        self.head = nn.Linear(widths[2], 100, bias=False)

    def pooled(self, x):  # features fed to the classifier, for a kNN head if ever wanted (unused by default)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        x = self.block3(self.block2(self.block1(self.whiten_act(self.whiten(x)))))
        return self.pool(x).flatten(1)

    def forward(self, x):
        return self.head(self.pooled(x)) * self.logit_scale


def make_model(config):
    # Only random initialization or compilation here.
    torch.backends.cudnn.deterministic = bool(config.get('deterministic', False))
    channels_last = bool(config.get('channels_last', False))
    if config.get('arch') == 'airbench94':
        model = Airbench94Net(tuple(config.get('widths', (64, 256, 256))), config.get('bn_momentum', 0.6),
                              config.get('logit_scale', 1 / 9), channels_last)
        return model.to(memory_format=torch.channels_last) if channels_last else model
    if config.get('model', 'simple') == 'fast':
        model = FastNet(config['widths'], config.get('depths', [2, 2, 2]), config.get('cos_head') or config['logit_scale'],
                        bool(config.get('whiten', False)) and not config.get('whiten_trainable', False),
                        channels_last, bool(config.get('residual', False)), config.get('stem_stride', 1),
                        config.get('dropout', 0.0), config.get('activation', 'gelu'), config.get('stride_blocks', ()),
                        config.get('pairs'), config.get('first_kernels', (3, 3, 3)), config.get('global_pool', 'amax'),
                        config.get('bn_momentum', 0.4), bool(config.get('unit_head', False)),
                        config.get('stem_patch', 2), config.get('unpooled', ()), config.get('pool_first', ()),
                        config.get('pool_impl', 'torch'), config.get('whiten_keep'), bool(config.get('bn_scale', False)),
                        config.get('se'), config.get('mid_extra'), config.get('first_mid'), bool(config.get('pool_split')),
                        stem_abs=bool(config.get('whiten_abs')), stem_residual=bool(config.get('whiten_residual')),
                        stem_half=bool(config.get('whiten_half')), separable=tuple(config.get('separable', ())),
                        tap=config.get('ms_tap'), tap_detach=bool(config.get('ms_detach')),
                        tap_knn=bool(config.get('ms_knn_only')), tap_split=bool(config.get('ms_split')),
                        res_nobn=tuple(config.get('res_nobn', ())), avg_pool=tuple(config.get('avg_pool', ())),
                        late_pool=tuple(config.get('late_pool', ())), pool_ceil=tuple(config.get('pool_ceil', ())),
                        extra_res=tuple(config.get('extra_res', ())), mlp_head=bool(config.get('mlp_head')),
                        cos_head=bool(config.get('cos_head')))
        for m in model.features.modules():
            if isinstance(m, nn.BatchNorm2d) and 'bn_eps' in config:
                m.eps = config['bn_eps']
            if isinstance(m, nn.Conv2d) and not config.get('dirac', True):  # plain random init, no identity filters
                m.reset_parameters()
            if isinstance(m, Residual) and config.get('skip_init'):
                m.gate = nn.Parameter(torch.zeros(()))
            if isinstance(m, Residual) and config.get('inner_pad'):  # 3x3 convs on the small maps: mirror, not zero, borders
                for conv in m.body.modules():
                    if isinstance(conv, nn.Conv2d) and conv.kernel_size == (3, 3):
                        conv.padding_mode = config['inner_pad']
        if config.get('aux_weight'):
            model.aux_head = nn.Linear(config['widths'][1], 100, bias=False)
    else:
        model = PlainCNN(config['widths'], channels_last)
    model = model.to(memory_format=torch.channels_last) if channels_last else model
    if config.get('compile', False):
        torch._dynamo.config.suppress_errors = True  # a failed compilation falls back to the plain model
        # compile='dynamic': one compiled graph for every image size, so resolution stages need no recompilation
        model = torch.compile(model, dynamic=True if config['compile'] == 'dynamic' else None)
    return model


def random_crop_flip(images, pad=4, flip=None, mode='zeros'):
    """GPU version of RandomCrop(32, padding=4) + RandomHorizontalFlip for a uint8 NHWC batch."""
    batch, height, width, _ = images.shape
    device = images.device
    padded = nn.functional.pad(images, (0, 0, pad, pad, pad, pad))  # zero-pad H and W, like the baseline
    top = torch.randint(0, 2 * pad + 1, (batch, 1, 1), device=device)
    left = torch.randint(0, 2 * pad + 1, (batch, 1, 1), device=device)
    rows = top + torch.arange(height, device=device).view(1, height, 1)
    cols = torch.arange(width, device=device).view(1, 1, width)
    if flip is None:
        flip = torch.rand(batch, 1, 1, device=device) < 0.5
    random_crop_flip.last_flip = flip  # read by head_keep_views (sweep only)
    cols = left + torch.where(flip, width - 1 - cols, cols)  # reversed column order = horizontal flip
    if mode == 'reflect':  # index the original directly: -k -> k, last + k -> last - k
        rows = height - 1 - (height - 1 - (rows - pad).abs()).abs()
        cols = width - 1 - (width - 1 - (cols - pad).abs()).abs()
        return images[torch.arange(batch, device=device).view(batch, 1, 1), rows, cols]
    return padded[torch.arange(batch, device=device).view(batch, 1, 1), rows, cols]

def cutout(images, size):
    """Zero one random size x size square in every image of a float NCHW batch (zero is mid-grey here)."""
    batch, _, height, width = images.shape
    device = images.device
    top = torch.randint(0, height - size + 1, (batch, 1, 1), device=device)
    left = torch.randint(0, width - size + 1, (batch, 1, 1), device=device)
    rows = torch.arange(height, device=device).view(1, height, 1)
    cols = torch.arange(width, device=device).view(1, 1, width)
    keep = (rows < top) | (rows >= top + size) | (cols < left) | (cols >= left + size)
    return images * keep.unsqueeze(1)

def to_model_input(images, keep_layout=False):
    # uint8 NHWC -> float32 NCHW in [-1, 1], the same scaling as Normalize(0.5, 0.5).
    images = images.permute(0, 3, 1, 2)
    return (images if keep_layout else images.contiguous()).float().div_(127.5).sub_(1.0)

def lr_scale(progress, warm=0.23, drop=0.93, start=0.2, rex=False):
    """LR multiplier at a given fraction of training: start -> 1.0 over the first `warm`, then linear down to 1 -
    drop."""
    if progress < warm:
        return start + (1 - start) * progress / warm
    if rex:
        done = (progress - warm) / (1 - warm)
        return 1.0 - drop * (1 - (1 - done) / (1 - done / 2))
    return 1.0 - drop * (progress - warm) / (1 - warm)

def planned_steps(config, per_epoch):
    """Training steps of the whole run."""
    select = config.get('select')
    picked = max(0, config['epochs'] - 1 - select[1]) if select else 0
    return (config['epochs'] - picked) * per_epoch + (int(picked * per_epoch * select[0] + 1e-9) if picked else 0)

def orthogonalize(matrix, dtype, steps=3):
    """Newton-Schulz iteration from Muon (K. Jordan): push every singular value of the matrix towards 1 while
    keeping its singular vectors, without computing an SVD."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = (matrix / (matrix.norm() + 1e-7)).to(dtype)  # largest singular value <= 1, so the iteration is stable
    tall = x.shape[0] > x.shape[1]
    x = x.T if tall else x
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return (x.T if tall else x).to(matrix.dtype)

class MuonSGD(torch.optim.Optimizer):
    """Nesterov SGD, except for groups marked muon=True (conv filters)."""

    def __init__(self, groups, dtype):
        super().__init__(groups, dict(lr=0.0, momentum=0.0, weight_decay=0.0, muon=False))
        self.dtype = dtype

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if not group['muon'] and group['weight_decay']:
                    gradient = gradient.add(parameter, alpha=group['weight_decay'])
                state = self.state[parameter]
                if 'momentum' not in state:
                    state['momentum'] = torch.zeros_like(parameter)
                state['momentum'].mul_(group['momentum']).add_(gradient)
                update = gradient.add(state['momentum'], alpha=group['momentum'])  # Nesterov look-ahead
                if group['muon']:
                    parameter.mul_(len(parameter) ** 0.5 / parameter.norm())
                    update = orthogonalize(update.reshape(len(parameter), -1), self.dtype).view_as(parameter)
                parameter.add_(update, alpha=-group['lr'])

def color_jitter(images, brightness, contrast):
    """Per image: add a random brightness shift, then multiply by a random contrast factor."""
    shape = (len(images), 1, 1, 1)
    shift = (torch.rand(shape, device=images.device) * 2 - 1) * brightness
    scale = (torch.rand(shape, device=images.device) * 2 - 1) * contrast
    return (images + shift) * (scale + 1)

def make_optimizer(model, config):
    if config.get('arch') == 'airbench94':
        # Original decoupling: kilostep_scale = 1024 * (1 + 1/(1-momentum)); lr = lr_base / kilostep_scale, wd =
        # wd_base * batch / kilostep_scale, lr_biases = lr * bias_scaler.
        momentum = config.get('momentum', 0.85)
        batch = config['batch_size']
        kilostep_scale = 1024 * (1 + 1 / (1 - momentum))
        lr = config.get('learning_rate', 11.5) / kilostep_scale * batch
        wd = config.get('weight_decay', 0.0153) * batch / kilostep_scale  # decay per step, the same as the original's
        lr_biases = lr * config.get('bias_scaler', 64.0)
        norm_biases = [p for name, p in model.named_parameters() if 'norm' in name and p.requires_grad]
        others = [p for name, p in model.named_parameters() if 'norm' not in name and p.requires_grad]
        # weight_decay stored as wd/lr so that lr * weight_decay = wd for both groups (the original's decoupling)
        groups = [dict(params=norm_biases, lr=lr_biases, weight_decay=wd / lr_biases),
                  dict(params=others, lr=lr, weight_decay=wd / lr)]
        optimizer = torch.optim.SGD(groups, momentum=momentum, nesterov=True)
        for group in groups:
            group['peak_lr'] = group['lr']  # the per-step schedule multiplies this
        optimizer.steps_done = 0
        return optimizer, None
    if config.get('schedule', 'cosine_epoch') == 'cosine_epoch':  # the baseline's recipe
        optimizer = torch.optim.SGD(model.parameters(), lr=config['learning_rate'],
                                    momentum=0.9, nesterov=True, weight_decay=config['weight_decay'])
        return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    # Per-step schedule: train_one_epoch sets the LR from optimizer.steps_done, so no scheduler object.
    lr, decay, boost = config['learning_rate'], config['weight_decay'], config.get('bias_lr_scale', 1.0)
    norm_biases = [m.bias for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if config.get('res_nobn'):  # conv biases standing in for a removed BN's shift train like the BN biases they replace
        norm_biases += [m.bias for m in model.features.modules() if isinstance(m, nn.Conv2d) and m.bias is not None]
    norm_scales = [m.weight for m in model.modules()
                   if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) and m.weight.requires_grad]
    skip = {id(p) for p in norm_biases + norm_scales}
    others = [p for p in model.parameters() if p.requires_grad and id(p) not in skip]
    # BN biases get a larger LR; their decay is divided by the same factor so lr * decay stays unchanged.
    groups = [dict(params=norm_biases, lr=lr * boost, weight_decay=decay / boost),
              dict(params=others, lr=lr, weight_decay=decay)]
    delta = getattr(model, 'whiten_delta', None)
    if delta is not None:  # whiten_residual = decay multiplier: the L2 pull of the correction back to the PCA filters
        groups[1]['params'] = [p for p in others if p is not delta]
        groups.append(dict(params=[delta], lr=lr, weight_decay=decay * config['whiten_residual']))
    if norm_scales:  # trainable BN scales (bn_scale): no decay, which would pull them towards zero
        groups.append(dict(params=norm_scales, lr=lr, weight_decay=0.0))
    if config.get('head_lr_scale'):  # the classifier has no BatchNorm after it, so its own step size matters
        head = {id(p) for p in model.head.parameters()}
        groups[1]['params'] = [p for p in others if id(p) not in head]
        groups.append(dict(params=list(model.head.parameters()), lr=lr * config['head_lr_scale'], weight_decay=decay))
    if config.get('cos_head') and not config.get('cos_decay'):  # the cosine head ignores its weights' length: decay
        # only shrinks them, which enlarges every later step's turn of their direction (as for a conv before a BN,
        # where length growth and decay settle at a balance).
        head = {id(p) for p in model.head.parameters()}
        groups[1]['params'] = [p for p in groups[1]['params'] if id(p) not in head]
        groups.append(dict(params=list(model.head.parameters()), lr=lr, weight_decay=0.0))
    anneal = config.get('freeze_anneal')  # [blocks, start, end]: own groups for the first blocks (see train_one_epoch)
    if anneal:
        early = {id(p) for p in model.features[:([0] + model.block_ends)[anneal[0]]].parameters()}
        groups = [dict(group, params=[p for p in group['params'] if (id(p) in early) == annealed], anneal=annealed)
                  for annealed in (False, True) for group in groups]
        groups = [group for group in groups if group['params']]
    if config.get('optimizer') == 'muon':  # conv filters take Muon steps; biases and the classifier stay on SGD
        groups[0]['params'] = norm_biases + [model.whiten.bias]
        groups[1]['params'] = [p for p in others if p.ndim != 4 and p is not model.whiten.bias]
        groups = [dict(group, momentum=config['momentum']) for group in groups]
        groups.append(dict(params=[p for p in others if p.ndim == 4], lr=config.get('muon_lr', 0.24),
                           momentum=config.get('muon_momentum', 0.6), muon=True))
        optimizer = MuonSGD(groups, torch.float16 if config['amp'] else torch.float32)
    else:
        optimizer = torch.optim.SGD(groups, momentum=config['momentum'], nesterov=config.get('nesterov', True),
                                    fused=config.get('fused'))
    # grad_scaling='static': the loss is multiplied by a fixed factor before backward, like GradScaler does, so
    # small fp16 gradients do not vanish.
    optimizer.loss_scale = float(config.get('loss_scale', 65536.0)) if config.get('grad_scaling') == 'static' else 1.0
    for group in optimizer.param_groups:
        group['peak_lr'] = group['lr']
        if not group.get('muon'):  # a Muon step ignores the gradient's size
            group['peak_lr'] /= optimizer.loss_scale
            group['weight_decay'] *= optimizer.loss_scale
    optimizer.steps_done = 0
    return optimizer, None

def airbench_whiten(model, train_images, config):
    """Original init_whitening_conv: fill the 24-channel 2x2 stem with the whitening filters of 5000 training
    images."""
    # The training split is sorted by class: a stride of 9 makes the 5000 images cover all 100 (CIFAR-10's [:5000]
    # did).
    images = to_model_input(torch.from_numpy(
        train_images[::config.get('whiten_stride', 1)][:config.get('whiten_count', 5000)]))  # uint8 NHWC -> NCHW in [-1, 1]
    patches = images.unfold(2, 2, 1).unfold(3, 2, 1).transpose(1, 3).reshape(-1, 3, 2, 2).float()
    flat = patches.reshape(len(patches), -1)
    eigenvalues, eigenvectors = torch.linalg.eigh((flat.T @ flat / len(flat)), UPLO='U')
    eigenvalues = eigenvalues.flip(0)  # eigh sorts ascending; the original uses the descending order
    eigenvectors = eigenvectors.T.reshape(12, 3, 2, 2).flip(0)
    scaled = eigenvectors / (eigenvalues.view(-1, 1, 1, 1) + config.get('whiten_eps', 5e-4)).sqrt()
    model.whiten.weight.data.copy_(torch.cat([scaled, -scaled]).to(model.whiten.weight.dtype))

def fit_preprocessing(model, train_images, train_labels, config):
    """Data-dependent initialization (timed): make the stem PCA-whiten 2x2 patches of the training images."""
    if config.get('arch') == 'airbench94':
        airbench_whiten(model, train_images, config)
        train_one_epoch.airbench_step = 0  # counts steps across epochs, for the LR and Lookahead schedules
        train_one_epoch.airbench_slow = None  # the Lookahead slow copy, built on the first step
        return
    if not config.get('whiten', False):
        return
    # The training split is sorted by class: [:5000] is classes 0-10 only, a stride of 9 covers all 100.
    images = to_model_input(torch.from_numpy(
        train_images[::config.get('whiten_stride', 1)][:config.get('whiten_count', 5000)]))  # stays on the CPU: no un-warmed GPU solver
    step = config.get('stem_stride', 1)  # whiten exactly the patches the stem will see
    size = model.whiten.kernel_size[0]
    patches = images.unfold(2, size, step).unfold(3, size, step).permute(0, 2, 3, 1, 4, 5).reshape(-1, 3 * size * size)
    # whiten_center: covariance of mean-removed patches (the default is the uncentred second moment X^T X / N)
    mean = patches.mean(0) if config.get('whiten_center') else None
    moment = patches - mean if mean is not None else patches
    eigenvalues, eigenvectors = torch.linalg.eigh((moment.T @ moment / len(moment)).double())
    # whiten_eps: floor added to every eigenvalue, relative to their mean; it limits how much weak directions are
    # amplified.
    floor = config.get('whiten_eps', 5e-4) * eigenvalues.mean()
    keep = model.stem_dims  # eigh sorts ascending: the strongest directions are the last columns
    # whiten_select (when keep < all): 'top' = the largest eigenvalues; 'bottom' = the smallest; 'mix' = half the
    # largest, half the smallest; 'uniform' = evenly spaced over the spectrum.
    total, select = len(eigenvalues), config.get('whiten_select', 'top')
    index = (torch.arange(total - keep, total) if select == 'top' else torch.arange(keep) if select == 'bottom' else
             torch.cat([torch.arange(keep - keep // 2), torch.arange(total - keep // 2, total)]) if select == 'mix' else
             torch.linspace(0, total - 1, keep).round().long())
    assert len(index.unique()) == keep, 'whitening directions repeat'
    eigenvalues, eigenvectors = eigenvalues[index], eigenvectors[:, index]
    # Column i divided by sqrt(eigenvalue i) maps patches to unit variance along that principal direction.
    power = config.get('whiten_power', 0.5)
    # whiten_floor 'hard': max(eigenvalue, floor) changes only the directions below the floor; the default adds it
    # to all
    damped = eigenvalues.clamp(min=floor) if config.get('whiten_floor') == 'hard' else eigenvalues + floor
    filters = eigenvectors / damped.sqrt() if power == 0.5 else eigenvectors * damped ** -power
    filters = filters * config.get('whiten_scale', 1.0)
    if config.get('whiten_zca'):  # rotate back to pixel space: each filter becomes a local, centred pattern (ZCA)
        assert keep == len(patches[0]), 'ZCA needs every direction'
        filters = filters @ eigenvectors.T
    # bias -W mean: the stem then sees (patch - mean). whiten_center 'cov' centres only the covariance, bias stays
    # 0.
    shift = -(filters.T @ mean.double()) if mean is not None and config['whiten_center'] != 'cov' else None
    filters = filters.T.reshape(-1, 3, size, size).float()
    signed = model.whiten.out_channels > len(filters)  # both signs of each filter, unless the stem uses |x|
    model.whiten.weight.data.copy_(torch.cat([filters, -filters]) if signed else filters)
    if shift is not None:
        model.whiten.bias.data.copy_((torch.cat([shift, -shift]) if signed else shift).float())
    if config.get('pca_block1'):
        # The same idea one layer deeper: start the random filters of block 1's first conv (the ones after its
        # identity part) as the strongest principal directions of its own input, 3x3 patches of the whitened map.
        conv = model.features[1]
        stem = nn.functional.gelu(nn.functional.conv2d(images[:50], model.whiten.weight.cpu(), model.whiten.bias.cpu()))
        patches = nn.functional.unfold(stem, conv.kernel_size, padding=conv.padding).transpose(1, 2).reshape(-1, conv.weight[0].numel())
        _, directions = torch.linalg.eigh((patches.T @ patches / len(patches)).double())
        free = conv.out_channels - conv.in_channels if config['pca_block1'] == 'free' else conv.out_channels
        conv.weight.data[-free:] = directions[:, -free:].T.reshape(free, *conv.weight.shape[1:]).float().to(conv.weight.device)

def lookahead_step(model, slow, decay):
    """Lookahead: move the slow copy toward the model's weights, then restart the model from the slow copy."""
    for name, value in model.state_dict().items():  # values share storage with the model
        if value.is_floating_point():
            slow[name].lerp_(value, 1 - decay)
            value.copy_(slow[name])

def airbench_augment(images, translate):
    """Original aug: reflect-pad by `translate`, then one random crop and random horizontal flip per image, from the
    uint8 NHWC batch the loader yields."""
    images = to_model_input(images)  # uint8 NHWC -> float32 NCHW in [-1, 1]
    padded = nn.functional.pad(images, (translate,) * 4, mode='reflect')
    batch, _, height, width = images.shape
    top = torch.randint(0, 2 * translate + 1, (batch, 1, 1), device=images.device)
    left = torch.randint(0, 2 * translate + 1, (batch, 1, 1), device=images.device)
    rows = top + torch.arange(height, device=images.device).view(1, height, 1)
    cols = left + torch.arange(width, device=images.device).view(1, 1, width)
    flip = torch.rand(batch, 1, 1, device=images.device) < 0.5
    cols = torch.where(flip, left + width - 1 - torch.arange(width, device=images.device).view(1, 1, width), cols)
    rows, cols = rows.unsqueeze(1), cols.unsqueeze(1)  # broadcast over the channel axis
    batch_idx = torch.arange(batch, device=images.device).view(batch, 1, 1, 1)
    chan_idx = torch.arange(3, device=images.device).view(1, 3, 1, 1)
    return padded[batch_idx, chan_idx, rows, cols]

def airbench_train_epoch(model, loader, optimizer, scaler, config):
    model.train()
    epochs, translate = config['epochs'], config.get('translate', 2)
    total_steps = len(loader) * int(epochs)  # epochs is an integer for the airbench run
    smoothing = config.get('label_smoothing', 0.2)
    every, bias_epochs = config.get('la_every', 5), config.get('whiten_bias_epochs', 3)
    epoch = optimizer.steps_done // len(loader)
    model.whiten.bias.requires_grad = epoch < bias_epochs  # original: train the stem bias for the first few epochs
    if train_one_epoch.airbench_slow is None:  # Lookahead slow copy; built once, kept across epochs on the function
        train_one_epoch.airbench_slow = {name: value.clone() for name, value in model.state_dict().items()}
    warmup = int(total_steps * 0.23)
    for images, labels in loader:
        images = airbench_augment(images.to(DEVICE, non_blocking=True), translate)
        labels = labels.to(DEVICE, non_blocking=True)
        step = optimizer.steps_done
        frac = step / warmup if step < warmup else (step - warmup) / (total_steps - warmup)
        scale = (0.2 + 0.8 * frac) if step < warmup else (1.0 - 0.93 * frac)  # 0.2 -> 1.0 over 23%, down to 0.07
        for group in optimizer.param_groups:
            group['lr'] = group['peak_lr'] * scale
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
            logits = model(images)
        loss = nn.functional.cross_entropy(logits.float(), labels, label_smoothing=smoothing)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.steps_done += 1
        if optimizer.steps_done % every == 0 or optimizer.steps_done == total_steps:
            # Lookahead: pull the slow copy toward the model (grows as (step/total)^3 x 0.95^5), then restart from
            # it; decay 1.0 on the last step so the model ends exactly on the slow average.
            decay = 1.0 if optimizer.steps_done == total_steps else 0.95 ** every * (optimizer.steps_done / total_steps) ** 3
            lookahead_step(model, train_one_epoch.airbench_slow, decay)
        if optimizer.steps_done >= total_steps:
            break
    return loss.detach()

def image_key(images):
    """One integer per uint8 image that tells the training images apart: a fixed random projection of its pixels."""
    weights = torch.randint(-2 ** 62, 2 ** 62, (images[0].numel(),), generator=torch.Generator().manual_seed(0))
    return (images.flatten(1).long() * weights.to(images.device)).sum(1)

def select_batches(loader, optimizer, share, easy=0.0):
    """Training batches under 'select' (loss-based example selection, as InfoBatch and the speedrun entry "Team
    Anything" do): of each loader batch only `share` is kept, the images with the highest loss when last trained
    on, `easy` of that number drawn at random from the others instead."""
    held = getattr(optimizer, 'select_held', [])
    for images, labels in loader:
        images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        slot = torch.searchsorted(optimizer.select_keys, image_key(images)).clamp(max=len(optimizer.select_keys) - 1)
        count = round(share * len(images))
        assert count == share * len(images), 'planned_steps counts on share x batch size being whole'
        spare = round(easy * count)
        order = optimizer.select_loss[slot].argsort(descending=True)  # fixed sizes throughout: no GPU sync
        rest = order[count - spare:]
        pick = torch.cat([order[:count - spare], rest[torch.randperm(len(rest), device=rest.device)[:spare]]])
        held.append((images[pick], labels[pick], slot[pick]))
        if sum(len(part[0]) for part in held) >= len(images):
            joined = [torch.cat(parts) for parts in zip(*held)]
            held = [tuple(part[len(images):] for part in joined)]
            yield tuple(part[:len(images)] for part in joined)
    optimizer.select_held = held

def train_one_epoch(model, loader, optimizer, scaler, config):
    if config.get('arch') == 'airbench94':
        return airbench_train_epoch(model, loader, optimizer, scaler, config)
    model.train()
    stepwise = hasattr(optimizer, 'steps_done')
    total_steps = planned_steps(config, len(loader))
    # select [share, first(, easy)]: from epoch `first` on, train on the hardest `share` of every batch.
    select = config.get('select') if stepwise else None
    epoch = getattr(optimizer, 'epochs_done', 0)
    selecting = bool(select) and select[1] <= epoch < config['epochs'] - 1
    recording = bool(select) and select[1] - 1 <= epoch < config['epochs'] - 1
    first_losses = []  # (key, loss) of every batch of the last whole epoch before selection starts
    smoothing, translate = config.get('label_smoothing', 0.0), config.get('translate', 4)
    mixup = config.get('mixup', 0.0)
    lookahead = stepwise and bool(config.get('lookahead', False))
    if lookahead and not hasattr(optimizer, 'slow'):
        optimizer.slow = {name: value.clone() for name, value in model.state_dict().items()}
    # ema_decay: per-step decay of an exponential moving average of all float state.
    ema = config.get('ema_decay') if stepwise else None
    if ema and not hasattr(optimizer, 'ema'):
        optimizer.ema = {name: value.clone() for name, value in model.state_dict().items() if value.is_floating_point()}
    prefetch, scaling = bool(config.get('prefetch', False)), config.get('grad_scaling', True) is True
    low = config.get('low_res') if stepwise else None  # [size, share] or a list of them: smaller images early on
    low = [low] if low and not isinstance(low[0], list) else low
    # [blocks, share]: after this share of all steps, stop training the stem bias and the first `blocks` blocks.
    freeze = config.get('freeze_early') if stepwise else None
    freeze = [freeze] if freeze and not isinstance(freeze[0], list) else freeze or []  # one stage or several
    # freeze_anneal [blocks, start, end]: those blocks' LR falls linearly to 0 between start and end (they settle at
    # a low-noise point), then they freeze and backward stops before them (FreezeOut).
    anneal = config.get('freeze_anneal') if stepwise else None
    freeze = freeze + [[anneal[0], anneal[2]]] if anneal else freeze
    # head_fit: after the last step, fit a classical-ML head on the pooled features of the training images, taken
    # from the last epoch's own forward passes ('free'), from one extra plain pass (head_pass='plain'), or both
    # ('both': the augmented views of the last epoch join the plain bank at no extra forward pass).
    last_epoch = stepwise and optimizer.steps_done + len(loader) == total_steps
    collect = bool(config.get('head_fit')) and last_epoch and config.get('head_pass', 'free') in ('free', 'both')
    store, store_labels = [], []
    # head_keep_views (sweep only): keep the last epoch's raw batches and which images it mirrored, so head_eval can
    # pair each image's augmented feature with a plain pass in a chosen direction.
    keep_views, raw_views, raw_flips = collect and bool(config.get('head_keep_views')), [], []
    hook = model.head.register_forward_hook(lambda m, inputs, out: store.append(inputs[0].detach())) if collect else None
    ols = config.get('ols') if stepwise else None  # weight of the soft-target loss; the first epoch has none yet
    if ols:
        optimizer.ols_targets = getattr(optimizer, 'ols_targets', None)
        optimizer.ols_sum = torch.zeros(100, 100, device=DEVICE)
        optimizer.ols_count = torch.zeros(100, device=DEVICE)
    loss = torch.zeros((), device=DEVICE)  # returned only by an epoch without a step (tiny data under 'select')
    batches = iter(select_batches(loader, optimizer, select[0], *select[2:]) if selecting else loader)
    batch = next(batches, None)
    while batch is not None:
        images, labels, *slot = batch  # slot: under 'select', each image's row in the table of last-seen losses
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        if recording and not selecting:
            key = image_key(images)  # of the raw image, before augmentation
        if collect:
            store_labels.append(labels)
        if keep_views:
            raw_views.append(images)
        if images.dtype == torch.uint8:  # fast data path: augment and normalize on the GPU
            flip = None
            if config.get('alternating_flip'):  # mirror each image in every other epoch instead of at random
                parity = images.view(len(images), -1).sum(1, dtype=torch.int64)  # a fixed bit per image
                flip = ((parity + optimizer.steps_done // len(loader)) % 2 == 1).view(-1, 1, 1)
            if not (last_epoch and config.get('plain_last')):  # plain_last: the last epoch sees images as tested
                images = random_crop_flip(images, translate, flip, config.get('pad_mode', 'zeros'))
                if keep_views:
                    raw_flips.append(random_crop_flip.last_flip.flatten())
            images = to_model_input(images, config.get('input_cl', False))
            if config.get('cutout', 0):
                images = cutout(images, config['cutout'])
        # low_res stages [size, share], in order: the first one whose share of all steps is not over yet applies
        size = next((s for s, share in low if optimizer.steps_done < share * total_steps), 32) if low else 32
        if size < 32:  # early steps on smaller images cost less GPU time
            if config.get('low_res_crop', False):  # a random window at full resolution
                top, left = torch.randint(0, images.shape[-1] - size + 1, (2,)).tolist()
                images = images[:, :, top:top + size, left:left + size]
            else:  # the whole image, shrunk
                images = nn.functional.interpolate(images, size=size, mode='bilinear',
                                                   antialias=config.get('antialias', True))
        if config.get('color_jitter'):
            images = color_jitter(images, *config['color_jitter'])
        if mixup:  # train on a blend of two images and, below, of their two labels
            share = float(np.random.beta(mixup, mixup))
            partner = torch.randperm(len(images), device=images.device)
            images = share * images + (1 - share) * images[partner]
        for blocks, share in freeze:
            if optimizer.steps_done == int(share * total_steps):
                early = model.features[:([0] + model.block_ends)[blocks]]
                stem = [p for p in (model.whiten.bias, getattr(model, 'whiten_delta', None)) if p is not None]
                for parameter in [*stem, *early.parameters()]:
                    parameter.requires_grad_(False)
        if stepwise:
            scale = lr_scale(optimizer.steps_done / total_steps, config.get('lr_warm', 0.23), config.get('lr_drop', 0.93),
                             config.get('lr_start', 0.2), config.get('lr_rex', False))
            for group in optimizer.param_groups:
                group['lr'] = group['peak_lr'] * scale
                if group.get('anneal'):
                    progress = optimizer.steps_done / total_steps
                    group['lr'] *= min(1.0, max(0.0, (anneal[2] - progress) / (anneal[2] - anneal[1])))
            optimizer.steps_done += 1
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
            logits = model(images)
        loss = nn.functional.cross_entropy(logits.float(), labels, label_smoothing=smoothing)
        if recording:
            hard = nn.functional.cross_entropy(logits.detach().float(), labels, reduction='none')
            if selecting:
                optimizer.select_loss[slot[0]] = hard
            else:
                first_losses.append((key, hard))
        if config.get('aux_weight'):
            loss = loss + config['aux_weight'] * nn.functional.cross_entropy(
                model.aux_logits.float(), labels, label_smoothing=smoothing)
        if mixup:
            loss = share * loss + (1 - share) * nn.functional.cross_entropy(
                logits.float(), labels[partner], label_smoothing=smoothing)
        if ols:  # online label smoothing (Zhang et al. 2021): soft targets = last epoch's mean prediction per class
            if optimizer.ols_targets is not None:
                soft = -(optimizer.ols_targets[labels] * nn.functional.log_softmax(logits.float(), 1)).sum(1).mean()
                loss = (1 - ols) * loss + ols * soft
            with torch.no_grad():  # only correctly classified images count; weights instead of a mask: no GPU sync
                probs = nn.functional.softmax(logits.float(), 1)
                right = (probs.argmax(1) == labels).float()
                optimizer.ols_sum.index_add_(0, labels, probs * right[:, None])
                optimizer.ols_count.index_add_(0, labels, right)
        if scaling:
            scaler.scale(loss).backward()
        else:
            (loss * getattr(optimizer, 'loss_scale', 1.0)).backward()
        if prefetch:  # backward is only queued on the GPU so far: build the next batch on the CPU meanwhile
            batch = next(batches, None)
        if scaling:
            scaler.step(optimizer)  # waits for the GPU: it checks the gradients for infinities first
            scaler.update()
        else:
            optimizer.step()
        # Lookahead every la_every steps; the pull toward the slow copy grows from 0 to la_base^la_every over
        # training, as progress^la_power; the last step ends on the slow copy.
        every, base, power = config.get('la_every', 5), config.get('la_base', 0.95), config.get('la_power', 3)
        if lookahead and (optimizer.steps_done % every == 0 or optimizer.steps_done == total_steps):
            on_schedule = optimizer.steps_done % every == 0
            lookahead_step(model, optimizer.slow,
                           base ** every * (optimizer.steps_done / total_steps) ** power if on_schedule else 1.0)
        if ema and (optimizer.steps_done % 5 == 0 or optimizer.steps_done == total_steps):
            updates = optimizer.steps_done // 5  # early on, average over fewer steps so the start does not linger
            decay = min(ema ** 5, (1 + updates) / (10 + updates))
            state = {name: value for name, value in model.state_dict().items() if value.is_floating_point()}
            for name, value in state.items():
                optimizer.ema[name].lerp_(value, 1 - decay)
            if optimizer.steps_done == total_steps:
                for name, value in state.items():
                    value.copy_(optimizer.ema[name])
        if not prefetch:
            batch = next(batches, None)
    if ols:  # a class no image of which was classified correctly keeps its one-hot target
        known = optimizer.ols_count[:, None] > 0
        optimizer.ols_targets = torch.where(known, optimizer.ols_sum / optimizer.ols_count.clamp(min=1)[:, None],
                                            torch.eye(100, device=DEVICE))
    if hook:  # before any further forward pass
        hook.remove()
    if first_losses:  # the table selection reads: every training image's key, sorted, and its loss in this epoch
        keys, order = torch.cat([key for key, _ in first_losses]).sort()
        optimizer.select_keys, optimizer.select_loss = keys, torch.cat([hard for _, hard in first_losses])[order]
    if select:
        optimizer.epochs_done = epoch + 1
        assert epoch + 1 < config['epochs'] or optimizer.steps_done == total_steps, 'select: the step plan does not add up'
    if config.get('bn_recal') and optimizer.steps_done == total_steps:
        # Training batches are shifted, colour-jittered and partly downsized, test images are not: re-estimate the
        # BatchNorm statistics on a few plain 32x32 training batches (an average over them, not a moving one).
        norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        momenta = [m.momentum for m in norms]
        for m in norms:
            m.reset_running_stats()
            m.momentum = None
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
            for _, (images, _) in zip(range(config['bn_recal']), loader):
                model(to_model_input(images.to(DEVICE, non_blocking=True)))
        for m, momentum in zip(norms, momenta):
            m.momentum = momentum
    if config.get('head_fit') and last_epoch:
        if config.get('head_pass', 'free') != 'free':  # one extra forward pass over the plain 32x32 training images
            model.eval()
            hook = model.head.register_forward_hook(lambda m, inputs, out: store.append(inputs[0].detach()))
            share = round(config.get('head_share', 1.0) * len(loader))  # a random part of the (shuffled) training set
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
                for _, (images, labels) in zip(range(share), loader):
                    images = to_model_input(images.to(DEVICE, non_blocking=True))
                    for view in (images, images.flip(-1)) if config.get('head_flip_bank') else (images,):
                        store_labels.append(labels.to(DEVICE, non_blocking=True))  # mirrored copies join the bank
                        model(view)
            hook.remove()
            model.train()
        if config.get('head_keep_bank'):  # sweep only: head_eval refits on this run's own bank (e.g. 'both')
            model.head_bank = torch.cat(store).float(), torch.cat(store_labels)
        if keep_views:
            model.head_views = torch.cat(raw_views), torch.cat(raw_flips)
        fit_head(model, torch.cat(store).float(), torch.cat(store_labels), config)
    return loss.detach()

def class_kmeans(points, labels, k, steps=20):
    """Spherical k-means inside each class, all 100 classes at once: 100 x k unit-length prototypes."""
    order = labels.argsort(stable=True)
    counts = torch.bincount(labels, minlength=100)
    rank = torch.arange(len(labels), device=labels.device) - (counts.cumsum(0) - counts)[labels[order]]
    padded = points.new_zeros(100, int(counts.max()), points.shape[1])
    padded[labels[order], rank] = points[order]
    real = (torch.arange(padded.shape[1], device=labels.device) < counts[:, None]).float()  # 100 x most: not padding
    start = (torch.linspace(0, 1, k, device=labels.device)[None] * (counts[:, None] - 1)).round().long()
    protos = padded.gather(1, start[..., None].expand(-1, -1, padded.shape[2]))
    for _ in range(steps if k > 1 else 1):
        members = nn.functional.one_hot((padded @ protos.transpose(1, 2)).argmax(2), k).float() * real[..., None]
        sums = members.transpose(1, 2) @ padded  # 100 x k x d
        protos = torch.where(members.sum(1)[..., None] > 0, nn.functional.normalize(sums, dim=2), protos)  # empty: keep
    return protos

def fit_head(model, features, labels, config):
    """Classical-ML classifier on the trained network's pooled features (timed, closed form, no gradient steps):
    'ridge' = least squares onto one-hot targets (normal equations with a ridge term), 'lda' = class means with
    one shared covariance (Gaussian generative classifier), 'knn' = similarity-weighted vote of the k nearest
    training features."""
    kind, mix = config['head_fit'], config.get('head_mix', 1.0)
    onehot = nn.functional.one_hot(labels, 100).float()
    # head_power p (kNN): signed power normalization sign(x)|x|^p of bank and queries first (Perronnin et al. 2010),
    # damping the few very large feature values that dominate a cosine similarity.
    power = config.get('head_power') if kind == 'knn' else None
    shape = (lambda z: z) if power is None else (lambda z: z.sign() * z.abs().pow(power))
    # head_cols [start, stop]: the head compares these feature columns only (multi-scale tap: [0, 512] = the final
    # maps, [512, 768] = the tapped block's); the trained classifier still reads them all.
    pick = (lambda z: z[:, slice(*config['head_cols'])]) if config.get('head_cols') else (lambda z: z)
    raw, features = features, shape(pick(features))
    mean = features.mean(0)
    centered = features - mean
    if kind in ('ridge', 'lda'):
        eye = torch.eye(centered.shape[1], device=centered.device)
        if kind == 'ridge':
            gram = centered.T @ centered / len(centered)
            weight = torch.linalg.solve(gram + config.get('head_ridge', 1e-2) * gram.diagonal().mean() * eye,
                                        centered.T @ onehot / len(centered))
            bias = onehot.mean(0)
        else:
            means = onehot.T @ centered / onehot.sum(0).clamp(min=1)[:, None]  # class means, 100 x d
            within = centered - means[labels]
            cov = within.T @ within / len(centered)
            weight = torch.linalg.solve(cov + config.get('head_ridge', 1e-2) * cov.diagonal().mean() * eye, means.T)
            bias = -0.5 * (means * weight.T).sum(1)  # equal class priors

        def score(x):
            return (x.float() - mean) @ weight + bias
    else:
        # head_pca [dims, whiten(, floor(, power))]: compare features in their top principal directions only (PCA
        # denoising), optionally whitened (each direction scaled to unit variance, with a floor of `floor` x the
        # mean eigenvalue, default 1%; a large floor approaches plain cosine).
        project = None
        blocks = config.get('head_blocks')
        if config.get('head_pca'):
            dims, whiten, *more = config['head_pca']
            floor, power = (more + [1e-2, 0.5][len(more):])[:2]

            def directions(columns, dims):  # these centred columns' projection onto their own principal directions
                spread = columns
                if config.get('head_within'):
                    spread = columns - (onehot.T @ columns / onehot.sum(0).clamp(min=1)[:, None])[labels]
                if config.get('head_eigh_gpu'):  # float32 where the features are; a session's first call loads the solver
                    values, vectors = torch.linalg.eigh(spread.T @ spread / len(spread))
                else:
                    values, vectors = torch.linalg.eigh((spread.T @ spread / len(spread)).double().cpu())  # CPU: no
                values, vectors = values.flip(0).float(), vectors.flip(1).float()  # un-warmed GPU solver; largest first
                scale = values[:dims] + floor * values.mean()
                project = vectors[:, :dims] / ((scale.sqrt() if power == 0.5 else scale.pow(power)) if whiten else 1.0)
                return project.to(columns.device)
            if not blocks:
                project = directions(centered, dims)
        embed = (lambda z: z) if project is None else (lambda z: z @ project)
        # head_blocks [[start, stop, weight], ...] (with head_pca): each column range is whitened on its own (all
        # its directions) and brought to unit length, then the ranges are joined with these weights.
        if blocks:
            parts = [(slice(a, b), w, directions(centered[:, a:b], b - a)) for a, b, w in blocks]

            def embed(z):
                return torch.cat([w * nn.functional.normalize(z[:, cols] @ p, dim=1) for cols, w, p in parts], 1)
        bank = nn.functional.normalize(embed(centered), dim=1).half()
        k, temperature = config.get('head_k', 20), config.get('head_temp', 0.1)
        # head_hub: hubness reduction (CSLS, Conneau et al. 2018).
        hub = 0.0
        if config.get('head_hub') and kind == 'knn':
            step, near = config.get('head_hub_ref', 1), []
            reference = bank[::step]
            for start in range(0, len(bank), 2500):
                similar = bank[start:start + 2500] @ reference.T
                rows = torch.arange(start, start + len(similar), device=bank.device)
                own = rows % step == 0  # these points are in the reference: not their own neighbour
                similar[own.nonzero()[:, 0], rows[own] // step] = -1
                near.append(similar.topk(10, dim=1).values.float().mean(1))
            hub = config['head_hub'] * torch.cat(near).half()
        # head_aug_weight w (head_pass 'both'): the last epoch's augmented features vote with weight w; they come
        # from training mode mid-update and alone score below the plain pass (v44).
        weight = None
        if config.get('head_aug_weight') is not None and config.get('head_pass') == 'both':
            weight = torch.ones(len(bank), device=bank.device)
            weight[:len(bank) // 2] = config['head_aug_weight']

        # head_qe [n, weight]: query expansion with training points only.
        expand = config.get('head_qe')

        def score(x):
            query = nn.functional.normalize(embed(shape(x.float()) - mean), dim=1).half()
            if expand:
                near = (query @ bank.T - hub).topk(expand[0], dim=1).indices
                query = nn.functional.normalize(query.float() + expand[1] * bank[near].float().mean(1), dim=1).half()
            similar, index = (query @ bank.T - hub).topk(k, dim=1)
            votes = (similar.float() / temperature).exp()
            if weight is not None:
                votes = votes * weight[index]
            return torch.zeros(len(x), 100, device=x.device).scatter_add_(1, labels[index], votes)
        if kind == 'proto':  # head_proto K: each class becomes K prototypes (nearest class multiple centroids,
            protos = class_kmeans(bank.float(), labels, config.get('head_proto', 1))  # Mensink et al. 2013)

            def score(x):  # each class scores by its most similar prototype
                query = nn.functional.normalize(embed(shape(x.float()) - mean), dim=1)
                return (query @ protos.flatten(0, 1).T).view(len(x), 100, -1).amax(2)
    with torch.no_grad():
        sample = raw[:5000]  # shortcut: the kNN spread includes each sample's match with itself; fine for scaling
        factor = (model.head(sample) * model.logit_scale).std() / score(pick(sample)).std()
    model.extra_replace = bool(config.get('head_replace', False))
    weight_on_extra = 1.0 if model.extra_replace else mix
    model.extra_head = lambda x: weight_on_extra * factor * score(pick(x))
    # head_adapt [uncertain, confident]: the kNN weight times a fixed function of each image's own trained-head
    # output, uncertain + (confident - uncertain) x (probability of its top class - of the runner-up).
    adapt = config.get('head_adapt')
    if adapt:
        model.adapt_stats = torch.zeros(3, device=raw.device)  # sum, sum of squares, count of the multipliers used

        def multiplier(x):  # functional: calling model.head here would fire the hooks that collect its inputs twice
            logits = nn.functional.linear(x[:, :model.head.in_features], model.head.weight, model.head.bias)
            top = (logits * model.logit_scale).float().softmax(1).topk(2, dim=1).values
            out = adapt[0] + (adapt[1] - adapt[0]) * (top[:, 0] - top[:, 1])
            model.adapt_stats += torch.stack([out.sum(), out.square().sum(), out.new_tensor(float(len(out)))]).detach()
            return out[:, None]
        model.extra_head = lambda x: multiplier(x) * weight_on_extra * factor * score(pick(x))

def predict_batch(model, images, config):
    # Return class scores, one row per input image. Final prediction is timed.
    if config.get('arch') == 'airbench94':
        # Original tta_level 2 (infer_mirror_translate): 0.5 * mirror-average + 0.5 * mean of two reflect-pad-1
        # diagonal shifts, each also mirror-averaged.
        x = to_model_input(images) if images.dtype == torch.uint8 else images
        with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
            mirror = lambda v: 0.5 * (model(v) + model(v.flip(-1)))
            padded = nn.functional.pad(x, (1, 1, 1, 1), mode='reflect')
            shifts = 0.5 * (mirror(padded[:, :, :-2, :-2]) + mirror(padded[:, :, 2:, 2:]))
            return 0.5 * mirror(x) + 0.5 * shifts
    if images.dtype == torch.uint8:
        images = to_model_input(images, config.get('input_cl', False))
    if config.get('predict_res'):  # predict at the smaller size the model was trained on
        images = nn.functional.interpolate(images, size=config['predict_res'], mode='bilinear', antialias=True)
    tta = config.get('tta', 0)  # test-time augmentation: 1 = average with the mirrored image, 2 = also two shifts

    # tta_prob: average the views' class probabilities instead of their logits
    run = (lambda x: model(x).float().softmax(1)) if config.get('tta_prob') else model

    def mirrored(x):
        return 0.5 * (run(x) + run(x.flip(-1))) if tta else run(x)

    def uncertain(scores, share, stage):  # rows of the given share with the smallest gap between the top two scores
        gap = scores.float().topk(2, dim=1).values.diff(dim=1).squeeze(1)  # second minus first, so <= 0
        if config.get('tta_gap'):  # batch-independent: every row whose top-two gap is below a fixed limit
            chosen = (gap > -config['tta_gap'][stage]).nonzero()[:, 0]
        else:
            order = gap.argsort(descending=True)
            chosen = order[:round(len(scores) * share)]
            if config.get('tta_cuts') is not None:  # calibration (tta_eval): the gap of the first row left out
                config['tta_cuts'][stage].append(-gap[order[min(len(chosen), len(gap) - 1)]].item())
        if config.get('tta_counts') is not None:  # tta_eval: share of the rows actually chosen
            config['tta_counts'][stage].append(len(chosen) / len(scores))
        return chosen

    def pieces(function, x):  # tta_chunk: fixed-size pieces (last one padded), so no new shape reaches cuDNN autotune
        size = config.get('tta_chunk')
        if not size:
            return function(x)
        filled = x[torch.arange(-(-len(x) // size) * size, device=x.device).clamp(max=len(x) - 1)]
        return torch.cat([function(part) for part in filled.split(size)])[:len(x)]

    with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        if tta == 2 and config.get('tta_concat'):  # all six views in one forward pass of a 6x larger batch
            padded = nn.functional.pad(images, (1, 1, 1, 1), mode='reflect')
            views = [images, padded[:, :, :-2, :-2], padded[:, :, 2:, 2:]]
            plain, up, down, *flipped = model(torch.cat(views + [view.flip(-1) for view in views])).split(len(images))
            return (0.25 * (plain + flipped[0]) + 0.125 * (up + flipped[1]) + 0.125 * (down + flipped[2]))
        if tta and config.get('tta_flip_keep'):  # cascade (fp3): the mirrored view only for the least certain share
            scores = run(images).clone()
            index = uncertain(scores, config['tta_flip_keep'], 0)
            if len(index):
                flipped = pieces(lambda x: run(x.flip(-1)), images[index])
                scores[index] = (0.5 * (scores[index] + flipped)).to(scores.dtype)
        else:
            scores = mirrored(images)
        if tta in (2, 3):  # airbench: half weight on the image itself, a quarter on each diagonal 1-pixel shift
            shifted = mirrored if tta == 2 else run  # 3: the shifted views without their mirror images, 4 passes not 6
            center = config.get('tta_center', 0.5)  # weight of the unshifted view; the two shifts share the rest
            # tta_keep (fp2): shifted views only for this share of the batch, the least certain images; the others
            # keep their flip-averaged scores (only the argmax is used, so the mixed scales do not matter)
            keep = config.get('tta_keep')
            index = uncertain(scores, keep, 1) if keep else slice(None)
            if keep and not len(index):
                return scores
            # tta_pad 'black': the border training's zero padding produces (-1 after scaling) instead of the mirror
            # image
            padding = dict(mode='constant', value=-1.0) if config.get('tta_pad') == 'black' else dict(mode='reflect')
            s = config.get('tta_shift', 1)  # pixels per shifted view (training shifts by up to `translate`)

            def shift_views(x):  # the shifted views' share of the mixed scores
                padded = nn.functional.pad(x, (s, s, s, s), **padding)
                views = [padded[:, :, :-2 * s, :-2 * s], padded[:, :, 2 * s:, 2 * s:]]
                if config.get('tta_diag'):  # both diagonals: four shifted views share the weight
                    views += [padded[:, :, :-2 * s, 2 * s:], padded[:, :, 2 * s:, :-2 * s]]
                # tta_zoom [sizes]: the last shifted views give way to zoomed ones, the centre size x size window
                # (mirror-padded when larger than the image) resized to the image's own size, so no new input shape
                zoom = config.get('tta_zoom', ())
                for place, size in zip(range(len(views) - len(zoom), len(views)), zoom):
                    edge = (size - x.shape[-1]) // 2
                    window = (nn.functional.pad(x, (edge,) * 4, mode='reflect') if edge > 0
                              else x[:, :, -edge:x.shape[-2] + edge, -edge:x.shape[-1] + edge])
                    views[place] = nn.functional.interpolate(window, size=x.shape[-2:], mode='bilinear', antialias=True)
                outs = [shifted(view) for view in views]
                return (1 - center) / len(views) * sum(outs[1:], outs[0])

            mixed = center * scores[index] + pieces(shift_views, images[index])
            if not keep:
                return mixed
            scores = scores.clone()
            scores[index] = mixed.to(scores.dtype)
    return scores
