"""Image classifiers: baselines, CPU-tuned CNNs, ViT, and weight-tied (looped) variants."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model
from .layers import Block, RMSNorm, init_weights

IMG = ("image",)


def conv_bn(cin, cout, k=3, s=1, groups=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.GELU())
    return nn.Sequential(*layers)


# ----------------------------------------------------------------------------- baselines


class MLP(nn.Module):
    def __init__(self, spec, hidden=512, depth=2):
        super().__init__()
        d = spec["in_channels"] * spec["image_size"] ** 2
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers.append(nn.Linear(d, spec["num_classes"]))
        self.net = nn.Sequential(nn.Flatten(), *layers)

    def forward(self, x):
        return self.net(x)


@register_model("mlp", family="mlp", kinds=IMG, description="2-layer MLP baseline",
                recipe={"lr": 1e-3})
def mlp(spec, hidden=512, depth=2):
    return MLP(spec, hidden, depth)


class LeNet5(nn.Module):
    def __init__(self, spec):
        super().__init__()
        c, s = spec["in_channels"], spec["image_size"]
        self.features = nn.Sequential(
            nn.Conv2d(c, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        )
        with torch.no_grad():
            n = self.features(torch.zeros(1, c, s, s)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU(),
                                  nn.Linear(84, spec["num_classes"]))

    def forward(self, x):
        return self.head(self.features(x))


@register_model("lenet5", family="cnn", kinds=IMG, description="LeNet-5 (LeCun et al., 1998)",
                reference="LeCun et al. 1998")
def lenet5(spec):
    return LeNet5(spec)


# ----------------------------------------------------------------------------- ResNet


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = conv_bn(cin, cout, 3, stride)
        self.c2 = conv_bn(cout, cout, 3, 1, act=False)
        self.short = None if (stride == 1 and cin == cout) else conv_bn(cin, cout, 1, stride, act=False)

    def forward(self, x):
        s = x if self.short is None else self.short(x)
        return F.gelu(self.c2(self.c1(x)) + s)


class ResNet(nn.Module):
    def __init__(self, spec, widths=(16, 32, 64), blocks=(1, 1, 1)):
        super().__init__()
        self.stem = conv_bn(spec["in_channels"], widths[0])
        layers, cin = [], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            for j in range(n):
                layers.append(BasicBlock(cin, w, 2 if (j == 0 and i > 0) else 1))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(cin, spec["num_classes"])

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.head(x.mean((2, 3)))


@register_model("resnet8", family="cnn", kinds=IMG, description="ResNet-8 (3 stages x 1 basic block), widths 16/32/64",
                reference="He et al. 2016", recipe={"lr": 3e-3},
                task_recipes={"cifar10": {"augment": True, "tta": True, "label_smoothing": 0.1}})
def resnet8(spec, widths=(16, 32, 64), blocks=(1, 1, 1)):
    return ResNet(spec, widths, blocks)


# ----------------------------------------------------------------------------- MobileNetV2


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride, expand=4):
        super().__init__()
        h = cin * expand
        self.net = nn.Sequential(conv_bn(cin, h, 1), conv_bn(h, h, 3, stride, groups=h), conv_bn(h, cout, 1, act=False))
        self.res = stride == 1 and cin == cout

    def forward(self, x):
        y = self.net(x)
        return x + y if self.res else y


@register_model("mobilenetv2_tiny", family="cnn", kinds=IMG,
                description="MobileNetV2-style inverted residuals with depthwise convs (low FLOPs; shows FLOPs != CPU latency)",
                reference="Sandler et al. 2018", recipe={"lr": 3e-3},
                task_recipes={"cifar10": {"augment": True, "tta": True, "label_smoothing": 0.1}})
def mobilenetv2_tiny(spec, widths=(16, 24, 48, 64), expand=4):
    layers = [conv_bn(spec["in_channels"], widths[0])]
    cin = widths[0]
    for i, w in enumerate(widths[1:]):
        layers += [InvertedResidual(cin, w, 2 if i < 2 else 1, expand), InvertedResidual(w, w, 1, expand)]
        cin = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(cin, spec["num_classes"]))


# ----------------------------------------------------------------------------- ConvMixer & looped ConvMixer


class ConvMixerBlock(nn.Module):
    def __init__(self, dim, k, norm="bn"):
        super().__init__()

        def N():
            return nn.BatchNorm2d(dim) if norm == "bn" else nn.GroupNorm(1, dim)

        self.dw = nn.Sequential(nn.Conv2d(dim, dim, k, groups=dim, padding=k // 2), nn.GELU(), N())
        self.pw = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.GELU(), N())

    def forward(self, x):
        return self.pw(x + self.dw(x))


class ConvMixer(nn.Module):
    def __init__(self, spec, dim=128, depth=6, k=5, patch=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(spec["in_channels"], dim, patch, patch), nn.GELU(), nn.BatchNorm2d(dim))
        self.blocks = nn.Sequential(*[ConvMixerBlock(dim, k) for _ in range(depth)])
        self.head = nn.Linear(dim, spec["num_classes"])

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean((2, 3)))


@register_model("convmixer_tiny", family="cnn", kinds=IMG, description="ConvMixer-128/6, patch 2, kernel 5",
                reference="Trockman & Kolter 2022", recipe={"lr": 3e-3},
                task_recipes={"cifar10": {"augment": True, "tta": True, "label_smoothing": 0.1}})
def convmixer_tiny(spec, dim=128, depth=6, k=5, patch=2):
    return ConvMixer(spec, dim, depth, k, patch)


class LoopedConvMixer(nn.Module):
    """Weight-tied ConvMixer: one block's convolutions applied ``loops`` times with input injection.

    h_0 = stem(x);  h_{i+1} = block_i(h_i + h_0), where every block_i shares the depthwise and
    pointwise conv weights and only owns its BatchNorm (iteration-specific normalisation, a
    standard trick for weight-shared nets because activation statistics drift per iteration).
    Conv weights are those of a *single* block, so the working set stays in L2 cache, and the
    number of iterations is a test-time knob trading latency for accuracy. Training samples
    the loop count from ``train_loops`` (stochastic depth over iterations) so that early exits
    remain usable ("anytime" inference).
    """

    def __init__(self, spec, dim=128, loops=6, k=5, patch=2, train_loops=None):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(spec["in_channels"], dim, patch, patch), nn.GELU(), nn.BatchNorm2d(dim))
        self.dw = nn.Conv2d(dim, dim, k, groups=dim, padding=k // 2)
        self.pw = nn.Conv2d(dim, dim, 1)
        self.bn_dw = nn.ModuleList([nn.BatchNorm2d(dim) for _ in range(loops)])
        self.bn_pw = nn.ModuleList([nn.BatchNorm2d(dim) for _ in range(loops)])
        self.loops = loops
        self.train_loops = tuple(train_loops) if train_loops else (max(1, loops - 2), loops)
        self.head = nn.Linear(dim, spec["num_classes"])
        self.eval_loops = loops

    # test-time compute knob, swept by the benchmark harness
    anytime_values = (1, 2, 4, 6, 8)

    def set_anytime(self, v):
        self.eval_loops = v

    def forward(self, x, loops=None):
        if loops is None:
            loops = int(torch.randint(self.train_loops[0], self.train_loops[1] + 1, (1,))) if self.training else self.eval_loops
        e = self.stem(x)
        h = e
        for i in range(loops):
            j = min(i, self.loops - 1)
            u = h + e if i else h
            u = u + self.bn_dw[j](F.gelu(self.dw(u)))
            h = self.bn_pw[j](F.gelu(self.pw(u)))
        return self.head(h.mean((2, 3)))


@register_model("looped_convmixer", family="looped", kinds=IMG,
                description="Weight-tied ConvMixer (1 shared block x 6 iterations, per-iteration BN, input injection, anytime depth)",
                tags=("novel",), recipe={"lr": 3e-3},
                task_recipes={"cifar10": {"augment": True, "tta": True, "label_smoothing": 0.1}})
def looped_convmixer(spec, dim=128, loops=6, k=5, patch=2):
    return LoopedConvMixer(spec, dim, loops, k, patch)


# ----------------------------------------------------------------------------- AirNet (airbench-inspired)


class AirNet(nn.Module):
    """A small CNN tuned for fast training, inspired by the airbench / hlb-CIFAR10 line of work.

    Ingredients: a 2x2 patch-whitening stem initialised from the eigenvectors of the
    training-patch covariance (frozen), BatchNorm with no affine scale, GELU, max-pooling
    stages, Nesterov SGD, label smoothing, flip-TTA. Whitening removes most of the
    "early layers learning a decorrelating filter bank" work, which is exactly the part
    that costs many epochs -- valuable on a CPU where epochs are expensive.
    """

    def __init__(self, spec, widths=(64, 128, 128), whiten_patch=2):
        super().__init__()
        c = spec["in_channels"]
        self.k = whiten_patch
        nw = c * whiten_patch * whiten_patch * 2
        self.whiten = nn.Conv2d(c, nw, whiten_patch, padding=0, bias=True)
        self.whiten.weight.requires_grad_(False)
        self.whiten.bias.requires_grad_(False)
        layers, cin = [], nw
        for w in widths:
            layers += [
                nn.Conv2d(cin, w, 3, padding=1, bias=False), nn.MaxPool2d(2), nn.BatchNorm2d(w), nn.GELU(),
                nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.GELU(),
            ]
            cin = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(cin, spec["num_classes"], bias=False)
        self.scale = 1 / 9

    @torch.no_grad()
    def init_from_data(self, task, n=5000, eps=5e-4):
        x = task.xtr[:n]
        k = self.k
        patches = F.unfold(x, k).transpose(1, 2).reshape(-1, x.shape[1] * k * k).double()
        patches = patches - patches.mean(0)
        cov = patches.T @ patches / len(patches)
        evals, evecs = torch.linalg.eigh(cov)
        w = (evecs.T / torch.sqrt(evals + eps)[:, None]).float()  # rows: whitening filters
        w = w.view(-1, x.shape[1], k, k)
        self.whiten.weight.copy_(torch.cat([w, -w], 0))
        self.whiten.bias.zero_()

    def forward(self, x):
        x = F.gelu(self.whiten(x))
        x = self.body(x)
        x = F.adaptive_max_pool2d(x, 1).flatten(1)
        return self.head(x) * self.scale


@register_model("airnet", family="cnn", kinds=IMG,
                description="Fast-training CNN with frozen patch-whitening stem (airbench-inspired)",
                reference="Jordan 2024 (airbench); Page 2018", tags=("cpu-tuned",),
                recipe={"optimizer": "sgd", "lr": 0.2, "momentum": 0.85, "nesterov": True, "weight_decay": 5e-4,
                        "label_smoothing": 0.2, "batch_size": 256, "warmup": 0.1, "schedule": "linear", "grad_clip": 0},
                task_recipes={"cifar10": {"augment": True, "tta": True}})
def airnet(spec, widths=(64, 128, 128)):
    return AirNet(spec, widths)


# ----------------------------------------------------------------------------- ViT


class ViT(nn.Module):
    def __init__(self, spec, dim=128, depth=4, heads=4, patch=4, bit=False):
        super().__init__()
        s = spec["image_size"]
        assert s % patch == 0
        n = (s // patch) ** 2
        self.patch = nn.Conv2d(spec["in_channels"], dim, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, causal=False, bit=bit, mlp_ratio=2) for _ in range(depth)])
        for b in self.blocks:
            b.attn.rope = False
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec["num_classes"])
        init_weights(self)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x).mean(1))


_vit_cifar = {"cifar10": {"augment": True, "tta": True, "label_smoothing": 0.1}}


@register_model("vit_tiny", family="transformer", kinds=IMG, description="ViT, dim 128, depth 4, patch 4",
                reference="Dosovitskiy et al. 2021", recipe={"lr": 2e-3, "weight_decay": 0.05}, task_recipes=_vit_cifar)
def vit_tiny(spec, dim=128, depth=4, heads=4, patch=4):
    return ViT(spec, dim, depth, heads, patch)


@register_model("vit_tiny_bitnet", family="transformer", kinds=IMG,
                description="ViT-tiny with BitNet b1.58 ternary linear layers (QAT)",
                reference="Ma et al. 2024", tags=("quantized",),
                recipe={"lr": 2e-3, "weight_decay": 0.05}, task_recipes=_vit_cifar)
def vit_tiny_bitnet(spec, dim=128, depth=4, heads=4, patch=4):
    return ViT(spec, dim, depth, heads, patch, bit=True)
