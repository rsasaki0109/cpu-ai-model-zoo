"""Line-following vision models (task kind ``line``): image (B, 1, 60, 80) -> (B, 6) =
three visibility logits (near, middle, far rows) + three x positions in [-1, 1].

* ``line_classic``: no learning beyond one threshold. For each row, the column that stands
  out most from the row's median (either polarity, after smoothing); "visible" if it stands
  out by more than ``k`` times the row's noise. What most hobby line followers do.
* ``line_mlp``: 4x average-pooled image (15 x 20) into a 2-layer MLP.
* ``line_cnn_s`` / ``line_cnn``: four stride-2 conv layers then a small fully connected head.
Every learned model standardizes each image first (subtract its mean, divide by its std), so
exposure and contrast do not have to be learned.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.lines import ROWS
from ..registry import register_model

LINE = ("line",)


def standardize(img):
    m = img.mean((1, 2, 3), keepdim=True)
    s = img.std((1, 2, 3), keepdim=True)
    return (img - m) / (s + 0.02)


class LineCNN(nn.Module):
    def __init__(self, widths=(16, 32, 64, 64), fc=128):
        super().__init__()
        layers, c = [], 1
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
            c = w
        self.features = nn.Sequential(*layers)            # 60x80 -> 4x5
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * 4 * 5, fc), nn.ReLU(inplace=True), nn.Linear(fc, 6))

    def forward(self, img):
        out = self.head(self.features(standardize(img)))
        return torch.cat([out[:, :3], torch.tanh(out[:, 3:]) * 1.05], 1)


class LineMLP(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(15 * 20, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 6))

    def forward(self, img):
        out = self.net(F.avg_pool2d(standardize(img), 4))
        return torch.cat([out[:, :3], torch.tanh(out[:, 3:]) * 1.05], 1)


class LineClassic(nn.Module):
    """Row scan: smooth each row band, find the column that deviates most from the row median."""

    def __init__(self):
        super().__init__()
        self.register_buffer("k", torch.tensor(4.0))

    def scores(self, img):
        H, W = img.shape[-2:]
        out = []
        for r in ROWS:
            y = int(r * H)
            band = img[:, 0, max(0, y - 2): y + 3].mean(1)                       # B, W
            band = F.avg_pool1d(band[:, None], 3, 1, 1)[:, 0]
            med = band.median(-1, keepdim=True).values
            dev = (band - med).abs()
            noise = (band - med).abs().median(-1).values + 1e-3                  # robust spread
            best = dev.argmax(-1)
            out.append((dev.amax(-1) / noise, (best.float() + 0.5) / W * 2 - 1))
        z = torch.stack([o[0] for o in out], -1)
        x = torch.stack([o[1] for o in out], -1)
        return z, x

    def forward(self, img):
        z, x = self.scores(img)
        return torch.cat([z - self.k, x], 1)

    def fit(self, task, recipe, budget_s):
        """Pick the one threshold k on training images (no other learning)."""
        from ..tasks.line_follow import line_metrics

        img, x, v = task.X[:3000].float() / 255, task.x[:3000], task.v[:3000]
        z, xs = self.scores(img)
        best = max((line_metrics(torch.cat([z - k, xs], 1), x, v)["line_hit"], k) for k in torch.linspace(1, 12, 45).tolist())
        self.k.fill_(best[1])
        return {"steps": 1, "samples": 3000}


@register_model("line_classic", family="classical", kinds=LINE,
                description="Row scan: column that stands out most from each row's median; one tuned threshold")
def line_classic(spec):
    return LineClassic()


@register_model("line_mlp", family="mlp", kinds=LINE, description="2x256 MLP on the 4x average-pooled frame")
def line_mlp(spec):
    return LineMLP()


@register_model("line_cnn_s", family="cnn", kinds=LINE, description="4 stride-2 convs (8-16-32-32) + 64-unit head")
def line_cnn_s(spec):
    return LineCNN((8, 16, 32, 32), 64)


@register_model("line_cnn", family="cnn", kinds=LINE, description="4 stride-2 convs (16-32-64-64) + 128-unit head")
def line_cnn(spec):
    return LineCNN((16, 32, 64, 64), 128)
