"""End-to-end steering policies (task kind ``steer``): camera frame (B, 1, 60, 80) -> steering
(B,) in [-1, 1].

* ``steer_cnn``: the ``line_cnn`` backbone (four stride-2 convs) with one tanh output.
* ``steer_cnn_s``: the smaller backbone (8-16-32-32).
* ``steer_gru``: the small backbone's features into a GRU (64 units): it can remember what
  it saw a moment ago (a bend that went out of view, the tape before a gap).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..registry import register_model
from .line import standardize

STEER = ("steer",)


def backbone(widths):
    layers, c = [], 1
    for w in widths:
        layers += [nn.Conv2d(c, w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
        c = w
    return nn.Sequential(*layers, nn.Flatten()), c * 4 * 5


class SteerCNN(nn.Module):
    def __init__(self, widths=(16, 32, 64, 64), fc=128):
        super().__init__()
        self.features, d = backbone(widths)
        self.head = nn.Sequential(nn.Linear(d, fc), nn.ReLU(inplace=True), nn.Linear(fc, 1))

    def forward(self, img):
        return torch.tanh(self.head(self.features(standardize(img))))[:, 0]


class SteerGRU(nn.Module):
    recurrent = True

    def __init__(self, widths=(8, 16, 32, 32), hidden=64):
        super().__init__()
        self.features, d = backbone(widths)
        self.proj = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(inplace=True))
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def sequence(self, x, h=None):
        """x (B, T, 1, H, W) -> steering (B, T)."""
        B, T = x.shape[:2]
        f = self.proj(self.features(standardize(x.flatten(0, 1)))).view(B, T, -1)
        y, h = self.gru(f, h)
        return torch.tanh(self.out(y))[..., 0], h

    def step(self, img, h=None):
        y, h = self.sequence(img[:, None], h)
        return y[:, 0], h

    def forward(self, img):                  # one frame from a blank memory (latency, export)
        return self.step(img)[0]


@register_model("steer_cnn", family="cnn", kinds=STEER, description="line_cnn backbone -> steering (behaviour cloning)")
def steer_cnn(spec):
    return SteerCNN()


@register_model("steer_cnn_s", family="cnn", kinds=STEER, description="small conv backbone -> steering")
def steer_cnn_s(spec):
    return SteerCNN((8, 16, 32, 32), 64)


@register_model("steer_gru", family="rnn", kinds=STEER, description="small conv backbone + GRU(64) -> steering, with memory")
def steer_gru(spec):
    return SteerGRU()
