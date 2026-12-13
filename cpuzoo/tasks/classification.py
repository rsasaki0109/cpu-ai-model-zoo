"""Image classification tasks."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data import vision
from ..registry import register_task
from .base import Task

_STATS = {
    "mnist": ((0.1307,), (0.3081,)),
    "fashion_mnist": ((0.2860,), (0.3530,)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "shapes": ((0.2,), (0.3,)),
    "tiny_imagenet": ((0.482, 0.450, 0.399), (0.262, 0.254, 0.268)),
}


class ImageClassification(Task):
    kind = "image"
    metric = "accuracy"
    higher_is_better = True
    default_recipe = {"optimizer": "adamw", "lr": 2e-3, "weight_decay": 5e-4, "batch_size": 128,
                      "warmup": 0.05, "label_smoothing": 0.0, "augment": False, "tta": False,
                      "channels_last": True}

    def setup(self):
        name = self.name
        if name in ("mnist", "fashion_mnist"):
            d = vision.load_idx_dataset(name)
        elif name == "cifar10":
            d = vision.load_cifar10()
        elif name == "tiny_imagenet":
            d = vision.load_tiny_imagenet(self.kwargs.get("size", 32))
        elif name == "shapes":
            d = vision.make_shapes(seed=self.seed)
        else:
            raise ValueError(name)
        mean, std = _STATS[name]
        self.mean = torch.tensor(mean).view(1, -1, 1, 1)
        self.std = torch.tensor(std).view(1, -1, 1, 1)
        self.xtr_u8, self.ytr = d["train"]
        self.xte_u8, self.yte = d["test"]
        n_train = self.kwargs.get("n_train")
        if n_train:
            self.xtr_u8, self.ytr = self.xtr_u8[:n_train], self.ytr[:n_train]
        n_test = self.kwargs.get("n_test")
        if n_test:
            self.xte_u8, self.yte = self.xte_u8[:n_test], self.yte[:n_test]
        # pre-normalised float copies (memory is cheap at this scale, conversion per batch is not)
        self.xtr = self.normalize(self.xtr_u8)
        self.xte = self.normalize(self.xte_u8)
        return self

    def normalize(self, x_u8):
        return ((x_u8.float() / 255.0) - self.mean) / self.std

    def spec(self):
        c, h, w = self.xtr.shape[1:]
        return {"in_channels": c, "image_size": h, "num_classes": int(self.ytr.max()) + 1, "task": self.name}

    def sample_batch(self, batch_size, gen, train=True):
        x, y = (self.xtr, self.ytr) if train else (self.xte, self.yte)
        idx = torch.randint(0, len(x), (batch_size,), generator=gen)
        return x[idx], y[idx]

    def loss(self, model, batch, recipe):
        if hasattr(model, "loss"):
            return model.loss(batch, recipe)
        x, y = batch
        if recipe.get("augment"):
            x = vision.random_crop_flip(x, pad=recipe.get("pad", 2), flip=recipe.get("flip", True))
        if recipe.get("channels_last"):
            x = x.contiguous(memory_format=torch.channels_last)
        logits = model(x)
        loss = F.cross_entropy(logits, y, label_smoothing=recipe.get("label_smoothing", 0.0))
        return loss, {}

    @torch.inference_mode()
    def evaluate(self, model, recipe, bs: int = 1000):
        if hasattr(model, "eval"):
            model.eval()
        correct, tot_loss = 0, 0.0
        for i in range(0, len(self.xte), bs):
            x, y = self.xte[i:i + bs], self.yte[i:i + bs]
            if recipe.get("channels_last"):
                x = x.contiguous(memory_format=torch.channels_last)
            logits = model(x)
            if recipe.get("tta"):
                logits = logits + model(x.flip(3))
                logits = logits / 2
            tot_loss += float(F.cross_entropy(logits, y, reduction="sum"))
            correct += int((logits.argmax(1) == y).sum())
        n = len(self.xte)
        return {"accuracy": correct / n, "test_loss": tot_loss / n}

    def example_input(self, batch_size):
        return (self.xte[:batch_size].clone(),)


for _n in ("mnist", "fashion_mnist", "cifar10", "shapes"):
    register_task(_n)(type(f"Task_{_n}", (ImageClassification,), {}))
# 200-class, 100K-image natural images at CIFAR resolution: same models/recipes as CIFAR-10
register_task("tiny_imagenet")(type("Task_tiny_imagenet", (ImageClassification,), {"recipe_alias": "cifar10"}))
