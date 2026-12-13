from __future__ import annotations

from typing import Any, Dict, Tuple

import torch


class Task:
    """Interface every task implements.

    kind            : model-compatibility group ("image", "lm", "algo", "world")
    metric          : name of the primary metric reported by :meth:`evaluate`
    higher_is_better: direction of the primary metric
    default_recipe  : training hyper-parameters every model starts from
    """

    name: str = "task"
    kind: str = ""
    metric: str = ""
    higher_is_better: bool = True
    default_recipe: Dict[str, Any] = {}

    def __init__(self, seed: int = 0, **kwargs):
        self.seed = seed
        self.kwargs = kwargs

    def setup(self):
        raise NotImplementedError

    def spec(self) -> Dict[str, Any]:
        raise NotImplementedError

    def sample_batch(self, batch_size: int, gen: torch.Generator | None, train: bool = True):
        raise NotImplementedError

    def loss(self, model, batch, recipe) -> Tuple[torch.Tensor, Dict[str, float]]:
        if hasattr(model, "loss"):
            return model.loss(batch, recipe)
        raise NotImplementedError

    @torch.inference_mode()
    def evaluate(self, model, recipe) -> Dict[str, float]:
        raise NotImplementedError

    def example_input(self, batch_size: int):
        """Inputs used for latency / FLOP measurements: a tuple of positional args."""
        raise NotImplementedError

    def infer(self, model, *inputs):
        """The single inference call that latency is measured on."""
        return model(*inputs)
