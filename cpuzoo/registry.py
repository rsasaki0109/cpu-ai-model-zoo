"""Model and task registries.

Every model in the zoo is registered with :func:`register_model`. A registration
records *what* the model is (family, description, the task kinds it supports)
and *how* to train it by default (a recipe of hyper-parameters). Recipes are
merged in this order, later entries winning::

    task default recipe  <  model recipe  <  model per-task recipe  <  user overrides
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class ModelEntry:
    name: str
    builder: Callable[..., Any]
    family: str
    kinds: Tuple[str, ...]
    description: str = ""
    recipe: Dict[str, Any] = field(default_factory=dict)
    task_recipes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    hparams: Dict[str, Any] = field(default_factory=dict)
    tags: Tuple[str, ...] = ()
    reference: str = ""


MODELS: Dict[str, ModelEntry] = {}
TASKS: Dict[str, Callable[..., Any]] = {}


def register_model(
    name: str,
    *,
    family: str,
    kinds: Tuple[str, ...],
    description: str = "",
    recipe: Optional[Dict[str, Any]] = None,
    task_recipes: Optional[Dict[str, Dict[str, Any]]] = None,
    hparams: Optional[Dict[str, Any]] = None,
    tags: Tuple[str, ...] = (),
    reference: str = "",
):
    """Decorator registering a model builder ``builder(spec, **hparams) -> nn.Module``."""

    def deco(fn):
        if name in MODELS:
            raise ValueError(f"model '{name}' registered twice")
        MODELS[name] = ModelEntry(
            name=name,
            builder=fn,
            family=family,
            kinds=tuple(kinds),
            description=description,
            recipe=dict(recipe or {}),
            task_recipes={k: dict(v) for k, v in (task_recipes or {}).items()},
            hparams=dict(hparams or {}),
            tags=tuple(tags),
            reference=reference,
        )
        return fn

    return deco


def register_task(name: str):
    def deco(cls):
        if name in TASKS:
            raise ValueError(f"task '{name}' registered twice")
        TASKS[name] = cls
        cls.name = name
        return cls

    return deco


def _ensure_loaded():
    # Importing these packages populates the registries.
    from . import models  # noqa: F401
    from . import tasks  # noqa: F401


def get_model_entry(name: str) -> ModelEntry:
    _ensure_loaded()
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name]


def get_task(name: str, **kwargs):
    _ensure_loaded()
    if name not in TASKS:
        raise KeyError(f"unknown task '{name}'. Available: {sorted(TASKS)}")
    return TASKS[name](**kwargs)


def list_models(kind: Optional[str] = None):
    _ensure_loaded()
    return [m for m in MODELS.values() if kind is None or kind in m.kinds]


def list_tasks():
    _ensure_loaded()
    return dict(TASKS)


def resolve_recipe(entry: ModelEntry, task, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    recipe: Dict[str, Any] = {}
    recipe.update(getattr(task, "default_recipe", {}))
    recipe.update(entry.recipe)
    # tasks may borrow another task's per-model recipes (e.g. tiny_imagenet uses cifar10's)
    recipe.update(entry.task_recipes.get(task.name, entry.task_recipes.get(getattr(task, "recipe_alias", None), {})))
    recipe.update(overrides or {})
    return recipe


def build_model(name: str, task, hparams: Optional[Dict[str, Any]] = None):
    entry = get_model_entry(name)
    if task.kind not in entry.kinds:
        raise ValueError(f"model '{name}' supports {entry.kinds}, not task kind '{task.kind}'")
    hp = dict(entry.hparams)
    hp.update(hparams or {})
    return entry.builder(task.spec(), **hp)
