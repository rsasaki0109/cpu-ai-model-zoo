"""cpu-model-zoo: AI models that train and run in realistic time on a commodity CPU."""
from .registry import build_model, get_task, list_models, list_tasks  # noqa: F401

__version__ = "0.1.0"
