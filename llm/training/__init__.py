"""Training loops, optimizers, and evaluation utilities."""

from llm.training.config import TrainConfig
from llm.training.device import detect_best_device
from llm.training.device import detect_best_dtype
from llm.training.device import resolve_device_and_dtype
from llm.training.scheduler import get_lr
from llm.training.trainer import Trainer
from llm.training.trainer import configure_optimizer

__all__ = [
    "TrainConfig",
    "Trainer",
    "configure_optimizer",
    "detect_best_device",
    "detect_best_dtype",
    "get_lr",
    "resolve_device_and_dtype",
]
