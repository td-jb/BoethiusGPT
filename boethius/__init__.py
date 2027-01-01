"""BoethiusGPT: minimal modern Transformer training stack for small corpora."""

from boethius.model import GPT, GPTConfig
from boethius.optim import Muon, build_optimizer
from boethius.utils import get_lr_scale, seed_everything, select_amp_dtype, select_device

__all__ = [
    "GPT",
    "GPTConfig",
    "Muon",
    "build_optimizer",
    "get_lr_scale",
    "seed_everything",
    "select_amp_dtype",
    "select_device",
]
