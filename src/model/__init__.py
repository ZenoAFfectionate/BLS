"""BLS model family and variant registry."""

from utils.registry import Registry

from .node_generator import ACTIVATIONS, DEFAULT_DTYPE, NodeGenerator
from .bls import BLS
from .attnbls import AttnBLS
from .attnmapbls import AttnMapBLS
from .trbls import TRBLS
from .ffn import FFN
from .elm import ELM


MODEL_REGISTRY = Registry("model")
MODEL_REGISTRY.register("bls", BLS)
MODEL_REGISTRY.register("attnbls", AttnBLS)
MODEL_REGISTRY.register("attnmapbls", AttnMapBLS)
MODEL_REGISTRY.register("trbls", TRBLS)
MODEL_REGISTRY.register("ffn", FFN)
MODEL_REGISTRY.register("elm", ELM)

register_model = MODEL_REGISTRY.register


def available_models():
    return MODEL_REGISTRY.keys()


def get_model_class(name):
    try:
        return MODEL_REGISTRY.get(name)
    except KeyError as exc:
        raise ValueError(
            f"Unknown model '{name}'. Available: {available_models()}"
        ) from exc


def build_model(name, **kwargs):
    return get_model_class(name)(**kwargs)


from .factory import (  # noqa: E402  (needs registry defined above)
    BLS_FAMILY,
    MODEL_ORDER,
    build_configured_model,
    options_from_args,
)


__all__ = [
    "BLS",
    "AttnBLS",
    "AttnMapBLS",
    "TRBLS",
    "FFN",
    "ELM",
    "NodeGenerator",
    "ACTIVATIONS",
    "DEFAULT_DTYPE",
    "MODEL_REGISTRY",
    "register_model",
    "available_models",
    "get_model_class",
    "build_model",
    "build_configured_model",
    "options_from_args",
    "BLS_FAMILY",
    "MODEL_ORDER",
]
