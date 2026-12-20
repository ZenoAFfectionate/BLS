"""Backbone feature extractors with a registry (default: pass-through)."""

from utils.registry import Registry

from .base import Backbone, NoBackbone, NoneBackbone, build_none
from .clip_backbone import CLIPBackbone, build_clip


BACKBONE_REGISTRY = Registry("backbone")
BACKBONE_REGISTRY.register("none", build_none)
BACKBONE_REGISTRY.register("clip", build_clip)

register_backbone = BACKBONE_REGISTRY.register


def available_backbones():
    return BACKBONE_REGISTRY.keys()


def build_backbone(name="none", **kwargs):
    """Build a registered backbone by name (default: ``none``)."""
    if not isinstance(name, str):
        raise ValueError("Backbone name must be a string.")
    key = name.strip().lower()
    if key not in BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown backbone '{name}'. Choose from {available_backbones()}."
        )
    return BACKBONE_REGISTRY.create(key, **kwargs)


__all__ = [
    "Backbone",
    "NoBackbone",
    "NoneBackbone",
    "build_none",
    "CLIPBackbone",
    "build_clip",
    "build_backbone",
    "available_backbones",
    "register_backbone",
    "BACKBONE_REGISTRY",
]
