"""Common backbone interface and the default pass-through backbone.

A backbone converts a batch of images/features into a 2-D float32 matrix that
can be consumed directly by the BLS readout layer. ``Backbone`` defines the
shared contract, while :class:`NoBackbone` is the built-in default driver that
passes raw features/pixels through with optional normalization and flattening.
Additional drivers can be added as sibling modules/packages and registered in
:mod:`src.backbone`.
"""

from abc import ABC, abstractmethod

import numpy as np

from utils.common import resolve_device


def _to_numpy(values):
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


class Backbone(ABC):
    """Base class for image backbone drivers.

    Subclasses load weights lazily, freeze parameters when needed and map raw
    images to feature vectors. ``mean``/``std`` may be a scalar, a 1-tuple or
    a 3-tuple.
    """

    name = "backbone"
    output_dim = 0
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    input_size = None

    @abstractmethod
    def forward(self, images):
        """Run the network on a normalized float tensor ``(N, C, H, W)``."""

    def _prepare_tensor(self, tensor):
        """Optional hook for model-specific batch preparation."""
        return tensor

    def extract_features(self, images, batch_size=64, device=None):
        """Extract float32 numpy features from raw images/arrays.

        ``images`` may be shaped ``(N, H, W)``, ``(N, H, W, C)`` or
        ``(N, C, H, W)`` with values in ``[0, 255]`` or ``[0, 1]``. They are
        converted, normalized with ``mean``/``std`` and optionally resized to
        ``input_size`` before entering the network.
        """
        import torch

        if batch_size is None or int(batch_size) <= 0:
            batch_size = 64
        batch_size = int(batch_size)
        device = resolve_device(device)
        tensor = self.to_normalized_tensor(images)
        if tensor.shape[0] == 0:
            return np.empty((0, int(self.output_dim or 0)), dtype=np.float32)
        feats = []
        with torch.no_grad():
            for start in range(0, tensor.shape[0], batch_size):
                batch = tensor[start:start + batch_size].to(device)
                batch = self._prepare_tensor(batch)
                out = self.forward(batch)
                if hasattr(out, "last_hidden_state"):
                    out = out.last_hidden_state
                elif hasattr(out, "pooler_output") and not isinstance(out, torch.Tensor):
                    out = out.pooler_output
                if not isinstance(out, torch.Tensor):
                    out = torch.as_tensor(out)
                out = out.detach().float().cpu().numpy()
                if out.ndim > 2:
                    out = out.reshape(out.shape[0], -1)
                feats.append(out)
        features = np.concatenate(feats, axis=0).astype(np.float32, copy=False)
        if self.output_dim and features.shape[1] != self.output_dim:
            self.output_dim = int(features.shape[1])
        elif not self.output_dim:
            self.output_dim = int(features.shape[1])
        return features

    def to_normalized_tensor(self, images):
        """Convert numpy/array images to a normalized float torch tensor."""
        import torch
        import torch.nn.functional as F

        arr = _to_numpy(images)
        if arr.ndim == 3:
            arr = arr[:, None, :, :]
        elif arr.ndim == 4 and arr.shape[1] not in (1, 3):
            if arr.shape[-1] in (1, 3):
                arr = np.transpose(arr, (0, 3, 1, 2))
            else:
                raise ValueError(
                    f"Expected channels in axis 1 or 3, got shape {arr.shape}"
                )
        elif arr.ndim != 4:
            raise ValueError(
                f"Expected 3-D or 4-D images for backbone '{self.name}', "
                f"got shape {arr.shape}"
            )

        is_uint8 = arr.dtype == np.uint8
        tensor = torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float32)
        if arr.size == 0:
            return tensor
        if is_uint8 or float(tensor.max()) > 1.0:
            tensor = tensor / 255.0

        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        if mean.ndim == 0:
            mean = mean.reshape(1)
        if std.ndim == 0:
            std = std.reshape(1)
        mean = mean.reshape(1, -1, 1, 1)
        std = std.reshape(1, -1, 1, 1)
        if tensor.shape[1] == 1 and mean.shape[1] == 3:
            tensor = tensor.repeat(1, 3, 1, 1)
        elif tensor.shape[1] not in (mean.shape[1], 1) and mean.shape[1] != 1:
            raise ValueError(
                f"Backbone '{self.name}' expects {mean.shape[1]} channels, "
                f"got {tensor.shape[1]}"
            )
        tensor = (tensor - torch.as_tensor(mean)) / torch.as_tensor(std)

        if self.input_size is not None:
            size = int(self.input_size)
            if tuple(tensor.shape[-2:]) != (size, size):
                tensor = F.interpolate(
                    tensor, size=(size, size), mode="bilinear", align_corners=False
                )
        return tensor


class NoBackbone(Backbone):
    """Default backbone: optional normalization + flattening of inputs."""

    name = "none"
    output_dim = 0

    def __init__(self, mean=None, std=None, flatten=True):
        self.mean = mean
        self.std = std
        self.flatten = bool(flatten)
        self.output_dim = 0
        self.input_size = None

    def forward(self, images):
        raise NotImplementedError(
            "The 'none' backbone operates directly on numpy arrays via "
            "extract_features; use extract_features(...)."
        )

    def extract_features(self, images, batch_size=64, device=None):
        arr = _to_numpy(images)
        if arr.ndim == 2:
            out = arr.astype(np.float32, copy=False)
            if self.mean is not None and self.std is not None:
                mean = np.asarray(self.mean, dtype=np.float32)
                std = np.asarray(self.std, dtype=np.float32)
                if mean.size in (1, out.shape[1]) and std.size in (1, out.shape[1]):
                    out = (out - mean.reshape(1, -1)) / std.reshape(1, -1)
            self.output_dim = int(out.shape[1])
            return out.astype(np.float32, copy=False)

        if arr.ndim == 3:
            arr = arr[:, None, :, :]
        elif arr.ndim == 4:
            if arr.shape[1] not in (1, 3) and arr.shape[-1] in (1, 3):
                arr = np.transpose(arr, (0, 3, 1, 2))
        else:
            raise ValueError(
                f"The 'none' backbone expects 2-D features or 3-D/4-D images, "
                f"got shape {arr.shape}"
            )

        is_uint8 = arr.dtype == np.uint8
        out = arr.astype(np.float32, copy=False)
        if is_uint8 or (out.size and float(out.max()) > 1.0):
            out = out / 255.0

        if self.mean is not None and self.std is not None:
            mean = np.asarray(self.mean, dtype=np.float32)
            std = np.asarray(self.std, dtype=np.float32)
            if mean.ndim == 0:
                mean = mean.reshape(1)
            if std.ndim == 0:
                std = std.reshape(1)
            mean = mean.reshape(1, -1, 1, 1)
            std = std.reshape(1, -1, 1, 1)
            if out.shape[1] == 1 and mean.shape[1] == 3:
                out = np.repeat(out, 3, axis=1)
            elif mean.shape[1] not in (1, out.shape[1]):
                raise ValueError(
                    f"Channel mismatch for 'none' backbone: data has "
                    f"{out.shape[1]} channels, normalization expects {mean.shape[1]}."
                )
            out = (out - mean) / std

        if self.flatten:
            out = out.reshape(out.shape[0], -1)
        self.output_dim = int(out.shape[1]) if out.ndim == 2 else int(
            np.prod(out.shape[1:])
        )
        return out.astype(np.float32, copy=False)


NoneBackbone = NoBackbone


def build_none(mean=None, std=None, flatten=True, **kwargs):
    """Create the default pass-through backbone."""
    return NoBackbone(mean=mean, std=std, flatten=flatten)


__all__ = ["Backbone", "NoBackbone", "NoneBackbone", "build_none"]
