"""CLIP image backbone for extracting frozen image embeddings.

The adapter loads local OpenAI CLIP checkpoints (TorchScript archives or plain
state dicts) without downloading weights.  It resizes raw images with bicubic
interpolation and normalizes them using the official CLIP image statistics.
"""

from pathlib import Path

import numpy as np

from .base import Backbone


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class CLIPBackbone(Backbone):
    """Frozen CLIP visual encoder used as a feature extractor."""

    name = "clip"
    mean = CLIP_MEAN
    std = CLIP_STD
    input_size = 224
    output_dim = 512

    def __init__(
        self,
        model_name="ViT-B/16",
        checkpoint=None,
        cache_dir=None,
        normalize=True,
        **kwargs,
    ):
        self.model_name = str(model_name)
        self.checkpoint = None if checkpoint is None else str(checkpoint)
        self.cache_dir = (
            Path(cache_dir).expanduser()
            if cache_dir is not None
            else Path.home() / ".cache" / "clip"
        )
        self.normalize = bool(normalize)
        self.input_size = int(kwargs.get("input_size", self.input_size) or 224)
        self.model = None
        self._model_device = None
        self._loaded_checkpoint = None

    def _resolve_checkpoint(self):
        raw = self.checkpoint if self.checkpoint else self.model_name
        path = Path(raw).expanduser()
        if path.is_file():
            return path
        name = raw.replace("/", "-").replace("@", "-")
        candidates = [
            self.cache_dir / f"{name}.pt",
            self.cache_dir / f"{name}.pth",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            "CLIP checkpoint not found for %r. Checked: %s. "
            "Pass checkpoint=/path/to/ViT-B-16.pt or place it in %s."
            % (
                raw,
                ", ".join(str(candidate) for candidate in candidates),
                self.cache_dir,
            )
        )

    @staticmethod
    def _checkpoint_state_dict(checkpoint_path):
        import torch

        try:
            loaded = torch.jit.load(str(checkpoint_path), map_location="cpu")
        except Exception:
            loaded = torch.load(
                str(checkpoint_path), map_location="cpu", weights_only=False
            )
        if hasattr(loaded, "state_dict"):
            state_dict = loaded.state_dict()
        elif isinstance(loaded, dict) and "state_dict" in loaded:
            state_dict = loaded["state_dict"]
        elif isinstance(loaded, dict):
            state_dict = loaded
        else:
            raise TypeError(
                "Unsupported CLIP checkpoint object: %s"
                % type(loaded).__name__
            )

        cleaned = {}
        for key, value in state_dict.items():
            if key.startswith("module."):
                key = key[len("module."):]
            if key in ("input_resolution", "context_length", "vocab_size"):
                continue
            cleaned[key] = value
        return cleaned

    def _ensure_model(self, device):
        if self.model is None:
            from .clip.model import build_model

            checkpoint = self._resolve_checkpoint()
            state_dict = self._checkpoint_state_dict(checkpoint)
            self.model = build_model(state_dict).float().eval()
            self._loaded_checkpoint = checkpoint
        if self._model_device != device:
            self.model = self.model.to(device)
            self._model_device = device
        return self.model

    def to_normalized_tensor(self, images):
        import torch
        import torch.nn.functional as F

        arr = images.detach().cpu().numpy() if hasattr(images, "detach") else np.asarray(images)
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
                f"Expected 3-D or 4-D images for backbone 'clip', "
                f"got shape {arr.shape}"
            )

        is_uint8 = arr.dtype == np.uint8
        tensor = torch.as_tensor(
            np.ascontiguousarray(arr), dtype=torch.float32
        )
        if arr.size == 0:
            return tensor
        if is_uint8 or float(tensor.max()) > 1.0:
            tensor = tensor / 255.0
        if tensor.shape[1] == 1:
            tensor = tensor.repeat(1, 3, 1, 1)
        elif tensor.shape[1] != 3:
            raise ValueError(
                f"Backbone 'clip' expects 3 channels, got {tensor.shape[1]}"
            )

        size = int(self.input_size)
        if tuple(tensor.shape[-2:]) != (size, size):
            tensor = F.interpolate(
                tensor,
                size=(size, size),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        mean = torch.as_tensor(self.mean, dtype=torch.float32).reshape(1, 3, 1, 1)
        std = torch.as_tensor(self.std, dtype=torch.float32).reshape(1, 3, 1, 1)
        return (tensor - mean) / std

    def forward(self, images):
        model = self._ensure_model(images.device)
        features = model.encode_image(images)
        if self.normalize:
            features = features / features.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-12)
        return features


def build_clip(**kwargs):
    return CLIPBackbone(**kwargs)


__all__ = ["CLIPBackbone", "build_clip", "CLIP_MEAN", "CLIP_STD"]
