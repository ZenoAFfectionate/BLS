"""Model, JSON and experiment artifact serialization helpers."""

import json
import pickle
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np


def to_jsonable(value):
    """Recursively convert numpy / path / dataclass values to JSON-safe ones."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "__dict__"):
        return to_jsonable(vars(value))
    return str(value)


def save_json(data, path, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(data), handle, ensure_ascii=False, indent=indent)


def load_json(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def store_model(model, path):
    """Persist a fitted model using pickle (atomic write)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with tmp_path.open("wb") as handle:
            pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return path


def save_model(model, path):
    """Alias for :func:`store_model`."""
    return store_model(model, path)


def load_model(ModelClass, path=None):
    """Load a pickled model and optionally validate its class."""
    if path is None:
        path = ModelClass
        ModelClass = None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    with path.open("rb") as handle:
        model = pickle.load(handle)
    if isinstance(model, dict) and "model" in model:
        model = model["model"]
    if ModelClass is not None and not isinstance(model, ModelClass):
        raise TypeError(
            f"Expected an instance of {ModelClass.__name__}, "
            f"got {type(model).__name__}"
        )
    return model


def save_metrics(metrics, path):
    save_json(metrics, path)
    return Path(path)


def save_config(config, path):
    save_json(config, path)
    return Path(path)


__all__ = [
    "to_jsonable",
    "save_json",
    "load_json",
    "store_model",
    "save_model",
    "load_model",
    "save_metrics",
    "save_config",
]
