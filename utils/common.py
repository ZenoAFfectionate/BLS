"""Common experiment helpers: seeding, device selection, timing, paths."""

import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def set_seed(seed=None, deterministic=False):
    """Seed Python, NumPy and (when installed) PyTorch."""
    if seed is None:
        return None
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except AttributeError:
            pass
    return seed


def resolve_device(device=None):
    """Return a torch device string/object; defaults to CUDA when available."""
    try:
        import torch
    except ImportError:
        if device in (None, "auto", "cpu"):
            return "cpu"
        raise ImportError("PyTorch is required to use device %r." % (device,))

    if device is None or str(device).lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    device = str(device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {device!r} but CUDA is unavailable.")
    return device


class Timer:
    """Simple wall-clock timer context manager."""

    def __init__(self, name="", logger=None, verbose=False):
        self.name = name
        self.logger = logger
        self.verbose = verbose
        self.start = None
        self.end = None
        self.elapsed = None

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end = time.perf_counter()
        self.elapsed = self.end - self.start
        if self.verbose:
            message = f"{self.name or 'elapsed'}: {self.elapsed:.3f}s"
            if self.logger is not None:
                self.logger.info(message)
            else:
                print(message)
        return False

    @property
    def minutes(self):
        return None if self.elapsed is None else self.elapsed / 60.0


@contextmanager
def timed(name="", logger=None, verbose=False):
    timer = Timer(name=name, logger=logger, verbose=verbose)
    with timer:
        yield timer


def ensure_dir(path):
    """Create a directory (and parents) and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def format_duration(seconds):
    if seconds is None:
        return "n/a"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, rest = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rest:.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m {rest:.1f}s"


__all__ = [
    "set_seed",
    "resolve_device",
    "Timer",
    "timed",
    "ensure_dir",
    "format_duration",
]
