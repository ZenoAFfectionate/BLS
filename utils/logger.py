"""Logging helpers shared by all BLS experiments."""

import logging
import sys
from pathlib import Path


DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logger(
    name="bls",
    level="INFO",
    log_file=None,
    console=True,
    overwrite=False,
    fmt=DEFAULT_FORMAT,
    datefmt=DEFAULT_DATE_FORMAT,
):
    """Create/configure a logger with optional console and file handlers.

    Calling it again with the same name replaces only this module's handlers,
    so repeated experiments do not duplicate log lines.
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper(), None)
        if not isinstance(level, int):
            raise ValueError(f"Invalid log level: {level!r}")
    if not isinstance(level, int):
        raise ValueError(f"log level must be int or str, got {level!r}")

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)
    if console:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            log_path, mode="w" if overwrite else "a", encoding="utf-8"
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def get_logger(name="bls"):
    """Return an existing logger (creating a plain one if needed)."""
    return logging.getLogger(name)


def log_config(logger, config, title="Configuration"):
    """Log an experiment config dictionary in a readable block."""
    logger.info("%s:", title)
    if hasattr(config, "__dict__"):
        config = vars(config)
    for key in sorted(config):
        logger.info("  %-24s = %s", key, config[key])


def log_metrics(logger, metrics, prefix="metrics"):
    """Log a metrics dictionary in insertion order."""
    for key, value in metrics.items():
        if isinstance(value, float):
            logger.info("  %-18s : %.4f", key, value)
        else:
            logger.info("  %-18s : %s", key, value)
    logger.debug("%s summary: %s", prefix, metrics)


def close_logger(logger):
    """Close and remove all handlers of a logger."""
    if logger is None:
        return
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


__all__ = [
    "DEFAULT_FORMAT",
    "setup_logger",
    "get_logger",
    "log_config",
    "log_metrics",
    "close_logger",
]
