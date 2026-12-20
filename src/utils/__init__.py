"""Backward-compatible re-exports of the top-level ``utils`` package."""

from utils.common import (
    Timer,
    ensure_dir,
    format_duration,
    resolve_device,
    set_seed,
    timed,
)
from utils.logger import (
    close_logger,
    get_logger,
    log_config,
    log_metrics,
    setup_logger,
)
from utils.metric import (
    accuracy,
    classification_report,
    compute_confusion_matrix,
    compute_metrics,
    confusion_matrix,
    evaluate_model,
    format_metrics,
    per_class_report,
    print_metrics,
    top_k_accuracy,
)
from utils.registry import Registry
from utils.serialization import (
    load_json,
    load_model,
    save_config,
    save_json,
    save_metrics,
    save_model,
    store_model,
    to_jsonable,
)

__all__ = [
    "accuracy",
    "top_k_accuracy",
    "compute_metrics",
    "evaluate_model",
    "format_metrics",
    "print_metrics",
    "per_class_report",
    "compute_confusion_matrix",
    "classification_report",
    "confusion_matrix",
    "store_model",
    "load_model",
    "save_model",
    "save_json",
    "load_json",
    "save_metrics",
    "save_config",
    "to_jsonable",
    "setup_logger",
    "get_logger",
    "log_config",
    "log_metrics",
    "close_logger",
    "set_seed",
    "resolve_device",
    "Timer",
    "timed",
    "ensure_dir",
    "format_duration",
    "Registry",
]
