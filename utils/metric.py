"""Classification metrics and evaluation helpers for BLS experiments."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def _to_numpy(values):
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def _as_labels(values):
    values = _to_numpy(values)
    if values.ndim > 1:
        values = np.argmax(values, axis=1)
    return values.astype(np.int64, copy=False).reshape(-1)


def accuracy(model_or_y_true, X_or_y_pred, y_true=None):
    """Accuracy in percent.

    Supports both ``accuracy(model, X, y)`` and ``accuracy(y_true, y_pred)``.
    """
    if hasattr(model_or_y_true, "predict") and y_true is not None:
        y = _as_labels(y_true)
        y_pred = _as_labels(model_or_y_true.predict(X_or_y_pred))
    else:
        y = _as_labels(model_or_y_true)
        y_pred = _as_labels(X_or_y_pred)
    if y.size == 0:
        return 0.0
    return float(accuracy_score(y, y_pred) * 100.0)


def top_k_accuracy(y_true, y_proba, k=5):
    """Top-k accuracy as a fraction in [0, 1]."""
    y_true = _as_labels(y_true)
    proba = _to_numpy(y_proba)
    if proba.ndim != 2:
        raise ValueError("y_proba must be a 2-D array.")
    if y_true.size == 0:
        return 0.0
    n_classes = proba.shape[1]
    k = max(1, min(int(k), n_classes))
    top_k = np.argpartition(-proba, kth=k - 1, axis=1)[:, :k]
    hits = [y_true[i] in top_k[i] for i in range(y_true.shape[0])]
    return float(np.mean(hits))


def _infer_n_classes(y_true, y_proba=None):
    n = int(np.max(y_true)) + 1 if y_true.size else 0
    if y_proba is not None and y_proba.ndim == 2:
        n = max(n, int(y_proba.shape[1]))
    return n


def compute_metrics(
    y_true,
    y_pred,
    y_proba=None,
    n_classes=None,
    average="macro",
    include_top_k=None,
):
    """Compute standard classification metrics from labels/probabilities.

    Accuracy/precision/recall/F1/balanced accuracy are percentages; top-k
    accuracy is also reported as a percentage.
    """
    y_true = _as_labels(y_true)
    y_pred = _as_labels(y_pred)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"y_true and y_pred lengths differ: {y_true.shape[0]} vs {y_pred.shape[0]}"
        )
    proba = None if y_proba is None else _to_numpy(y_proba)
    num_classes = int(n_classes) if n_classes is not None else _infer_n_classes(
        y_true, proba
    )

    metrics = {}
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred) * 100.0)

    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_micro, r_micro, f_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    p_weight, r_weight, f_weight, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    metrics.update(
        {
            "recall_macro": float(r_macro * 100.0),
            "recall_micro": float(r_micro * 100.0),
            "recall_weighted": float(r_weight * 100.0),
            "precision_macro": float(p_macro * 100.0),
            "precision_micro": float(p_micro * 100.0),
            "precision_weighted": float(p_weight * 100.0),
            "f1_macro": float(f_macro * 100.0),
            "f1_micro": float(f_micro * 100.0),
            "f1_weighted": float(f_weight * 100.0),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_true, y_pred) * 100.0
            ),
        }
    )

    if proba is not None:
        if include_top_k is None:
            include_top_k = num_classes > 10
        if include_top_k and proba.ndim == 2 and proba.shape[1] >= 2:
            metrics["top5_accuracy"] = float(top_k_accuracy(y_true, proba, k=5) * 100.0)
            metrics["top10_accuracy"] = float(
                top_k_accuracy(y_true, proba, k=10) * 100.0
            )
    return metrics


def evaluate_model(
    model,
    X,
    y,
    n_classes=None,
    include_top_k=None,
    average="macro",
):
    """Evaluate a fitted classifier on ``X`` and ``y``.

    Returns a dict of percentage metrics compatible with the original BLS
    evaluation interface (accuracy, macro/micro precision/recall/F1, and
    top5/top10 when ``n_classes > 10`` and ``predict_proba`` is available).
    """
    y_true = _as_labels(y)
    y_pred = _to_numpy(model.predict(X))
    if y_pred.ndim > 1:
        y_pred = np.argmax(y_pred, axis=1)
    y_pred = y_pred.astype(np.int64, copy=False).reshape(-1)

    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = _to_numpy(model.predict_proba(X))
    elif hasattr(model, "decision_function"):
        scores = _to_numpy(model.decision_function(X))
        if scores.ndim == 1:
            probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -50, 50)))
            y_proba = np.column_stack([1.0 - probs, probs])
        else:
            scores = scores - scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            y_proba = exp_scores / exp_scores.sum(axis=1, keepdims=True)

    num_classes = int(n_classes) if n_classes is not None else _infer_n_classes(
        y_true, y_proba
    )
    return compute_metrics(
        y_true,
        y_pred,
        y_proba=y_proba,
        n_classes=num_classes,
        average=average,
        include_top_k=include_top_k,
    )


def format_metrics(metrics, prefix=""):
    """Format a metrics dictionary as a readable multi-line string."""
    lines = []
    title = f"{prefix} " if prefix else ""
    for key, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            lines.append(f"{title}{key}: {float(value):.4f}")
        else:
            lines.append(f"{title}{key}: {value}")
    return "\n".join(lines)


def print_metrics(metrics, prefix="", n_classes=None, logger=None):
    """Print/log metrics in a compact and human-readable form."""
    lead = f"{prefix}: " if prefix else ""
    if logger is not None:
        logger.info("%sAccuracy: %.2f%%", lead, metrics.get("accuracy", 0.0))
        for key in (
            "f1_macro", "f1_micro", "f1_weighted",
            "precision_macro", "recall_macro", "balanced_accuracy",
            "recall_micro", "precision_micro",
        ):
            if key in metrics:
                logger.info("%s%s: %.2f%%", lead, key, metrics[key])
        if n_classes is not None and n_classes > 10:
            for key in ("top5_accuracy", "top10_accuracy"):
                if key in metrics:
                    logger.info("%s%s: %.2f%%", lead, key, metrics[key])
        return

    print(f"{lead}Accuracy: {metrics.get('accuracy', 0.0):.2f}%")
    for key in (
        "f1_macro", "f1_micro", "f1_weighted",
        "precision_macro", "recall_macro", "balanced_accuracy",
        "recall_micro", "precision_micro",
    ):
        if key in metrics:
            print(f"{lead}{key}: {metrics[key]:.2f}%")
    if n_classes is not None and n_classes > 10:
        for key in ("top5_accuracy", "top10_accuracy"):
            if key in metrics:
                print(f"{lead}{key}: {metrics[key]:.2f}%")


def per_class_report(y_true, y_pred, digits=4):
    """Return sklearn's per-class classification report string."""
    return classification_report(
        _as_labels(y_true), _as_labels(y_pred), digits=digits, zero_division=0
    )


def compute_confusion_matrix(y_true, y_pred, labels=None):
    """Return the confusion matrix as an integer numpy array."""
    return confusion_matrix(_as_labels(y_true), _as_labels(y_pred), labels=labels)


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
]
