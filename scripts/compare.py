#!/usr/bin/env python
"""Compare BLS, TRBLS, AttnBLS, AttnMapBLS, FFN and ELM across datasets and backbones.

Examples
--------
Quick local check with the built-in synthetic dataset (no torch required)::

    python scripts/compare.py \
        --datasets synthetic --backbones none \
        --feature_times 2 --enhance_times 2 --feature_size 64 \
        --synthetic_train 800 --synthetic_test 300

Torchvision datasets with the default pass-through backbone::

    python scripts/compare.py \
        --datasets MNIST FashionMNIST CIFAR10 CIFAR100 \
        --backbones none --data_root ./data

With backbones registered in ``src.backbone`` (e.g. resnet / clip)::

    python scripts/compare.py \
        --datasets CIFAR10 --backbones none resnet clip \
        --backbone_kwargs '{"model_name": "resnet18"}'
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backbone import available_backbones, build_backbone
from src.dataset.data_loader import (
    available_datasets,
    extract_data,
    get_dataset,
    get_dataset_spec,
)
from src.model import (
    BLS_FAMILY,
    MODEL_ORDER,
    build_configured_model,
    options_from_args,
)
from src.utils import evaluate_model


MODEL_ORDER = list(MODEL_ORDER)
BASE_FIELDS = [
    "dataset",
    "backbone",
    "model",
    "seed",
    "n_classes",
    "n_train",
    "n_test",
    "input_dim",
    "feature_dim",
    "feature_times",
    "enhance_times",
    "feature_size",
    "enhance_size",
    "mapping_function",
    "enhance_function",
    "reg",
    "use_sparse",
    "input_preprocess",
    "input_representation",
    "fisher_reg",
    "residual_components",
    "residual_energy_ratio",
    "supervised_features",
    "supervised_epochs",
    "supervised_batch_size",
    "supervised_learning_rate",
    "supervised_weight_decay",
    "supervised_preprocess",
    "node_mode",
    "learnable_nodes",
    "node_learning_epochs",
    "node_learning_batch_size",
    "node_learning_learning_rate",
    "node_learning_weight_decay",
    "class_weight_beta",
    "attention_stages",
    "attention_query",
    "attention_scale",
    "attention_prior",
    "attention_temperature",
    "attention_anchor_mode",
    "attention_n_anchors",
    "attention_rank",
    "attention_value_dim",
    "attention_map_temperature",
    "attention_whiten",
    "attention_kmeans_iters",
    "attention_projection",
    "attention_fisher_reg",
    "attention_input_calibration",
    "attention_input_scale",
    "attention_input_reg",
    "transductive_rounds",
    "transductive_neighbors",
    "transductive_bandwidth",
    "transductive_temperature",
    "transductive_damping",
    "transductive_sinkhorn_steps",
    "ffn_hidden_dims",
    "ffn_activation",
    "ffn_learning_rate",
    "ffn_epochs",
    "ffn_batch_size",
    "ffn_weight_decay",
    "ffn_dropout",
    "elm_hidden",
    "elm_activation",
    "elm_orthogonalize",
    "train_time_s",
    "predict_time_s",
]
METRIC_ORDER = [
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_micro",
    "recall_micro",
    "f1_micro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
    "top5_accuracy",
    "top10_accuracy",
]
METRIC_LABELS = {
    "accuracy": "Accuracy (%)",
    "balanced_accuracy": "Balanced Accuracy (%)",
    "precision_macro": "Precision (macro, %)",
    "recall_macro": "Recall (macro, %)",
    "f1_macro": "F1 (macro, %)",
    "precision_micro": "Precision (micro, %)",
    "recall_micro": "Recall (micro, %)",
    "f1_micro": "F1 (micro, %)",
    "precision_weighted": "Precision (weighted, %)",
    "recall_weighted": "Recall (weighted, %)",
    "f1_weighted": "F1 (weighted, %)",
    "top5_accuracy": "Top-5 Accuracy (%)",
    "top10_accuracy": "Top-10 Accuracy (%)",
}
CORE_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "recall_macro",
    "f1_macro",
    "precision_macro",
]
OVERVIEW_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
]



def auto_or_int(value):
    if str(value).strip().lower() == "auto":
        return "auto"
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "expected an integer or 'auto', got %r" % (value,)
        ) from exc


def positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "expected a positive integer, got %r" % (value,)
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            "expected a positive integer, got %r" % (value,)
        )
    return parsed


def hidden_dims_arg(value):
    if isinstance(value, (list, tuple)):
        return tuple(int(item) for item in value)
    text = str(value).strip()
    if text.lower() in ("none", "linear", ""):
        return ()
    try:
        dims = tuple(
            int(part.strip()) for part in text.split(",") if part.strip()
        )
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "expected comma-separated hidden widths, got %r" % (value,)
        ) from exc
    if not dims or any(dim <= 0 for dim in dims):
        raise argparse.ArgumentTypeError(
            "expected comma-separated positive hidden widths, got %r"
            % (value,)
        )
    return dims


def positive_int_or_none(value):
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "expected a non-negative integer, got %r" % (value,)
        ) from exc
    return parsed if parsed > 0 else None


def parse_json_object(text, name):
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "%s must be a valid JSON object: %s" % (name, exc)
        ) from exc
    if not isinstance(value, dict):
        raise ValueError("%s must decode to a JSON object/dict." % name)
    return value


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Compare BLS, TRBLS, AttnBLS, AttnMapBLS, FFN and ELM across "
            "datasets and backbones."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["synthetic"],
        help="Dataset names. Built-ins: %s plus 'synthetic'."
        % ", ".join(available_datasets()),
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["none"],
        help="Registered backbones (currently: %s)."
        % ", ".join(available_backbones()),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["bls", "attnbls"],
        choices=MODEL_ORDER,
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
        help="Random seeds; defaults to 5 seeds (0-4) for mean/std reporting.",
    )

    # Shared BLS / AttnBLS hyperparameters.
    parser.add_argument("--feature_times", type=positive_int, default=10)
    parser.add_argument("--enhance_times", type=positive_int, default=10)
    parser.add_argument("--feature_size", type=auto_or_int, default=1024)
    parser.add_argument("--enhance_size", type=positive_int, default=None)
    parser.add_argument("--mapping_func", type=str, default="gelu")
    parser.add_argument("--enhance_func", type=str, default="gelu")
    parser.add_argument("--reg", type=float, default=10.0)
    parser.add_argument("--sparse", action="store_true", default=False)

    # Optional feature-pipeline extensions (BLS model family).
    parser.add_argument(
        "--input_preprocess",
        type=str,
        default="none",
        choices=["none", "center", "center_l2"],
    )
    parser.add_argument(
        "--input_representation",
        type=str,
        default="none",
        choices=["none", "fisher_residual_pca"],
    )
    parser.add_argument("--fisher_reg", type=float, default=0.01)
    parser.add_argument("--residual_components", type=positive_int, default=64)
    parser.add_argument("--residual_energy_ratio", type=float, default=0.1)
    parser.add_argument("--supervised_features", type=int, default=0)
    parser.add_argument("--supervised_epochs", type=positive_int, default=45)
    parser.add_argument(
        "--supervised_batch_size", type=positive_int, default=512
    )
    parser.add_argument(
        "--supervised_learning_rate", type=float, default=1e-3
    )
    parser.add_argument(
        "--supervised_weight_decay", type=float, default=1e-5
    )
    parser.add_argument(
        "--supervised_preprocess",
        type=str,
        default="center_l2",
        choices=["none", "center", "center_l2"],
    )
    parser.add_argument(
        "--node_mode",
        type=str,
        default="fix",
        choices=["fix", "learn"],
        help="Node projection weights: fixed or learned",
    )
    parser.add_argument(
        "--learnable_nodes",
        action="store_true",
        default=False,
        help="Legacy alias for --node_mode learn",
    )
    parser.add_argument(
        "--node_learning_epochs", type=positive_int, default=10
    )
    parser.add_argument(
        "--node_learning_batch_size", type=positive_int, default=256
    )
    parser.add_argument(
        "--node_learning_learning_rate", type=float, default=1e-3
    )
    parser.add_argument(
        "--node_learning_weight_decay", type=float, default=1e-5
    )

    # AttnBLS hyperparameters.
    parser.add_argument("--attention_stages", type=str, default="both")
    parser.add_argument(
        "--attention_query",
        type=str,
        default="fisher",
        choices=["fisher", "variance", "random"],
    )
    parser.add_argument("--attention_scale", type=float, default=0.1)
    parser.add_argument("--attention_prior", type=float, default=0.2)
    parser.add_argument("--attention_temperature", type=float, default=2.0)

    # AttnMapBLS attention-map hyperparameters.
    parser.add_argument(
        "--attention_anchor_mode",
        type=str,
        default="both",
        choices=["prototype", "kmeans", "both"],
    )
    parser.add_argument("--attention_n_anchors", type=positive_int, default=32)
    parser.add_argument("--attention_rank", type=positive_int, default=64)
    parser.add_argument(
        "--attention_value_dim", type=positive_int, default=64
    )
    parser.add_argument("--attention_map_temperature", type=float, default=1.0)
    parser.add_argument(
        "--attention_whiten",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--attention_kmeans_iters", type=int, default=15)
    parser.add_argument(
        "--attention_projection",
        type=str,
        default="pca",
        choices=["pca", "fisher"],
    )
    parser.add_argument("--attention_fisher_reg", type=float, default=0.1)
    parser.add_argument(
        "--attention_input_calibration",
        type=str,
        default="none",
        choices=["none", "fisher"],
    )
    parser.add_argument("--attention_input_scale", type=float, default=0.5)
    parser.add_argument("--attention_input_reg", type=float, default=0.01)

    # TRBLS transductive refinement hyperparameters.
    parser.add_argument("--transductive_rounds", type=int, default=1)
    parser.add_argument("--transductive_neighbors", type=int, default=20)
    parser.add_argument("--transductive_bandwidth", type=float, default=0.08)
    parser.add_argument("--transductive_temperature", type=float, default=0.4)
    parser.add_argument("--transductive_damping", type=float, default=0.05)
    parser.add_argument("--transductive_sinkhorn_steps", type=int, default=100)

    # ELM class-frequency weighting.
    parser.add_argument("--class_weight_beta", type=float, default=0.5)

    # FFN baseline (iteratively trained).
    parser.add_argument(
        "--ffn_hidden_dims",
        type=hidden_dims_arg,
        default=(256, 256),
        help="Comma-separated hidden widths; 'none' = linear probe.",
    )
    parser.add_argument("--ffn_activation", type=str, default="relu")
    parser.add_argument("--ffn_learning_rate", type=float, default=1e-3)
    parser.add_argument("--ffn_epochs", type=positive_int, default=60)
    parser.add_argument("--ffn_batch_size", type=positive_int, default=256)
    parser.add_argument("--ffn_weight_decay", type=float, default=1e-4)
    parser.add_argument("--ffn_dropout", type=float, default=0.0)

    # ELM baseline (closed-form).
    parser.add_argument("--elm_hidden", type=positive_int, default=1024)
    parser.add_argument("--elm_activation", type=str, default="relu")
    parser.add_argument(
        "--elm_orthogonalize", action="store_true", default=False
    )

    # Dataset options.
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--no_download", action="store_true", default=False)
    parser.add_argument(
        "--max_train_samples",
        type=positive_int_or_none,
        default=None,
        help="Optional stratified cap on training samples.",
    )
    parser.add_argument(
        "--max_test_samples",
        type=positive_int_or_none,
        default=None,
        help="Optional stratified cap on test samples.",
    )

    # Synthetic dataset options.
    parser.add_argument("--synthetic_train", type=positive_int, default=1500)
    parser.add_argument("--synthetic_test", type=positive_int, default=500)
    parser.add_argument("--synthetic_features", type=positive_int, default=64)
    parser.add_argument("--synthetic_classes", type=positive_int, default=10)
    parser.add_argument("--synthetic_informative", type=positive_int, default=20)
    parser.add_argument("--synthetic_redundant", type=int, default=10)
    parser.add_argument("--synthetic_clusters", type=positive_int, default=1)
    parser.add_argument("--synthetic_sep", type=float, default=1.0)

    # Backbone options.
    parser.add_argument("--backbone_batch_size", type=positive_int, default=64)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--backbone_kwargs",
        type=str,
        default="{}",
        help="JSON dict passed to build_backbone().",
    )
    parser.add_argument(
        "--feature_cache_dir",
        type=str,
        default=str(PROJECT_ROOT / "result" / "feature_cache"),
        help="Directory for caching extracted features (pass '' to disable).",
    )

    # Output.
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(PROJECT_ROOT / "result"),
        help=(
            "Root result directory; each experiment is written to a "
            "meaningful dataset/backbone subfolder below it."
        ),
    )
    parser.add_argument("--fail_fast", action="store_true", default=False)
    return parser


def canonical_dataset(name):
    text = str(name).strip()
    if text.lower() == "synthetic":
        return "synthetic"
    for candidate in available_datasets():
        if candidate.lower() == text.lower():
            return candidate
    raise ValueError(
        "Unknown dataset %r. Available: %s, synthetic"
        % (name, ", ".join(available_datasets()))
    )


def canonical_backbone(name):
    text = str(name).strip().lower()
    if text in available_backbones():
        return text
    raise ValueError(
        "Unknown backbone %r. Available: %s"
        % (name, ", ".join(available_backbones()))
    )


def experiment_slug(datasets, backbones, overrides=None):
    """Build a readable folder name such as ``cifar10_clip``."""
    dataset_part = "_".join(str(name).strip().lower() for name in datasets)
    backbone_part = "_".join(str(name).strip().lower() for name in backbones)
    parts = [part for part in (dataset_part, backbone_part) if part]
    model_name = (overrides or {}).get("model_name")
    if model_name:
        tag = "".join(
            ch.lower() for ch in str(model_name) if ch.isalnum()
        )
        if tag and tag not in parts:
            parts.append(tag)
    return "_".join(parts) if parts else "experiment"


def resolve_output_dir(args, datasets, backbones, overrides=None):
    root = Path(args.output_dir).expanduser()
    slug = experiment_slug(datasets, backbones, overrides)
    if root.name == slug:
        return root
    return root / slug


def stratified_subsample(y, max_samples, seed):
    """Return deterministic class-proportional indices (or all indices)."""
    y = np.asarray(y).reshape(-1)
    n = y.shape[0]
    if max_samples is None or max_samples >= n or max_samples <= 0:
        return np.arange(n)
    rng = np.random.RandomState(int(seed))
    classes, counts = np.unique(y, return_counts=True)
    if max_samples < classes.size:
        return np.sort(rng.choice(n, size=max_samples, replace=False))

    quotas = np.maximum(
        np.floor(counts * (max_samples / float(n))).astype(int), 1
    )
    quotas = np.minimum(quotas, counts)
    while quotas.sum() > max_samples:
        adjustable = np.where(quotas > 1)[0]
        if adjustable.size == 0:
            break
        j = adjustable[np.argmax(quotas[adjustable])]
        quotas[j] -= 1
    while quotas.sum() < max_samples:
        remaining = counts - quotas
        candidates = np.where(remaining > 0)[0]
        if candidates.size == 0:
            break
        j = candidates[np.argmax(remaining[candidates])]
        quotas[j] += 1

    chunks = []
    for cls, quota in zip(classes, quotas):
        cls_indices = np.where(y == cls)[0]
        chunks.append(rng.choice(cls_indices, size=int(quota), replace=False))
    indices = np.concatenate(chunks)
    rng.shuffle(indices)
    return indices


def make_synthetic_dataset(args, seed):
    """Create a lightweight 2-D classification dataset (no torch needed)."""
    from sklearn.datasets import make_classification

    n_classes = int(args.synthetic_classes)
    n_clusters = int(args.synthetic_clusters)
    n_features = max(2, int(args.synthetic_features))
    n_informative = min(
        max(1, int(args.synthetic_informative)), n_features
    )
    n_redundant = min(
        max(0, int(args.synthetic_redundant or 0)),
        n_features - n_informative,
    )
    required_bits = max(
        1, int(np.ceil(np.log2(max(2, n_classes * n_clusters))))
    )
    if n_informative < required_bits:
        n_informative = min(n_features, required_bits)
    if n_informative + n_redundant > n_features:
        n_redundant = max(0, n_features - n_informative)

    n_total = int(args.synthetic_train) + int(args.synthetic_test)
    X, y = make_classification(
        n_samples=n_total,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_classes=n_classes,
        n_clusters_per_class=n_clusters,
        class_sep=float(args.synthetic_sep),
        random_state=int(seed),
    )
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    n_train = int(args.synthetic_train)
    X_train, y_train = X[:n_train], y[:n_train]
    X_test, y_test = X[n_train:], y[n_train:]

    train_idx = stratified_subsample(
        y_train, args.max_train_samples, seed + 101
    )
    test_idx = stratified_subsample(
        y_test, args.max_test_samples, seed + 202
    )
    return (
        X_train[train_idx],
        y_train[train_idx],
        X_test[test_idx],
        y_test[test_idx],
        n_classes,
        {"mean": None, "std": None},
    )


def load_raw_dataset(dataset_name, args, data_seed):
    """Return raw train/test arrays, class count and normalization info."""
    if dataset_name == "synthetic":
        return make_synthetic_dataset(args, data_seed)

    np.random.seed(int(data_seed))
    train_loader, test_loader, n_classes = get_dataset(
        dataset_name,
        data_root=args.data_root,
        train=True,
        preprocess="raw",
        shuffle=False,
        download=not args.no_download,
    )
    X_train, y_train = extract_data(train_loader)
    X_test, y_test = extract_data(test_loader)

    train_idx = stratified_subsample(
        y_train, args.max_train_samples, data_seed + 101
    )
    test_idx = stratified_subsample(
        y_test, args.max_test_samples, data_seed + 202
    )
    spec = get_dataset_spec(dataset_name)
    return (
        np.asarray(X_train[train_idx], dtype=np.float32),
        np.asarray(y_train[train_idx], dtype=np.int64),
        np.asarray(X_test[test_idx], dtype=np.float32),
        np.asarray(y_test[test_idx], dtype=np.int64),
        int(n_classes),
        {"mean": spec.mean, "std": spec.std},
    )


def build_backbone_instance(backbone_name, meta, overrides):
    kwargs = dict(overrides)
    if backbone_name == "none":
        if "mean" not in kwargs and meta.get("mean") is not None:
            kwargs["mean"] = meta["mean"]
        if "std" not in kwargs and meta.get("std") is not None:
            kwargs["std"] = meta["std"]
    return build_backbone(backbone_name, **kwargs)


def extract_features(raw_X, backbone_name, meta, args, overrides):
    backbone = build_backbone_instance(backbone_name, meta, overrides)
    features = backbone.extract_features(
        raw_X, batch_size=args.backbone_batch_size, device=args.device
    )
    return np.asarray(features, dtype=np.float32)


def feature_cache_path(
    cache_dir, dataset_name, backbone_name, overrides, args, data_seed
):
    signature = {
        "dataset": dataset_name,
        "backbone": backbone_name,
        "backbone_kwargs": overrides,
        "data_root": None if args.data_root is None else str(
            Path(args.data_root).resolve()
        ),
        "no_download": bool(args.no_download),
        "max_train_samples": args.max_train_samples,
        "max_test_samples": args.max_test_samples,
        "synthetic": {
            "train": args.synthetic_train,
            "test": args.synthetic_test,
            "features": args.synthetic_features,
            "classes": args.synthetic_classes,
            "informative": args.synthetic_informative,
            "redundant": args.synthetic_redundant,
            "clusters": args.synthetic_clusters,
            "sep": args.synthetic_sep,
        },
        "data_seed": int(data_seed),
    }
    payload = json.dumps(signature, sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.md5(payload).hexdigest()[:12]
    filename = "%s_%s_%s.npz" % (
        dataset_name.lower(),
        backbone_name.replace("/", "_"),
        digest,
    )
    return Path(cache_dir) / filename


def load_features(dataset_name, backbone_name, args, overrides, data_seed):
    cache_path = None
    if args.feature_cache_dir:
        cache_dir = Path(args.feature_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = feature_cache_path(
            cache_dir,
            dataset_name,
            backbone_name,
            overrides,
            args,
            data_seed,
        )
        if cache_path.exists():
            cached = np.load(cache_path, allow_pickle=False)
            print("  [cache] loaded %s" % cache_path.name, flush=True)
            return (
                cached["X_train"],
                cached["y_train"],
                cached["X_test"],
                cached["y_test"],
                int(cached["n_classes"]),
            )

    X_train, y_train, X_test, y_test, n_classes, meta = load_raw_dataset(
        dataset_name, args, data_seed
    )
    print(
        "  [data] raw train=%s test=%s input_shape=%s"
        % (X_train.shape, X_test.shape, tuple(X_train.shape[1:])),
        flush=True,
    )
    F_train = extract_features(
        X_train, backbone_name, meta, args, overrides
    )
    F_test = extract_features(X_test, backbone_name, meta, args, overrides)
    print(
        "  [features] train=%s test=%s" % (F_train.shape, F_test.shape),
        flush=True,
    )
    if cache_path is not None:
        np.savez(
            cache_path,
            X_train=F_train,
            y_train=np.asarray(y_train, dtype=np.int64),
            X_test=F_test,
            y_test=np.asarray(y_test, dtype=np.int64),
            n_classes=np.int64(n_classes),
        )
    return F_train, y_train, F_test, y_test, n_classes


def build_model_instance(
    model_name, n_classes, args, seed, cls_num_list=None
):
    return build_configured_model(
        model_name,
        n_classes=int(n_classes),
        seed=seed,
        cls_num_list=cls_num_list,
        options=options_from_args(args, model_name),
    )


def make_result_row(
    dataset_name,
    backbone_name,
    model_name,
    seed,
    n_classes,
    X_train,
    X_test,
    model,
    args,
    metrics,
    train_time,
    predict_time,
):
    feature_dim = getattr(model, "feature_dim_", None)
    if feature_dim is None and getattr(model, "W", None) is not None:
        feature_dim = int(model.W.shape[0])
    row = {
        "dataset": dataset_name,
        "backbone": backbone_name,
        "model": model_name,
        "seed": int(seed),
        "n_classes": int(n_classes),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "input_dim": int(X_train.shape[1]),
        "feature_dim": (
            int(feature_dim) if feature_dim is not None else ""
        ),
        "feature_times": args.feature_times,
        "enhance_times": args.enhance_times,
        "feature_size": args.feature_size,
        "enhance_size": args.enhance_size,
        "mapping_function": args.mapping_func,
        "enhance_function": args.enhance_func,
        "reg": args.reg if model_name != "ffn" else "",
        "use_sparse": (
            bool(args.sparse)
            if model_name in BLS_FAMILY
            else ""
        ),
        "input_preprocess": (
            args.input_preprocess
            if model_name in BLS_FAMILY
            else ""
        ),
        "input_representation": (
            args.input_representation
            if model_name in BLS_FAMILY
            else ""
        ),
        "fisher_reg": (
            args.fisher_reg
            if model_name in BLS_FAMILY
            and args.input_representation == "fisher_residual_pca"
            else ""
        ),
        "residual_components": (
            args.residual_components
            if model_name in BLS_FAMILY
            and args.input_representation == "fisher_residual_pca"
            else ""
        ),
        "residual_energy_ratio": (
            args.residual_energy_ratio
            if model_name in BLS_FAMILY
            and args.input_representation == "fisher_residual_pca"
            else ""
        ),
        "supervised_features": (
            args.supervised_features
            if model_name in BLS_FAMILY
            else ""
        ),
        "supervised_epochs": (
            args.supervised_epochs
            if model_name in BLS_FAMILY
            and args.supervised_features > 0
            else ""
        ),
        "supervised_batch_size": (
            args.supervised_batch_size
            if model_name in BLS_FAMILY
            and args.supervised_features > 0
            else ""
        ),
        "supervised_learning_rate": (
            args.supervised_learning_rate
            if model_name in BLS_FAMILY
            and args.supervised_features > 0
            else ""
        ),
        "supervised_weight_decay": (
            args.supervised_weight_decay
            if model_name in BLS_FAMILY
            and args.supervised_features > 0
            else ""
        ),
        "supervised_preprocess": (
            args.supervised_preprocess
            if model_name in BLS_FAMILY
            and args.supervised_features > 0
            else ""
        ),
        "node_mode": (
            (
                "learn"
                if args.node_mode == "learn" or args.learnable_nodes
                else "fix"
            )
            if model_name in BLS_FAMILY
            else ""
        ),
        "learnable_nodes": (
            (
                args.node_mode == "learn" or args.learnable_nodes
            )
            if model_name in BLS_FAMILY
            else ""
        ),
        "node_learning_epochs": (
            args.node_learning_epochs
            if model_name in BLS_FAMILY
            and (args.node_mode == "learn" or args.learnable_nodes)
            else ""
        ),
        "node_learning_batch_size": (
            args.node_learning_batch_size
            if model_name in BLS_FAMILY
            and (args.node_mode == "learn" or args.learnable_nodes)
            else ""
        ),
        "node_learning_learning_rate": (
            args.node_learning_learning_rate
            if model_name in BLS_FAMILY
            and (args.node_mode == "learn" or args.learnable_nodes)
            else ""
        ),
        "node_learning_weight_decay": (
            args.node_learning_weight_decay
            if model_name in BLS_FAMILY
            and (args.node_mode == "learn" or args.learnable_nodes)
            else ""
        ),
        "class_weight_beta": (
            args.class_weight_beta if model_name == "elm" else ""
        ),
        "attention_stages": (
            args.attention_stages
            if model_name in ("attnbls", "attnmapbls")
            else ""
        ),
        "attention_query": (
            args.attention_query if model_name == "attnbls" else ""
        ),
        "attention_scale": (
            args.attention_scale if model_name == "attnbls" else ""
        ),
        "attention_prior": (
            args.attention_prior if model_name == "attnbls" else ""
        ),
        "attention_temperature": (
            args.attention_temperature if model_name == "attnbls" else ""
        ),
        "attention_anchor_mode": (
            args.attention_anchor_mode if model_name == "attnmapbls" else ""
        ),
        "attention_n_anchors": (
            args.attention_n_anchors if model_name == "attnmapbls" else ""
        ),
        "attention_rank": (
            args.attention_rank if model_name == "attnmapbls" else ""
        ),
        "attention_value_dim": (
            args.attention_value_dim if model_name == "attnmapbls" else ""
        ),
        "attention_map_temperature": (
            args.attention_map_temperature
            if model_name == "attnmapbls"
            else ""
        ),
        "attention_whiten": (
            bool(args.attention_whiten)
            if model_name == "attnmapbls"
            else ""
        ),
        "attention_kmeans_iters": (
            args.attention_kmeans_iters
            if model_name == "attnmapbls"
            else ""
        ),
        "attention_projection": (
            args.attention_projection if model_name == "attnmapbls" else ""
        ),
        "attention_fisher_reg": (
            args.attention_fisher_reg if model_name == "attnmapbls" else ""
        ),
        "attention_input_calibration": (
            args.attention_input_calibration
            if model_name == "attnmapbls"
            else ""
        ),
        "attention_input_scale": (
            args.attention_input_scale if model_name == "attnmapbls" else ""
        ),
        "attention_input_reg": (
            args.attention_input_reg if model_name == "attnmapbls" else ""
        ),
        "transductive_rounds": (
            args.transductive_rounds if model_name == "trbls" else ""
        ),
        "transductive_neighbors": (
            args.transductive_neighbors if model_name == "trbls" else ""
        ),
        "transductive_bandwidth": (
            args.transductive_bandwidth if model_name == "trbls" else ""
        ),
        "transductive_temperature": (
            args.transductive_temperature if model_name == "trbls" else ""
        ),
        "transductive_damping": (
            args.transductive_damping if model_name == "trbls" else ""
        ),
        "transductive_sinkhorn_steps": (
            args.transductive_sinkhorn_steps if model_name == "trbls" else ""
        ),
        "ffn_hidden_dims": (
            ",".join(str(dim) for dim in args.ffn_hidden_dims) or "linear"
            if model_name == "ffn"
            else ""
        ),
        "ffn_activation": args.ffn_activation if model_name == "ffn" else "",
        "ffn_learning_rate": (
            args.ffn_learning_rate if model_name == "ffn" else ""
        ),
        "ffn_epochs": args.ffn_epochs if model_name == "ffn" else "",
        "ffn_batch_size": args.ffn_batch_size if model_name == "ffn" else "",
        "ffn_weight_decay": (
            args.ffn_weight_decay if model_name == "ffn" else ""
        ),
        "ffn_dropout": args.ffn_dropout if model_name == "ffn" else "",
        "elm_hidden": args.elm_hidden if model_name == "elm" else "",
        "elm_activation": args.elm_activation if model_name == "elm" else "",
        "elm_orthogonalize": (
            bool(args.elm_orthogonalize) if model_name == "elm" else ""
        ),
        "train_time_s": round(float(train_time), 4),
        "predict_time_s": round(float(predict_time), 4),
    }
    row.update(metrics)
    return row


def _group_results(results):
    grouped = {}
    order = []
    for row in results:
        key = (row["dataset"], row["backbone"])
        if key not in grouped:
            grouped[key] = {}
            order.append(key)
        grouped[key].setdefault(row["model"], []).append(row)
    return order, grouped


def _metric_values(rows, key):
    return [
        float(row[key])
        for row in rows
        if row.get(key) not in (None, "")
    ]


def _mean_std(values):
    if not values:
        return None
    mean = float(np.mean(values))
    std = float(np.std(values)) if len(values) > 1 else 0.0
    return mean, std


def _ordered_models(by_model):
    ordered = [name for name in MODEL_ORDER if name in by_model]
    ordered.extend(sorted(name for name in by_model if name not in MODEL_ORDER))
    return ordered


def _paired_deltas(by_model, key, model_name="attnbls", baseline="bls"):
    bls_rows = by_model.get(baseline, [])
    model_rows = by_model.get(model_name, [])
    if not bls_rows or not model_rows:
        return []
    bls_by_seed = {
        row["seed"]: float(row[key])
        for row in bls_rows
        if row.get(key) not in (None, "")
    }
    model_by_seed = {
        row["seed"]: float(row[key])
        for row in model_rows
        if row.get(key) not in (None, "")
    }
    common = sorted(set(bls_by_seed) & set(model_by_seed))
    return [model_by_seed[seed] - bls_by_seed[seed] for seed in common]


def _present_metrics(results):
    present = []
    for key in METRIC_ORDER:
        if any(row.get(key) not in (None, "") for row in results):
            present.append(key)
    for row in results:
        for key in row:
            if key in BASE_FIELDS or key in present:
                continue
            if key in ("train_time_s", "predict_time_s"):
                continue
            present.append(key)
    return present


def summarize_results(results):
    order, grouped = _group_results(results)
    metrics = _present_metrics(results)
    numeric_keys = metrics + ["train_time_s", "predict_time_s"]
    summary = []
    for dataset_name, backbone_name in order:
        by_model = grouped[(dataset_name, backbone_name)]
        models_present = _ordered_models(by_model)
        all_rows = [
            row
            for model_name in models_present
            for row in by_model[model_name]
        ]
        first = all_rows[0] if all_rows else {}
        entry = {
            "dataset": dataset_name,
            "backbone": backbone_name,
            "n_classes": first.get("n_classes", ""),
            "n_train": first.get("n_train", ""),
            "n_test": first.get("n_test", ""),
            "input_dim": first.get("input_dim", ""),
        }
        for model_name in models_present:
            rows = by_model.get(model_name, [])
            entry["%s_n_runs" % model_name] = len(rows)
            for key in numeric_keys:
                stats = _mean_std(_metric_values(rows, key))
                if stats is None:
                    entry["%s_%s_mean" % (model_name, key)] = ""
                    entry["%s_%s_std" % (model_name, key)] = ""
                else:
                    entry["%s_%s_mean" % (model_name, key)] = round(
                        stats[0], 2
                    )
                    entry["%s_%s_std" % (model_name, key)] = round(
                        stats[1], 2
                    )
        for key in numeric_keys:
            stats = _mean_std(_paired_deltas(by_model, key))
            if stats is None:
                entry["delta_%s_mean" % key] = ""
                entry["delta_%s_std" % key] = ""
            else:
                entry["delta_%s_mean" % key] = round(stats[0], 2)
                entry["delta_%s_std" % key] = round(stats[1], 2)
        for model_name in models_present:
            if model_name == "bls":
                continue
            for key in numeric_keys:
                stats = _mean_std(
                    _paired_deltas(by_model, key, model_name=model_name)
                )
                prefix = "delta_%s_%s" % (model_name, key)
                if stats is None:
                    entry[prefix + "_mean"] = ""
                    entry[prefix + "_std"] = ""
                else:
                    entry[prefix + "_mean"] = round(stats[0], 2)
                    entry[prefix + "_std"] = round(stats[1], 2)
        summary.append(entry)
    return summary


def _md_cell(value):
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def _md_table(headers, aligns, rows):
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(c) for c in row) + " |")
    return "\n".join(lines)


def format_stats(values, digits=2, signed=False):
    stats = _mean_std(values)
    if stats is None:
        return "—"
    mean, std = stats
    if abs(mean) < 0.5 * (10 ** (-digits)):
        mean = 0.0
    text = (
        f"{mean:+.{digits}f}" if signed else f"{mean:.{digits}f}"
    )
    if len(values) > 1:
        text += f" ± {std:.{digits}f}"
    return text


def _model_comparison_cells(by_model, key, digits=2, higher_is_better=True):
    """Return per-model formatted cells and paired deltas against BLS."""
    models_present = _ordered_models(by_model)
    values = {
        model_name: _metric_values(by_model.get(model_name, []), key)
        for model_name in models_present
    }
    stats = {name: _mean_std(vals) for name, vals in values.items()}
    cells = {name: format_stats(vals, digits) for name, vals in values.items()}
    eps = 0.5 * (10 ** (-digits))

    valid = {name: stat for name, stat in stats.items() if stat is not None}
    if len(valid) > 1:
        best = (
            max(valid, key=lambda name: valid[name][0])
            if higher_is_better
            else min(valid, key=lambda name: valid[name][0])
        )
        better_than_any = any(
            abs(valid[best][0] - stat[0]) > eps
            for name, stat in valid.items()
            if name != best
        )
        if better_than_any and cells[best] != "—":
            cells[best] = f"**{cells[best]}**"

    deltas = {}
    for model_name in models_present:
        if model_name == "bls":
            deltas[model_name] = "—"
            continue
        paired = _paired_deltas(by_model, key, model_name=model_name)
        delta_text = format_stats(paired, digits, signed=True)
        delta_stats = _mean_std(paired)
        if delta_stats is not None:
            delta_mean = delta_stats[0]
            better = (
                delta_mean > eps if higher_is_better else delta_mean < -eps
            )
            if better and delta_text != "—":
                delta_text = f"**{delta_text}**"
        deltas[model_name] = delta_text
    return cells, deltas


def _comparison_cells(by_model, key, digits=2, higher_is_better=True):
    """Return (BLS cell, AttnBLS cell, paired-delta cell) for one field."""
    cells, deltas = _model_comparison_cells(
        by_model, key, digits=digits, higher_is_better=higher_is_better
    )
    return (
        cells.get("bls", "—"),
        cells.get("attnbls", "—"),
        deltas.get("attnbls", "—"),
    )


def write_outputs(results, summary, args, failures):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_fields = _present_metrics(results)
    fieldnames = BASE_FIELDS + metric_fields
    results_path = output_dir / "results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    summary_path = output_dir / "summary.csv"
    summary_fields = []
    for entry in summary:
        for key in entry:
            if key not in summary_fields:
                summary_fields.append(key)
    if summary_fields:
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=summary_fields)
            writer.writeheader()
            writer.writerows(summary)
    else:
        summary_path.write_text("", encoding="utf-8")

    config_path = output_dir / "config.json"
    config_path.write_text(
        json.dumps(
            {"args": vars(args), "failures": failures},
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )
    report_path = output_dir / "report.md"
    report_path.write_text(
        build_markdown_report(results, args, failures),
        encoding="utf-8",
    )
    return report_path, results_path, summary_path, config_path


def _model_label(name):
    return {
        "bls": "BLS",
        "trbls": "TRBLS",
        "attnbls": "AttnBLS",
        "attnmapbls": "AttnMapBLS",
        "ffn": "FFN",
        "elm": "ELM",
    }.get(name, str(name))


def _format_float(value, digits=2):
    if value in (None, ""):
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _display_path(value):
    if not value:
        return "未启用"
    path = Path(str(value)).expanduser()
    try:
        display = path.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        display = path
    return f"`{display}`"


def _render_config_section(results, args):
    datasets, backbones, models, seeds = [], [], [], []
    for row in results:
        for bucket, value in (
            (datasets, row["dataset"]),
            (backbones, row["backbone"]),
            (models, row["model"]),
            (seeds, row["seed"]),
        ):
            if value not in bucket:
                bucket.append(value)

    model_text = " / ".join(f"`{_model_label(m)}`" for m in models)
    dataset_text = ", ".join(f"`{d}`" for d in datasets)
    backbone_text = ", ".join(f"`{b}`" for b in backbones)
    seed_text = ", ".join(f"`{s}`" for s in seeds)
    data_root = (
        "默认" if args.data_root is None else f"`{args.data_root}`"
    )
    cache_dir = _display_path(args.feature_cache_dir)
    output_dir = _display_path(getattr(args, "output_dir", ""))
    backbone_kwargs = (
        "`{}`（默认）"
        if args.backbone_kwargs.strip() == "{}"
        else f"`{args.backbone_kwargs}`"
    )

    basic_rows = [
        ["对比模型", model_text or "—"],
        ["数据集", dataset_text or "—"],
        ["Backbone", backbone_text or "—"],
        ["随机种子", seed_text or "—"],
        ["数据集根目录", data_root],
        ["Backbone 参数", backbone_kwargs],
        ["结果目录", output_dir],
        ["特征缓存目录", cache_dir],
        ["最大训练样本数", _display_value(args.max_train_samples)],
        ["最大测试样本数", _display_value(args.max_test_samples)],
    ]
    if "clip" in backbones:
        basic_rows.insert(
            3,
            [
                "Backbone 说明",
                "CLIP 冻结视觉编码器（默认 ViT-B/16，224×224 双三次缩放，"
                "输出 512 维 L2 归一化特征）",
            ],
        )
    lines = ["## 1. 实验配置", "", "### 1.1 基本设置", ""]
    lines.append(
        _md_table(
            ["项目", "设置"],
            [":---", ":---"],
            basic_rows,
        )
    )
    lines.extend(["", "### 1.2 模型超参数", ""])
    present_models = _ordered_models(
        {name: None for name in models}
    )
    enhance_size = (
        "auto" if args.enhance_size is None else str(args.enhance_size)
    )
    sparse_text = "是" if args.sparse else "否"
    hidden_text = (
        ",".join(str(dim) for dim in args.ffn_hidden_dims)
        if args.ffn_hidden_dims
        else "linear"
    )
    family = list(BLS_FAMILY)
    hyper_specs = [
        ("feature_times", family, str(args.feature_times)),
        ("enhance_times", family, str(args.enhance_times)),
        ("feature_size", family, str(args.feature_size)),
        ("enhance_size", family, enhance_size),
        ("mapping_function", family, str(args.mapping_func)),
        ("enhance_function", family, str(args.enhance_func)),
        ("reg", family + ["elm"], str(args.reg)),
        ("use_sparse", family, sparse_text),
        (
            "input_preprocess",
            family,
            str(args.input_preprocess),
        ),
        (
            "input_representation",
            family,
            str(args.input_representation),
        ),
        (
            "fisher_reg",
            family
            if args.input_representation == "fisher_residual_pca"
            else [],
            str(args.fisher_reg),
        ),
        (
            "residual_components",
            family
            if args.input_representation == "fisher_residual_pca"
            else [],
            str(args.residual_components),
        ),
        (
            "residual_energy_ratio",
            family
            if args.input_representation == "fisher_residual_pca"
            else [],
            str(args.residual_energy_ratio),
        ),
        (
            "class_weight_beta",
            ["elm"],
            str(args.class_weight_beta),
        ),
        (
            "attention_stages",
            ["attnbls", "attnmapbls"],
            str(args.attention_stages),
        ),
        (
            "attention_query",
            ["attnbls"],
            str(args.attention_query),
        ),
        (
            "attention_scale",
            ["attnbls"],
            str(args.attention_scale),
        ),
        (
            "attention_prior",
            ["attnbls"],
            str(args.attention_prior),
        ),
        (
            "attention_temperature",
            ["attnbls"],
            str(args.attention_temperature),
        ),
        (
            "attention_anchor_mode",
            ["attnmapbls"],
            str(args.attention_anchor_mode),
        ),
        (
            "attention_n_anchors",
            ["attnmapbls"],
            str(args.attention_n_anchors),
        ),
        (
            "attention_rank",
            ["attnmapbls"],
            str(args.attention_rank),
        ),
        (
            "attention_value_dim",
            ["attnmapbls"],
            str(args.attention_value_dim),
        ),
        (
            "attention_map_temperature",
            ["attnmapbls"],
            str(args.attention_map_temperature),
        ),
        (
            "attention_whiten",
            ["attnmapbls"],
            _display_value(bool(args.attention_whiten)),
        ),
        (
            "attention_kmeans_iters",
            ["attnmapbls"],
            str(args.attention_kmeans_iters),
        ),
        (
            "attention_projection",
            ["attnmapbls"],
            str(args.attention_projection),
        ),
        (
            "attention_fisher_reg",
            ["attnmapbls"],
            str(args.attention_fisher_reg),
        ),
        (
            "attention_input_calibration",
            ["attnmapbls"],
            str(args.attention_input_calibration),
        ),
        (
            "attention_input_scale",
            ["attnmapbls"],
            str(args.attention_input_scale),
        ),
        (
            "attention_input_reg",
            ["attnmapbls"],
            str(args.attention_input_reg),
        ),
        ("transductive_rounds", ["trbls"], str(args.transductive_rounds)),
        (
            "transductive_neighbors",
            ["trbls"],
            str(args.transductive_neighbors),
        ),
        (
            "transductive_bandwidth",
            ["trbls"],
            str(args.transductive_bandwidth),
        ),
        (
            "transductive_temperature",
            ["trbls"],
            str(args.transductive_temperature),
        ),
        ("transductive_damping", ["trbls"], str(args.transductive_damping)),
        (
            "transductive_sinkhorn_steps",
            ["trbls"],
            str(args.transductive_sinkhorn_steps),
        ),
        ("ffn_hidden_dims", ["ffn"], hidden_text),
        ("ffn_activation", ["ffn"], str(args.ffn_activation)),
        (
            "ffn_learning_rate",
            ["ffn"],
            str(args.ffn_learning_rate),
        ),
        ("ffn_epochs", ["ffn"], str(args.ffn_epochs)),
        (
            "ffn_batch_size",
            ["ffn"],
            str(args.ffn_batch_size),
        ),
        (
            "ffn_weight_decay",
            ["ffn"],
            str(args.ffn_weight_decay),
        ),
        ("ffn_dropout", ["ffn"], str(args.ffn_dropout)),
        ("elm_hidden", ["elm"], str(args.elm_hidden)),
        ("elm_activation", ["elm"], str(args.elm_activation)),
        (
            "elm_orthogonalize",
            ["elm"],
            _display_value(bool(args.elm_orthogonalize)),
        ),
    ]
    hyper_rows = [
        [name]
        + [
            value if model_name in applicable else "—"
            for model_name in present_models
        ]
        for name, applicable, value in hyper_specs
    ]
    lines.append(
        _md_table(
            ["参数"] + [_model_label(m) for m in present_models],
            [":---"] + ["---:"] * len(present_models),
            hyper_rows,
        )
    )
    lines.append("")
    return lines


def _display_value(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (list, tuple)):
        return ", ".join(_display_value(item) for item in value)
    return str(value)


def _overview_specs():
    return [
        ("accuracy", "Accuracy (%)"),
        ("balanced_accuracy", "Balanced Acc (%)"),
        ("f1_macro", "Macro F1 (%)"),
        ("recall_macro", "Macro Recall (%)"),
    ]


def _render_performance_section(results, args):
    order, grouped = _group_results(results)
    metrics = _present_metrics(results)
    lines = ["## 2. 核心指标对比", ""]
    lines.append(
        "> 数值为多次运行的 `均值 ± 标准差`（默认 5 个 seed：`0, 1, 2, 3, 4`，"
        "保留两位小数）；Δ 为同 seed 配对差 `<模型> − BLS`。"
        "性能指标单位为百分点（pp），耗时单位为秒（s）；"
        "性能指标为正表示优于 BLS，耗时为正表示慢于 BLS。"
        "加粗表示较优值。"
    )
    lines.append("")

    overview = _overview_specs()
    time_specs = [
        ("train_time_s", "训练耗时 (s)", 2),
        ("predict_time_s", "推理耗时 (s)", 2),
    ]
    for index, (dataset_name, backbone_name) in enumerate(order, start=1):
        by_model = grouped[(dataset_name, backbone_name)]
        models_present = _ordered_models(by_model)
        all_rows = [
            row for name in models_present for row in by_model[name]
        ]
        first = all_rows[0] if all_rows else {}
        lines.append(
            f"### 2.{index} {dataset_name} · backbone `{backbone_name}`"
        )
        lines.append("")
        lines.append(
            "- 样本：训练 `%s`，测试 `%s`；类别数 `%s`；输入维度 `%s`"
            % (
                first.get("n_train", "—"),
                first.get("n_test", "—"),
                first.get("n_classes", "—"),
                first.get("input_dim", "—"),
            )
        )
        lines.append("")
        specs = [
            (key, label, 2, True) for key, label in overview
        ] + [
            (key, label, digits, False)
            for key, label, digits in time_specs
        ]
        headers = ["模型"] + [label for _, label, _, _ in specs]
        aligns = [":---"] + ["---:"] * (len(headers) - 1)
        comparison = {
            key: _model_comparison_cells(
                by_model,
                key,
                digits=digits,
                higher_is_better=higher_is_better,
            )
            for key, _, digits, higher_is_better in specs
        }
        rows = [
            [_model_label(model_name)]
            + [comparison[key][0].get(model_name, "—") for key, *_ in specs]
            for model_name in models_present
        ]
        if "bls" in models_present:
            for model_name in models_present:
                if model_name == "bls":
                    continue
                rows.append(
                    [f"Δ ({_model_label(model_name)} − BLS)"]
                    + [
                        comparison[key][1].get(model_name, "—")
                        for key, *_ in specs
                    ]
                )
        lines.append(_md_table(headers, aligns, rows))
        lines.append("")

    lines.extend(["## 3. 详细指标对比", ""])
    for index, (dataset_name, backbone_name) in enumerate(order, start=1):
        by_model = grouped[(dataset_name, backbone_name)]
        models_present = _ordered_models(by_model)
        delta_models = (
            [name for name in models_present if name != "bls"]
            if "bls" in models_present
            else []
        )
        lines.append(
            f"### 3.{index} {dataset_name} · backbone `{backbone_name}`"
        )
        lines.append("")
        specs = [(key, METRIC_LABELS.get(key, key), 2, True) for key in metrics]
        specs.extend(
            (key, label, digits, False)
            for key, label, digits in time_specs
        )
        rows = []
        for key, label, digits, higher_is_better in specs:
            cells, deltas = _model_comparison_cells(
                by_model,
                key,
                digits=digits,
                higher_is_better=higher_is_better,
            )
            rows.append(
                [label]
                + [cells.get(name, "—") for name in models_present]
                + [deltas.get(name, "—") for name in delta_models]
            )
        headers = (
            ["指标"]
            + [_model_label(name) for name in models_present]
            + [
                f"Δ ({_model_label(name)} − BLS)"
                for name in delta_models
            ]
        )
        lines.append(
            _md_table(
                headers,
                [":---"] + ["---:"] * (len(headers) - 1),
                rows,
            )
        )
        lines.append("")
    return lines


def _render_run_section(results, failures):
    lines = ["## 4. 逐次运行记录", ""]
    headers = [
        "数据集",
        "Backbone",
        "模型",
        "Seed",
        "训练样本",
        "测试样本",
        "输入维度",
        "特征维度",
        "Accuracy (%)",
        "Balanced Acc (%)",
        "Macro F1 (%)",
        "训练耗时 (s)",
        "推理耗时 (s)",
    ]
    aligns = [":---", ":---", ":---"] + ["---:"] * (len(headers) - 3)
    rows = []
    for row in results:
        rows.append(
            [
                row["dataset"],
                row["backbone"],
                _model_label(row["model"]),
                row["seed"],
                _display_value(row.get("n_train")),
                _display_value(row.get("n_test")),
                _display_value(row.get("input_dim")),
                _format_float(row.get("feature_dim"), 0),
                _format_float(row.get("accuracy"), 2),
                _format_float(row.get("balanced_accuracy"), 2),
                _format_float(row.get("f1_macro"), 2),
                _format_float(row.get("train_time_s"), 2),
                _format_float(row.get("predict_time_s"), 2),
            ]
        )
    lines.append(_md_table(headers, aligns, rows))
    lines.extend(["", "## 5. 失败配置", ""])
    if failures:
        for failure in failures:
            lines.append(f"- {failure}")
    else:
        lines.append("无。")
    lines.append("")
    return lines


def build_markdown_report(results, args, failures):
    order, _ = _group_results(results)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# BLS 与基线模型对比实验报告",
        "",
        f"- 生成时间：`{generated}`",
        f"- 运行记录：`{len(results)}` 条",
        f"- 数据集 / Backbone 组合：`{len(order)}` 组",
        "- 报告文件：`report.md`",
        "- 原始结果：`results.csv` / `summary.csv`",
        "- 完整配置：`config.json`",
        "",
    ]
    lines.extend(_render_config_section(results, args))
    lines.extend(_render_performance_section(results, args))
    lines.extend(_render_run_section(results, failures))
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    args = build_parser().parse_args(argv)
    overrides = parse_json_object(args.backbone_kwargs, "--backbone_kwargs")
    datasets = []
    for name in args.datasets:
        canonical = canonical_dataset(name)
        if canonical not in datasets:
            datasets.append(canonical)
    backbones = []
    for name in args.backbones:
        canonical = canonical_backbone(name)
        if canonical not in backbones:
            backbones.append(canonical)
    models = []
    for name in args.models:
        canonical = str(name).strip().lower()
        if canonical not in models:
            models.append(canonical)
    seeds = list(dict.fromkeys(int(seed) for seed in args.seeds))
    args.output_dir = str(
        resolve_output_dir(args, datasets, backbones, overrides)
    )

    results = []
    failures = []
    data_seed = seeds[0] if seeds else 0

    for dataset_name in datasets:
        for backbone_name in backbones:
            print(
                "\n>>> dataset=%s backbone=%s" % (
                    dataset_name, backbone_name
                ),
                flush=True,
            )
            try:
                (
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    n_classes,
                ) = load_features(
                    dataset_name,
                    backbone_name,
                    args,
                    overrides,
                    data_seed,
                )
            except Exception as exc:
                message = (
                    "dataset=%s backbone=%s failed: %s: %s"
                    % (
                        dataset_name,
                        backbone_name,
                        type(exc).__name__,
                        exc,
                    )
                )
                failures.append(message)
                print("  [ERROR] %s" % message, flush=True)
                if args.fail_fast:
                    raise
                continue

            cls_num_list = np.bincount(
                np.asarray(y_train, dtype=np.int64),
                minlength=int(n_classes),
            )
            for model_name in models:
                for seed in seeds:
                    print(
                        "  [fit] model=%s seed=%d" % (model_name, seed),
                        flush=True,
                    )
                    try:
                        model = build_model_instance(
                            model_name,
                            n_classes,
                            args,
                            seed,
                            cls_num_list=cls_num_list,
                        )
                        start = time.perf_counter()
                        model.fit(X_train, y_train)
                        train_time = time.perf_counter() - start

                        start = time.perf_counter()
                        metrics = evaluate_model(
                            model, X_test, y_test, n_classes=n_classes
                        )
                        predict_time = time.perf_counter() - start
                        row = make_result_row(
                            dataset_name,
                            backbone_name,
                            model_name,
                            seed,
                            n_classes,
                            X_train,
                            X_test,
                            model,
                            args,
                            metrics,
                            train_time,
                            predict_time,
                        )
                    except Exception as exc:
                        message = (
                            "dataset=%s backbone=%s model=%s seed=%d failed: "
                            "%s: %s"
                            % (
                                dataset_name,
                                backbone_name,
                                model_name,
                                seed,
                                type(exc).__name__,
                                exc,
                            )
                        )
                        failures.append(message)
                        print("  [ERROR] %s" % message, flush=True)
                        if args.fail_fast:
                            raise
                        continue
                    results.append(row)

    if not results:
        print(
            "\nNo experiments succeeded. Failures:\n  "
            + "\n  ".join(failures),
            file=sys.stderr,
        )
        return 1

    summary = summarize_results(results)
    (
        report_path,
        results_path,
        summary_path,
        config_path,
    ) = write_outputs(results, summary, args, failures)
    print("\nReport saved to: %s" % report_path)
    print("Raw results: %s" % results_path)
    if failures:
        print(
            "%d configuration(s) failed (see report.md / config.json)."
            % len(failures)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
