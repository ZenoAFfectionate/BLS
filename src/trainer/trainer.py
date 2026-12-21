"""Training, evaluation and model lifecycle orchestration for all baselines."""

import numpy as np

from src.model import (
    build_configured_model,
    get_model_class,
    options_from_args,
)
from src.dataset.data_loader import get_dataset, extract_data, count_classes
from src.utils import (
    accuracy,
    evaluate_model,
    print_metrics,
    load_model,
    store_model,
)


def load_dataset(args):
    """Load train/test splits and return arrays plus class statistics."""
    print(f"> Loading the dataset {args.dataset} ...", end=" ")
    train_loader, valid_loader, n_classes = get_dataset(
        args.dataset,
        data_root=args.data_root,
        imbalance_factor=args.imbalance_factor,
        train=True,
    )
    X_train, y_train = extract_data(train_loader)
    X_valid, y_valid = extract_data(valid_loader)
    print("Success")

    cls_num_list = count_classes(y_train, n_classes)
    print(f"  Train samples: {X_train.shape[0]}, Test samples: {X_valid.shape[0]}")
    print(f"  Class distribution: min={min(cls_num_list)}, max={max(cls_num_list)}")
    return X_train, y_train, X_valid, y_valid, n_classes, cls_num_list


def build_model(args, n_classes, cls_num_list):
    """Instantiate (or restore) the selected model."""
    model_type = args.model.upper()
    print(f"\n> Initialize the {model_type} model ...")

    if args.loading:
        ModelClass = get_model_class(args.model)
        return load_model(
            ModelClass, f"{args.dataset}_{args.model}_best.pkl"
        )

    return build_configured_model(
        args.model,
        n_classes=n_classes,
        seed=args.seed,
        cls_num_list=cls_num_list,
        options=options_from_args(args, args.model),
    )


def evaluate(model, X_train, y_train, X_valid, y_valid, n_classes):
    """Report training accuracy and full validation metrics."""
    train_acc = accuracy(model, X_train, y_train)
    print(f"  * Accuracy (train): {train_acc:.2f}%")

    test_metrics = evaluate_model(model, X_valid, y_valid, n_classes=n_classes)
    print_metrics(test_metrics, prefix="valid", n_classes=n_classes)
    print()
    return test_metrics


def train_and_evaluate(model, X_train, y_train, X_valid, y_valid,
                       n_classes, enhance_epoch=0, enhance_nodes=10):
    """Fit the model, run incremental rounds and return final metrics."""
    print("> Training model ...")
    model.fit(X_train, y_train)
    print("  Finish training\n")

    test_metrics = evaluate(
        model, X_train, y_train, X_valid, y_valid, n_classes
    )

    if enhance_epoch and not hasattr(model, "add_enhancement_nodes"):
        print(
            f"> Skipping {enhance_epoch} incremental round(s): "
            f"{model.__class__.__name__} does not support incremental enhancement"
        )
    elif enhance_epoch:
        for epoch in range(enhance_epoch):
            print(f"> Incremental round {epoch + 1}/{enhance_epoch}")
            model.add_enhancement_nodes(X_train, y_train, enhance_nodes)
            test_metrics = evaluate(
                model, X_train, y_train, X_valid, y_valid, n_classes
            )

    return test_metrics


def save_if_requested(model, args):
    """Persist the fitted model when ``--storing`` is set."""
    if not args.storing:
        return
    filename = f"{args.dataset}_{args.model}_best.pkl"
    store_model(model, filename)
    print(f"  Model saved to {filename}")


def print_summary(args, test_metrics):
    """Print the final experiment summary."""
    print("-" * 50)
    imb_str = (
        f"IF={int(args.imbalance_factor)}"
        if args.imbalance_factor
        else "balanced"
    )
    print(f"  Dataset: {args.dataset} ({imb_str})")
    print(f"  Model: {args.model.upper()}")
    print(f"  Test Accuracy: {test_metrics['accuracy']:.2f}%")
    if "recall_macro" in test_metrics:
        print(f"  Recall (macro): {test_metrics['recall_macro']:.2f}%")
    if "f1_macro" in test_metrics:
        print(f"  F1 (macro): {test_metrics['f1_macro']:.2f}%")
    if "top5_accuracy" in test_metrics:
        print(f"  Top-5 Accuracy: {test_metrics['top5_accuracy']:.2f}%")
    print("-" * 50)


def run(args):
    """End-to-end driver: data -> model -> train -> evaluate -> save."""
    np.random.seed(args.seed)

    X_train, y_train, X_valid, y_valid, n_classes, cls_num_list = load_dataset(args)
    model = build_model(args, n_classes, cls_num_list)
    test_metrics = train_and_evaluate(
        model,
        X_train,
        y_train,
        X_valid,
        y_valid,
        n_classes,
        enhance_epoch=args.enhance_epoch,
        enhance_nodes=args.enhance_nodes,
    )
    save_if_requested(model, args)
    print_summary(args, test_metrics)
    return test_metrics
