"""Training, evaluation and model lifecycle orchestration for all baselines."""

import numpy as np

from src.model import (
    ARBN,
    AttnBLS,
    BLS,
    ELM,
    FFN,
    TRBLS,
    get_model_class,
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

    if args.model == "ffn":
        return FFN(
            hidden_dims=args.ffn_hidden_dims,
            n_classes=n_classes,
            activation=args.ffn_activation,
            learning_rate=args.ffn_learning_rate,
            epochs=args.ffn_epochs,
            batch_size=args.ffn_batch_size,
            weight_decay=args.ffn_weight_decay,
            dropout=args.ffn_dropout,
            random_state=args.seed,
        )
    if args.model == "elm":
        return ELM(
            n_hidden=args.elm_hidden,
            n_classes=n_classes,
            activation=args.elm_activation,
            reg=args.reg,
            random_state=args.seed,
            orthogonalize=args.elm_orthogonalize,
            cls_num_list=cls_num_list,
            class_weight_beta=args.class_weight_beta,
        )

    common_kwargs = dict(
        feature_times=args.feature_times,
        enhance_times=args.enhance_times,
        feature_size=args.feature_size,
        n_classes=n_classes,
        mapping_function=args.mapping_func,
        enhance_function=args.enhance_func,
        reg=args.reg,
        use_sparse=args.sparse,
    )
    feature_kwargs = dict(
        input_preprocess=getattr(args, "input_preprocess", "none"),
        supervised_features=getattr(args, "supervised_features", 0),
        supervised_epochs=getattr(args, "supervised_epochs", 45),
        supervised_batch_size=getattr(args, "supervised_batch_size", 512),
        supervised_learning_rate=getattr(
            args, "supervised_learning_rate", 1e-3
        ),
        supervised_weight_decay=getattr(args, "supervised_weight_decay", 1e-5),
        supervised_preprocess=getattr(
            args, "supervised_preprocess", "center_l2"
        ),
    )
    node_kwargs = dict(
        node_mode=getattr(args, "node_mode", "fix"),
        learnable_nodes=getattr(args, "learnable_nodes", False),
        node_learning_epochs=getattr(args, "node_learning_epochs", 10),
        node_learning_batch_size=getattr(
            args, "node_learning_batch_size", 256
        ),
        node_learning_learning_rate=getattr(
            args, "node_learning_learning_rate", 1e-3
        ),
        node_learning_weight_decay=getattr(
            args, "node_learning_weight_decay", 1e-5
        ),
    )
    if args.model == "arbn":
        return ARBN(
            **common_kwargs,
            cls_num_list=cls_num_list,
            adaptive_reg=not args.no_adaptive_reg,
            class_weight_beta=args.class_weight_beta,
        )
    if args.model == "trbls":
        return TRBLS(
            **common_kwargs,
            **feature_kwargs,
            **node_kwargs,
            random_state=args.seed,
            transductive_rounds=args.transductive_rounds,
            transductive_neighbors=args.transductive_neighbors,
            transductive_bandwidth=args.transductive_bandwidth,
            transductive_temperature=args.transductive_temperature,
            transductive_damping=args.transductive_damping,
            transductive_sinkhorn_steps=args.transductive_sinkhorn_steps,
        )
    if args.model == "attnbls":
        return AttnBLS(
            **common_kwargs,
            **feature_kwargs,
            **node_kwargs,
            random_state=args.seed,
            attention_stages=args.attention_stages,
            attention_query=args.attention_query,
            attention_scale=args.attention_scale,
            attention_prior=args.attention_prior,
            attention_temperature=args.attention_temperature,
        )
    return BLS(
        **common_kwargs,
        **feature_kwargs,
        **node_kwargs,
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
