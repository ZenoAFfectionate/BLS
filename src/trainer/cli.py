"""Command-line entry point for BLS training and evaluation."""

import argparse

from src.model import available_models

from .trainer import run


def auto_or_int(value):
    """Accept 'auto' string or integer value."""
    if value == "auto":
        return "auto"
    try:
        return int(value)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(
        f"invalid value: '{value}' (expected int or 'auto')"
    )


def hidden_dims_arg(value):
    """Parse comma-separated hidden widths, e.g. '256,256' or 'none'."""
    text = str(value).strip()
    if text.lower() in ("none", "linear", ""):
        return ()
    parts = [part.strip() for part in text.replace("x", ",").split(",")]
    try:
        dims = tuple(int(part) for part in parts if part)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid hidden dims: '{value}' (expected e.g. '256,256')"
        ) from exc
    if not dims or any(dim <= 0 for dim in dims):
        raise argparse.ArgumentTypeError(
            f"invalid hidden dims: '{value}' (widths must be positive)"
        )
    return dims


def build_parser():
    parser = argparse.ArgumentParser(description="BLS Training Script")

    # Dataset
    parser.add_argument(
        "--dataset", type=str, default="MNIST",
        choices=["MNIST", "FashionMNIST", "CIFAR10", "CIFAR100"],
    )
    parser.add_argument("--data_root", type=str, default=None,
                        help="Root directory for datasets")
    parser.add_argument("--imbalance_factor", type=float, default=None,
                        help="Long-tail imbalance factor (e.g. 100)")

    # Model selection
    model_names = list(available_models())
    parser.add_argument("--model", type=str, default="bls",
                        choices=model_names,
                        help="Model type: " + ", ".join(model_names))

    # Network structure
    parser.add_argument("--feature_times", type=int, default=10)
    parser.add_argument("--enhance_times", type=int, default=10)
    parser.add_argument("--feature_size", type=auto_or_int, default=1024)
    parser.add_argument("--enhance_size", type=int, default=None,
                        help="Enhancement node count (None = same as feature_size)")
    parser.add_argument("--enhance_func", type=str, default="gelu")
    parser.add_argument("--mapping_func", type=str, default="gelu")

    # Regularization
    parser.add_argument("--reg", type=float, default=10.0)

    # Feature pipeline options shared by the BLS model family
    parser.add_argument(
        "--input_preprocess", type=str, default="none",
        choices=["none", "center", "center_l2"],
        help="Input preprocessing for random nodes: none, center, center_l2",
    )
    parser.add_argument(
        "--input_representation", type=str, default="none",
        choices=["none", "fisher_residual_pca"],
        help="Input representation: plain input or Fisher residual PCA",
    )
    parser.add_argument(
        "--fisher_reg", type=float, default=0.01,
        help="Within-class covariance ridge for Fisher residual PCA",
    )
    parser.add_argument(
        "--residual_components", type=int, default=64,
        help="Residual PCA components for Fisher residual PCA",
    )
    parser.add_argument(
        "--residual_energy_ratio", type=float, default=0.1,
        help="Residual fraction of energy for Fisher residual PCA",
    )
    parser.add_argument(
        "--supervised_features", type=int, default=0,
        help="Width of the label-aware MLP hidden feature branch (0 disables)",
    )
    parser.add_argument(
        "--supervised_epochs", type=int, default=45,
        help="Epochs for the label-aware MLP",
    )
    parser.add_argument(
        "--supervised_batch_size", type=int, default=512,
        help="Mini-batch size for the label-aware MLP",
    )
    parser.add_argument(
        "--supervised_learning_rate", type=float, default=1e-3,
        help="Adam learning rate for the label-aware MLP",
    )
    parser.add_argument(
        "--supervised_weight_decay", type=float, default=1e-5,
        help="L2 weight decay for the label-aware MLP",
    )
    parser.add_argument(
        "--supervised_preprocess", type=str, default="center_l2",
        choices=["none", "center", "center_l2"],
        help="Input preprocessing for the label-aware MLP",
    )
    parser.add_argument(
        "--node_mode", type=str, default="fix",
        choices=["fix", "learn"],
        help="Node projection weights: random fixed or learned",
    )
    parser.add_argument(
        "--learnable_nodes", action="store_true", default=False,
        help="Legacy alias for --node_mode learn",
    )
    parser.add_argument(
        "--node_learning_epochs", type=int, default=10,
        help="Epochs for learnable node weights (node_mode='learn')",
    )
    parser.add_argument(
        "--node_learning_batch_size", type=int, default=256,
        help="Mini-batch size for learnable node weights",
    )
    parser.add_argument(
        "--node_learning_learning_rate", type=float, default=1e-3,
        help="Adam learning rate for learnable node weights",
    )
    parser.add_argument(
        "--node_learning_weight_decay", type=float, default=1e-5,
        help="L2 weight decay for learnable node weights",
    )

    # TRBLS-specific (transductive refinement at prediction time)
    parser.add_argument("--transductive_rounds", type=int, default=1,
                        help="Number of transductive graph refinement rounds")
    parser.add_argument("--transductive_neighbors", type=int, default=20,
                        help="k for the query cosine k-NN graph")
    parser.add_argument("--transductive_bandwidth", type=float, default=0.08,
                        help="Similarity bandwidth of the graph kernel")
    parser.add_argument("--transductive_temperature", type=float, default=0.4,
                        help="Score temperature for Sinkhorn/refinement")
    parser.add_argument("--transductive_damping", type=float, default=0.05,
                        help="Damping of the graph term")
    parser.add_argument("--transductive_sinkhorn_steps", type=int, default=100,
                        help="Sinkhorn iterations (0 disables class balancing)")

    # ELM-specific class-frequency weighting.
    parser.add_argument("--class_weight_beta", type=float, default=0.5,
                        help="Beta for class weight computation in ELM")

    # AttnBLS-specific
    parser.add_argument("--attention_stages", type=str, default="both",
                        help="Attention stages for AttnBLS/AttnMapBLS: both, "
                             "mapping, enhancement or none")
    parser.add_argument("--attention_query", type=str, default="fisher",
                        choices=["fisher", "variance", "random"],
                        help="Attention prior type")
    parser.add_argument("--attention_scale", type=float, default=0.1,
                        help="Strength of the dynamic attention gate in [0, 1]")
    parser.add_argument("--attention_prior", type=float, default=0.2,
                        help="Strength of the static attention prior")
    parser.add_argument("--attention_temperature", type=float, default=2.0,
                        help="Softmax temperature of the AttnBLS attention gate")

    # AttnMapBLS-specific (nonlinear attention-map features)
    parser.add_argument("--attention_anchor_mode", type=str, default="both",
                        choices=["prototype", "kmeans", "both"],
                        help="Anchor source for AttnMapBLS attention maps")
    parser.add_argument("--attention_n_anchors", type=int, default=32,
                        help="Number of AttnMapBLS anchors")
    parser.add_argument("--attention_rank", type=int, default=64,
                        help="Projection rank of AttnMapBLS attention maps")
    parser.add_argument("--attention_value_dim", type=int, default=64,
                        help="Value-embedding width of AttnMapBLS attention maps")
    parser.add_argument("--attention_map_temperature", type=float, default=1.0,
                        help="Softmax temperature of AttnMapBLS attention maps")
    parser.add_argument("--attention_whiten", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Standardize AttnMapBLS attention input coordinates")
    parser.add_argument("--attention_kmeans_iters", type=int, default=15,
                        help="k-means iterations for AttnMapBLS kmeans anchors")
    parser.add_argument("--attention_projection", type=str, default="pca",
                        choices=["pca", "fisher"],
                        help="AttnMapBLS attention projection mode")
    parser.add_argument("--attention_fisher_reg", type=float, default=0.1,
                        help="Fisher regularization for AttnMapBLS fisher projection")
    parser.add_argument("--attention_input_calibration", type=str, default="none",
                        choices=["none", "fisher"],
                        help="AttnMapBLS input calibration: none or fisher")
    parser.add_argument("--attention_input_scale", type=float, default=0.5,
                        help="AttnMapBLS Fisher input calibration scale")
    parser.add_argument("--attention_input_reg", type=float, default=0.01,
                        help="AttnMapBLS Fisher input calibration ridge")

    # FFN-specific (iteratively trained baseline)
    parser.add_argument("--ffn_hidden_dims", type=hidden_dims_arg,
                        default=(256, 256),
                        help="FFN hidden widths, e.g. '256,256'; 'none' = linear probe")
    parser.add_argument("--ffn_activation", type=str, default="relu",
                        help="FFN hidden activation")
    parser.add_argument("--ffn_learning_rate", type=float, default=1e-3,
                        help="FFN peak AdamW learning rate")
    parser.add_argument("--ffn_epochs", type=int, default=60,
                        help="FFN training epochs")
    parser.add_argument("--ffn_batch_size", type=int, default=256,
                        help="FFN mini-batch size")
    parser.add_argument("--ffn_weight_decay", type=float, default=1e-4,
                        help="FFN decoupled weight decay")
    parser.add_argument("--ffn_dropout", type=float, default=0.0,
                        help="FFN hidden dropout rate")

    # ELM-specific (closed-form baseline)
    parser.add_argument("--elm_hidden", type=int, default=1024,
                        help="ELM hidden node count")
    parser.add_argument("--elm_activation", type=str, default="relu",
                        help="ELM hidden activation")
    parser.add_argument("--elm_orthogonalize", action="store_true",
                        help="QR-orthogonalize ELM input weights when possible")

    # Incremental learning
    parser.add_argument("--enhance_epoch", type=int, default=0,
                        help="Number of incremental enhancement rounds")
    parser.add_argument("--enhance_nodes", type=int, default=10,
                        help="Enhancement nodes per round")

    # I/O
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loading", "-l", action="store_true", default=False)
    parser.add_argument("--storing", "-s", action="store_true", default=False)
    parser.add_argument("--sparse", "-p", action="store_true", default=False)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    main()
