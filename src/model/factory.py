"""Unified model construction for the BLS family and baselines.

Both the training CLI (``src/trainer``) and the comparison harness
(``scripts/compare.py``) build models through :func:`build_configured_model`
so that every registered variant receives the same shared options and model
specific hyperparameters cannot silently drift between entry points.
"""

from . import MODEL_REGISTRY, available_models


BLS_FAMILY = ("bls", "trbls", "attnbls", "attnmapbls")
MODEL_ORDER = ("bls", "trbls", "attnbls", "attnmapbls", "ffn", "elm")

_BLS_COMMON_KEYS = (
    "feature_times",
    "enhance_times",
    "mapping_function",
    "enhance_function",
    "feature_size",
    "enhance_size",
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
)

_MODEL_EXTRA_KEYS = {
    "bls": (),
    "trbls": (
        "transductive_rounds",
        "transductive_neighbors",
        "transductive_bandwidth",
        "transductive_temperature",
        "transductive_damping",
        "transductive_sinkhorn_steps",
        "transductive_class_prior",
    ),
    "attnbls": (
        "attention_stages",
        "attention_query",
        "attention_scale",
        "attention_prior",
        "attention_temperature",
    ),
    "attnmapbls": (
        "attention_stages",
        "attention_anchor_mode",
        "attention_n_anchors",
        "attention_rank",
        "attention_value_dim",
        "attention_temperature",
        "attention_whiten",
        "attention_kmeans_iters",
        "attention_projection",
        "attention_fisher_reg",
        "attention_input_calibration",
        "attention_input_scale",
        "attention_input_reg",
    ),
}

_FFN_KEYS = (
    "hidden_dims",
    "activation",
    "learning_rate",
    "epochs",
    "batch_size",
    "weight_decay",
    "dropout",
)

_ELM_KEYS = (
    "n_hidden",
    "activation",
    "reg",
    "orthogonalize",
    "class_weight_beta",
)


def _select(options, keys):
    return {
        key: options[key]
        for key in keys
        if key in options and options[key] is not None
    }


def _put(options, args, attr, key=None):
    """Copy ``args.<attr>`` into ``options[<key>]`` when present/non-None."""
    if hasattr(args, attr):
        value = getattr(args, attr)
        if value is not None:
            options[key or attr] = value


def options_from_args(args, model_name):
    """Map CLI-style argparse attributes to canonical model options.

    Both ``src/trainer`` and ``scripts/compare.py`` share the same CLI option
    names (``feature_times``, ``mapping_func``, ``attention_*``, ``ffn_*`` ...),
    so a single mapping keeps the two entry points aligned.
    """
    name = str(model_name).strip().lower()
    if name == "ffn":
        mapping = (
            ("ffn_hidden_dims", "hidden_dims"),
            ("ffn_activation", "activation"),
            ("ffn_learning_rate", "learning_rate"),
            ("ffn_epochs", "epochs"),
            ("ffn_batch_size", "batch_size"),
            ("ffn_weight_decay", "weight_decay"),
            ("ffn_dropout", "dropout"),
        )
    elif name == "elm":
        mapping = (
            ("elm_hidden", "n_hidden"),
            ("elm_activation", "activation"),
            ("elm_orthogonalize", "orthogonalize"),
            ("reg", "reg"),
            ("class_weight_beta", "class_weight_beta"),
        )
    else:
        mapping = (
            ("feature_times", "feature_times"),
            ("enhance_times", "enhance_times"),
            ("feature_size", "feature_size"),
            ("enhance_size", "enhance_size"),
            ("mapping_func", "mapping_function"),
            ("enhance_func", "enhance_function"),
            ("reg", "reg"),
            ("sparse", "use_sparse"),
            ("input_preprocess", "input_preprocess"),
            ("input_representation", "input_representation"),
            ("fisher_reg", "fisher_reg"),
            ("residual_components", "residual_components"),
            ("residual_energy_ratio", "residual_energy_ratio"),
            ("supervised_features", "supervised_features"),
            ("supervised_epochs", "supervised_epochs"),
            ("supervised_batch_size", "supervised_batch_size"),
            ("supervised_learning_rate", "supervised_learning_rate"),
            ("supervised_weight_decay", "supervised_weight_decay"),
            ("supervised_preprocess", "supervised_preprocess"),
            ("node_mode", "node_mode"),
            ("learnable_nodes", "learnable_nodes"),
            ("node_learning_epochs", "node_learning_epochs"),
            ("node_learning_batch_size", "node_learning_batch_size"),
            ("node_learning_learning_rate", "node_learning_learning_rate"),
            ("node_learning_weight_decay", "node_learning_weight_decay"),
        )
        if name == "trbls":
            mapping += (
                ("transductive_rounds", "transductive_rounds"),
                ("transductive_neighbors", "transductive_neighbors"),
                ("transductive_bandwidth", "transductive_bandwidth"),
                ("transductive_temperature", "transductive_temperature"),
                ("transductive_damping", "transductive_damping"),
                (
                    "transductive_sinkhorn_steps",
                    "transductive_sinkhorn_steps",
                ),
                ("transductive_class_prior", "transductive_class_prior"),
            )
        elif name == "attnbls":
            mapping += (
                ("attention_stages", "attention_stages"),
                ("attention_query", "attention_query"),
                ("attention_scale", "attention_scale"),
                ("attention_prior", "attention_prior"),
                ("attention_temperature", "attention_temperature"),
            )
        elif name == "attnmapbls":
            mapping += (
                ("attention_stages", "attention_stages"),
                ("attention_anchor_mode", "attention_anchor_mode"),
                ("attention_n_anchors", "attention_n_anchors"),
                ("attention_rank", "attention_rank"),
                ("attention_value_dim", "attention_value_dim"),
                ("attention_map_temperature", "attention_temperature"),
                ("attention_whiten", "attention_whiten"),
                ("attention_kmeans_iters", "attention_kmeans_iters"),
                ("attention_projection", "attention_projection"),
                ("attention_fisher_reg", "attention_fisher_reg"),
                (
                    "attention_input_calibration",
                    "attention_input_calibration",
                ),
                ("attention_input_scale", "attention_input_scale"),
                ("attention_input_reg", "attention_input_reg"),
            )
    options = {}
    for attr, key in mapping:
        _put(options, args, attr, key)
    return options


def build_configured_model(
    model_name,
    *,
    n_classes,
    seed=0,
    cls_num_list=None,
    options=None,
):
    """Instantiate a registered model from canonical hyperparameter options.

    Parameters
    ----------
    model_name : str
        Registered model name (case-insensitive), e.g. ``"bls"``,
        ``"attnmapbls"`` or ``"elm"``.
    n_classes : int
        Number of target classes.
    seed : int, optional
        Random seed forwarded as ``random_state``.
    cls_num_list : array-like, optional
        Per-class training counts (used by ELM class weighting).
    options : dict, optional
        Hyperparameters keyed by model constructor argument names.  Keys not
        supported by the selected model are dropped explicitly so variants
        and baselines never receive unrelated options through ``**kwargs``.
    """
    name = str(model_name).strip().lower()
    available = available_models()
    if name not in available:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {available}"
        )
    options = dict(options or {})
    if name == "ffn":
        params = _select(options, _FFN_KEYS)
    elif name == "elm":
        params = _select(options, _ELM_KEYS)
        if cls_num_list is not None:
            params["cls_num_list"] = cls_num_list
    else:
        keys = _BLS_COMMON_KEYS + _MODEL_EXTRA_KEYS[name]
        params = _select(options, keys)
    params["n_classes"] = int(n_classes)
    params["random_state"] = None if seed is None else int(seed)
    return MODEL_REGISTRY.create(name, **params)
