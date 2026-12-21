"""Framework-level tests for model registry, factory and CLI integration."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone

from src.model import (
    BLS_FAMILY,
    MODEL_ORDER,
    BLS,
    AttnBLS,
    AttnMapBLS,
    ELM,
    FFN,
    TRBLS,
    available_models,
    build_configured_model,
    get_model_class,
    options_from_args,
)
from src.trainer.cli import build_parser as build_trainer_parser
from src.trainer.trainer import build_model as build_trainer_model
from utils.registry import Registry


def _dataset(seed=0, n=150, d=8, n_classes=3):
    rng = np.random.RandomState(seed)
    centers = rng.normal(scale=1.5, size=(n_classes, d))
    y = np.arange(n) % n_classes
    rng.shuffle(y)
    X = centers[y] + rng.normal(scale=0.8, size=(n, d))
    return X.astype(np.float32), y.astype(np.int64)


def _tiny_options(name):
    options = {
        "feature_times": 2,
        "enhance_times": 2,
        "feature_size": 8,
        "enhance_size": 8,
        "mapping_function": "gelu",
        "enhance_function": "gelu",
        "reg": 0.1,
        "use_sparse": False,
    }
    if name == "trbls":
        options.update(
            transductive_rounds=1,
            transductive_neighbors=5,
            transductive_sinkhorn_steps=10,
        )
    elif name == "attnbls":
        options.update(
            attention_stages="both",
            attention_query="fisher",
            attention_scale=0.1,
            attention_prior=0.2,
            attention_temperature=2.0,
        )
    elif name == "attnmapbls":
        options.update(
            attention_stages="both",
            attention_anchor_mode="both",
            attention_n_anchors=4,
            attention_rank=4,
            attention_value_dim=4,
            attention_kmeans_iters=4,
            attention_temperature=1.0,
        )
    elif name == "ffn":
        options.update(
            hidden_dims=(16,),
            epochs=2,
            batch_size=32,
            learning_rate=5e-3,
            dropout=0.0,
        )
    elif name == "elm":
        options.update(n_hidden=16, reg=0.01)
    return options


def _classes(args):
    return {
        "bls": BLS,
        "trbls": TRBLS,
        "attnbls": AttnBLS,
        "attnmapbls": AttnMapBLS,
        "ffn": FFN,
        "elm": ELM,
    }[args]


def test_registry_and_comparison_order_cover_all_models():
    assert set(MODEL_ORDER) == set(available_models())
    assert set(BLS_FAMILY) <= set(available_models())
    assert "arbn" not in available_models()


@pytest.mark.parametrize("model_name", list(MODEL_ORDER))
def test_factory_builds_and_trains_every_model(model_name):
    X, y = _dataset()
    cls_num_list = np.bincount(y, minlength=3)
    model = build_configured_model(
        model_name,
        n_classes=3,
        seed=0,
        cls_num_list=cls_num_list,
        options=_tiny_options(model_name),
    )
    assert isinstance(model, _classes(model_name))
    assert isinstance(model, get_model_class(model_name))

    assert model.fit(X, y) is model
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.isfinite(proba).all()
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert np.array_equal(model.predict(X), proba.argmax(axis=1))
    assert 0.0 <= model.score(X, y) <= 1.0

    restored = pickle.loads(pickle.dumps(model))
    assert np.allclose(restored.predict_proba(X), proba)


@pytest.mark.parametrize("model_name", list(MODEL_ORDER))
def test_factory_model_is_cloneable(model_name):
    model = build_configured_model(
        model_name,
        n_classes=3,
        seed=0,
        options=_tiny_options(model_name),
    )
    cloned = clone(model)
    assert type(cloned) is type(model)
    assert cloned.get_params() == model.get_params()


def test_factory_isolates_model_specific_options():
    options = {
        "feature_times": 2,
        "enhance_times": 2,
        "feature_size": 8,
        "attention_stages": "both",
        "attention_n_anchors": 4,
        "attention_rank": 4,
        "attention_value_dim": 4,
        "transductive_rounds": 1,
        "transductive_neighbors": 5,
        "transductive_sinkhorn_steps": 10,
        "hidden_dims": (16,),
        "epochs": 1,
        "n_hidden": 8,
    }
    bls = build_configured_model("bls", n_classes=3, seed=0, options=options)
    assert "attention_stages" not in bls.get_params()
    assert "attention_n_anchors" not in bls.get_params()
    assert "transductive_rounds" not in bls.get_params()
    assert "epochs" not in bls.get_params()

    attnmap = build_configured_model(
        "attnmapbls", n_classes=3, seed=0, options=options
    )
    assert attnmap.attention_n_anchors == 4
    assert attnmap.attention_stages == "both"
    assert "transductive_rounds" not in attnmap.get_params()

    attnbls = build_configured_model(
        "attnbls", n_classes=3, seed=1, options=options
    )
    assert attnbls.attention_stages == "both"
    assert "attention_n_anchors" not in attnbls.get_params()


def test_factory_rejects_unknown_model_and_handles_case():
    with pytest.raises(ValueError, match="Unknown model"):
        build_configured_model("not_a_model", n_classes=3)
    model = build_configured_model("BLS", n_classes=3, options={"feature_size": 8})
    assert isinstance(model, BLS)


@pytest.mark.parametrize("model_name", list(BLS_FAMILY))
def test_input_representation_is_available_across_bls_family(model_name):
    X, y = _dataset(n=180, d=8)
    options = _tiny_options(model_name)
    options.update(
        input_representation="fisher_residual_pca",
        fisher_reg=0.01,
        residual_components=4,
        residual_energy_ratio=0.5,
    )
    model = build_configured_model(
        model_name, n_classes=3, seed=0, options=options
    )
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.isfinite(proba).all()
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_incremental_api_contract():
    for model_name in BLS_FAMILY:
        model = build_configured_model(
            model_name, n_classes=3, seed=0, options=_tiny_options(model_name)
        )
        assert hasattr(model, "add_enhancement_nodes")
    for model_name in ("ffn", "elm"):
        model = build_configured_model(
            model_name, n_classes=3, seed=0, options=_tiny_options(model_name)
        )
        assert not hasattr(model, "add_enhancement_nodes")


def _common_cli_flags():
    return [
        "--feature_times", "3",
        "--enhance_times", "3",
        "--feature_size", "12",
        "--enhance_size", "12",
        "--reg", "0.5",
        "--mapping_func", "relu",
        "--enhance_func", "tanh",
        "--input_preprocess", "center_l2",
        "--input_representation", "fisher_residual_pca",
        "--fisher_reg", "0.02",
        "--residual_components", "4",
        "--residual_energy_ratio", "0.2",
        "--sparse",
        "--node_mode", "learn",
        "--node_learning_epochs", "1",
        "--node_learning_batch_size", "32",
        "--attention_stages", "mapping",
        "--attention_query", "variance",
        "--attention_scale", "0.2",
        "--attention_prior", "0.3",
        "--attention_temperature", "1.5",
        "--attention_anchor_mode", "kmeans",
        "--attention_n_anchors", "6",
        "--attention_rank", "4",
        "--attention_value_dim", "5",
        "--attention_map_temperature", "0.7",
        "--no-attention_whiten",
        "--attention_kmeans_iters", "4",
        "--attention_projection", "fisher",
        "--attention_fisher_reg", "0.2",
        "--attention_input_calibration", "fisher",
        "--attention_input_scale", "0.3",
        "--attention_input_reg", "0.02",
        "--transductive_rounds", "2",
        "--transductive_neighbors", "5",
        "--transductive_bandwidth", "2.0",
        "--transductive_temperature", "1.0",
        "--transductive_damping", "0.5",
        "--transductive_sinkhorn_steps", "10",
        "--ffn_hidden_dims", "16",
        "--ffn_activation", "relu",
        "--ffn_learning_rate", "0.002",
        "--ffn_epochs", "1",
        "--ffn_batch_size", "32",
        "--ffn_weight_decay", "0.0001",
        "--ffn_dropout", "0.1",
        "--elm_hidden", "24",
        "--elm_activation", "tanh",
        "--class_weight_beta", "0.7",
    ]


@pytest.mark.parametrize("model_name", list(MODEL_ORDER))
def test_trainer_cli_build_model_supports_all_models(model_name):
    parser = build_trainer_parser()
    args = parser.parse_args(
        ["--model", model_name, "--seed", "7"] + _common_cli_flags()
    )
    X, y = _dataset()
    cls_num_list = np.bincount(y, minlength=3)
    model = build_trainer_model(args, 3, cls_num_list)
    assert isinstance(model, get_model_class(model_name))
    assert model.random_state == 7
    assert model.n_classes == 3


def test_options_from_args_matches_between_cli_and_factory():
    parser = build_trainer_parser()
    args = parser.parse_args(
        ["--model", "attnmapbls", "--seed", "3"] + _common_cli_flags()
    )
    options = options_from_args(args, "attnmapbls")
    assert options["feature_size"] == 12
    assert options["input_representation"] == "fisher_residual_pca"
    assert options["attention_temperature"] == 0.7
    assert options["attention_anchor_mode"] == "kmeans"
    assert options["attention_whiten"] is False
    assert options["attention_projection"] == "fisher"

    model = build_configured_model(
        "attnmapbls", n_classes=3, seed=3, options=options
    )
    assert isinstance(model, AttnMapBLS)
    assert model.feature_size == 12
    assert model.input_representation == "fisher_residual_pca"
    assert model.attention_temperature == 0.7
    assert model.attention_n_anchors == 6
    assert model.attention_whiten is False
    assert model.attention_projection == "fisher"
    assert model.attention_input_calibration == "fisher"

    attn_opts = options_from_args(args, "attnbls")
    attn = build_configured_model(
        "attnbls", n_classes=3, seed=3, options=attn_opts
    )
    assert attn.attention_temperature == 1.5
    assert attn.attention_query == "variance"
    assert attn.attention_scale == 0.2


def test_registry_helpers_consistent():
    registry = Registry("test_models")
    registry.register("a", BLS)
    assert registry.get("a") is BLS
    assert registry.get("A") is BLS
    assert "a" in registry.keys()
    with pytest.raises(KeyError):
        registry.get("missing")
