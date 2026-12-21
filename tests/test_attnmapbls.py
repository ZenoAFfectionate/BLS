import numpy as np
import pytest
from sklearn.base import clone

from src.model import AttnMapBLS, BLS


def _toy_data(seed=0, n=180, d=8, n_classes=3):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d).astype(np.float32)
    y = np.arange(n) % n_classes
    rng.shuffle(y)
    return X, y.astype(np.int64)


def _model(**kwargs):
    params = dict(
        feature_times=2,
        enhance_times=2,
        n_classes=3,
        feature_size=8,
        random_state=1,
    )
    params.update(kwargs)
    return AttnMapBLS(**params)


@pytest.mark.parametrize("stages", ["both", "mapping", "enhancement", "none"])
def test_fit_predict_shapes(stages):
    X, y = _toy_data()
    model = _model(attention_stages=stages).fit(X, y)
    assert model.predict(X).shape == (len(X),)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    if stages in ("both", "mapping"):
        assert model._mapping_attention_bank_ is not None
    else:
        assert model._mapping_attention_bank_ is None
    if stages in ("both", "enhancement"):
        assert model._enhancement_attention_bank_ is not None
    else:
        assert model._enhancement_attention_bank_ is None


def test_disabled_attention_matches_bls():
    X, y = _toy_data()
    common = dict(
        feature_times=2, enhance_times=2, n_classes=3,
        feature_size=8, random_state=5,
    )
    base = BLS(**common).fit(X, y)
    disabled = AttnMapBLS(**common, attention_stages="none").fit(X, y)
    assert np.allclose(disabled.W, base.W)
    assert np.array_equal(disabled.predict(X), base.predict(X))
    assert disabled.feature_dim_ == base.feature_dim_


def test_attention_features_are_nonlinear_and_content_adaptive():
    X, y = _toy_data(seed=3, n=300, d=8)
    model = _model(
        attention_stages="mapping", attention_n_anchors=6,
        attention_rank=4, attention_value_dim=6, attention_temperature=0.7,
    ).fit(X, y)
    feats = model._stage_features(X, "mapping")
    assert feats.shape == (len(X), 6 + 2 * 4 + 6)
    assert np.isfinite(feats).all()
    # Attention rows must be proper distributions.
    rows = feats[:, :6].astype(np.float64)
    assert np.allclose(rows.sum(axis=1), 1.0, atol=1e-4)
    # Different inputs must receive content-dependent attention weights.
    assert not np.allclose(rows[0], rows[1])
    # Midpoint of two inputs is not the midpoint of their attention features
    # (softmax attention is nonlinear in the input).
    mid = 0.5 * X[:1] + 0.5 * X[1:2]
    mid_feats = model._stage_features(mid, "mapping")
    assert not np.allclose(mid_feats, 0.5 * (feats[:1] + feats[1:2]), atol=1e-4)


def test_inductive_single_sample_and_incremental():
    X, y = _toy_data()
    model = _model().fit(X, y)
    old_dim = model.feature_dim_
    pred = model.predict(X[:1])
    assert pred.shape == (1,)
    assert np.isclose(model.predict_proba(X[:1]).sum(), 1.0)
    model.add_enhancement_nodes(X, y, num_nodes=4)
    assert model.feature_dim_ == old_dim + 4
    assert model.W.shape[0] == old_dim + 4
    assert model.predict_proba(X[:5]).shape == (5, 3)
    assert np.isfinite(model.W).all()


def test_node_mode_learn_with_attention_banks():
    X, y = _toy_data()
    model = _model(
        node_mode="learn",
        node_learning_epochs=1,
        node_learning_batch_size=32,
        attention_anchor_mode="kmeans",
        attention_n_anchors=4,
    ).fit(X, y)
    assert model.predict(X).shape == (len(X),)
    assert model._mapping_attention_bank_ is not None
    assert model._enhancement_attention_bank_ is not None
    old_dim = model.feature_dim_
    model.add_enhancement_nodes(X, y, num_nodes=3)
    assert model.feature_dim_ == old_dim + 3


@pytest.mark.parametrize("mode", ["prototype", "kmeans", "both"])
def test_anchor_modes(mode):
    X, y = _toy_data()
    model = _model(attention_anchor_mode=mode, attention_n_anchors=8).fit(
        X, y
    )
    bank = model._mapping_attention_bank_
    expected = 3 if mode == "prototype" else 8
    assert bank["anchors"].shape[0] == expected
    assert np.isfinite(model.predict_proba(X[:5])).all()


@pytest.mark.parametrize("projection", ["pca", "fisher"])
def test_attention_projection_modes(projection):
    X, y = _toy_data(n=240)
    model = _model(
        attention_projection=projection,
        attention_anchor_mode="prototype",
        attention_rank=8,
    ).fit(X, y)
    bank = model._mapping_attention_bank_
    assert bank["projection"] == projection
    if projection == "fisher":
        # Fisher subspace rank is at most n_classes - 1.
        assert bank["proj"].shape[1] <= 2
        assert bank["anchors"].shape[1] == bank["proj"].shape[1]
    else:
        assert bank["proj"].shape[1] == 8
    assert np.isfinite(model.predict_proba(X[:10])).all()


def test_fisher_projection_falls_back_for_non_onehot_targets():
    rng = np.random.RandomState(4)
    X = rng.randn(120, 6).astype(np.float32)
    Y = rng.randn(120, 2).astype(np.float32)
    model = _model(
        n_classes=2, attention_projection="fisher", attention_value_dim=0,
    ).fit(X, Y)
    assert model._mapping_attention_bank_["projection"] == "fisher"
    assert np.isfinite(model.predict(X[:5])).all()


def test_fisher_input_calibration_augments_mapping_input():
    X, y = _toy_data(seed=6, n=240, d=8, n_classes=3)
    plain = _model(attention_stages=None).fit(X, y)
    calibrated = _model(
        attention_stages=None,
        attention_input_calibration="fisher",
        attention_input_scale=0.75,
    ).fit(X, y)
    assert calibrated._mapping_input_mode_ == "fisher"
    rank = calibrated._fisher_input_proj_.shape[1]
    assert 1 <= rank <= 2
    assert calibrated.mapping_generator.input_dim == X.shape[1] + rank
    # Calibration augments the mapping input, not the readout width.
    assert calibrated.feature_dim_ == plain.feature_dim_
    assert np.isfinite(calibrated.predict_proba(X[:10])).all()
    # Calibration changes the learned readout but keeps predictions inductive.
    assert not np.allclose(calibrated.W, plain.W)


def test_reset_and_clone():
    X, y = _toy_data()
    model = _model(attention_rank=4, attention_value_dim=0).fit(X, y)
    assert model._mapping_attention_bank_ is not None
    cloned = clone(model)
    assert cloned.attention_rank == 4
    assert cloned.attention_value_dim == 0
    model.reset()
    assert not model.is_fitted
    assert model._mapping_attention_bank_ is None
    assert model._enhancement_attention_bank_ is None
    model.fit(X, y)
    assert model.is_fitted
    assert model._mapping_attention_bank_ is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"attention_stages": "unknown"},
        {"attention_anchor_mode": "unknown"},
        {"attention_n_anchors": 0},
        {"attention_rank": 0},
        {"attention_value_dim": -1},
        {"attention_temperature": 0.0},
        {"attention_projection": "unknown"},
        {"attention_fisher_reg": -0.1},
        {"attention_input_calibration": "unknown"},
        {"attention_input_scale": 0.0},
        {"attention_input_reg": -0.1},
    ],
)
def test_invalid_attention_map_parameters(kwargs):
    X, y = _toy_data()
    with pytest.raises(ValueError):
        _model(**kwargs).fit(X, y)


def test_value_dim_zero_and_random_state_determinism():
    X, y = _toy_data()
    a = _model(attention_value_dim=0, random_state=7).fit(X, y)
    b = _model(attention_value_dim=0, random_state=7).fit(X, y)
    assert np.allclose(a.W, b.W)
    assert np.array_equal(a.predict(X), b.predict(X))
