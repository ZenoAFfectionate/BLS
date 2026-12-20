import numpy as np
import pytest
from sklearn.base import clone

from src.model import AttnBLS, BLS


def test_attention_backward_matches_finite_difference():
    rng = np.random.RandomState(0)
    X = rng.randn(100, 8).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int64)
    model = _model(
        attention_stages="both", attention_scale=0.5,
        attention_prior=0.7, attention_temperature=1.0,
    ).fit(X, y)
    A = rng.randn(4, 8).astype(np.float64)
    R = rng.randn(4, 8).astype(np.float64)
    out, cache = model._apply_attention_with_cache(A, "mapping")
    grad = model._apply_attention_backward(R, cache)
    eps = 1e-3
    numerical = np.zeros_like(A)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            A_plus = A.copy()
            A_plus[i, j] += eps
            A_minus = A.copy()
            A_minus[i, j] -= eps
            plus, _ = model._apply_attention_with_cache(A_plus, "mapping")
            minus, _ = model._apply_attention_with_cache(A_minus, "mapping")
            numerical[i, j] = np.sum(R * (plus - minus)) / (2 * eps)
    np.testing.assert_allclose(grad, numerical, atol=5e-3)
    np.testing.assert_allclose(out, model._apply_attention(A, "mapping"))


@pytest.mark.parametrize("stages", ["both", "mapping", "enhancement", "none"])
def test_attnbls_node_mode_learn(stages):
    X, y = _toy_data()
    fixed = _model(attention_stages=stages).fit(X, y)
    learned = _model(
        attention_stages=stages, node_mode="learn",
        node_learning_epochs=1, node_learning_batch_size=32,
    ).fit(X, y)
    assert learned.predict(X).shape == (len(X),)
    assert learned.predict_proba(X).shape == (len(X), 3)
    assert not np.allclose(
        np.hstack(learned.mapping_generator.Wlist),
        np.hstack(fixed.mapping_generator.Wlist),
    )
    assert not np.allclose(
        np.hstack(learned.enhance_generator.Wlist),
        np.hstack(fixed.enhance_generator.Wlist),
    )
    old_dim = learned.feature_dim_
    learned.add_enhancement_nodes(X, y, num_nodes=3)
    assert learned.feature_dim_ == old_dim + 3
    assert learned.predict_proba(X).shape == (len(X), 3)
    cloned = clone(learned)
    assert cloned.node_mode == "learn"


def _toy_data(seed=0, n=180, d=8, n_classes=3):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d).astype(np.float32)
    y = rng.randint(0, n_classes, size=n)
    y[: n // 3] = 0
    y[n // 3: 2 * n // 3] = 1
    y[2 * n // 3:] = 2
    return X, y


def _model(**kwargs):
    params = dict(
        feature_times=2,
        enhance_times=2,
        n_classes=3,
        feature_size=8,
        random_state=1,
    )
    params.update(kwargs)
    return AttnBLS(**params)


@pytest.mark.parametrize("stages", ["both", "mapping", "enhancement", "none"])
def test_fit_predict_shapes(stages):
    X, y = _toy_data()
    model = _model(attention_stages=stages)
    model.fit(X, y)
    pred = model.predict(X)
    proba = model.predict_proba(X)
    assert pred.shape == (len(X),)
    assert proba.shape == (len(X), 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert model.attention_stages_ == (
        tuple(s for s in ("mapping", "enhancement") if s in stages)
        if stages != "both" else ("mapping", "enhancement")
    )
    if stages in ("both", "mapping"):
        assert model.input_attention_.shape == (X.shape[1],)
    else:
        assert model.input_attention_ is None
    if stages in ("both", "enhancement"):
        assert model.feature_attention_.shape == (
            model.feature_times * model.feature_size_,
        )
    else:
        assert model.feature_attention_ is None


def test_disabled_attention_matches_bls():
    X, y = _toy_data()
    common = dict(feature_times=2, enhance_times=2, n_classes=3,
                  feature_size=8, random_state=5)
    base = BLS(**common).fit(X, y)
    disabled = AttnBLS(**common, attention_stages="none").fit(X, y)
    zero = AttnBLS(**common, attention_scale=0.0,
                    attention_prior=0.0).fit(X, y)
    assert np.allclose(disabled.W, base.W)
    assert np.allclose(zero.W, base.W)
    assert np.array_equal(disabled.predict(X), base.predict(X))


def test_attention_is_calibrated_and_inductive():
    rng = np.random.RandomState(3)
    X = rng.randn(200, 10).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    model = _model(n_classes=2, feature_size=10, random_state=2).fit(X, y)
    # Informative columns should receive a stronger Fisher prior.
    assert abs(model.input_attention_[0]) > abs(model.input_attention_[-1])
    # A single test sample must work with stored training calibration.
    pred = model.predict(X[:1])
    proba = model.predict_proba(X[:1])
    assert pred.shape == (1,)
    assert proba.shape == (1, 2)
    assert np.isclose(proba.sum(), 1.0)


def test_incremental_enhancement_and_reset():
    X, y = _toy_data()
    model = _model(use_sparse=False).fit(X, y)
    old_dim = model.W.shape[0]
    model.add_enhancement_nodes(X, y, num_nodes=4)
    assert model.W.shape[0] == old_dim + 4
    assert np.isfinite(model.W).all()
    assert model.predict(X[:5]).shape == (5,)
    model.reset()
    assert not model.is_fitted
    assert model.input_attention_ is None
    assert model.feature_attention_ is None
    model.fit(X, y)
    assert model.is_fitted
    assert model.input_attention_ is not None


def test_sparse_mode_with_attention():
    X, y = _toy_data()
    model = _model(use_sparse=True, feature_size=4).fit(X, y)
    assert np.isfinite(model.predict_proba(X[:5])).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"attention_stages": "unknown"},
        {"attention_scale": 1.5},
        {"attention_prior": -0.1},
        {"attention_temperature": 0.0},
        {"attention_query": "unknown"},
    ],
)
def test_invalid_attention_parameters(kwargs):
    X, y = _toy_data()
    with pytest.raises(ValueError):
        _model(**kwargs).fit(X, y)


def test_feature_dim_tracks_fit_and_incremental():
    X, y = _toy_data()
    model = _model(use_sparse=False).fit(X, y)
    assert model.feature_dim_ == model.W.shape[0]
    old = model.feature_dim_
    model.add_enhancement_nodes(X, y, num_nodes=4)
    assert model.feature_dim_ == old + 4


def test_sklearn_clone_and_params():
    model = _model(attention_stages="mapping", attention_prior=0.3)
    cloned = clone(model)
    assert cloned.get_params()["attention_stages"] == "mapping"
    assert cloned.get_params()["attention_prior"] == 0.3


def test_feature_learning_branch_and_incremental():
    X, y = _toy_data()
    model = _model(
        input_preprocess="center_l2",
        supervised_features=8,
        supervised_epochs=2,
        supervised_batch_size=32,
    ).fit(X, y)
    assert model.feature_dim_ == model.W.shape[0]
    features = model.transform(X)
    assert features.shape[1] == model.W.shape[0]
    old = model.feature_dim_
    model.add_enhancement_nodes(X, y, num_nodes=4)
    assert model.feature_dim_ == old + 4
    assert model.transform(X).shape[1] == model.W.shape[0]
    assert model.decision_function(X[:10]).shape == (10, 3)
    assert model.label_aware_W1_.shape == (X.shape[1], 8)


def test_feature_learning_clone_params():
    model = _model(
        input_preprocess="center",
        supervised_features=16,
        supervised_preprocess="none",
    )
    cloned = clone(model)
    params = cloned.get_params()
    assert params["input_preprocess"] == "center"
    assert params["supervised_features"] == 16
    assert params["supervised_preprocess"] == "none"
