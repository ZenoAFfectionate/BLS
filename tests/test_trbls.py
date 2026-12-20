import numpy as np
import pytest
from sklearn.base import clone

from src.model import BLS, TRBLS, get_model_class


def test_trbls_node_mode_learn():
    X, y = _toy_data()
    fixed = _model().fit(X, y)
    learned = _model(
        node_mode="learn", node_learning_epochs=1,
        node_learning_batch_size=32,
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
    cloned = clone(learned)
    assert cloned.node_mode == "learn"


def _toy_data(seed=0, n_samples=120, n_features=8, n_classes=3):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=1.5, size=(n_classes, n_features))
    y = np.arange(n_samples) % n_classes
    rng.shuffle(y)
    y = y.astype(np.int64)
    X = centers[y] + rng.normal(scale=0.8, size=(n_samples, n_features))
    return X.astype(np.float32), y


def _model(**overrides):
    params = dict(
        feature_times=4,
        enhance_times=4,
        feature_size=8,
        n_classes=3,
        reg=0.1,
        random_state=0,
        transductive_neighbors=5,
        transductive_sinkhorn_steps=20,
    )
    params.update(overrides)
    return TRBLS(**params)


def test_fit_predict_shapes_and_proba():
    X, y = _toy_data()
    model = _model(transductive_rounds=2).fit(X, y)
    scores = model.decision_function(X)
    pred = model.predict(X)
    proba = model.predict_proba(X)

    assert scores.shape == (len(X), 3)
    assert pred.shape == (len(X),)
    assert proba.shape == (len(X), 3)
    assert np.isfinite(scores).all()
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.array_equal(pred, proba.argmax(axis=1))
    assert model.feature_dim_ == model.W.shape[0]


def test_disabled_refinement_matches_bls():
    X, y = _toy_data()
    tr = _model(
        transductive_rounds=0, transductive_sinkhorn_steps=0
    ).fit(X, y)
    bls = BLS(
        feature_times=4,
        enhance_times=4,
        feature_size=8,
        n_classes=3,
        reg=0.1,
        random_state=0,
    ).fit(X, y)

    assert np.allclose(tr.decision_function(X), bls.decision_function(X))
    assert np.array_equal(tr.predict(X), bls.predict(X))


def test_quota_only_calibrates_class_marginals():
    X, y = _toy_data()
    model = _model(transductive_rounds=0, transductive_sinkhorn_steps=50)
    model.fit(X, y)
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(90, 3))
    assignment = model._refine_scores(scores, X[:90])
    # Ordered log-assignment matrix should have approximately uniform
    # column marginals under the default uniform class prior.
    probs = np.exp(assignment)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    counts = probs.sum(axis=0)
    assert np.allclose(counts, len(scores) / 3, atol=1.5)


def test_custom_class_prior_and_validation():
    X, y = _toy_data()
    prior = np.array([0.5, 0.3, 0.2])
    model = _model(transductive_class_prior=prior).fit(X, y)
    assert model.decision_function(X).shape == (len(X), 3)

    bad_priors = [
        np.array([1.0, 2.0]),
        np.array([-1.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 0.0]),
    ]
    for bad in bad_priors:
        with pytest.raises(ValueError):
            _model(transductive_class_prior=bad).fit(X, y)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"transductive_rounds": -1},
        {"transductive_rounds": 1.5},
        {"transductive_neighbors": 0},
        {"transductive_bandwidth": 0.0},
        {"transductive_bandwidth": -0.1},
        {"transductive_temperature": 0.0},
        {"transductive_damping": -0.1},
        {"transductive_sinkhorn_steps": -1},
    ],
)
def test_invalid_transductive_hyperparameters(kwargs):
    X, y = _toy_data()
    with pytest.raises(ValueError):
        _model(**kwargs).fit(X, y)


def test_single_sample_and_small_batch_are_safe():
    X, y = _toy_data()
    model = _model(transductive_rounds=2).fit(X, y)
    single_scores = model.decision_function(X[:1])
    single_proba = model.predict_proba(X[:1])
    assert single_scores.shape == (1, 3)
    assert np.isfinite(single_scores).all()
    assert np.allclose(single_proba.sum(axis=1), 1.0)

    raw = BLS(
        feature_times=4,
        enhance_times=4,
        feature_size=8,
        n_classes=3,
        reg=0.1,
        random_state=0,
    ).fit(X, y)
    assert int(single_scores.argmax()) == int(raw.decision_function(X[:1]).argmax())

    # Fewer query samples than classes: uniform quota is skipped safely.
    small = model.decision_function(X[:2])
    assert small.shape == (2, 3)
    assert np.isfinite(small).all()


def test_incremental_enhancement_nodes():
    X, y = _toy_data()
    model = _model().fit(X, y)
    old_dim = model.feature_dim_
    model.add_enhancement_nodes(X, y, num_nodes=4)
    assert model.feature_dim_ == old_dim + 4
    assert model.decision_function(X[:10]).shape == (10, 3)


def test_sklearn_clone_and_registry():
    model = _model(transductive_rounds=3)
    cloned = clone(model)
    assert cloned.get_params()["transductive_rounds"] == 3
    assert cloned.get_params()["transductive_neighbors"] == 5
    assert get_model_class("trbls") is TRBLS


def test_feature_learning_branch_and_incremental():
    X, y = _toy_data()
    model = _model(
        input_preprocess="center_l2",
        supervised_features=8,
        supervised_epochs=2,
        supervised_batch_size=32,
    ).fit(X, y)
    assert model.feature_dim_ == model.W.shape[0]
    assert model.transform(X).shape[1] == model.W.shape[0]
    old = model.feature_dim_
    model.add_enhancement_nodes(X, y, num_nodes=4)
    assert model.feature_dim_ == old + 4
    assert model.transform(X).shape[1] == model.W.shape[0]
    assert model.decision_function(X[:10]).shape == (10, 3)

    cloned = clone(model)
    params = cloned.get_params()
    assert params["input_preprocess"] == "center_l2"
    assert params["supervised_features"] == 8
    assert params["supervised_epochs"] == 2
