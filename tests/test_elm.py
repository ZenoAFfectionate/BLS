"""Tests for the closed-form ELM baseline."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification


def _dataset(n_train=300, n_test=120, n_features=16, n_classes=3, seed=0):
    X, y = make_classification(
        n_samples=n_train + n_test,
        n_features=n_features,
        n_informative=max(4, n_classes * 2),
        n_redundant=2,
        n_classes=n_classes,
        n_clusters_per_class=1,
        class_sep=1.5,
        random_state=seed,
    )
    X = X.astype(np.float32)
    y = y.astype(np.int64)
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def _small_elm(**kwargs):
    from src.model.elm import ELM

    params = dict(
        n_hidden=128,
        n_classes=3,
        reg=0.01,
        random_state=0,
    )
    params.update(kwargs)
    return ELM(**params)


def test_elm_fit_predict_proba_shapes():
    from src.model.elm import ELM

    X_train, y_train, X_test, y_test = _dataset()
    model = ELM(
        n_hidden=256, n_classes=3, reg=0.01, random_state=0
    )
    model.fit(X_train, y_train)

    assert model.is_fitted
    assert model.n_features_in_ == X_train.shape[1]
    assert model.feature_dim_ == 256
    assert model.W_.shape == (X_train.shape[1], 256)
    assert model.b_.shape == (256,)
    assert model.beta_.shape == (256, 3)

    proba = model.predict_proba(X_test)
    assert proba.shape == (X_test.shape[0], 3)
    assert np.all(proba >= 0.0)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert np.array_equal(model.predict(X_test), proba.argmax(axis=1))
    assert model.score(X_test, y_test) > 0.7


def test_elm_hidden_representation_closed_form():
    from src.model.elm import ELM

    X_train, y_train, X_test, _ = _dataset()
    model = ELM(
        n_hidden=64, n_classes=3, reg=0.01, random_state=3
    )
    hidden = model.fit_transform(X_train, y_train)
    assert hidden.shape == (X_train.shape[0], 64)
    assert np.allclose(model.transform(X_test), model.transform(X_test))

    # Closed-form readout must be linear in the hidden features.
    scores = model.decision_function(X_test)
    manual = model.transform(X_test) @ model.beta_
    assert np.allclose(scores, manual)


def test_elm_orthogonalize_when_wide_and_tall():
    from src.model.elm import ELM

    X_wide, y_wide, _, _ = _dataset(n_features=16)
    model = ELM(
        n_hidden=8,
        n_classes=3,
        reg=0.01,
        orthogonalize=True,
        random_state=0,
    )
    model.fit(X_wide, y_wide)
    gram = model.W_.T @ model.W_
    assert gram.shape == (8, 8)
    assert np.allclose(gram, np.eye(8), atol=1e-4)

    X_tall, y_tall, _, _ = _dataset(n_features=8)
    tall = ELM(
        n_hidden=16,
        n_classes=3,
        reg=0.01,
        orthogonalize=True,
        random_state=0,
    )
    tall.fit(X_tall, y_tall)
    assert tall.W_.shape == (8, 16)
    assert np.all(np.isfinite(tall.predict_proba(X_tall)))


def test_elm_clone_is_unfitted():
    model = _small_elm(n_hidden=64, orthogonalize=True)
    cloned = clone(model)
    assert cloned.get_params()["n_hidden"] == 64
    assert cloned.get_params()["orthogonalize"] is True
    assert not cloned.is_fitted
    with pytest.raises(Exception):
        cloned.predict(np.zeros((2, 4), dtype=np.float32))


def test_elm_sample_weight_ones_matches_unweighted():
    from src.model.elm import ELM

    X_train, y_train, X_test, _ = _dataset()
    kwargs = dict(n_hidden=64, n_classes=3, reg=0.01, random_state=5)
    base = ELM(**kwargs).fit(X_train, y_train)
    weighted = ELM(**kwargs).fit(
        X_train,
        y_train,
        sample_weight=np.ones(X_train.shape[0], dtype=np.float32),
    )
    assert np.allclose(base.beta_, weighted.beta_)
    assert np.allclose(
        base.predict_proba(X_test), weighted.predict_proba(X_test)
    )


def test_elm_class_frequency_weighting():
    from src.model.elm import ELM

    X_train, y_train, _, _ = _dataset()
    counts = np.bincount(y_train, minlength=3).astype(np.float64)
    model = ELM(
        n_hidden=64,
        n_classes=3,
        reg=0.01,
        random_state=0,
        cls_num_list=counts,
        class_weight_beta=1.0,
    )
    model.fit(X_train, y_train)
    assert np.all(np.isfinite(model.beta_))

    # Validation errors.
    with pytest.raises(ValueError):
        ELM(
            n_hidden=8,
            n_classes=3,
            cls_num_list=[10, 20],
        ).fit(X_train, y_train)
    with pytest.raises(ValueError):
        model.fit(X_train, y_train, sample_weight=np.ones(2))
    with pytest.raises(ValueError):
        model.fit(X_train, y_train, sample_weight=-np.ones(len(y_train)))


def test_elm_pickle_roundtrip_and_reset():
    from src.model.elm import ELM

    X_train, y_train, X_test, _ = _dataset()
    model = _small_elm(n_hidden=64)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)

    restored = pickle.loads(pickle.dumps(model))
    assert isinstance(restored, ELM)
    assert restored.is_fitted
    assert np.allclose(restored.predict_proba(X_test), proba)

    model.reset()
    assert not model.is_fitted
    assert model.beta_ is None


@pytest.mark.parametrize(
    "activation", ["relu", "tanh", "sigmoid", "gelu", "swish", "linear"]
)
def test_elm_supported_activations(activation):
    from src.model.elm import ELM

    X_train, y_train, X_test, _ = _dataset()
    model = ELM(
        n_hidden=32,
        n_classes=3,
        activation=activation,
        reg=0.01,
        random_state=0,
    )
    model.fit(X_train, y_train)
    assert np.all(np.isfinite(model.predict_proba(X_test)))


def test_elm_invalid_hyperparameters():
    from src.model.elm import ELM

    X_train, y_train, _, _ = _dataset()
    with pytest.raises(ValueError):
        ELM(activation="unknown", n_hidden=8).fit(X_train, y_train)
    with pytest.raises(ValueError):
        ELM(n_hidden=0).fit(X_train, y_train)
    with pytest.raises(ValueError):
        ELM(n_hidden=8, reg=-1.0).fit(X_train, y_train)
    with pytest.raises(ValueError):
        ELM(n_hidden=8, n_classes=2).fit(
            X_train, np.full(y_train.shape, 2, dtype=np.int64)
        )
