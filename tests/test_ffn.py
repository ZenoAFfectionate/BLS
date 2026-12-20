"""Tests for the iteratively trained FFN baseline."""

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


def _small_ffn(**kwargs):
    from src.model.ffn import FFN

    params = dict(
        hidden_dims=(32,),
        n_classes=3,
        epochs=15,
        batch_size=64,
        learning_rate=5e-3,
        random_state=0,
    )
    params.update(kwargs)
    return FFN(**params)


def test_ffn_fit_predict_proba_shapes():
    from src.model.ffn import FFN

    X_train, y_train, X_test, y_test = _dataset()
    model = FFN(
        hidden_dims=(32, 16),
        n_classes=3,
        epochs=20,
        batch_size=64,
        learning_rate=5e-3,
        random_state=0,
    )
    model.fit(X_train, y_train)

    assert model.is_fitted
    assert model.n_features_in_ == X_train.shape[1]
    assert model.feature_dim_ == 16
    assert len(model.weights_) == 3
    assert len(model.biases_) == 3

    proba = model.predict_proba(X_test)
    assert proba.shape == (X_test.shape[0], 3)
    assert np.all(proba >= 0.0)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    pred = model.predict(X_test)
    assert pred.shape == (X_test.shape[0],)
    assert set(np.unique(pred)).issubset({0, 1, 2})
    assert np.array_equal(pred, proba.argmax(axis=1))
    assert model.score(X_test, y_test) > 0.7


def test_ffn_training_is_iterative():
    from src.model.ffn import FFN

    X_train, y_train, _, _ = _dataset()
    model = FFN(
        hidden_dims=(32,),
        n_classes=3,
        epochs=25,
        batch_size=32,
        learning_rate=5e-3,
        random_state=1,
    )
    model.fit(X_train, y_train)

    assert len(model.loss_history_) == model.epochs
    assert all(np.isfinite(model.loss_history_))
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert all(
        weight.dtype == np.float32 for weight in model.weights_
    )
    assert all(
        weight.dtype == np.float32 for weight in model.biases_
    )


def test_ffn_supports_linear_probe():
    from src.model.ffn import FFN

    X_train, y_train, X_test, y_test = _dataset()
    model = FFN(
        hidden_dims=(),
        n_classes=3,
        epochs=30,
        batch_size=64,
        learning_rate=1e-2,
        weight_decay=1e-4,
        random_state=0,
    )
    model.fit(X_train, y_train)

    assert model.is_fitted
    assert len(model.weights_) == 1
    assert model.feature_dim_ == X_train.shape[1]
    assert model.transform(X_test).shape == X_test.shape
    assert model.predict(X_test).shape == (X_test.shape[0],)
    assert model.score(X_test, y_test) > 0.6


def test_ffn_transform_and_fit_transform():
    from src.model.ffn import FFN

    X_train, y_train, X_test, _ = _dataset()
    model = _small_ffn()
    hidden = model.fit_transform(X_train, y_train)
    assert hidden.shape == (X_train.shape[0], 32)
    assert np.all(np.isfinite(hidden))
    assert model.transform(X_test).shape == (X_test.shape[0], 32)


def test_ffn_clone_is_unfitted():
    model = _small_ffn(hidden_dims=(16, 8), dropout=0.1)
    cloned = clone(model)
    assert cloned.get_params()["hidden_dims"] == (16, 8)
    assert cloned.get_params()["dropout"] == 0.1
    assert not cloned.is_fitted
    with pytest.raises(Exception):
        cloned.predict(np.zeros((2, 4), dtype=np.float32))


def test_ffn_sample_weight_ones_matches_unweighted():
    from src.model.ffn import FFN

    X_train, y_train, X_test, _ = _dataset()
    kwargs = dict(
        hidden_dims=(24,),
        n_classes=3,
        epochs=10,
        batch_size=32,
        learning_rate=5e-3,
        random_state=7,
    )
    base = FFN(**kwargs).fit(X_train, y_train)
    weighted = FFN(**kwargs).fit(
        X_train,
        y_train,
        sample_weight=np.ones(X_train.shape[0], dtype=np.float32),
    )
    assert np.allclose(base.weights_[0], weighted.weights_[0])
    assert np.allclose(
        base.predict_proba(X_test), weighted.predict_proba(X_test)
    )


def test_ffn_sample_weight_validation_and_effect():
    from src.model.ffn import FFN

    X_train, y_train, _, _ = _dataset()
    model = _small_ffn(epochs=8)
    with pytest.raises(ValueError):
        model.fit(X_train, y_train, sample_weight=np.ones(3))
    with pytest.raises(ValueError):
        model.fit(X_train, y_train, sample_weight=-np.ones(len(y_train)))

    weights = np.ones(len(y_train), dtype=np.float32)
    weights[y_train == 0] = 20.0
    model.fit(X_train, y_train, sample_weight=weights)
    proba = model.predict_proba(X_train)
    assert np.mean(proba[:, 0]) > 0.4


def test_ffn_dropout_is_deterministic_with_seed():
    from src.model.ffn import FFN

    X_train, y_train, X_test, _ = _dataset()
    kwargs = dict(
        hidden_dims=(48, 32),
        n_classes=3,
        epochs=8,
        batch_size=32,
        learning_rate=5e-3,
        dropout=0.2,
        random_state=11,
    )
    first = FFN(**kwargs).fit(X_train, y_train)
    second = FFN(**kwargs).fit(X_train, y_train)
    assert np.allclose(first.weights_[0], second.weights_[0])
    assert np.allclose(
        first.predict_proba(X_test), second.predict_proba(X_test)
    )


@pytest.mark.parametrize(
    "activation",
    ["relu", "leaky_relu", "tanh", "sigmoid", "gelu", "swish", "silu", "linear"],
)
def test_ffn_supported_activations(activation):
    from src.model.ffn import FFN

    X_train, y_train, X_test, _ = _dataset()
    model = FFN(
        hidden_dims=(16,),
        n_classes=3,
        activation=activation,
        epochs=3,
        batch_size=64,
        learning_rate=5e-3,
        random_state=0,
    )
    model.fit(X_train, y_train)
    assert np.all(np.isfinite(model.predict_proba(X_test)))


def test_ffn_invalid_activation_raises():
    from src.model.ffn import FFN

    with pytest.raises(ValueError):
        FFN(activation="not-an-activation").fit(np.zeros((10, 4)), np.zeros(10, dtype=int))


def test_ffn_rejects_mismatched_labels():
    from src.model.ffn import FFN

    model = FFN(hidden_dims=(8,), n_classes=2, epochs=2, random_state=0)
    with pytest.raises(ValueError):
        model.fit(np.zeros((10, 4)), np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0]))


def test_ffn_pickle_roundtrip_and_reset():
    from src.model.ffn import FFN

    X_train, y_train, X_test, _ = _dataset()
    model = _small_ffn(epochs=10)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)

    restored = pickle.loads(pickle.dumps(model))
    assert isinstance(restored, FFN)
    assert restored.is_fitted
    assert np.allclose(restored.predict_proba(X_test), proba)

    model.reset()
    assert not model.is_fitted
    assert model.weights_ is None
