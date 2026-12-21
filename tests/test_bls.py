"""Tests for the BLS model (src/model/bls.py)."""

import pytest
import numpy as np
from src.model.bls import BLS


@pytest.fixture
def simple_data():
    """2-class linearly separable data in 2D."""
    np.random.seed(42)
    n = 200
    X = np.random.randn(n, 2).astype(np.float32)
    y = ((X[:, 0] + X[:, 1]) > 0).astype(np.int64)
    return X, y


@pytest.fixture
def multi_class_data():
    """3-class data in 4D."""
    np.random.seed(42)
    n = 300
    X = np.random.randn(n, 4).astype(np.float32)
    y = np.random.randint(0, 3, size=n).astype(np.int64)
    return X, y


@pytest.fixture
def tiny_data():
    """Very small dataset for edge-case testing."""
    X = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=np.float32)
    y = np.array([0, 1, 0, 1], dtype=np.int64)
    return X, y


# -----------------------------------------------------------------------
#  Basic fit / predict
# -----------------------------------------------------------------------

class TestBLSFitPredict:
    def test_fit_returns_self(self, simple_data):
        X, y = simple_data
        model = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=5)
        out = model.fit(X, y)
        assert out is model

    def test_is_fitted_flag(self, simple_data):
        X, y = simple_data
        model = BLS(n_classes=2)
        assert not model.is_fitted
        model.fit(X, y)
        assert model.is_fitted

    def test_predict_shape(self, simple_data):
        X, y = simple_data
        model = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=8)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (X.shape[0],)
        assert preds.dtype == np.int64

    def test_predict_proba_shape_and_range(self, simple_data):
        X, y = simple_data
        model = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=8)
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (X.shape[0], 2)
        assert np.all(proba >= 0) and np.all(proba <= 1)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_high_accuracy_on_linear_separable(self, simple_data):
        X, y = simple_data
        model = BLS(
            feature_times=5,
            enhance_times=5,
            n_classes=2,
            feature_size=16,
            reg=0.001,
        )
        model.fit(X, y)
        acc = np.mean(model.predict(X) == y)
        assert acc > 0.85, f"Expected > 85% on separable data, got {acc:.1%}"


# -----------------------------------------------------------------------
#  Multi-class
# -----------------------------------------------------------------------

class TestBLSMultiClass:
    def test_multi_class_fit_predict(self, multi_class_data):
        X, y = multi_class_data
        model = BLS(
            feature_times=3, enhance_times=3, n_classes=3, feature_size=16, reg=0.01
        )
        model.fit(X, y)
        preds = model.predict(X)
        assert set(preds).issubset({0, 1, 2})
        assert preds.shape[0] == X.shape[0]

    def test_multi_class_proba_shape(self, multi_class_data):
        X, y = multi_class_data
        model = BLS(feature_times=3, enhance_times=3, n_classes=3, feature_size=10)
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (X.shape[0], 3)


# -----------------------------------------------------------------------
#  Feature size = "auto"
# -----------------------------------------------------------------------

class TestBLSAutoFeatureSize:
    def test_auto_feature_size(self, simple_data):
        X, y = simple_data
        model = BLS(feature_times=2, enhance_times=1, n_classes=2, feature_size="auto")
        model.fit(X, y)
        assert model.feature_size == X.shape[1]

    def test_explicit_feature_size(self, simple_data):
        X, y = simple_data
        model = BLS(feature_times=2, enhance_times=1, n_classes=2, feature_size=20)
        model.fit(X, y)
        assert model.feature_size == 20


# -----------------------------------------------------------------------
#  Reset & re-fit
# -----------------------------------------------------------------------

class TestBLSReset:
    def test_reset_clears_state(self, simple_data):
        X, y = simple_data
        model = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=8)
        model.fit(X, y)
        assert model.is_fitted
        model.reset()
        assert not model.is_fitted
        assert model.W is None
        assert model._mapping_nodes is None

    def test_refit_after_reset(self, simple_data):
        X, y = simple_data
        model = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=8)
        model.fit(X, y)
        acc1 = np.mean(model.predict(X) == y)
        model.fit(X, y)  # triggers reset internally
        acc2 = np.mean(model.predict(X) == y)
        assert acc1 >= 0 and acc2 >= 0  # both should work


# -----------------------------------------------------------------------
#  Incremental learning
# -----------------------------------------------------------------------

class TestBLSIncremental:
    def test_add_enhancement_nodes(self, simple_data):
        X, y = simple_data
        model = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=8)
        model.fit(X, y)

        initial_groups = len(model.enhance_generator.Wlist)
        model.add_enhancement_nodes(X, y, num_nodes=5)
        updated_groups = len(model.enhance_generator.Wlist)
        assert updated_groups == initial_groups + 1  # one new group

    def test_add_zero_nodes_noop(self, simple_data):
        X, y = simple_data
        model = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=8)
        model.fit(X, y)
        n_before = len(model.enhance_generator.Wlist)
        model.add_enhancement_nodes(X, y, num_nodes=0)
        n_after = len(model.enhance_generator.Wlist)
        assert n_before == n_after

    def test_add_nodes_must_be_fitted(self, simple_data):
        X, y = simple_data
        model = BLS(n_classes=2)
        with pytest.raises(RuntimeError, match="not fitted"):
            model.add_enhancement_nodes(X, y, num_nodes=3)

    def test_add_too_many_nodes_raises(self, tiny_data):
        X, y = tiny_data
        model = BLS(feature_times=1, enhance_times=1, n_classes=2, feature_size=2)
        model.fit(X, y)
        with pytest.raises(ValueError, match="num_nodes must not exceed"):
            model.add_enhancement_nodes(X, y, num_nodes=10)


# -----------------------------------------------------------------------
#  Error handling
# -----------------------------------------------------------------------

class TestBLSErrors:
    def test_predict_before_fit(self):
        model = BLS(n_classes=2)
        X = np.random.randn(10, 5).astype(np.float32)
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(X)

    def test_predict_proba_before_fit(self):
        model = BLS(n_classes=2)
        X = np.random.randn(10, 5).astype(np.float32)
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict_proba(X)

    def test_onehot_wrong_shape(self, simple_data):
        X, _ = simple_data
        model = BLS(n_classes=2)
        # 3-class one-hot for a 2-class model → argmax gives label 2 → IndexError
        bad_y = np.eye(3, dtype=np.float32)[
            np.random.randint(0, 3, size=X.shape[0])
        ]
        with pytest.raises((ValueError, IndexError)):
            model.fit(X, bad_y)


# -----------------------------------------------------------------------
#  Regularization & solver
# -----------------------------------------------------------------------

class TestBLSSolver:
    def test_regularization_effect(self, simple_data):
        X, y = simple_data
        # High reg → large W norm penalty
        np.random.seed(42)
        m_high = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=10, reg=1e3)
        m_high.fit(X, y)

        np.random.seed(42)
        m_low = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=10, reg=1e-6)
        m_low.fit(X, y)

        assert np.linalg.norm(m_high.W) < np.linalg.norm(m_low.W)

    def test_solution_is_deterministic(self, simple_data):
        X, y = simple_data
        np.random.seed(123)
        m1 = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=8)
        m1.fit(X, y)
        w1 = m1.W.copy()

        np.random.seed(123)
        m2 = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=8)
        m2.fit(X, y)

        np.testing.assert_allclose(w1, m2.W)


# -----------------------------------------------------------------------
#  Sparse mode
# -----------------------------------------------------------------------

class TestBLSSparse:
    def test_sparse_mode(self, simple_data):
        X, y = simple_data
        model = BLS(
            feature_times=2, enhance_times=2, n_classes=2, feature_size=8,
            use_sparse=True,
        )
        model.fit(X, y)
        assert model.mapping_generator.spW is not None
        proba = model.predict_proba(X)
        assert proba.shape == (X.shape[0], 2)


# -----------------------------------------------------------------------
#  Edge cases
# -----------------------------------------------------------------------

class TestBLSEdgeCases:
    def test_data_unchanged_by_predict(self, simple_data):
        X, y = simple_data
        model = BLS(feature_times=2, enhance_times=2, n_classes=2, feature_size=8)
        model.fit(X, y)
        X_copy = X.copy()
        _ = model.predict(X)
        np.testing.assert_array_equal(X, X_copy)

    def test_single_sample(self):
        X = np.random.randn(1, 5).astype(np.float32)
        y = np.array([1], dtype=np.int64)
        # feature_size must be <= n_samples for orthogonalized enhancement
        model = BLS(feature_times=2, enhance_times=1, n_classes=2, feature_size=1)
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (1, 2)


# -----------------------------------------------------------------------
#  Default configuration
# -----------------------------------------------------------------------

class TestBLSDefaults:
    def test_defaults_use_nonlinear_gelu_nodes(self):
        params = BLS().get_params()
        assert params["mapping_function"] == "gelu"
        assert params["enhance_function"] == "gelu"
        assert params["feature_size"] == "auto"
        assert params["reg"] == 10.0

    def test_compare_and_cli_defaults(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parents[1]
        text = (root / "scripts" / "compare.py").read_text()
        assert 'default="gelu"' in text
        assert 'default=1024' in text
        assert 'default=10.0' in text
        cli_text = (root / "src" / "trainer" / "cli.py").read_text()
        assert 'default="gelu"' in cli_text
        assert 'default=1024' in cli_text
        assert 'default=10.0' in cli_text


# -----------------------------------------------------------------------
#  Input preprocessing and label-aware feature branch
# -----------------------------------------------------------------------

class TestBLSFeatureLearning:
    def test_defaults_preserve_plain_bls(self, simple_data):
        X, y = simple_data
        params = BLS().get_params()
        assert params["input_preprocess"] == "none"
        assert params["supervised_features"] == 0
        assert params["supervised_preprocess"] == "center_l2"
        model = BLS(feature_times=2, enhance_times=2, n_classes=2,
                    feature_size=8).fit(X, y)
        assert model.label_aware_W1_ is None
        assert model._input_mean_ is None
        assert model.feature_dim_ == 2 * 8 + 2 * 8

    def test_input_preprocess_center_l2(self, simple_data):
        X, y = simple_data
        model = BLS(
            feature_times=2, enhance_times=2, n_classes=2, feature_size=8,
            input_preprocess="center_l2", random_state=0,
        ).fit(X, y)
        assert model._input_mean_ is not None
        np.testing.assert_allclose(
            model._input_mean_, X.mean(axis=0), rtol=1e-5, atol=1e-5
        )
        proba = model.predict_proba(X)
        assert proba.shape == (X.shape[0], 2)
        assert np.all(np.isfinite(proba))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_supervised_features_alignment_and_increment(self, simple_data):
        X, y = simple_data
        model = BLS(
            feature_times=2, enhance_times=2, n_classes=2, feature_size=8,
            input_preprocess="center_l2", supervised_features=8,
            supervised_epochs=2, supervised_batch_size=32,
            random_state=0,
        ).fit(X, y)
        base_dim = 2 * 8 + 2 * 8
        assert model.feature_dim_ == base_dim + 8
        assert model.label_aware_W1_.shape == (X.shape[1], 8)
        assert model.W.shape[0] == base_dim + 8

        F = model.transform(X)
        hidden = model._transform_label_aware_features(X)
        np.testing.assert_allclose(F[:, :8], hidden, atol=0.0, rtol=0.0)
        assert F.shape[1] == model.W.shape[0]

        model.add_enhancement_nodes(X, y, num_nodes=4)
        F2 = model.transform(X)
        assert F2.shape[1] == model.W.shape[0]
        np.testing.assert_allclose(F2[:, :8], hidden, atol=0.0, rtol=0.0)
        assert model._A_for_incremental.shape[1] == model.W.shape[0]
        assert model.predict(X).shape == (X.shape[0],)

    def test_reset_clears_feature_learning_state(self, simple_data):
        X, y = simple_data
        model = BLS(
            feature_times=2, enhance_times=2, n_classes=2, feature_size=8,
            input_preprocess="center", supervised_features=4,
            supervised_epochs=1, supervised_batch_size=32,
            random_state=0,
        ).fit(X, y)
        assert model.label_aware_W1_ is not None
        assert model._input_mean_ is not None
        model.reset()
        assert model.label_aware_W1_ is None
        assert model._input_mean_ is None
        assert model._supervised_input_mean_ is None
        assert model.label_aware_dim_ == 0
        assert not model.is_fitted

    def test_invalid_feature_learning_params(self, simple_data):
        X, y = simple_data
        with pytest.raises(ValueError):
            BLS(
                feature_times=2, enhance_times=2, n_classes=2,
                feature_size=8, input_preprocess="zca",
            ).fit(X, y)
        with pytest.raises(ValueError):
            BLS(
                feature_times=2, enhance_times=2, n_classes=2,
                feature_size=8, supervised_features=-1,
            ).fit(X, y)
        with pytest.raises(ValueError):
            BLS(
                feature_times=2, enhance_times=2, n_classes=2,
                feature_size=8, supervised_features=4,
                supervised_epochs=0,
            ).fit(X, y)
        with pytest.raises(ValueError):
            BLS(
                feature_times=2, enhance_times=2, n_classes=2,
                feature_size=8, supervised_features=4,
                supervised_preprocess="bad",
            ).fit(X, y)

    def test_clone_and_pickle_preserve_feature_learning(self, simple_data):
        import pickle
        from sklearn.base import clone

        X, y = simple_data
        model = BLS(
            feature_times=2, enhance_times=2, n_classes=2, feature_size=8,
            input_preprocess="center_l2", supervised_features=8,
            supervised_epochs=2, supervised_batch_size=32,
            random_state=0,
        ).fit(X, y)
        proba = model.predict_proba(X)

        cloned = clone(model)
        assert cloned.supervised_features == 8
        assert cloned.input_preprocess == "center_l2"
        assert cloned.supervised_preprocess == "center_l2"

        loaded = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(loaded.predict_proba(X), proba, atol=1e-6)
        assert loaded.feature_dim_ == model.feature_dim_
        assert loaded.label_aware_W1_.shape == model.label_aware_W1_.shape


class TestBLSNodeLearning:
    def _kwargs(self, **overrides):
        kwargs = dict(
            feature_times=2,
            enhance_times=2,
            n_classes=2,
            feature_size=8,
            reg=0.1,
            random_state=0,
            learnable_nodes=True,
            node_learning_epochs=2,
            node_learning_batch_size=32,
            node_learning_learning_rate=1e-3,
            node_learning_weight_decay=1e-5,
        )
        kwargs.update(overrides)
        return kwargs

    def test_defaults_keep_nodes_fixed(self, simple_data):
        X, y = simple_data
        params = BLS().get_params()
        assert params["node_mode"] == "fix"
        assert params["learnable_nodes"] is False
        assert params["node_learning_epochs"] == 10
        assert params["node_learning_batch_size"] == 256
        assert params["node_learning_learning_rate"] == 1e-3
        assert params["node_learning_weight_decay"] == 1e-5

    def test_node_weights_are_learned(self, simple_data):
        X, y = simple_data
        model = BLS(**self._kwargs()).fit(X, y)
        fixed = BLS(**self._kwargs(learnable_nodes=False)).fit(X, y)
        assert model.is_fitted
        assert model.predict(X).shape == (X.shape[0],)
        assert model.transform(X).shape == (X.shape[0], model.W.shape[0])
        assert not np.allclose(
            np.hstack(model.mapping_generator.Wlist),
            np.hstack(fixed.mapping_generator.Wlist),
        )
        assert not np.allclose(
            np.hstack(model.enhance_generator.Wlist),
            np.hstack(fixed.enhance_generator.Wlist),
        )

    def test_learnable_nodes_incremental(self, simple_data):
        X, y = simple_data
        model = BLS(**self._kwargs()).fit(X, y)
        old_dim = model.feature_dim_
        model.add_enhancement_nodes(X, y, num_nodes=4)
        assert model.feature_dim_ == old_dim + 4
        assert model.transform(X).shape[1] == model.W.shape[0]
        assert model.predict_proba(X).shape == (X.shape[0], 2)

    def test_learnable_nodes_validation(self, simple_data):
        X, y = simple_data
        with pytest.raises(ValueError):
            BLS(**self._kwargs(learnable_nodes="yes")).fit(X, y)
        with pytest.raises(ValueError):
            BLS(**self._kwargs(node_learning_epochs=0)).fit(X, y)
        with pytest.raises(ValueError):
            BLS(**self._kwargs(node_learning_batch_size=0)).fit(X, y)
        with pytest.raises(ValueError):
            BLS(**self._kwargs(node_learning_learning_rate=0.0)).fit(X, y)
        with pytest.raises(ValueError):
            BLS(**self._kwargs(node_learning_weight_decay=-1.0)).fit(X, y)
        with pytest.raises(ValueError):
            BLS(**self._kwargs(mapping_function="mish")).fit(X, y)

    def test_learnable_nodes_clone_and_pickle(self, simple_data):
        import pickle
        from sklearn.base import clone

        X, y = simple_data
        model = BLS(**self._kwargs()).fit(X, y)
        proba = model.predict_proba(X)

        cloned = clone(model)
        assert cloned.learnable_nodes is True
        assert cloned.node_learning_epochs == 2

        loaded = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(loaded.predict_proba(X), proba, atol=1e-6)
        np.testing.assert_allclose(
            np.hstack(loaded.mapping_generator.Wlist),
            np.hstack(model.mapping_generator.Wlist),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            np.hstack(loaded.enhance_generator.Wlist),
            np.hstack(model.enhance_generator.Wlist),
            atol=1e-6,
        )

    def test_node_mode_api_and_precedence(self, simple_data):
        X, y = simple_data
        base = dict(
            feature_times=2, enhance_times=2, n_classes=2, feature_size=8,
            reg=0.1, random_state=0, node_learning_epochs=1,
            node_learning_batch_size=32,
        )
        learn = BLS(**base, node_mode="learn").fit(X, y)
        alias = BLS(**base, learnable_nodes=True).fit(X, y)
        learn_wins = BLS(
            **base, node_mode="learn", learnable_nodes=False
        ).fit(X, y)
        fixed = BLS(**base, node_mode="fix").fit(X, y)
        assert learn.is_fitted
        np.testing.assert_allclose(
            learn.predict_proba(X), learn_wins.predict_proba(X), atol=1e-6
        )
        assert not np.allclose(
            np.hstack(learn.mapping_generator.Wlist),
            np.hstack(fixed.mapping_generator.Wlist),
        )
        assert alias._resolve_node_mode() == "learn"
        assert fixed._resolve_node_mode() == "fix"

    def test_node_mode_invalid(self, simple_data):
        X, y = simple_data
        for bad in ("auto", "fixed", 1, None):
            with pytest.raises(ValueError):
                BLS(
                    feature_times=2, enhance_times=2, n_classes=2,
                    feature_size=8, node_mode=bad,
                ).fit(X, y)
        with pytest.raises(ValueError):
            BLS(
                feature_times=2, enhance_times=2, n_classes=2,
                feature_size=8, learnable_nodes="yes",
            ).fit(X, y)

    def test_node_mode_learn_with_sparse(self, simple_data):
        X, y = simple_data
        model = BLS(
            feature_times=2, enhance_times=2, n_classes=2, feature_size=8,
            use_sparse=True, node_mode="learn", node_learning_epochs=1,
            node_learning_batch_size=32, random_state=0, reg=0.1,
        ).fit(X, y)
        assert model.mapping_generator.sparse_weights is not None
        assert model.predict(X).shape == (X.shape[0],)
        assert model.predict_proba(X).shape == (X.shape[0], 2)


class TestBLSInputRepresentation:
    def test_default_representation_is_plain_bls(self, multi_class_data):
        X, y = multi_class_data
        base = BLS(
            feature_times=2, enhance_times=2, n_classes=3, feature_size=8,
            reg=0.1, random_state=0,
        ).fit(X, y)
        explicit = BLS(
            feature_times=2, enhance_times=2, n_classes=3, feature_size=8,
            reg=0.1, random_state=0, input_representation="none",
        ).fit(X, y)
        np.testing.assert_allclose(
            base.predict_proba(X), explicit.predict_proba(X), atol=1e-7
        )
        assert base._input_repr_state_ is None

    def test_fisher_residual_fit_predict(self, multi_class_data):
        X, y = multi_class_data
        model = BLS(
            feature_times=2, enhance_times=2, n_classes=3, feature_size=8,
            reg=0.1, random_state=0,
            input_representation="fisher_residual_pca",
            residual_components=3, residual_energy_ratio=0.1,
        ).fit(X, y)
        state = model._input_repr_state_
        assert state["fisher_dim"] == 2
        # d=4 with a 2-dim discriminative subspace leaves 2 residual dims.
        assert state["residual_dim"] == 2
        X_rep = model._apply_input_preprocess(X)
        assert X_rep.shape == (X.shape[0], 4)
        # Discriminative block has unit per-column std on the training set.
        np.testing.assert_allclose(
            X_rep[:, :2].std(axis=0), np.ones(2), atol=1e-4
        )
        proba = model.predict_proba(X)
        assert proba.shape == (X.shape[0], 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
        preds = model.predict(X)
        assert preds.shape == (X.shape[0],)
        assert set(preds).issubset({0, 1, 2})

    def test_fisher_residual_zero_residual(self, multi_class_data):
        X, y = multi_class_data
        model = BLS(
            feature_times=2, enhance_times=2, n_classes=3, feature_size=8,
            reg=0.1, random_state=0,
            input_representation="fisher_residual_pca",
            residual_components=0,
        ).fit(X, y)
        assert model._input_repr_state_["residual_dim"] == 0
        assert model._apply_input_preprocess(X).shape == (X.shape[0], 2)
        assert model.predict(X).shape == (X.shape[0],)

    def test_fisher_residual_incremental_and_refit(self, multi_class_data):
        X, y = multi_class_data
        model = BLS(
            feature_times=2, enhance_times=2, n_classes=3, feature_size=8,
            reg=0.1, random_state=0,
            input_representation="fisher_residual_pca",
            residual_components=3,
        ).fit(X, y)
        dim_before = model.feature_dim_
        proba_initial = model.predict_proba(X)
        model.add_enhancement_nodes(X, y, num_nodes=4)
        assert model.feature_dim_ == dim_before + 4
        assert model.predict_proba(X).shape == (X.shape[0], 3)
        model.fit(X, y)
        assert model.feature_dim_ == dim_before
        np.testing.assert_allclose(
            model.predict_proba(X), proba_initial, atol=1e-6
        )
        model.reset()
        assert model._input_repr_state_ is None

    def test_fisher_residual_serialization(self, multi_class_data):
        import os
        import tempfile
        from src.utils.serialization import load_model, store_model

        X, y = multi_class_data
        model = BLS(
            feature_times=2, enhance_times=2, n_classes=3, feature_size=8,
            reg=0.1, random_state=0,
            input_representation="fisher_residual_pca",
            residual_components=3,
        ).fit(X, y)
        proba = model.predict_proba(X)
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            path = tmp.name
        try:
            store_model(model, path)
            loaded = load_model(BLS, path)
            np.testing.assert_allclose(
                loaded.predict_proba(X), proba, atol=1e-6
            )
            assert loaded._input_repr_state_["fisher_dim"] == 2
        finally:
            os.unlink(path)

    def test_fisher_residual_validation_errors(self, multi_class_data):
        X, y = multi_class_data
        common = dict(
            feature_times=2, enhance_times=2, n_classes=3, feature_size=8,
        )
        with pytest.raises(ValueError):
            BLS(**common, input_representation="bogus").fit(X, y)
        with pytest.raises(ValueError):
            BLS(
                **common, input_representation="fisher_residual_pca",
                fisher_reg=-1.0,
            ).fit(X, y)
        for bad_k in (-1, 1.5, True):
            with pytest.raises(ValueError):
                BLS(
                    **common, input_representation="fisher_residual_pca",
                    residual_components=bad_k,
                ).fit(X, y)
        for bad_f in (-0.1, 1.0, 1.5, float("nan")):
            with pytest.raises(ValueError):
                BLS(
                    **common, input_representation="fisher_residual_pca",
                    residual_energy_ratio=bad_f,
                ).fit(X, y)
        with pytest.raises(ValueError):
            BLS(
                **common, input_representation="fisher_residual_pca",
            ).fit(X, np.zeros(X.shape[0], dtype=np.int64))

    def test_fisher_residual_with_attnmapbls(self, multi_class_data):
        from src.model.attnmapbls import AttnMapBLS

        X, y = multi_class_data
        model = AttnMapBLS(
            feature_times=2, enhance_times=2, n_classes=3, feature_size=8,
            reg=0.1, random_state=0,
            attention_stages="none",
            input_representation="fisher_residual_pca",
            residual_components=3,
        ).fit(X, y)
        assert model._input_repr_state_["fisher_dim"] == 2
        assert model.predict_proba(X).shape == (X.shape[0], 3)

    def test_fisher_residual_inherited_by_variants(self, multi_class_data):
        from sklearn.base import clone

        from src.model.attnbls import AttnBLS
        from src.model.attnmapbls import AttnMapBLS
        from src.model.trbls import TRBLS

        X, y = multi_class_data
        common = dict(
            feature_times=2, enhance_times=2, n_classes=3, feature_size=8,
            reg=0.1, random_state=0,
            input_representation="fisher_residual_pca",
            fisher_reg=0.01, residual_components=3,
            residual_energy_ratio=0.1,
        )
        variants = [
            (AttnBLS, dict(attention_stages="none")),
            (AttnMapBLS, dict(attention_stages="none")),
            (TRBLS, dict(transductive_rounds=0)),
        ]
        for cls, extra in variants:
            model = cls(**common, **extra)
            params = model.get_params()
            assert params["input_representation"] == "fisher_residual_pca"
            assert params["residual_components"] == 3
            cloned = clone(model)
            assert cloned.get_params()["fisher_reg"] == 0.01
            cloned.fit(X, y)
            assert cloned._input_repr_state_["fisher_dim"] == 2
            assert cloned.predict_proba(X).shape == (X.shape[0], 3)
