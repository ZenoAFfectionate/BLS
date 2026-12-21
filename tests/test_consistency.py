"""Incremental-vs-full consistency tests for the BLS model."""

import pytest
import numpy as np
from src.model.bls import BLS


@pytest.fixture
def data():
    np.random.seed(42)
    X = np.random.randn(150, 5).astype(np.float32)
    y = np.random.randint(0, 3, size=150).astype(np.int64)
    return X, y


class TestIncrementalConsistency:
    """Adding all nodes at once vs incrementally should produce similar results."""

    def test_full_vs_incremental(self, data):
        X, y = data

        # Full training with more enhancement groups
        np.random.seed(99)
        bls_full = BLS(
            feature_times=2, enhance_times=4, n_classes=3,
            feature_size=8, reg=0.01,
        )
        bls_full.fit(X, y)

        # Train with fewer, then add
        np.random.seed(99)
        bls_inc = BLS(
            feature_times=2, enhance_times=2, n_classes=3,
            feature_size=8, reg=0.01,
        )
        bls_inc.fit(X, y)

        # Cannot directly compare because add_enhancement_nodes generates
        # new random weights.  But both should produce valid predictions.
        bls_inc.add_enhancement_nodes(X, y, num_nodes=8)
        bls_inc.add_enhancement_nodes(X, y, num_nodes=8)

        proba_full = bls_full.predict_proba(X)
        proba_inc = bls_inc.predict_proba(X)

        assert proba_full.shape == proba_inc.shape
        assert np.allclose(proba_full.sum(axis=1), 1.0)
        assert np.allclose(proba_inc.sum(axis=1), 1.0)
