"""Extreme learning machine (ELM) baseline for the BLS comparison suite.

ELM uses one layer of randomly initialized hidden nodes followed by a
closed-form ridge readout.  The estimator follows the reference
``DS-PCRBN/src/classifier/elm.py`` design (random uniform input weights,
optional QR orthogonalization, optional class-frequency weighting for
imbalanced training sets), but uses this repository's shared activation,
target-validation and ridge-solver utilities so ELM is evaluated under the
same numerical conventions as BLS.
"""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_array

from .node_generator import DEFAULT_DTYPE, get_activation
from .solvers import softmax, solve_ridge


class ELM(BaseEstimator):
    """Single-hidden-layer extreme learning machine classifier.

    Parameters
    ----------
    n_hidden : int, default=1024
        Number of random hidden nodes.
    n_classes : int, default=10
        Number of classes.
    activation : str, default='relu'
        Hidden activation name (same registry as :class:`NodeGenerator`).
    reg : float, default=0.01
        Ridge regularization strength for the closed-form output solve.
    random_state : int, RandomState or None, default=None
        Seed/state used for random hidden weights and biases.
    orthogonalize : bool, default=False
        If True and ``n_features >= n_hidden``, orthonormalize the random
        input weight columns with reduced QR before computing hidden features.
    cls_num_list : sequence of int, optional
        Per-class training sample counts.  When supplied, class weights are
        computed as ``E_max / count**class_weight_beta`` following the
        reference ELM implementation for class-imbalanced comparisons.
    class_weight_beta : float, default=0.5
        Exponent used by the optional class-frequency weights.

    Attributes
    ----------
    W_ : ndarray of shape (n_features, n_hidden)
        Random input weights.
    b_ : ndarray of shape (n_hidden,)
        Random hidden biases.
    beta_ : ndarray of shape (n_hidden, n_classes)
        Closed-form ridge readout weights.
    feature_dim_ : int
        Number of hidden features (``n_hidden``).
    """

    def __init__(
        self,
        n_hidden=1024,
        n_classes=10,
        activation="relu",
        reg=0.01,
        random_state=None,
        orthogonalize=False,
        cls_num_list=None,
        class_weight_beta=0.5,
    ):
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.activation = activation
        self.reg = reg
        self.random_state = random_state
        self.orthogonalize = orthogonalize
        self.cls_num_list = cls_num_list
        self.class_weight_beta = class_weight_beta

    # ------------------------------------------------------------------
    #  Validation helpers
    # ------------------------------------------------------------------

    def _validate_hyperparameters(self):
        if isinstance(self.n_hidden, (bool, np.bool_)):
            raise ValueError("n_hidden must be a positive integer.")
        try:
            n_hidden = int(self.n_hidden)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("n_hidden must be a positive integer.") from exc
        if n_hidden != self.n_hidden or n_hidden <= 0:
            raise ValueError("n_hidden must be a positive integer.")
        if int(self.n_classes) < 2:
            raise ValueError("n_classes must be at least 2.")
        if not np.isfinite(self.reg) or self.reg < 0.0:
            raise ValueError("reg must be non-negative and finite.")
        if not np.isfinite(self.class_weight_beta) or self.class_weight_beta < 0:
            raise ValueError("class_weight_beta must be non-negative and finite.")
        # Fail fast on an unknown activation name.
        activation = get_activation(self.activation)
        return n_hidden, activation

    @staticmethod
    def _prepare_targets(y, n_classes):
        y_arr = np.asarray(y)
        if y_arr.ndim == 1:
            y_idx = y_arr.astype(np.int64, copy=False)
            if y_idx.size and (
                y_idx.min() < 0 or y_idx.max() >= n_classes
            ):
                raise ValueError(
                    "y labels must be in [0, n_classes-1] for n_classes=%d."
                    % n_classes
                )
            return y_idx
        if y_arr.ndim == 2:
            if y_arr.shape[1] != n_classes:
                raise ValueError(
                    "2-D y must have %d columns, got shape %s."
                    % (n_classes, y_arr.shape)
                )
            return y_arr.argmax(axis=1).astype(np.int64, copy=False)
        raise ValueError("y must be 1-D labels or 2-D one-hot targets.")

    def _class_weights(self, y_idx):
        if self.cls_num_list is None:
            return None
        counts = np.asarray(self.cls_num_list, dtype=np.float64)
        if counts.ndim != 1 or counts.shape[0] != int(self.n_classes):
            raise ValueError(
                "cls_num_list must have shape (%d,), got %s."
                % (int(self.n_classes), counts.shape)
            )
        if not np.all(np.isfinite(counts)) or np.any(counts <= 0.0):
            raise ValueError("cls_num_list must contain positive counts.")
        weights = 1.0 / np.power(counts, float(self.class_weight_beta))
        weights *= float(self.n_classes) / float(weights.sum())
        return weights[y_idx]

    @staticmethod
    def _prepare_sample_weight(sample_weight, n_samples):
        if sample_weight is None:
            return None
        weights = np.asarray(sample_weight, dtype=np.float64)
        if weights.ndim != 1 or weights.shape[0] != n_samples:
            raise ValueError(
                "sample_weight must have shape (%d,), got %s."
                % (n_samples, weights.shape)
            )
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("sample_weight must be finite and non-negative.")
        if weights.sum() <= 0.0:
            raise ValueError("sample_weight must have a positive sum.")
        return weights

    # ------------------------------------------------------------------
    #  Public estimator API
    # ------------------------------------------------------------------

    @property
    def is_fitted(self):
        return getattr(self, "W_", None) is not None

    def reset(self):
        """Clear learned parameters."""
        self.W_ = None
        self.b_ = None
        self.beta_ = None
        self.n_features_in_ = None
        self.n_classes_ = None
        self.feature_dim_ = None
        return self

    def _check_input(self, X):
        X = check_array(X, dtype=DEFAULT_DTYPE, ensure_2d=True, copy=False)
        if self.is_fitted and X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has %d features, but ELM was fitted with %d features."
                % (X.shape[1], self.n_features_in_)
            )
        return X

    def transform(self, X):
        """Return the random hidden-layer representation."""
        if not self.is_fitted:
            raise RuntimeError("ELM is not fitted yet. Call fit() first.")
        X = self._check_input(X)
        activation = get_activation(self.activation)
        hidden = activation(X @ self.W_ + self.b_)
        return hidden.astype(DEFAULT_DTYPE, copy=False)

    def fit(self, X, y, sample_weight=None):
        """Fit random hidden weights and solve the ridge readout in closed form."""
        self.reset()
        n_hidden, activation = self._validate_hyperparameters()
        X = check_array(X, dtype=DEFAULT_DTYPE, ensure_2d=True, copy=False)
        n_samples, n_features = X.shape
        if n_samples == 0:
            raise ValueError("Cannot fit ELM on an empty dataset.")
        n_classes = int(self.n_classes)
        y_idx = self._prepare_targets(y, n_classes)
        if y_idx.shape[0] != n_samples:
            raise ValueError(
                "X has %d samples but y has %d." % (n_samples, y_idx.shape[0])
            )
        sample_weights = self._prepare_sample_weight(sample_weight, n_samples)
        class_weights = self._class_weights(y_idx)

        rng = check_random_state(self.random_state)
        W = rng.uniform(
            -1.0, 1.0, size=(n_features, n_hidden)
        ).astype(DEFAULT_DTYPE, copy=False)
        b = rng.uniform(
            -0.5, 0.5, size=n_hidden
        ).astype(DEFAULT_DTYPE, copy=False)
        if self.orthogonalize and n_features >= n_hidden:
            Q, _ = np.linalg.qr(W, mode="reduced")
            W = Q.astype(DEFAULT_DTYPE, copy=False)

        hidden = activation(X @ W + b).astype(DEFAULT_DTYPE, copy=False)
        targets = np.zeros((n_samples, n_classes), dtype=DEFAULT_DTYPE)
        targets[np.arange(n_samples), y_idx] = 1.0

        weights = None
        if sample_weights is not None:
            weights = sample_weights.copy()
        if class_weights is not None:
            weights = class_weights if weights is None else weights * class_weights
        if weights is not None:
            scale = np.sqrt(weights).astype(DEFAULT_DTYPE)
            hidden_fit = hidden * scale[:, None]
            targets_fit = targets * scale[:, None]
        else:
            hidden_fit = hidden
            targets_fit = targets

        beta = solve_ridge(hidden_fit, targets_fit, float(self.reg))
        beta = np.asarray(beta, dtype=DEFAULT_DTYPE)

        self.W_ = W
        self.b_ = b
        self.beta_ = beta
        self.n_features_in_ = n_features
        self.n_classes_ = n_classes
        self.feature_dim_ = n_hidden
        return self

    def decision_function(self, X):
        """Return raw readout scores for each class."""
        if not self.is_fitted:
            raise RuntimeError("ELM is not fitted yet. Call fit() first.")
        hidden = self.transform(X)
        logits = hidden @ self.beta_
        if logits.ndim == 1:
            logits = logits[:, None]
        return logits.astype(DEFAULT_DTYPE, copy=False)

    def predict_proba(self, X):
        """Return class probabilities via softmax of readout scores."""
        return softmax(self.decision_function(X), axis=1).astype(
            DEFAULT_DTYPE, copy=False
        )

    def predict(self, X):
        """Return predicted class labels."""
        return self.decision_function(X).argmax(axis=1)

    def score(self, X, y):
        """Return classification accuracy."""
        y = np.asarray(y)
        if y.ndim == 2:
            y = y.argmax(axis=1)
        return float((self.predict(X) == y).mean())

    def fit_transform(self, X, y, sample_weight=None):
        return self.fit(X, y, sample_weight=sample_weight).transform(X)
