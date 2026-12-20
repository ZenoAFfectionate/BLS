"""Feed-forward neural network baseline trained iteratively on frozen features.

Unlike BLS/ELM readouts, which are obtained by a closed-form ridge solve, this
baseline trains a multi-layer fully-connected network with mini-batch AdamW.
The public API mirrors the project estimators (``fit``, ``predict``,
``predict_proba``, ``decision_function``, ``reset`` and sklearn-style
``get_params``), so it can be evaluated with the same trainer and comparison
scripts as the BLS family.  With ``hidden_dims=()`` the model reduces to an
iteratively trained linear probe, matching the linear-FFN convention in the
reference project.

Only NumPy and SciPy are required, which keeps the baseline runnable in the
same lightweight environment as the rest of this repository.
"""

import numpy as np
from scipy.special import erf, expit
from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_array

from .node_generator import DEFAULT_DTYPE
from .solvers import softmax


_SQRT_2 = np.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _activation_forward(name, z):
    """Return output and cached values needed by the backward pass."""
    if name == "relu":
        h = np.maximum(z, 0.0)
    elif name == "leaky_relu":
        h = np.where(z > 0.0, z, 0.01 * z)
    elif name == "tanh":
        h = np.tanh(z)
    elif name == "sigmoid":
        h = expit(z)
    elif name == "gelu":
        h = 0.5 * z * (1.0 + erf(z / _SQRT_2))
    elif name in ("swish", "silu"):
        h = z * expit(z)
    elif name == "linear":
        h = z
    else:
        raise ValueError(
            "Unknown FFN activation %r. Supported: relu, leaky_relu, tanh, "
            "sigmoid, gelu, swish, silu, linear." % (name,)
        )
    return h


def _activation_backward(name, z, h):
    if name == "relu":
        return (z > 0.0).astype(z.dtype, copy=False)
    if name == "leaky_relu":
        return np.where(z > 0.0, 1.0, 0.01).astype(z.dtype, copy=False)
    if name == "tanh":
        return 1.0 - h * h
    if name == "sigmoid":
        return h * (1.0 - h)
    if name == "gelu":
        cdf = 0.5 * (1.0 + erf(z / _SQRT_2))
        pdf_term = z * np.exp(-0.5 * z * z) * _INV_SQRT_2PI
        return cdf + pdf_term
    if name in ("swish", "silu"):
        s = expit(z)
        return s * (1.0 + z * (1.0 - s))
    if name == "linear":
        return np.ones_like(z)
    raise ValueError("Unknown FFN activation %r." % (name,))


class FFN(BaseEstimator):
    """Iteratively trained fully-connected neural network classifier.

    Parameters
    ----------
    hidden_dims : int or sequence of int, default=(256, 256)
        Hidden layer widths.  A single int is treated as one hidden layer;
        an empty sequence trains a linear classifier.
    n_classes : int, default=10
        Number of output classes.
    activation : str, default='relu'
        Hidden activation: ``relu``, ``leaky_relu``, ``tanh``, ``sigmoid``,
        ``gelu``, ``swish``/``silu`` or ``linear``.
    learning_rate : float, default=1e-3
        Peak AdamW step size (cosine-decayed over training).
    epochs : int, default=60
        Number of passes over the training set.
    batch_size : int, default=256
        Mini-batch size.
    weight_decay : float, default=1e-4
        Decoupled (AdamW) weight decay applied to weight matrices.
    dropout : float, default=0.0
        Inverted dropout rate on hidden activations.
    standardize : bool, default=True
        Standardize input features using training-set mean/std.
    random_state : int, RandomState or None, default=None
        Controls initialization, shuffling and dropout.
    verbose : bool, default=False
        Print training loss once per epoch.

    Attributes
    ----------
    weights_ : list of ndarray
        Weight matrices of shape ``(fan_in, fan_out)``.
    biases_ : list of ndarray
        Bias vectors.
    feature_dim_ : int
        Width of the last hidden layer (or input width for a linear model).
    loss_history_ : list of float
        Mean training loss recorded each epoch.
    """

    def __init__(
        self,
        hidden_dims=(256, 256),
        n_classes=10,
        activation="relu",
        learning_rate=1e-3,
        epochs=60,
        batch_size=256,
        weight_decay=1e-4,
        dropout=0.0,
        standardize=True,
        random_state=None,
        verbose=False,
    ):
        self.hidden_dims = hidden_dims
        self.n_classes = n_classes
        self.activation = activation
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.standardize = standardize
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------
    #  Validation / normalization helpers
    # ------------------------------------------------------------------

    def _parse_hidden_dims(self):
        hidden = self.hidden_dims
        if isinstance(hidden, (int, np.integer)):
            hidden = (int(hidden),)
        else:
            try:
                hidden = tuple(int(v) for v in hidden)
            except TypeError as exc:
                raise ValueError(
                    "hidden_dims must be an int or a sequence of positive ints."
                ) from exc
        if any(v <= 0 for v in hidden):
            raise ValueError("hidden_dims must contain positive integers.")
        return hidden

    def _validate_hyperparameters(self):
        if int(self.n_classes) < 2:
            raise ValueError("n_classes must be at least 2.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite.")
        if int(self.epochs) < 1:
            raise ValueError("epochs must be at least 1.")
        if int(self.batch_size) < 1:
            raise ValueError("batch_size must be at least 1.")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative and finite.")
        if not np.isfinite(self.dropout) or not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must lie in [0, 1).")
        activation = str(self.activation)
        _activation_forward(activation, np.zeros(1, dtype=DEFAULT_DTYPE))
        return activation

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
        return getattr(self, "weights_", None) is not None

    def reset(self):
        """Clear all learned parameters."""
        self.weights_ = None
        self.biases_ = None
        self.n_features_in_ = None
        self.n_classes_ = None
        self.feature_dim_ = None
        self.loss_history_ = []
        self._x_mean = None
        self._x_scale = None
        return self

    def _check_input(self, X):
        X = check_array(X, dtype=DEFAULT_DTYPE, ensure_2d=True, copy=False)
        if self.is_fitted and X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has %d features, but FFN was fitted with %d features."
                % (X.shape[1], self.n_features_in_)
            )
        return X

    def _normalize_inputs(self, X, fit=False):
        if not self.standardize:
            return X
        if fit:
            mean = X.mean(axis=0, dtype=np.float64).astype(DEFAULT_DTYPE)
            scale = X.std(axis=0, dtype=np.float64).astype(DEFAULT_DTYPE)
            scale[scale < 1e-6] = 1.0
            self._x_mean = mean
            self._x_scale = scale
        else:
            mean = self._x_mean
            scale = self._x_scale
        return ((X - mean) / scale).astype(DEFAULT_DTYPE, copy=False)

    def _init_parameters(self, n_features, hidden, activation, rng):
        dims = [int(n_features), *hidden, int(self.n_classes)]
        weights, biases = [], []
        nonlinear = activation not in ("linear",)
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            if nonlinear and activation in ("relu", "leaky_relu", "gelu",
                                            "swish", "silu"):
                std = np.sqrt(2.0 / max(fan_in, 1))
            else:
                std = np.sqrt(2.0 / max(fan_in + fan_out, 1))
            W = rng.normal(
                0.0, std, size=(fan_in, fan_out)
            ).astype(DEFAULT_DTYPE)
            b = np.zeros(fan_out, dtype=DEFAULT_DTYPE)
            weights.append(W)
            biases.append(b)
        return weights, biases

    def fit(self, X, y, sample_weight=None):
        """Train the network with mini-batch AdamW."""
        self.reset()
        activation = self._validate_hyperparameters()
        X = check_array(X, dtype=DEFAULT_DTYPE, ensure_2d=True, copy=False)
        n_samples, n_features = X.shape
        if n_samples == 0:
            raise ValueError("Cannot fit FFN on an empty dataset.")
        y_idx = self._prepare_targets(y, int(self.n_classes))
        if y_idx.shape[0] != n_samples:
            raise ValueError(
                "X has %d samples but y has %d." % (n_samples, y_idx.shape[0])
            )
        weights_in = self._prepare_sample_weight(sample_weight, n_samples)
        hidden = self._parse_hidden_dims()
        rng = check_random_state(self.random_state)

        self.n_features_in_ = n_features
        self.n_classes_ = int(self.n_classes)
        self.feature_dim_ = int(hidden[-1]) if hidden else n_features
        Xn = self._normalize_inputs(X, fit=True)
        weights, biases = self._init_parameters(
            n_features, hidden, activation, rng
        )

        # AdamW moments per parameter.
        m_w = [np.zeros_like(W) for W in weights]
        v_w = [np.zeros_like(W) for W in weights]
        m_b = [np.zeros_like(b) for b in biases]
        v_b = [np.zeros_like(b) for b in biases]

        beta1, beta2 = 0.9, 0.999
        eps = 1e-8
        step = 0
        epochs = int(self.epochs)
        batch_size = min(int(self.batch_size), n_samples)
        lr_base = float(self.learning_rate)
        wd = float(self.weight_decay)
        act = activation
        n_layers = len(weights)
        dropout = float(self.dropout)
        loss_history = []
        dtype = DEFAULT_DTYPE
        n_classes = int(self.n_classes)

        # Scale weights so the weighted mean loss uses unit total weight.
        if weights_in is None:
            w_epoch = None
        else:
            w_epoch = weights_in.astype(np.float64, copy=False)

        for epoch in range(epochs):
            # Cosine decay to 5% of the peak learning rate.
            if epochs > 1:
                cos = 0.5 * (1.0 + np.cos(np.pi * epoch / (epochs - 1)))
                lr = lr_base * (0.05 + 0.95 * cos)
            else:
                lr = lr_base
            order = rng.permutation(n_samples)
            epoch_loss = 0.0
            epoch_weight = 0.0

            for start in range(0, n_samples, batch_size):
                batch_idx = order[start : start + batch_size]
                xb = Xn[batch_idx]
                yb = y_idx[batch_idx]
                if w_epoch is None:
                    wb = None
                else:
                    wb = w_epoch[batch_idx]
                    wb_sum = float(wb.sum())
                    if wb_sum <= 0.0:
                        continue

                # Forward pass with per-layer cache.
                cache = []
                a = xb
                for layer in range(n_layers):
                    a_prev = a
                    z = a_prev @ weights[layer] + biases[layer]
                    if layer == n_layers - 1:
                        cache.append((a_prev, z, None, None))
                        logits = z
                        break
                    h = _activation_forward(act, z)
                    if dropout > 0.0:
                        keep = 1.0 - dropout
                        mask = (rng.random(z.shape) < keep).astype(
                            dtype, copy=False
                        )
                        mask *= dtype(1.0 / keep)
                        a = h * mask
                    else:
                        mask = None
                        a = h
                    cache.append((a_prev, z, h, mask))

                # Stable log-softmax and gradients.
                max_logits = logits.max(axis=1, keepdims=True)
                shifted = logits - max_logits
                exp_logits = np.exp(shifted)
                sum_exp = exp_logits.sum(axis=1, keepdims=True)
                log_probs = shifted - np.log(sum_exp)
                row = np.arange(xb.shape[0])
                losses = -log_probs[row, yb]
                probs = exp_logits / sum_exp
                dscores = probs
                dscores[row, yb] -= 1.0
                if wb is None:
                    batch_loss = float(losses.mean())
                    dscores *= dtype(1.0 / xb.shape[0])
                    weight_total = float(xb.shape[0])
                else:
                    batch_loss = float(np.dot(wb, losses) / wb_sum)
                    dscores *= (wb / wb_sum).astype(dtype)[:, None]
                    weight_total = wb_sum
                epoch_loss += batch_loss * weight_total
                epoch_weight += weight_total

                # Backward pass.
                grads_w = [None] * n_layers
                grads_b = [None] * n_layers
                grad_a = None
                for layer in range(n_layers - 1, -1, -1):
                    a_prev, z, h, mask = cache[layer]
                    if layer == n_layers - 1:
                        grad_z = dscores
                    else:
                        if mask is not None:
                            grad_h = grad_a * mask
                        else:
                            grad_h = grad_a
                        grad_z = grad_h * _activation_backward(act, z, h)
                    grads_w[layer] = a_prev.T @ grad_z
                    grads_b[layer] = grad_z.sum(axis=0)
                    if layer > 0:
                        grad_a = grad_z @ weights[layer].T

                step += 1
                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                for layer in range(n_layers):
                    grad_W = grads_w[layer]
                    grad_b = grads_b[layer]
                    m_w[layer] *= beta1
                    m_w[layer] += (1.0 - beta1) * grad_W
                    v_w[layer] *= beta2
                    v_w[layer] += (1.0 - beta2) * (grad_W * grad_W)
                    m_b[layer] *= beta1
                    m_b[layer] += (1.0 - beta1) * grad_b
                    v_b[layer] *= beta2
                    v_b[layer] += (1.0 - beta2) * (grad_b * grad_b)
                    m_hat = m_w[layer] / bias_correction1
                    v_hat = v_w[layer] / bias_correction2
                    update = m_hat / (np.sqrt(v_hat) + eps)
                    if wd > 0.0:
                        update += wd * weights[layer]
                    weights[layer] -= lr * update
                    m_b_hat = m_b[layer] / bias_correction1
                    v_b_hat = v_b[layer] / bias_correction2
                    biases[layer] -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

            epoch_loss = epoch_loss / max(epoch_weight, 1e-12)
            loss_history.append(epoch_loss)
            if self.verbose:
                print(
                    "FFN epoch %3d/%d loss=%.6f lr=%.6g"
                    % (epoch + 1, epochs, epoch_loss, lr)
                )

        self.weights_ = weights
        self.biases_ = biases
        self.loss_history_ = loss_history
        return self

    def decision_function(self, X):
        """Return raw logits for each class."""
        if not self.is_fitted:
            raise RuntimeError("FFN is not fitted yet. Call fit() first.")
        X = self._check_input(X)
        Xn = self._normalize_inputs(X, fit=False)
        a = Xn
        act = str(self.activation)
        for layer in range(len(self.weights_) - 1):
            z = a @ self.weights_[layer] + self.biases_[layer]
            a = _activation_forward(act, z)
        logits = a @ self.weights_[-1] + self.biases_[-1]
        return logits.astype(DEFAULT_DTYPE, copy=False)

    def predict_proba(self, X):
        """Return class probabilities."""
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

    def transform(self, X):
        """Return the final hidden-layer representation."""
        if not self.is_fitted:
            raise RuntimeError("FFN is not fitted yet. Call fit() first.")
        X = self._check_input(X)
        a = self._normalize_inputs(X, fit=False)
        act = str(self.activation)
        for layer in range(len(self.weights_) - 1):
            z = a @ self.weights_[layer] + self.biases_[layer]
            a = _activation_forward(act, z)
        return a.astype(DEFAULT_DTYPE, copy=False)

    def fit_transform(self, X, y, sample_weight=None):
        return self.fit(X, y, sample_weight=sample_weight).transform(X)
