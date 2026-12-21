"""Random-feature node generators used by Broad Learning System models.

The module provides:

* numerically stable activation functions in :data:`ACTIVATIONS`;
* :class:`NodeGenerator`, which maps inputs to random feature groups with
  optional weight whitening, pre-activation variance normalization and
  group-wise centered output whitening;
* incremental extension of existing feature groups via :meth:`update`.
"""

import warnings

import numpy as np
from scipy.special import erf, expit


DEFAULT_DTYPE = np.float32
# Pre-activation scale for nonlinear random features.  Keeping different
# groups at the same pre-activation standard deviation prevents tanh-family
# and ReLU-family nodes from saturating when an upstream layer has a very
# different feature scale from the raw input.
DEFAULT_PREACTIVATION_STD = 0.7


# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------


def linear(x):
    return np.asarray(x)


def relu(x):
    x = np.asarray(x)
    return np.maximum(x, 0)


def sigmoid(x):
    return expit(x)


def tanh(x):
    return np.tanh(np.asarray(x))


def leaky_relu(x, negative_slope=0.01):
    x = np.asarray(x)
    return np.where(x >= 0, x, negative_slope * x)


def swish(x):
    x = np.asarray(x)
    return x * expit(x)


def mish(x):
    x = np.asarray(x)
    softplus = np.logaddexp(0, x)
    return x * np.tanh(softplus)


def hard_sigmoid(x):
    x = np.asarray(x)
    return np.clip(0.2 * x + 0.5, 0.0, 1.0)


def hard_swish(x):
    x = np.asarray(x)
    return x * hard_sigmoid(x)


def softplus(x):
    return np.logaddexp(0, np.asarray(x))


def softsign(x):
    x = np.asarray(x)
    return x / (1.0 + np.abs(x))


def elu(x, alpha=1.0):
    x = np.asarray(x)
    # Clipping only inside the negative branch avoids overflow for large x.
    return np.where(x > 0, x, alpha * np.expm1(np.minimum(x, 0)))


def gelu(x):
    x = np.asarray(x)
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


ACTIVATIONS = {
    "linear": linear,
    "relu": relu,
    "sigmoid": sigmoid,
    "tanh": tanh,
    "leaky_relu": leaky_relu,
    "swish": swish,
    "mish": mish,
    "hard_sigmoid": hard_sigmoid,
    "hard_swish": hard_swish,
    "softplus": softplus,
    "softsign": softsign,
    "elu": elu,
    "gelu": gelu,
}


def get_activation(name):
    """Return the activation callable registered under ``name``."""
    if not isinstance(name, str):
        raise ValueError(
            "Activation name must be a string, got %r." % (name,)
        )
    try:
        return ACTIVATIONS[name]
    except KeyError as exc:
        raise ValueError(
            "Unknown activation %r. Available activations: %s."
            % (name, sorted(ACTIVATIONS))
        ) from exc


def register_activation(name, fn, *, override=False):
    """Register a custom activation function usable by :class:`NodeGenerator`."""
    if not isinstance(name, str) or not name:
        raise ValueError("Activation name must be a non-empty string.")
    if not callable(fn):
        raise TypeError("Activation function must be callable.")
    if name in ACTIVATIONS and not override:
        raise ValueError(
            "Activation %r is already registered; pass override=True to replace it."
            % (name,)
        )
    ACTIVATIONS[name] = fn
    return fn


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("%s must be a positive integer, got %r." % (name, value))
    try:
        ivalue = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "%s must be a positive integer, got %r." % (name, value)
        ) from exc
    if ivalue != value or ivalue <= 0:
        raise ValueError(
            "%s must be a positive integer, got %r." % (name, value)
        )
    return ivalue


def _as_2d_array(data, name="data"):
    array = np.asarray(data)
    if array.ndim != 2:
        raise ValueError(
            "%s must be a 2-D array, got shape %s." % (name, array.shape)
        )
    return array


def _working_dtype(array):
    if np.issubdtype(array.dtype, np.floating):
        return array.dtype
    return DEFAULT_DTYPE


def _resolve_uniform(rng):
    if rng is None:
        return np.random.uniform
    if hasattr(rng, "uniform"):
        return rng.uniform
    if isinstance(rng, (int, np.integer)):
        return np.random.RandomState(int(rng)).uniform
    raise TypeError(
        "rng must be None, a random state/generator with .uniform(), or an integer seed."
    )


class NodeGenerator:
    """Generate random hidden feature groups and transform new data.

    Parameters
    ----------
    activation : str
        Name of an activation registered in :data:`ACTIVATIONS`.
    whiten : bool
        Orthogonalize each random weight matrix (whitening) when possible.
    orthogonalize_output : bool
        Center and ZCA-whiten each generated feature group using its training
        statistics (legacy option name kept for API compatibility). This
        requires ``n_samples >= feature_size`` for every group.

    Attributes
    ----------
    Wlist : list of ndarray
        Legacy alias for :attr:`weights`; weight matrix per feature group.
    blist : list of ndarray
        Legacy alias for :attr:`biases`; bias vector per feature group.
    output_transform_list : list of ndarray
        Legacy alias for :attr:`output_transforms`.
    spW : ndarray or None
        Legacy alias for :attr:`sparse_weights`; optional direct projected
        weight matrix used as a sparse shortcut in :meth:`transform`.
    """

    def __init__(
        self,
        activation="relu",
        whiten=False,
        orthogonalize_output=False,
        preactivation_std=DEFAULT_PREACTIVATION_STD,
    ):
        self.activation = activation
        self.whiten = bool(whiten)
        self.orthogonalize_output = bool(orthogonalize_output)
        if preactivation_std is not None:
            target = float(preactivation_std)
            if not np.isfinite(target) or target <= 0.0:
                raise ValueError(
                    "preactivation_std must be a positive finite number or None."
                )
            self.preactivation_std = target
        else:
            self.preactivation_std = None
        self._weights = []
        self._biases = []
        self._output_transforms = []
        self._output_means = []
        self._sparse_weights = None

    # -- Modern and legacy attribute access --------------------------------

    @property
    def weights(self):
        return self._weights

    @weights.setter
    def weights(self, value):
        self._weights = list(value)

    @property
    def biases(self):
        return self._biases

    @biases.setter
    def biases(self, value):
        self._biases = list(value)

    @property
    def output_transforms(self):
        return self._output_transforms

    @output_transforms.setter
    def output_transforms(self, value):
        self._output_transforms = list(value)

    @property
    def sparse_weights(self):
        return self._sparse_weights

    @sparse_weights.setter
    def sparse_weights(self, value):
        self._sparse_weights = value

    @property
    def Wlist(self):
        return self._weights

    @Wlist.setter
    def Wlist(self, value):
        self._weights = list(value)

    @property
    def blist(self):
        return self._biases

    @blist.setter
    def blist(self, value):
        self._biases = list(value)

    @property
    def output_transform_list(self):
        return self._output_transforms

    @output_transform_list.setter
    def output_transform_list(self, value):
        self._output_transforms = list(value)

    @property
    def output_means(self):
        return self._output_means

    @output_means.setter
    def output_means(self, value):
        self._output_means = list(value)

    @property
    def spW(self):
        return self._sparse_weights

    @spW.setter
    def spW(self, value):
        self._sparse_weights = value

    # -- Introspection ------------------------------------------------------

    @property
    def n_groups(self):
        return len(self._weights)

    @property
    def input_dim(self):
        return int(self._weights[0].shape[0]) if self._weights else None

    @property
    def output_dim(self):
        if self.orthogonalize_output and self._output_transforms:
            return int(sum(int(t.shape[0]) for t in self._output_transforms))
        return int(sum(int(w.shape[1]) for w in self._weights))

    @property
    def is_fitted(self):
        return bool(self._weights)

    def __len__(self):
        return self.n_groups

    def __repr__(self):
        return (
            "NodeGenerator(activation=%r, whiten=%r, orthogonalize_output=%r, "
            "n_groups=%d, input_dim=%r, output_dim=%d)"
            % (
                self.activation,
                self.whiten,
                self.orthogonalize_output,
                self.n_groups,
                self.input_dim,
                self.output_dim,
            )
        )

    # -- Construction / feature mapping ------------------------------------

    @staticmethod
    def orth(W):
        """Whiten the columns of ``W`` when ``W`` has at least as many rows."""
        W = np.asarray(W)
        if W.ndim != 2:
            raise ValueError("W must be a 2-D array, got shape %s." % (W.shape,))
        if W.shape[0] < W.shape[1]:
            warnings.warn(
                "Cannot orthogonalize weight matrix: rows < cols "
                "(%d < %d); returning W unchanged." % (W.shape[0], W.shape[1]),
                UserWarning,
                stacklevel=2,
            )
            return W
        Q, _ = np.linalg.qr(W, mode="reduced")
        return Q.astype(W.dtype, copy=False)

    @staticmethod
    def fit_orthogonal_output_transform(H, return_mean=False):
        """Center and whiten feature columns of ``H`` by an affine map.

        The returned transform satisfies
        ``H_white = (H - mean) @ transform`` with zero column means and
        (approximately) identity column covariance on the training data.
        This makes independently normalized enhancement groups directly
        comparable to mapping nodes and to the ridge penalty.  Returns
        ``(H_white, transform)`` by default, or ``(H_white, transform, mean)``
        when ``return_mean=True`` so the same centering can be applied
        inductively by :meth:`transform`.
        """
        H = np.asarray(H)
        if H.ndim != 2:
            raise ValueError("H must be a 2-D array, got shape %s." % (H.shape,))
        n_samples, width = H.shape
        if n_samples < width:
            raise ValueError(
                "Cannot orthogonalize output: num_samples < group_width "
                "(%d < %d)." % (n_samples, width)
            )
        if width == 0:
            transformed = np.zeros((n_samples, 0), dtype=DEFAULT_DTYPE)
            transform = np.zeros((0, 0), dtype=DEFAULT_DTYPE)
            mean = np.zeros((0,), dtype=DEFAULT_DTYPE)
            if return_mean:
                return transformed, transform, mean
            return transformed, transform

        H64 = H.astype(np.float64, copy=False)
        mean64 = H64.mean(axis=0)
        centered = H64 - mean64
        if n_samples > 0:
            covariance = (centered.T @ centered) / float(n_samples)
            covariance = 0.5 * (covariance + covariance.T)
        else:
            covariance = np.zeros((width, width), dtype=np.float64)
        scale = float(np.trace(covariance)) / float(width)
        if not np.isfinite(scale):
            raise ValueError("Cannot orthogonalize output: non-finite statistics.")

        if scale <= np.finfo(np.float64).tiny:
            # All columns are constant: centering removes the offset; an
            # identity map keeps the output finite instead of amplifying noise.
            transform = np.eye(width, dtype=np.float64)
            transformed = centered
        else:
            # Symmetric ZCA whitening.  Flooring eigenvalues at a tiny relative
            # jitter handles rank-deficient groups without unstable inverses.
            jitter = 1e-10 * max(scale, 1e-12)
            eigvals, eigvecs = np.linalg.eigh(covariance)
            eigvals = np.maximum(eigvals, jitter)
            inv_sqrt = 1.0 / np.sqrt(eigvals)
            transform = (eigvecs * inv_sqrt) @ eigvecs.T
            transformed = centered @ transform

        if not (
            np.all(np.isfinite(transform))
            and np.all(np.isfinite(transformed))
        ):
            transform = np.eye(width, dtype=np.float64)
            transformed = centered

        transformed = transformed.astype(DEFAULT_DTYPE, copy=False)
        transform = transform.astype(DEFAULT_DTYPE, copy=False)
        if return_mean:
            mean = mean64.astype(DEFAULT_DTYPE, copy=False)
            return transformed, transform, mean
        return transformed, transform

    def clear(self):
        """Remove all generated groups and cached sparse weights."""
        self._weights = []
        self._biases = []
        self._output_transforms = []
        self._output_means = []
        self._sparse_weights = None
        return self

    # Backward-compatible explicit name.
    reset = clear

    def _check_input_dim(self, n_features):
        expected = self.input_dim
        if expected is not None and int(n_features) != expected:
            raise ValueError(
                "X has %d features but this generator expects %d."
                % (int(n_features), expected)
            )

    def _projection_scale(self, data):
        """Return the scalar that keeps expected pre-activations near target.

        For ``W ~ U(-1, 1)`` and ``b ~ U(-0.5, 0.5)``, the expected mean-square
        pre-activation of a random column is ``E[||x||^2] / 3 + 1 / 12``.
        Scaling both weights and biases by ``target / sqrt(...)`` fixes the
        saturation scale without an extra forward pass or a data-dependent
        weight update, so training and inductive transforms stay identical.
        """
        target = getattr(self, "preactivation_std", DEFAULT_PREACTIVATION_STD)
        if target is None or self.activation == "linear":
            return 1.0
        n_samples = int(data.shape[0])
        if n_samples <= 0:
            return 1.0
        row_energy = float(
            np.einsum("ij,ij->", data, data, dtype=np.float64)
        ) / float(n_samples)
        expected_rms = np.sqrt(max(row_energy / 3.0 + 1.0 / 12.0, 0.0))
        if not np.isfinite(expected_rms) or expected_rms <= 1e-12:
            return 1.0
        factor = float(target) / float(expected_rms)
        if not np.isfinite(factor) or factor <= 0.0:
            return 1.0
        return factor

    def _build_group(
        self,
        data,
        feature_size,
        uniform,
        activation,
        dtype,
        projection_factor=None,
    ):
        """Sample one group and return ``(H, W, b, transform, mean)``."""
        n_samples, n_features = data.shape
        if self.orthogonalize_output and n_samples < feature_size:
            raise ValueError(
                "Cannot orthogonalize output: num_samples < group_width "
                "(%d < %d)." % (n_samples, feature_size)
            )
        W = uniform(-1.0, 1.0, size=(n_features, feature_size)).astype(
            dtype, copy=False
        )
        b = uniform(-0.5, 0.5, size=(feature_size,)).astype(dtype, copy=False)
        if self.whiten:
            if self.orthogonalize_output and W.shape[0] >= W.shape[1]:
                warnings.warn(
                    "whiten=True orthonormalizes weight columns while "
                    "orthogonalize_output=True whitens the group outputs; "
                    "both transforms are applied.",
                    UserWarning,
                    stacklevel=3,
                )
            W = self.orth(W)

        if projection_factor is None:
            projection_factor = self._projection_scale(data)
        if projection_factor != 1.0:
            W = (W * projection_factor).astype(dtype, copy=False)
            b = (b * projection_factor).astype(dtype, copy=False)

        H = activation(data @ W + b).astype(dtype, copy=False)
        transform = None
        mean = None
        if self.orthogonalize_output:
            H, transform, mean = self.fit_orthogonal_output_transform(
                H, return_mean=True
            )
        return H, W, b, transform, mean

    def _append_group(self, W, b, transform=None, mean=None):
        self._weights.append(W)
        self._biases.append(b)
        if transform is not None:
            self._output_transforms.append(transform)
        if mean is not None:
            self._output_means.append(mean)
        self._sparse_weights = None

    def generate_nodes(self, data, feature_size, times, rng=None):
        """Generate ``times`` random feature groups each of width ``feature_size``.

        Parameters
        ----------
        data : array of shape (n_samples, n_features)
        feature_size : int
            Number of nodes per group.
        times : int
            Number of random feature groups.
        rng : None, int, or RandomState/Generator, optional
            Random source. ``None`` uses the global NumPy RNG (legacy behavior).

        Returns
        -------
        ndarray of shape (n_samples, times * feature_size), dtype float32
        """
        data = _as_2d_array(data)
        feature_size = _positive_int(feature_size, "feature_size")
        times = _positive_int(times, "times")
        uniform = _resolve_uniform(rng)
        activation = get_activation(self.activation)
        dtype = _working_dtype(data)
        self.clear()
        projection_factor = self._projection_scale(data)
        nodes = []
        for _ in range(times):
            H, W, b, transform, mean = self._build_group(
                data,
                feature_size,
                uniform,
                activation,
                dtype,
                projection_factor=projection_factor,
            )
            self._append_group(W, b, transform, mean)
            nodes.append(H)
        return np.hstack(nodes).astype(DEFAULT_DTYPE, copy=False)

    def add_group(self, data, feature_size, rng=None):
        """Sample and append one new feature group, returning its nodes.

        This is the incremental counterpart of :meth:`generate_nodes`: it
        samples new weights, applies the configured activation and output
        orthogonalization, stores them and returns the generated block.
        """
        data = _as_2d_array(data)
        feature_size = _positive_int(feature_size, "feature_size")
        self._check_input_dim(data.shape[1])
        uniform = _resolve_uniform(rng)
        activation = get_activation(self.activation)
        dtype = _working_dtype(data)
        projection_factor = self._projection_scale(data)
        H, W, b, transform, mean = self._build_group(
            data,
            feature_size,
            uniform,
            activation,
            dtype,
            projection_factor=projection_factor,
        )
        self._append_group(W, b, transform, mean)
        return H.astype(DEFAULT_DTYPE, copy=False)

    def refit_output_transforms(self, data):
        """Recompute per-group output centering/whitening on ``data``.

        Used after the projection weights of an already-fitted generator
        have been modified (for example by node learning), so that
        :meth:`transform` applies the calibration matching the new weights.
        No-op when ``orthogonalize_output`` is False.
        """
        if not self.orthogonalize_output:
            return self._output_transforms
        data = _as_2d_array(data, "data")
        self._check_input_dim(data.shape[1])
        activation = get_activation(self.activation)
        transforms = []
        means = []
        for W, b in zip(self._weights, self._biases):
            H = activation(data @ W + b)
            _, transform, mean = self.fit_orthogonal_output_transform(
                H, return_mean=True
            )
            transforms.append(transform)
            means.append(mean)
        self._output_transforms = transforms
        self._output_means = means
        return self._output_transforms

    def transform(self, X):
        """Apply the fitted random feature maps to ``X``.

        Returns an array of shape ``(n_samples, output_dim)``. The call is
        inductive: all parameters come from the training-time generation.
        """
        X_arr = _as_2d_array(X, "X")
        if not self._weights:
            return np.zeros((X_arr.shape[0], 0), dtype=DEFAULT_DTYPE)

        expected = self.input_dim
        if expected is not None and X_arr.shape[1] != expected:
            raise ValueError(
                "X has %d features but this generator expects %d."
                % (X_arr.shape[1], expected)
            )
        activation = get_activation(self.activation)

        # Sparse shortcut is only valid for the ordinary concatenated map.
        if self._sparse_weights is not None and not self.orthogonalize_output:
            projected = X_arr @ np.asarray(self._sparse_weights)
            return activation(projected).astype(DEFAULT_DTYPE, copy=False)

        if self.orthogonalize_output:
            if len(self._output_transforms) != len(self._weights):
                raise RuntimeError(
                    "Cannot transform with orthogonalize_output=True: "
                    "output transforms are missing for %d of %d groups."
                    % (
                        len(self._weights) - len(self._output_transforms),
                        len(self._weights),
                    )
                )
            means = getattr(self, "_output_means", None)
            if means is None or len(means) != len(self._weights):
                available = 0 if means is None else len(means)
                raise RuntimeError(
                    "Cannot transform with orthogonalize_output=True: "
                    "output means are missing for %d of %d groups."
                    % (len(self._weights) - available, len(self._weights))
                )
            outputs = []
            for W, b, transform, mean in zip(
                self._weights,
                self._biases,
                self._output_transforms,
                means,
            ):
                H = activation(X_arr @ W + b)
                centered = H - np.asarray(mean, dtype=H.dtype)
                outputs.append(centered @ np.asarray(transform, dtype=H.dtype))
            return np.hstack(outputs).astype(DEFAULT_DTYPE, copy=False)

        W_big = np.hstack(self._weights)
        b_big = np.concatenate(self._biases)
        return activation(X_arr @ W_big + b_big).astype(
            DEFAULT_DTYPE, copy=False
        )

    def _normalize_groups(self, matrices, vectors, name):
        if isinstance(matrices, np.ndarray):
            if matrices.ndim == 2:
                groups = [matrices]
            else:
                groups = list(matrices)
        else:
            groups = list(matrices)

        if isinstance(vectors, np.ndarray):
            if vectors.ndim == 1:
                bias_groups = [vectors]
            else:
                bias_groups = list(vectors)
        else:
            bias_groups = list(vectors)

        if len(groups) != len(bias_groups):
            raise ValueError(
                "%s weight and bias lists must have the same length (%d vs %d)."
                % (name, len(groups), len(bias_groups))
            )
        return groups, bias_groups

    def update(self, otherW, otherb, other_transforms=None, other_means=None):
        """Append one or more feature groups to the generator.

        Parameters
        ----------
        otherW : list of ndarray or ndarray
            New weight matrix/matrices with shape ``(input_dim, width)``.
        otherb : list of ndarray or ndarray
            New bias vector/vectors with shape ``(width,)``.
        other_transforms : list of ndarray, optional
            Required when ``orthogonalize_output=True``; one ``(width, width)``
            transform per new group.
        other_means : list of ndarray, optional
            Centering vector per new group.  When omitted, zero means are used
            for backward compatibility with legacy callers; internal callers
            always pass the means returned by
            :meth:`fit_orthogonal_output_transform`.

        Returns
        -------
        self
        """
        groups_W, groups_b = self._normalize_groups(otherW, otherb, "update")
        if self.orthogonalize_output:
            if other_transforms is None:
                transforms = []
            elif isinstance(other_transforms, np.ndarray):
                transforms = (
                    [other_transforms]
                    if other_transforms.ndim == 2
                    else list(other_transforms)
                )
            else:
                transforms = list(other_transforms)
            if len(transforms) != len(groups_W):
                raise ValueError(
                    "update requires matching output transforms when "
                    "orthogonalize_output=True (got %d transforms for %d groups)."
                    % (len(transforms), len(groups_W))
                )
            if other_means is None:
                means = None
            elif isinstance(other_means, np.ndarray):
                means = (
                    [other_means]
                    if other_means.ndim == 1
                    else list(other_means)
                )
            else:
                means = list(other_means)
            if means is not None and len(means) != len(groups_W):
                raise ValueError(
                    "update requires matching output means when "
                    "orthogonalize_output=True (got %d means for %d groups)."
                    % (len(means), len(groups_W))
                )
        else:
            transforms = None
            means = None

        expected_dim = self.input_dim
        new_W, new_b, new_t, new_m = [], [], [], []
        for index, (W, b) in enumerate(zip(groups_W, groups_b)):
            W_arr = np.asarray(W)
            b_arr = np.asarray(b)
            if W_arr.ndim != 2:
                raise ValueError(
                    "Weight matrix %d must be 2-D, got shape %s."
                    % (index, W_arr.shape)
                )
            if b_arr.ndim != 1 or b_arr.shape[0] != W_arr.shape[1]:
                raise ValueError(
                    "Bias %d must have shape (%d,), got %s."
                    % (index, W_arr.shape[1], b_arr.shape)
                )
            if expected_dim is None:
                expected_dim = int(W_arr.shape[0])
            elif W_arr.shape[0] != expected_dim:
                raise ValueError(
                    "Weight matrix %d has %d rows but generator input_dim is %d."
                    % (index, W_arr.shape[0], expected_dim)
                )
            new_W.append(W_arr)
            new_b.append(b_arr)
            if transforms is not None:
                T = np.asarray(transforms[index])
                if T.ndim != 2 or T.shape != (W_arr.shape[1], W_arr.shape[1]):
                    raise ValueError(
                        "Transform %d must have shape (%d, %d), got %s."
                        % (index, W_arr.shape[1], W_arr.shape[1], T.shape)
                    )
                new_t.append(T)
                if means is None:
                    new_m.append(np.zeros(W_arr.shape[1], dtype=W_arr.dtype))
                else:
                    mu = np.asarray(means[index])
                    if mu.ndim != 1 or mu.shape[0] != W_arr.shape[1]:
                        raise ValueError(
                            "Output mean %d must have shape (%d,), got %s."
                            % (index, W_arr.shape[1], mu.shape)
                        )
                    new_m.append(mu)

        existing_groups = len(self._weights)
        self._weights.extend(new_W)
        self._biases.extend(new_b)
        if self.orthogonalize_output:
            means_state = getattr(self, "_output_means", None)
            if means_state is None or len(means_state) != existing_groups:
                # Legacy generator loaded without stored means: align state
                # with existing groups using zero offsets.
                means_state = [
                    np.zeros(int(W.shape[1]), dtype=np.asarray(W).dtype)
                    for W in self._weights[:existing_groups]
                ]
            self._output_means = means_state
            self._output_transforms.extend(new_t)
            self._output_means.extend(new_m)
        # The cached sparse projection no longer covers the new groups.
        self._sparse_weights = None
        return self


__all__ = [
    "ACTIVATIONS",
    "DEFAULT_DTYPE",
    "NodeGenerator",
    "get_activation",
    "register_activation",
    "linear",
    "relu",
    "sigmoid",
    "tanh",
    "leaky_relu",
    "swish",
    "mish",
    "hard_sigmoid",
    "hard_swish",
    "softplus",
    "softsign",
    "elu",
    "gelu",
]
