"""Standard Broad Learning System (BLS) implementation.

Reference
---------
Chen, C. L. P., & Liu, Z. (2017). Broad Learning System:
An Effective and Efficient Incremental Learning System Without the
Need for Deep Architecture. IEEE TNNLS.

The class is organized around small overridable hooks so BLS variants
(weighted / class-imbalanced readout, attention enhancement, custom
solvers, ...) can subclass :class:`BLS` without copying the pipeline:
``_fit_input_representation`` / ``_apply_input_representation``,
``_fit_input_preprocess`` / ``_apply_input_preprocess``,
``_generate_mapping_nodes``, ``_generate_enhance_nodes``,
``_combine_nodes``, ``_transform_nodes``, ``_encode_targets``,
``_prepare_targets``, ``_ridge_solve``, ``_compute_pinv`` and
``_incremental_ridge_update``.
"""

import logging
import numpy as np
from scipy.special import erf, expit
from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_array

from .node_generator import (
    DEFAULT_DTYPE,
    ACTIVATIONS,
    NodeGenerator,
)
from .solvers import (
    fit_primal_cholesky,
    incremental_ridge_update,
    log_softmax,
    ridge_pinv,
    softmax,
    solve_ridge,
    svd_ridge_solve,
)

logger = logging.getLogger(__name__)

_PREPROCESS_MODES = ("none", "center", "center_l2")
_INPUT_REPRESENTATIONS = ("none", "fisher_residual_pca")


def _normalize_input_representation(value):
    """Normalize the ``input_representation`` option."""
    if not isinstance(value, str):
        raise ValueError(
            "input_representation must be a string in %s, got %r"
            % (_INPUT_REPRESENTATIONS, value)
        )
    mode = value.strip().lower()
    if mode not in _INPUT_REPRESENTATIONS:
        raise ValueError(
            "Unknown input_representation %r. Available: %s"
            % (value, ", ".join(_INPUT_REPRESENTATIONS))
        )
    return mode


def _fit_fisher_residual_representation(
    X,
    labels,
    n_classes,
    residual_components=64,
    residual_energy_ratio=0.1,
    fisher_reg=0.01,
):
    """Fit the supervised Fisher-discriminative + residual-PCA representation.

    The fitted transform standardizes the input columns and produces two
    blocks:

    1. the ``min(n_classes - 1, n_present_classes - 1, n_features)``-dimensional
       Fisher/LDA discriminative subspace (regularized within-class whitening
       followed by between-class eigen-decomposition);
    2. the leading principal components of the orthogonal residual
       complement, whitened and scaled so that the residual block carries
       ``residual_energy_ratio`` of the total block variance.

    Both blocks are merged into a single linear projection so applying the
    fitted representation is one matrix multiplication.
    """
    X64 = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    classes, inverse = np.unique(labels, return_inverse=True)
    if classes.size < 2:
        raise ValueError(
            "input_representation='fisher_residual_pca' requires at least two "
            "classes present in the training labels, got %d." % classes.size
        )
    n_samples, n_features = X64.shape
    q_dim = min(int(n_classes) - 1, int(classes.size) - 1, n_features)
    if q_dim <= 0:
        raise ValueError(
            "input_representation='fisher_residual_pca' needs n_classes >= 2 "
            "and at least one input feature."
        )

    mean = X64.mean(axis=0)
    std = X64.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Z = (X64 - mean) / std

    # Class means/counts via one-hot accumulation; class count is small.
    onehot = np.zeros((n_samples, classes.size), dtype=np.float64)
    onehot[np.arange(n_samples), inverse] = 1.0
    counts = onehot.sum(axis=0)
    means = (onehot.T @ Z) / counts[:, None]
    grand = Z.mean(axis=0)

    residual = Z - means[inverse]
    Sw = (residual.T @ residual) / float(n_samples)
    mean_centered = means - grand
    Sb = (mean_centered.T * counts) @ mean_centered / float(n_samples)
    Sw = 0.5 * (Sw + Sw.T)
    Sb = 0.5 * (Sb + Sb.T)

    # Regularized within-class whitening.
    trace_scale = float(np.trace(Sw)) / float(max(n_features, 1))
    if not np.isfinite(trace_scale) or trace_scale <= 0.0:
        trace_scale = 1.0
    Sw_reg = Sw + float(fisher_reg) * trace_scale * np.eye(n_features)
    evals, evecs = np.linalg.eigh(Sw_reg)
    evals = np.maximum(evals, 1e-12)
    Ww = (evecs / np.sqrt(evals)[None, :]) @ evecs.T

    # Discriminative subspace: leading eigenvectors of Whiten(Sb).
    M = Ww @ Sb @ Ww
    M = 0.5 * (M + M.T)
    eig_m, U = np.linalg.eigh(M)
    order = np.argsort(eig_m)[::-1][:q_dim]
    P = Ww @ U[:, order]
    q_fit = Z @ P
    q_std = np.maximum(q_fit.std(axis=0), 1e-8)
    fisher_proj = P / q_std[None, :]

    # Orthonormal basis of the discriminative subspace for residual deflation.
    orth_basis, _ = np.linalg.qr(P, mode="reduced")

    residual_proj = np.zeros((n_features, 0), dtype=np.float64)
    k_dim = int(residual_components)
    frac = float(residual_energy_ratio)
    if k_dim > 0 and frac > 0.0:
        Z_res = Z - (Z @ orth_basis) @ orth_basis.T
        cov = (Z_res.T @ Z_res) / float(n_samples)
        cov = 0.5 * (cov + cov.T)
        evp, Vp = np.linalg.eigh(cov)
        order_r = np.argsort(evp)[::-1]
        max_ev = float(evp[order_r[0]]) if order_r.size else 0.0
        if max_ev > 0.0:
            keep = [i for i in order_r if evp[i] > 1e-10 * max_ev][:k_dim]
            if keep:
                Vk = Vp[:, keep]
                evk = np.maximum(evp[keep], 1e-12)
                r_fit = (Z_res @ Vk) / np.sqrt(evk)[None, :]
                r_std = np.maximum(r_fit.std(axis=0), 1e-8)
                b = np.sqrt(
                    frac / max(1.0 - frac, 1e-12) * q_dim / float(len(keep))
                )
                residual_proj = Vk * (
                    b / (np.sqrt(evk) * r_std)
                )[None, :]

    if residual_proj.shape[1]:
        # Fold residual deflation into the projection weights so applying the
        # representation needs only one matrix multiplication.
        residual_proj = residual_proj - orth_basis @ (
            orth_basis.T @ residual_proj
        )
    projection = np.hstack((fisher_proj, residual_proj))

    return {
        "mean": mean,
        "std": std,
        "projection": projection,
        "fisher_dim": int(fisher_proj.shape[1]),
        "residual_dim": int(residual_proj.shape[1]),
    }


def _apply_fisher_residual_representation(X, state):
    """Apply a fitted Fisher + residual PCA input representation."""
    Z = (np.asarray(X, dtype=np.float64) - state["mean"]) / state["std"]
    return (Z @ state["projection"]).astype(DEFAULT_DTYPE, copy=False)


def _normalize_preprocess_mode(value, name):
    if not isinstance(value, str):
        raise ValueError(
            "%s must be a string in %s, got %r"
            % (name, _PREPROCESS_MODES, value)
        )
    mode = value.strip().lower()
    if mode not in _PREPROCESS_MODES:
        raise ValueError(
            "Unknown %s %r. Available: %s"
            % (name, value, ", ".join(_PREPROCESS_MODES))
        )
    return mode


def _apply_centering_and_l2(X, mean, mode):
    """Apply a fitted ``none``/``center``/``center_l2`` input transform."""
    if mode == "none" or mean is None:
        return X
    centered = np.asarray(X, dtype=DEFAULT_DTYPE) - np.asarray(
        mean, dtype=DEFAULT_DTYPE
    )
    if mode == "center_l2":
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        centered = centered / np.maximum(norms, 1e-12)
    return centered.astype(DEFAULT_DTYPE, copy=False)


_LEARNABLE_ACTIVATIONS = (
    "linear",
    "relu",
    "gelu",
    "tanh",
    "sigmoid",
    "leaky_relu",
    "softplus",
    "elu",
    "swish",
)


def _activation_and_derivative(name, z):
    """Return ``activation(z)`` and its derivative for learnable nodes."""
    if name == "linear":
        return z, np.ones_like(z)
    if name == "relu":
        return np.maximum(z, 0.0), (z > 0).astype(z.dtype)
    if name == "leaky_relu":
        slope = 0.01
        return (
            np.where(z >= 0, z, slope * z),
            np.where(z >= 0, 1.0, slope).astype(z.dtype),
        )
    if name == "sigmoid":
        s = expit(z)
        return s, s * (1.0 - s)
    if name == "tanh":
        t = np.tanh(z)
        return t, 1.0 - t * t
    if name == "softplus":
        return np.logaddexp(0.0, z), expit(z)
    if name == "elu":
        positive = z > 0
        neg = np.exp(np.minimum(z, 0.0))
        return (
            np.where(positive, z, np.expm1(np.minimum(z, 0.0))),
            np.where(positive, 1.0, neg),
        )
    if name == "swish":
        s = expit(z)
        return z * s, s + z * s * (1.0 - s)
    if name == "gelu":
        cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
        pdf = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
        return z * cdf, cdf + z * pdf
    raise ValueError(
        "node_mode='learn' does not support activation %r; supported: %s"
        % (name, ", ".join(_LEARNABLE_ACTIVATIONS))
    )


def _train_learnable_node_weights(
    X,
    Y,
    W1,
    b1,
    W2,
    b2,
    mapping_activation,
    enhance_activation,
    epochs,
    batch_size,
    learning_rate,
    weight_decay,
    rng,
    enhance_forward=None,
    enhance_backward=None,
):
    """Fine-tune BLS mapping/enhancement projection weights with CE.

    The random-node projection weights ``(W1, b1, W2, b2)`` are treated as
    learnable parameters of a two-layer nonlinear feature extractor and
    updated by mini-batch Adam on a softmax cross-entropy objective.  A
    temporary linear classification head is trained jointly but discarded
    afterwards: the returned weights are still passed through the usual
    closed-form BLS ridge readout.

    ``enhance_forward`` and ``enhance_backward`` are optional hooks for
    BLS variants that apply a differentiable input transform between the
    mapping activations and the enhancement projection (for example the
    AttnBLS enhancement attention).  ``enhance_forward(a1)`` returns
    ``(transformed_a1, cache)`` and ``enhance_backward(grad, cache)`` maps
    the upstream gradient back to the mapping activation space.
    """
    X = np.asarray(X, dtype=np.float32)
    targets = np.asarray(Y, dtype=np.float32)
    n_samples = X.shape[0]
    n_classes = targets.shape[1]
    if n_samples == 0:
        raise ValueError(
            "Cannot learn node weights on empty data."
        )
    row_sums = targets.sum(axis=1, keepdims=True)
    targets = targets / np.maximum(row_sums, 1e-12)

    W1 = np.asarray(W1, dtype=np.float32).copy()
    b1 = np.asarray(b1, dtype=np.float32).copy()
    W2 = np.asarray(W2, dtype=np.float32).copy()
    b2 = np.asarray(b2, dtype=np.float32).copy()
    hidden_dim = W1.shape[1]
    enhance_dim = W2.shape[1]
    Wc = (rng.randn(enhance_dim, n_classes) * np.sqrt(
        2.0 / max(enhance_dim, 1)
    )).astype(np.float32)
    bc = np.zeros(n_classes, dtype=np.float32)

    params = [W1, b1, W2, b2, Wc, bc]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    batch_size = max(1, int(batch_size))
    lr = float(learning_rate)
    wd = float(weight_decay)

    for _ in range(int(epochs)):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start:start + batch_size]
            xb = X[idx]
            yb = targets[idx]

            pre1 = xb @ W1 + b1
            a1, da1_pre = _activation_and_derivative(
                mapping_activation, pre1
            )
            if enhance_forward is None:
                a1_enhance, enhance_cache = a1, None
            else:
                a1_enhance, enhance_cache = enhance_forward(a1)
            pre2 = a1_enhance @ W2 + b2
            a2, da2_pre = _activation_and_derivative(
                enhance_activation, pre2
            )
            logits = a2 @ Wc + bc
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            delta = (probs - yb) / float(idx.shape[0])

            gWc = a2.T @ delta + wd * Wc
            gbc = delta.sum(axis=0)
            da2 = delta @ Wc.T
            dpre2 = da2 * da2_pre
            gW2 = a1_enhance.T @ dpre2 + wd * W2
            gb2 = dpre2.sum(axis=0)
            da1_enhance = dpre2 @ W2.T
            if enhance_backward is not None:
                da1 = enhance_backward(da1_enhance, enhance_cache)
            else:
                da1 = da1_enhance
            dpre1 = da1 * da1_pre
            gW1 = xb.T @ dpre1 + wd * W1
            gb1 = dpre1.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2, gWc, gbc]

            step += 1
            bias_correction1 = 1.0 - beta1 ** step
            bias_correction2 = 1.0 - beta2 ** step
            for i, (param, grad) in enumerate(zip(params, grads)):
                m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * grad
                v_adam[i] = beta2 * v_adam[i] + (
                    1.0 - beta2
                ) * (grad * grad)
                m_hat = m_adam[i] / bias_correction1
                v_hat = v_adam[i] / bias_correction2
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return W1, b1, W2, b2


def _train_label_aware_features(
    X,
    Y,
    hidden_dim,
    epochs,
    batch_size,
    learning_rate,
    weight_decay,
    rng,
):
    """Train a one-hidden-layer ReLU MLP for label-aware hidden features.

    The auxiliary network is trained with softmax cross-entropy and Adam
    (mean loss over each mini-batch with L2 weight decay), then
    frozen; its hidden activations are prepended to the BLS node matrix so
    the closed-form ridge readout can combine random and supervised
    features.  Returns ``(W1, b1, W2, b2, H)`` where ``H`` are the hidden
    features for ``X``.
    """
    X = np.asarray(X, dtype=np.float32)
    targets = np.asarray(Y, dtype=np.float32)
    n_samples, n_features = X.shape
    n_classes = targets.shape[1]
    if n_samples == 0:
        raise ValueError("Cannot train label-aware features on empty data.")
    row_sums = targets.sum(axis=1, keepdims=True)
    targets = targets / np.maximum(row_sums, 1e-12)

    W1 = (rng.randn(n_features, hidden_dim) * np.sqrt(
        2.0 / max(n_features, 1)
    )).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    W2 = (rng.randn(hidden_dim, n_classes) * np.sqrt(
        2.0 / max(hidden_dim, 1)
    )).astype(np.float32)
    b2 = np.zeros(n_classes, dtype=np.float32)

    params = [W1, b1, W2, b2]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    batch_size = max(1, int(batch_size))
    lr = float(learning_rate)
    wd = float(weight_decay)

    for _ in range(int(epochs)):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start:start + batch_size]
            xb = X[idx]
            yb = targets[idx]
            z1 = xb @ W1 + b1
            a1 = np.maximum(z1, 0.0)
            logits = a1 @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            delta = (probs - yb) / float(idx.shape[0])

            gW2 = a1.T @ delta + wd * W2
            gb2 = delta.sum(axis=0)
            da1 = delta @ W2.T
            dz1 = da1 * (z1 > 0)
            gW1 = xb.T @ dz1 + wd * W1
            gb1 = dz1.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]

            step += 1
            bias_correction1 = 1.0 - beta1 ** step
            bias_correction2 = 1.0 - beta2 ** step
            for i, (param, grad) in enumerate(zip(params, grads)):
                m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * grad
                v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * (grad * grad)
                m_hat = m_adam[i] / bias_correction1
                v_hat = v_adam[i] / bias_correction2
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    hidden = np.maximum(X @ W1 + b1, 0.0).astype(DEFAULT_DTYPE, copy=False)
    return W1, b1, W2, b2, hidden


def _normalize_node_mode(value, name="node_mode"):
    """Normalize ``"fix"`` / ``"learn"`` (booleans accepted as aliases)."""
    if isinstance(value, str):
        mode = value.strip().lower()
        if mode in ("fix", "learn"):
            return mode
    elif isinstance(value, (bool, np.bool_)):
        return "learn" if bool(value) else "fix"
    raise ValueError(
        "%s must be 'fix' or 'learn', got %r" % (name, value)
    )


def _validate_integer(value, name, minimum=0, qualifier=None):
    """Validate an integer hyperparameter (booleans are rejected)."""
    if qualifier is None:
        if minimum == 1:
            qualifier = "a positive integer"
        elif minimum == 0:
            qualifier = "a non-negative integer"
        else:
            qualifier = "an integer >= %d" % minimum
    message = "%s must be %s, got %r" % (name, qualifier, value)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        ivalue = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if ivalue != value or ivalue < minimum:
        raise ValueError(message)
    return ivalue


def _validate_float(
    value, name, minimum=0.0, strict_min=False, exclusive_max=None
):
    """Validate a finite float hyperparameter."""
    if exclusive_max is not None:
        qualifier = "[%g, %g)" % (minimum, exclusive_max)
    elif strict_min:
        qualifier = "a positive finite number"
    else:
        qualifier = "a non-negative finite number"
    message = "%s must be %s, got %r" % (name, qualifier, value)
    try:
        fvalue = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    invalid = not np.isfinite(fvalue)
    if strict_min:
        invalid = invalid or fvalue <= minimum
    else:
        invalid = invalid or fvalue < minimum
    if exclusive_max is not None:
        invalid = invalid or fvalue >= exclusive_max
    if invalid:
        raise ValueError(message)
    return fvalue


class BLS(BaseEstimator):
    """Broad Learning System.

    Builds random feature mappings and orthogonally-constrained
    enhancement nodes, then learns the linear readout in closed form via
    ridge regression.

    Parameters
    ----------
    feature_times : int
        Number of feature-node groups.
    enhance_times : int
        Number of enhancement-node groups (each group orthogonalized).
    n_classes : int
        Number of target classes.
    mapping_function : str
        Activation for feature nodes (default ``"gelu"``).
    enhance_function : str
        Activation for enhancement nodes (default ``"gelu"``).
    feature_size : int or ``"auto"``
        Width per feature-node group; ``"auto"`` uses ``input_dim``.
    reg : float
        L2 regularization strength (ridge parameter lambda).
    use_sparse : bool
        If True, use a sparse autoencoder shortcut for feature nodes.
    enhance_size : int or None
        Width per enhancement group; ``None`` reuses the feature width
        (original BLS behaviour).
    random_state : int, RandomState instance or None
        Seed / RNG for node generation. ``None`` keeps legacy global
        ``numpy.random`` behaviour.
    input_preprocess : str, default ``"none"``
        Optional input transform applied before the random nodes are
        generated: ``"none"``, ``"center"`` (subtract the training mean) or
        ``"center_l2"`` (subtract the training mean, then L2-normalize each
        sample).  Statistics are fit on the training data and reused by
        ``transform`` and ``add_enhancement_nodes``.
    input_representation : str, default ``"none"``
        Optional supervised input representation applied before
        ``input_preprocess``.  ``"none"`` keeps the raw input.
        ``"fisher_residual_pca"`` replaces the input with two standardized
        blocks: the ``min(n_classes - 1, n_present_classes - 1, n_features)``
        -dimensional Fisher/LDA discriminative subspace coordinates and the
        top-PCA coordinates of the orthogonal residual complement.  The
        residual block is scaled to
        carry ``residual_energy_ratio`` of the total block variance.  This
        concentrates the limited random-feature budget on task-relevant
        directions instead of blind isotropic projections.  The fitted state
        is reused by ``transform`` and ``add_enhancement_nodes``.
    fisher_reg : float, default 0.01
        Relative ridge regularization (as a fraction of the mean within-class
        variance) used for within-class whitening when
        ``input_representation="fisher_residual_pca"``.
    residual_components : int, default 64
        Number of top-PCA coordinates kept for the residual block of the
        ``"fisher_residual_pca"`` input representation.  ``0`` disables the
        residual block.
    residual_energy_ratio : float, default 0.1
        Fraction of the total variance of the ``"fisher_residual_pca"``
        representation allocated to the residual block (the discriminative
        block carries the remaining ``1 - residual_energy_ratio``).  Must lie
        in ``[0, 1)``.
    supervised_features : int, default 0
        Width of the label-aware hidden feature branch.  ``0`` disables the
        branch and preserves plain BLS behaviour.  When positive, a
        one-hidden-layer ReLU MLP is trained on the training split with
        softmax cross-entropy, frozen, and its hidden activations are
        prepended to the BLS node matrix before the closed-form ridge solve.
    supervised_epochs : int, default 45
        Number of epochs for the label-aware MLP.
    supervised_batch_size : int, default 512
        Mini-batch size for the label-aware MLP.
    supervised_learning_rate : float, default 1e-3
        Adam learning rate for the label-aware MLP.
    supervised_weight_decay : float, default 1e-5
        L2 weight decay for the label-aware MLP.
    supervised_preprocess : str, default ``"center_l2"``
        Input transform used by the label-aware MLP (same options as
        ``input_preprocess``).  Independent from the random-node transform.
    node_mode : {"fix", "learn"}, default ``"fix"``
        Controls how mapping/enhancement node projection weights are
        obtained.  ``"fix"`` keeps the original random-fixed BLS.  ``"learn"``
        fine-tunes ``(W, b)`` of both node generators with mini-batch Adam on
        a softmax cross-entropy objective (using a temporary linear head that
        is discarded afterwards), writes the learned weights back into the
        generators, refreshes enhancement whitening/any variant attention
        calibration, and finally solves the usual closed-form ridge readout.
        Subclasses inherit the learning pipeline through the hooks
        ``_node_learning_input``, ``_node_learning_enhance_forward``,
        ``_node_learning_enhance_backward``,
        ``_enhancement_input_for_learning`` and
        ``_refresh_variant_node_state_after_learning``, and should call
        ``_maybe_learn_node_weights`` in their ``fit`` if they override it.
    learnable_nodes : bool or {"fix", "learn"}, default False
        Legacy alias for ``node_mode`` kept for backwards compatibility.
        ``True`` / ``"learn"`` enables learning and ``False`` / ``"fix"``
        keeps fixed nodes; the effective mode is ``"learn"`` if either
        ``node_mode="learn"`` or this alias requests learning.
    node_learning_epochs : int, default 10
        Epochs used to fine-tune node weights when the node mode is
        ``"learn"``.
    node_learning_batch_size : int, default 256
        Mini-batch size for node-weight learning.
    node_learning_learning_rate : float, default 1e-3
        Adam learning rate for node-weight learning.
    node_learning_weight_decay : float, default 1e-5
        L2 weight decay for node-weight learning.
    """

    def __init__(
        self,
        feature_times=10,
        enhance_times=10,
        n_classes=10,
        mapping_function="gelu",
        enhance_function="gelu",
        feature_size="auto",
        reg=10.0,
        use_sparse=False,
        enhance_size=None,
        random_state=None,
        input_preprocess="none",
        input_representation="none",
        fisher_reg=0.01,
        residual_components=64,
        residual_energy_ratio=0.1,
        supervised_features=0,
        supervised_epochs=45,
        supervised_batch_size=512,
        supervised_learning_rate=1e-3,
        supervised_weight_decay=1e-5,
        supervised_preprocess="center_l2",
        node_mode="fix",
        learnable_nodes=False,
        node_learning_epochs=10,
        node_learning_batch_size=256,
        node_learning_learning_rate=1e-3,
        node_learning_weight_decay=1e-5,
        **kwargs,
    ):
        self.feature_times = feature_times
        self.enhance_times = enhance_times
        self.n_classes = n_classes
        self.mapping_function = mapping_function
        self.enhance_function = enhance_function
        # Original spec is preserved so "auto" can be re-resolved on refit.
        self._feature_size_spec = feature_size
        self.reg = reg
        self.use_sparse = use_sparse
        self.enhance_size = enhance_size
        self.random_state = random_state
        self.input_preprocess = input_preprocess
        self.input_representation = input_representation
        self.fisher_reg = fisher_reg
        self.residual_components = residual_components
        self.residual_energy_ratio = residual_energy_ratio
        self.supervised_features = supervised_features
        self.supervised_epochs = supervised_epochs
        self.supervised_batch_size = supervised_batch_size
        self.supervised_learning_rate = supervised_learning_rate
        self.supervised_weight_decay = supervised_weight_decay
        self.supervised_preprocess = supervised_preprocess
        self.node_mode = node_mode
        self.learnable_nodes = learnable_nodes
        self.node_learning_epochs = node_learning_epochs
        self.node_learning_batch_size = node_learning_batch_size
        self.node_learning_learning_rate = node_learning_learning_rate
        self.node_learning_weight_decay = node_learning_weight_decay

        # Store extra kwargs (e.g. sig) for serialization compatibility
        self._extra_kwargs = kwargs

        self._create_generators()

        self.W = None
        self.is_fitted = False
        self._mapping_nodes = None
        self._chol_L = None
        self._A_for_incremental = None
        self._Y_for_incremental = None
        self._sample_weight = None
        self._rng = None
        self.feature_size_ = None
        self.enhance_size_ = None
        self.feature_dim_ = None
        self._init_feature_learning_state()

    # ------------------------------------------------------------------
    #  Generator lifecycle
    # ------------------------------------------------------------------

    def _create_generators(self):
        """Create mapping and centered-whitening enhancement generators.

        Both generators share the same pre-activation scaling policy so that
        enhancement nodes start from the same non-saturated scale as mapping
        nodes (important for tanh/sigmoid/ReLU families), while their outputs
        are centered and whitened to unit covariance before entering ridge.
        """
        self.mapping_generator = NodeGenerator(self.mapping_function)
        self.enhance_generator = NodeGenerator(
            self.enhance_function,
            orthogonalize_output=True,
        )

    def _init_feature_learning_state(self):
        """Reset optional preprocessing / label-aware feature state."""
        self._input_preprocess_mode_ = "none"
        self._input_mean_ = None
        self._input_repr_state_ = None
        self._supervised_preprocess_mode_ = "none"
        self._supervised_input_mean_ = None
        self.label_aware_W1_ = None
        self.label_aware_b1_ = None
        self.label_aware_W2_ = None
        self.label_aware_b2_ = None
        self.label_aware_dim_ = 0

    @property
    def feature_size(self):
        """Resolved feature width after fit; parameter value before fit."""
        spec = self._feature_size_spec
        if isinstance(spec, str) and spec.strip().lower() == "auto":
            fitted = getattr(self, "feature_size_", None)
            if fitted is not None:
                return fitted
        return spec

    @feature_size.setter
    def feature_size(self, value):
        self._feature_size_spec = value
        self.feature_size_ = None

    def get_params(self, deep=True):
        """Return parameters, keeping ``feature_size='auto'`` unmutated."""
        params = super().get_params(deep=deep)
        if "feature_size" in params:
            params["feature_size"] = self._feature_size_spec
        return params

    # ------------------------------------------------------------------
    #  Validation helpers
    # ------------------------------------------------------------------

    def _resolve_node_mode(self):
        """Return the effective node mode (``"fix"`` or ``"learn"``).

        ``node_mode`` is the canonical switch.  The legacy ``learnable_nodes``
        alias can only promote the mode to ``"learn"`` so older code using
        ``learnable_nodes=True`` keeps working, while
        ``node_mode="learn"`` always wins over ``learnable_nodes=False``.
        """
        mode = _normalize_node_mode(self.node_mode, "node_mode")
        alias = self.learnable_nodes
        if alias is not None and not (
            isinstance(alias, (bool, np.bool_)) and not bool(alias)
        ):
            alias_mode = _normalize_node_mode(alias, "learnable_nodes")
            if alias_mode == "learn":
                mode = "learn"
        return mode

    def _node_learning_enabled(self):
        return self._resolve_node_mode() == "learn"

    def _validate_input_representation_hyperparameters(self):
        """Validate the optional supervised input representation options."""
        mode = _normalize_input_representation(self.input_representation)
        if mode == "none":
            return
        _validate_float(self.fisher_reg, "fisher_reg")
        _validate_integer(self.residual_components, "residual_components")
        _validate_float(
            self.residual_energy_ratio,
            "residual_energy_ratio",
            exclusive_max=1.0,
        )

    def _validate_hyperparameters(self):
        """Validate all hyperparameters before fitting."""
        _validate_float(self.reg, "reg")
        _validate_integer(self.n_classes, "n_classes", minimum=2)
        _validate_integer(self.feature_times, "feature_times", minimum=1)
        _validate_integer(self.enhance_times, "enhance_times", minimum=1)
        if self.mapping_function not in ACTIVATIONS:
            raise ValueError(
                "Unknown mapping_function %r. Available: %s"
                % (self.mapping_function, sorted(ACTIVATIONS))
            )
        if self.enhance_function not in ACTIVATIONS:
            raise ValueError(
                "Unknown enhance_function %r. Available: %s"
                % (self.enhance_function, sorted(ACTIVATIONS))
            )
        _normalize_preprocess_mode(self.input_preprocess, "input_preprocess")
        self._validate_input_representation_hyperparameters()
        _normalize_preprocess_mode(
            self.supervised_preprocess, "supervised_preprocess"
        )
        sup_dim = _validate_integer(
            self.supervised_features, "supervised_features"
        )
        if sup_dim > 0:
            _validate_integer(
                self.supervised_epochs, "supervised_epochs", minimum=1
            )
            _validate_integer(
                self.supervised_batch_size,
                "supervised_batch_size",
                minimum=1,
            )
            _validate_float(
                self.supervised_learning_rate,
                "supervised_learning_rate",
                strict_min=True,
            )
            _validate_float(
                self.supervised_weight_decay,
                "supervised_weight_decay",
            )
        if self._node_learning_enabled():
            _validate_integer(
                self.node_learning_epochs,
                "node_learning_epochs",
                minimum=1,
            )
            _validate_integer(
                self.node_learning_batch_size,
                "node_learning_batch_size",
                minimum=1,
            )
            _validate_float(
                self.node_learning_learning_rate,
                "node_learning_learning_rate",
                strict_min=True,
            )
            _validate_float(
                self.node_learning_weight_decay,
                "node_learning_weight_decay",
            )
            for name, value in (
                ("mapping_function", self.mapping_function),
                ("enhance_function", self.enhance_function),
            ):
                if value not in _LEARNABLE_ACTIVATIONS:
                    raise ValueError(
                        "node_mode='learn' does not support %s=%r; supported: "
                        "%s"
                        % (name, value, ", ".join(_LEARNABLE_ACTIVATIONS))
                    )

    def _resolve_node_sizes(self, X):
        spec = self._feature_size_spec
        if isinstance(spec, str) and spec.strip().lower() == "auto":
            feat_size = int(X.shape[1])
        else:
            feat_size = _validate_integer(
                spec, "feature_size", minimum=1
            )
        if self.enhance_size is None:
            enhance_size = feat_size
        else:
            enhance_size = _validate_integer(
                self.enhance_size, "enhance_size", minimum=1
            )
        return feat_size, enhance_size

    def _check_X(self, X):
        X = check_array(X, ensure_2d=True, dtype=DEFAULT_DTYPE)
        expected = getattr(self, "n_features_in_", None)
        if expected is not None and X.shape[1] != expected:
            raise ValueError(
                "X has %d features, but %s is expecting %d features as input."
                % (X.shape[1], self.__class__.__name__, expected)
            )
        return X

    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

    # ------------------------------------------------------------------
    #  Target / sample-weight helpers
    # ------------------------------------------------------------------

    def _validate_labels(self, y):
        """Validate 1-D integer labels and return them as int64."""
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError("Class labels must be a 1-D array.")
        if not np.issubdtype(y.dtype, np.integer):
            if np.issubdtype(y.dtype, np.floating):
                if not np.all(np.isfinite(y)) or not np.all(y == np.floor(y)):
                    raise ValueError("y must contain integer class labels.")
            else:
                raise ValueError("y must contain integer class labels.")
        labels = y.astype(np.int64, copy=False)
        if labels.size:
            low, high = int(labels.min()), int(labels.max())
            if low < 0 or high >= int(self.n_classes):
                raise ValueError(
                    "Class labels must be in [0, %d], got range [%d, %d]."
                    % (int(self.n_classes) - 1, low, high)
                )
        return labels

    def _encode_targets(self, y):
        """Convert integer labels or one-hot targets to a target matrix."""
        y = np.asarray(y)
        if y.ndim == 1:
            labels = self._validate_labels(y)
            return np.eye(int(self.n_classes), dtype=DEFAULT_DTYPE)[labels]
        if y.ndim == 2:
            if y.shape[1] != int(self.n_classes):
                raise ValueError(
                    "One-hot targets must have n_classes=%d columns, got %d."
                    % (int(self.n_classes), y.shape[1])
                )
            y_enc = np.asarray(y, dtype=DEFAULT_DTYPE)
            if not np.all(np.isfinite(y_enc)):
                raise ValueError("Target matrix contains non-finite values.")
            return y_enc
        raise ValueError("Targets must be 1-D labels or a 2-D target matrix.")

    def _prepare_targets(self, y, n_samples):
        """Validate targets and return ``(Y, labels)``."""
        y = np.asarray(y)
        if y.size == 0:
            raise ValueError("Empty targets passed to fit().")
        if y.ndim not in (1, 2):
            raise ValueError("Targets must be 1-D labels or 2-D one-hot matrix.")
        if y.shape[0] != n_samples:
            raise ValueError(
                "X and y have inconsistent numbers of samples: %d vs %d."
                % (n_samples, y.shape[0])
            )
        if y.ndim == 2 and y.shape[1] != int(self.n_classes):
            raise ValueError(
                "One-hot targets must have n_classes=%d columns, got %d."
                % (int(self.n_classes), y.shape[1])
            )
        Y = self._encode_targets(y)
        labels = self._validate_labels(y) if y.ndim == 1 else np.argmax(Y, axis=1)
        return Y, np.asarray(labels, dtype=np.int64)

    def _prepare_sample_weight(self, sample_weight, n_samples):
        """Validate optional per-sample weights."""
        if sample_weight is None:
            return None
        w = np.asarray(sample_weight, dtype=np.float64)
        if w.ndim != 1 or w.shape[0] != n_samples:
            raise ValueError(
                "sample_weight must be a 1-D array of length %d, got shape %s."
                % (n_samples, w.shape)
            )
        if not np.all(np.isfinite(w)):
            raise ValueError("sample_weight contains non-finite values.")
        if np.any(w < 0):
            raise ValueError("sample_weight must be non-negative.")
        return w

    @staticmethod
    def _weight_matrix(A, sample_weight):
        if sample_weight is None:
            return np.asarray(A, dtype=np.float64)
        sqrt_w = np.sqrt(sample_weight)
        return np.asarray(A, dtype=np.float64) * sqrt_w[:, None]

    def _apply_sample_weight(self, A, Y, sample_weight):
        return (
            self._weight_matrix(A, sample_weight),
            self._weight_matrix(Y, sample_weight),
        )

    # ------------------------------------------------------------------
    #  Solver helpers
    # ------------------------------------------------------------------

    def _solve_svd(self, A64, B64):
        """Minimum-norm ridge solution via SVD (numerically robust fallback)."""
        return svd_ridge_solve(A64, B64, self.reg)

    def _ridge_solve(self, A, B, return_factor=False):
        """Solve ``(A^T A + λI) W = A^T B`` via primal/dual Cholesky.

        When ``return_factor`` is True, also returns the cached primal
        Cholesky factor (or ``None`` for dual/SVD solutions).
        """
        return solve_ridge(
            A, B, self.reg, dtype=DEFAULT_DTYPE, return_factor=return_factor
        )

    def _compute_pinv(self, A):
        """Ridge pseudo-inverse: ``(A^T A + λI)^-1 A^T``."""
        return ridge_pinv(A, self.reg, dtype=DEFAULT_DTYPE)

    def _fit_cholesky(self, A):
        """Cache primal Cholesky factor only when it is cheap and valid."""
        return fit_primal_cholesky(A, self.reg)

    def _incremental_ridge_update(
        self, A_old, H_new, Y, chol_L, return_factor=False
    ):
        """Update the ridge solution when appending columns ``H_new``.

        Reuses the stored Cholesky factor of ``A_old^T A_old + λI`` through
        a Schur-complement update. Falls back to a full solve if the Schur
        complement cannot be stably factorized. Returns ``W`` or
        ``(W, updated_chol_L)`` when ``return_factor=True``.
        """
        return incremental_ridge_update(
            A_old,
            H_new,
            Y,
            W_old=self.W,
            reg=self.reg,
            chol_L=chol_L,
            dtype=DEFAULT_DTYPE,
            return_factor=return_factor,
        )

    # ------------------------------------------------------------------
    #  Feature pipeline hooks (override in subclasses)
    # ------------------------------------------------------------------

    def _generate_mapping_nodes(self, X, feat_size):
        return self.mapping_generator.generate_nodes(
            X, feat_size, int(self.feature_times),
            rng=getattr(self, "_rng", None),
        )

    def _generate_enhance_nodes(self, mapping_nodes, enhance_size):
        return self.enhance_generator.generate_nodes(
            mapping_nodes, enhance_size, int(self.enhance_times),
            rng=getattr(self, "_rng", None),
        )

    def _combine_nodes(self, mapping_nodes, enhance_nodes):
        return np.hstack((mapping_nodes, enhance_nodes)).astype(
            DEFAULT_DTYPE, copy=False
        )

    # ------------------------------------------------------------------
    #  Optional input preprocessing and label-aware feature branch
    # ------------------------------------------------------------------

    def _fit_input_representation(self, X, labels=None):
        """Fit the optional supervised input representation and transform ``X``.

        Subclasses with a custom ``fit`` pipeline should call this before
        node generation (passing training labels) or simply delegate to
        ``_fit_input_preprocess``.  Returns the represented input.
        """
        mode = _normalize_input_representation(self.input_representation)
        if mode == "none":
            self._input_repr_state_ = None
            return X
        if labels is None:
            raise ValueError(
                "input_representation=%r requires training labels; "
                "pass labels to _fit_input_preprocess."
                % (self.input_representation,)
            )
        self._input_repr_state_ = _fit_fisher_residual_representation(
            X,
            labels,
            self.n_classes,
            residual_components=int(self.residual_components),
            residual_energy_ratio=float(self.residual_energy_ratio),
            fisher_reg=float(self.fisher_reg),
        )
        return _apply_fisher_residual_representation(
            X, self._input_repr_state_
        )

    def _apply_input_representation(self, X):
        """Apply the fitted optional supervised input representation."""
        mode = _normalize_input_representation(self.input_representation)
        if mode == "none":
            return X
        state = getattr(self, "_input_repr_state_", None)
        if state is None:
            raise RuntimeError(
                "Input representation is not fitted. Call fit() first."
            )
        return _apply_fisher_residual_representation(X, state)

    def _fit_input_preprocess(self, X, labels=None):
        """Fit the random-node input transform and return transformed X.

        The optional supervised representation is fitted first (it needs
        training labels), then the optional centering/L2 preprocessing is
        fitted on its output.
        """
        X = self._fit_input_representation(X, labels=labels)
        mode = _normalize_preprocess_mode(
            self.input_preprocess, "input_preprocess"
        )
        self._input_preprocess_mode_ = mode
        if mode == "none":
            self._input_mean_ = None
            return X
        mean = np.asarray(X, dtype=DEFAULT_DTYPE).mean(
            axis=0, dtype=np.float64
        ).astype(DEFAULT_DTYPE)
        self._input_mean_ = mean
        return _apply_centering_and_l2(X, mean, mode)

    def _apply_input_preprocess(self, X):
        """Apply the fitted random-node input transform to ``X``."""
        X = self._apply_input_representation(X)
        return _apply_centering_and_l2(
            X,
            getattr(self, "_input_mean_", None),
            getattr(self, "_input_preprocess_mode_", "none"),
        )

    def _apply_supervised_preprocess(self, X):
        """Apply the fitted label-aware input transform to ``X``."""
        return _apply_centering_and_l2(
            X,
            getattr(self, "_supervised_input_mean_", None),
            getattr(self, "_supervised_preprocess_mode_", "none"),
        )

    def _fit_label_aware_features(self, X, Y):
        """Fit the optional supervised MLP and return its hidden features."""
        try:
            hidden_dim = int(self.supervised_features)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "supervised_features must be a non-negative integer, got %r"
                % (self.supervised_features,)
            ) from exc
        if hidden_dim <= 0:
            self._supervised_preprocess_mode_ = "none"
            self._supervised_input_mean_ = None
            self.label_aware_dim_ = 0
            return None

        mode = _normalize_preprocess_mode(
            self.supervised_preprocess, "supervised_preprocess"
        )
        self._supervised_preprocess_mode_ = mode
        if mode == "none":
            self._supervised_input_mean_ = None
            X_sup = X
        else:
            X_arr = np.asarray(X, dtype=DEFAULT_DTYPE)
            mean = X_arr.mean(axis=0, dtype=np.float64).astype(DEFAULT_DTYPE)
            self._supervised_input_mean_ = mean
            X_sup = _apply_centering_and_l2(X_arr, mean, mode)

        # The auxiliary MLP uses an RNG independent from node generation so
        # enabling it does not perturb the random BLS nodes.
        if isinstance(self.random_state, (int, np.integer)):
            seed = int(self.random_state)
        else:
            seed = 0
        rng = np.random.RandomState(seed)
        W1, b1, W2, b2, hidden = _train_label_aware_features(
            X_sup,
            Y,
            hidden_dim,
            int(self.supervised_epochs),
            int(self.supervised_batch_size),
            float(self.supervised_learning_rate),
            float(self.supervised_weight_decay),
            rng,
        )
        self.label_aware_W1_ = W1
        self.label_aware_b1_ = b1
        self.label_aware_W2_ = W2
        self.label_aware_b2_ = b2
        self.label_aware_dim_ = int(hidden.shape[1])
        return hidden

    @staticmethod
    def _set_generator_weights(generator, W_big, b_big):
        """Write concatenated learned weights back into a NodeGenerator."""
        widths = [int(w.shape[1]) for w in generator.weights]
        if sum(widths) != int(W_big.shape[1]):
            raise ValueError(
                "Learned weight width %d does not match generator groups "
                "(expected %d)." % (int(W_big.shape[1]), sum(widths))
            )
        new_weights = []
        new_biases = []
        offset = 0
        for original in generator.weights:
            width = int(original.shape[1])
            Wg = np.asarray(
                W_big[:, offset:offset + width], dtype=DEFAULT_DTYPE
            )
            bg = np.asarray(
                b_big[offset:offset + width], dtype=DEFAULT_DTYPE
            )
            if Wg.shape != original.shape:
                raise ValueError(
                    "Learned weight shape %s does not match group shape %s."
                    % (Wg.shape, original.shape)
                )
            new_weights.append(np.ascontiguousarray(Wg))
            new_biases.append(np.ascontiguousarray(bg))
            offset += width
        generator.weights = new_weights
        generator.biases = new_biases

    # ------------------------------------------------------------------
    #  Node-learning extension hooks (shared by BLS variants)
    # ------------------------------------------------------------------

    def _node_learning_input(self, X_in):
        """Mapping-stage input used during node learning and refresh."""
        return X_in

    def _node_learning_enhance_forward(self, mapping_activation):
        """Differentiable enhancement-stage input transform.

        Returns ``(enhance_input, cache)``; the default is the identity.
        """
        return mapping_activation, None

    def _node_learning_enhance_backward(self, grad_enhance_input, cache):
        """Backpropagate through ``_node_learning_enhance_forward``."""
        return grad_enhance_input

    def _enhancement_input_for_learning(self, mapping_nodes):
        """Enhancement-generator input used when refreshing nodes."""
        return mapping_nodes

    def _refresh_variant_node_state_after_learning(
        self, X_in, mapping_nodes, Y
    ):
        """Hook for variant-specific state derived from node activations.

        Subclasses with calibrated transforms that depend on mapping nodes
        (for example AttnBLS enhancement attention) can override this and
        refresh that state once the learned weights have been written back.
        """
        return None

    def _fit_learnable_node_weights(self, X_in, Y):
        """Train mapping/enhancement node weights and refresh node outputs."""
        mapping = self.mapping_generator
        enhance = self.enhance_generator
        if not mapping.weights or not enhance.weights:
            raise RuntimeError(
                "Node generators must be initialized before node learning."
            )
        W1 = np.hstack(
            [np.asarray(w, dtype=DEFAULT_DTYPE) for w in mapping.weights]
        )
        b1 = np.concatenate(
            [np.asarray(b, dtype=DEFAULT_DTYPE) for b in mapping.biases]
        )
        W2 = np.hstack(
            [np.asarray(w, dtype=DEFAULT_DTYPE) for w in enhance.weights]
        )
        b2 = np.concatenate(
            [np.asarray(b, dtype=DEFAULT_DTYPE) for b in enhance.biases]
        )
        # Independent RNG for the learning order/temporary head so node
        # learning does not perturb the generator RNG state.
        if isinstance(self.random_state, (int, np.integer)):
            seed = int(self.random_state)
        else:
            seed = 0
        rng = np.random.RandomState(seed)
        X_learning = np.asarray(
            self._node_learning_input(X_in), dtype=DEFAULT_DTYPE
        )
        W1, b1, W2, b2 = _train_learnable_node_weights(
            X_learning,
            Y,
            W1,
            b1,
            W2,
            b2,
            self.mapping_function,
            self.enhance_function,
            int(self.node_learning_epochs),
            int(self.node_learning_batch_size),
            float(self.node_learning_learning_rate),
            float(self.node_learning_weight_decay),
            rng,
            enhance_forward=self._node_learning_enhance_forward,
            enhance_backward=self._node_learning_enhance_backward,
        )
        self._set_generator_weights(mapping, W1, b1)
        self._set_generator_weights(enhance, W2, b2)
        mapping.sparse_weights = None
        enhance.sparse_weights = None

        # Rebuild node outputs through the same pipeline used at prediction
        # time. The first pass feeds the refresh hook, whose calibrated state
        # (for example variant attention) may change the mapping transform, so
        # the mapping nodes are recomputed afterwards.
        mapping_input = self._node_learning_input(X_in)
        mapping_nodes = mapping.transform(mapping_input)
        self._refresh_variant_node_state_after_learning(
            X_in, mapping_nodes, Y
        )
        mapping_input = self._node_learning_input(X_in)
        mapping_nodes = mapping.transform(mapping_input)
        enhance_input = np.asarray(
            self._enhancement_input_for_learning(mapping_nodes),
            dtype=DEFAULT_DTYPE,
        )
        enhance.refit_output_transforms(enhance_input)
        enhance_nodes = enhance.transform(enhance_input)
        return (
            np.asarray(mapping_nodes, dtype=DEFAULT_DTYPE),
            np.asarray(enhance_nodes, dtype=DEFAULT_DTYPE),
        )

    def _maybe_learn_node_weights(
        self, X_in, Y, mapping_nodes, enhance_nodes
    ):
        """Apply learnable-node training when ``node_mode == 'learn'``."""
        if not self._node_learning_enabled():
            return mapping_nodes, enhance_nodes
        mapping_nodes, enhance_nodes = self._fit_learnable_node_weights(
            X_in, Y
        )
        self._mapping_nodes = mapping_nodes
        if self.use_sparse:
            mapping_input = self._node_learning_input(X_in)
            pinvX = self._compute_pinv(mapping_input)
            self.mapping_generator.sparse_weights = pinvX @ mapping_nodes
        return mapping_nodes, enhance_nodes

    def _transform_label_aware_features(self, X):
        """Compute fitted label-aware hidden features for ``X``."""
        W1 = getattr(self, "label_aware_W1_", None)
        if W1 is None:
            return None
        X_sup = self._apply_supervised_preprocess(X)
        hidden = np.maximum(
            np.asarray(X_sup, dtype=DEFAULT_DTYPE) @ W1
            + self.label_aware_b1_,
            0.0,
        )
        return hidden.astype(DEFAULT_DTYPE, copy=False)

    def _attach_label_aware_features(self, base_nodes, hidden_nodes):
        """Prepend label-aware columns so incremental appends stay aligned."""
        if hidden_nodes is None:
            return base_nodes
        return np.hstack((hidden_nodes, base_nodes)).astype(
            DEFAULT_DTYPE, copy=False
        )

    def _transform_nodes(self, X):
        X_in = self._apply_input_preprocess(X)
        mapping_nodes = self.mapping_generator.transform(X_in)
        enhance_nodes = self.enhance_generator.transform(mapping_nodes)
        base_nodes = self._combine_nodes(mapping_nodes, enhance_nodes)
        return self._attach_label_aware_features(
            base_nodes, self._transform_label_aware_features(X)
        )

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def fit(self, X, y, sample_weight=None):
        """Train the BLS model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,) or (n_samples, n_classes)
        sample_weight : array-like of shape (n_samples,), optional
            Non-negative per-sample weights applied to the ridge loss.

        Returns
        -------
        self
        """
        X = check_array(X, ensure_2d=True, dtype=DEFAULT_DTYPE)
        if X.shape[0] == 0:
            raise ValueError("Empty input data passed to fit().")

        self._validate_hyperparameters()
        feat_size, enhance_size = self._resolve_node_sizes(X)
        Y, labels = self._prepare_targets(y, X.shape[0])
        weights = self._prepare_sample_weight(sample_weight, X.shape[0])

        if self.is_fitted:
            self.reset()
        self._init_feature_learning_state()
        self._rng = check_random_state(self.random_state)
        self.n_features_in_ = X.shape[1]
        self.feature_size_ = feat_size
        self.enhance_size_ = enhance_size
        self._sample_weight = weights

        # Optional input representation and centering / L2 normalization.
        X_in = self._fit_input_preprocess(X, labels=labels)

        # 1. Feature / mapping nodes.
        mapping_nodes = self._generate_mapping_nodes(X_in, feat_size)
        self._mapping_nodes = mapping_nodes

        # Optional sparse autoencoder shortcut for feature nodes.
        if self.use_sparse:
            pinvX = self._compute_pinv(X_in)
            self.mapping_generator.sparse_weights = pinvX @ mapping_nodes

        # 2. Enhancement nodes (orthogonalized per group).
        enhance_nodes = self._generate_enhance_nodes(mapping_nodes, enhance_size)

        # 2b. Optional end-to-end learning of node projection weights.
        mapping_nodes, enhance_nodes = self._maybe_learn_node_weights(
            X_in, Y, mapping_nodes, enhance_nodes
        )

        # 3. Optional label-aware hidden features prepended to the nodes.
        label_aware_hidden = self._fit_label_aware_features(X, Y)

        # 4. Concatenate and solve the ridge readout, caching the Cholesky
        #    factor from the same factorization for incremental updates.
        base_nodes = self._combine_nodes(mapping_nodes, enhance_nodes)
        A = self._attach_label_aware_features(base_nodes, label_aware_hidden)
        A_fit, Y_fit = self._apply_sample_weight(A, Y, weights)
        self.W, self._chol_L = self._ridge_solve(
            A_fit, Y_fit, return_factor=True
        )
        self._A_for_incremental = A
        self._Y_for_incremental = Y
        self.feature_dim_ = int(A.shape[1])
        self.is_fitted = True
        return self

    def _resolve_incremental_weights(self, sample_weight, n_samples):
        if sample_weight is not None:
            return self._prepare_sample_weight(sample_weight, n_samples)
        stored = self._sample_weight
        if stored is not None and stored.shape[0] != n_samples:
            raise ValueError(
                "Stored sample_weight has length %d but X has %d samples; "
                "pass sample_weight explicitly for this data."
                % (stored.shape[0], n_samples)
            )
        return stored

    def _ensure_rng(self):
        rng = getattr(self, "_rng", None)
        if rng is None:
            rng = check_random_state(self.random_state)
            self._rng = rng
        return rng

    def add_enhancement_nodes(self, X, y, num_nodes=5, sample_weight=None):
        """Add a new group of enhancement nodes incrementally.

        New nodes are generated on the current data with the fitted mapping
        generator, orthogonalized like the initial enhancement groups, and
        the readout is updated via a Schur-complement ridge update using the
        cached Cholesky factor (or a full solve when no factor is available).
        """
        self._check_fitted()
        X = self._check_X(X)
        num_nodes = _validate_integer(num_nodes, "num_nodes", minimum=0)
        if num_nodes <= 0:
            return self
        if num_nodes > X.shape[0]:
            raise ValueError(
                "num_nodes must not exceed the number of samples when "
                "enhancement outputs are orthogonalized."
            )

        Y, _ = self._prepare_targets(y, X.shape[0])
        weights = self._resolve_incremental_weights(sample_weight, X.shape[0])

        mapping_nodes = self.mapping_generator.transform(
            self._apply_input_preprocess(X)
        )
        current_enhance = self.enhance_generator.transform(mapping_nodes)
        new_nodes = self.enhance_generator.add_group(
            mapping_nodes, num_nodes, rng=self._ensure_rng()
        )

        base_old = self._combine_nodes(mapping_nodes, current_enhance)
        A_old = self._attach_label_aware_features(
            base_old, self._transform_label_aware_features(X)
        )
        A_old_fit, Y_fit = self._apply_sample_weight(A_old, Y, weights)
        H_new_fit = self._weight_matrix(new_nodes, weights)
        A_new = np.hstack((A_old, new_nodes)).astype(DEFAULT_DTYPE, copy=False)

        if self._chol_L is not None:
            self.W, self._chol_L = self._incremental_ridge_update(
                A_old_fit,
                H_new_fit,
                Y_fit,
                self._chol_L,
                return_factor=True,
            )
        else:
            A_new_fit = np.hstack((A_old_fit, H_new_fit))
            self.W, self._chol_L = self._ridge_solve(
                A_new_fit, Y_fit, return_factor=True
            )

        self._mapping_nodes = mapping_nodes
        self._A_for_incremental = A_new
        self._Y_for_incremental = Y
        self.feature_dim_ = int(A_new.shape[1])
        return self

    def __sklearn_is_fitted__(self):
        """Fitted-state protocol used by scikit-learn utilities."""
        return bool(self.is_fitted)

    def transform(self, X):
        """Return the concatenated mapping/enhancement features of ``X``."""
        self._check_fitted()
        X = self._check_X(X)
        return self._transform_nodes(X)

    def decision_function(self, X):
        """Raw linear readout scores of shape ``(n_samples, n_classes)``."""
        return self.transform(X) @ self.W

    def predict_proba(self, X):
        """Softmax class probabilities (numerically stable, float64)."""
        return softmax(self.decision_function(X), axis=1)

    def predict_log_proba(self, X):
        """Log of :meth:`predict_proba` (numerically stable, float64)."""
        return log_softmax(self.decision_function(X), axis=1)

    def predict(self, X):
        """Hard class predictions."""
        scores = self.decision_function(X)
        return np.argmax(scores, axis=1).astype(np.int64, copy=False)

    def score(self, X, y, sample_weight=None):
        """Mean accuracy of ``predict(X)`` against labels ``y``."""
        y_true = np.asarray(y)
        if y_true.ndim == 2:
            y_true = np.argmax(y_true, axis=1)
        return float(
            accuracy_score(y_true, self.predict(X), sample_weight=sample_weight)
        )

    def reset(self):
        """Reset model state for re-training."""
        self.W = None
        self._create_generators()
        self.is_fitted = False
        self._mapping_nodes = None
        self._chol_L = None
        self._A_for_incremental = None
        self._Y_for_incremental = None
        self._sample_weight = None
        self._rng = None
        self.feature_size_ = None
        self.enhance_size_ = None
        self.feature_dim_ = None
        self._init_feature_learning_state()
        if hasattr(self, "n_features_in_"):
            del self.n_features_in_
