"""Attention-mapped Broad Learning System (AttnMapBLS).

Motivation
----------
A standard BLS mapping layer computes ``phi(X W + b)`` with random, frozen
projections and an element-wise nonlinearity: the mapping directions are
content-independent, node groups do not interact, and enhancement nodes mix
mapping columns with random weights.  The earlier :class:`AttnBLS` variant
gates columns with a calibrated Fisher prior, which is mostly a diagonal
rescaling that a closed-form ridge readout can absorb.

AttnMapBLS replaces part of the mapping with a **content-based attention
feature bank** built on training-calibrated anchors.  For a stage matrix
``A`` (``X`` for mapping, ``Z`` for enhancement) with ``d`` columns:

1. Standardize columns and project to ``r`` leading principal components
   (optionally whitened): ``q = ((A - mean) / std) P``.
2. Build ``K`` data anchors ``M`` in the projected space from class
   prototypes and/or k-means centers calculated on the training split.
3. Compute per-sample attention over anchors::

       alpha_k(a) = softmax_k( <q(a), M_k> / (sqrt(r) * tau) )

4. Emit new features that the linear readout cannot obtain by merely
   re-weighting existing columns:

   * ``alpha`` (K dims): soft anchor assignment;
   * ``smooth = alpha M`` (r dims): prototype-smoothed location;
   * ``residual = q - smooth`` (r dims): data-adaptive local deviation;
   * ``value = alpha V`` (``value_dim`` dims): attention value aggregation,
     where ``V_k = activation(M_k W_v + b_v)`` are fixed random nonlinear
     anchor embeddings.

All statistics (projection, anchors, value bank) are fitted once on the
training split and reused inductively, so the whole model still ends in the
usual closed-form ridge readout and keeps incremental enhancement updates.

With ``attention_stages="none"`` no attention features are emitted and the
model is exactly :class:`~src.model.bls.BLS`.
"""

import numpy as np
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_array

from .bls import BLS, _validate_integer
from .node_generator import DEFAULT_DTYPE, get_activation


_STAGES = ("mapping", "enhancement")
_ANCHOR_MODES = ("prototype", "kmeans", "both")
_PROJECTIONS = ("pca", "fisher")
_INPUT_CALIBRATIONS = ("none", "fisher")
_CHUNK_ELEMENTS = 2_000_000


def _standardize_columns(A):
    A = np.asarray(A)
    m = int(A.shape[1])
    mean = np.zeros(m, dtype=np.float64)
    var = np.zeros(m, dtype=np.float64)
    n = A.shape[0]
    if n == 0:
        return mean, np.ones(m, dtype=np.float64)
    chunk = max(1, min(n, _CHUNK_ELEMENTS // max(1, m)))
    for start in range(0, n, chunk):
        block = np.asarray(A[start:start + chunk], dtype=np.float64)
        mean += block.sum(axis=0)
    mean /= n
    for start in range(0, n, chunk):
        block = np.asarray(A[start:start + chunk], dtype=np.float64)
        centered = block - mean[None, :]
        var += np.einsum("ij,ij->j", centered, centered)
    var /= n
    std = np.sqrt(np.maximum(var, 0.0))
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def _labels_from_targets(Y):
    """Return integer class labels if ``Y`` looks one-hot, else ``None``."""
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim != 2:
        return None
    if not np.all((Y == 0.0) | (Y == 1.0)):
        return None
    if not np.allclose(Y.sum(axis=1), 1.0):
        return None
    return np.argmax(Y, axis=1).astype(np.int64, copy=False)


def _kmeans_centers(A, k, rng, n_iters=15):
    """Small deterministic k-means++ implementation (no sklearn dependency)."""
    A = np.asarray(A, dtype=np.float64)
    n, d = A.shape
    k = int(min(max(0, k), n))
    if k <= 0:
        return np.empty((0, d), dtype=np.float64)
    centers = np.empty((k, d), dtype=np.float64)
    first = int(rng.randint(n))
    centers[0] = A[first]
    closest = np.sum((A - centers[0]) ** 2, axis=1)
    for j in range(1, k):
        total = float(closest.sum())
        if not np.isfinite(total) or total <= 0.0:
            idx = int(rng.randint(n))
        else:
            probs = closest / total
            idx = int(rng.choice(n, p=probs))
        centers[j] = A[idx]
        dist = np.sum((A - centers[j]) ** 2, axis=1)
        closest = np.minimum(closest, dist)

    chunk = max(1, min(n, _CHUNK_ELEMENTS // max(1, k)))
    labels = np.empty(n, dtype=np.int64)
    one_hot = np.zeros((n, k), dtype=np.float64)
    row_idx = np.arange(n)
    for _ in range(int(n_iters)):
        c_sq = np.sum(centers ** 2, axis=1)
        for start in range(0, n, chunk):
            block = A[start:start + chunk]
            dist = (
                np.sum(block ** 2, axis=1)[:, None]
                + c_sq[None, :]
                - 2.0 * (block @ centers.T)
            )
            labels[start:start + chunk] = np.argmin(dist, axis=1)
        one_hot.fill(0.0)
        one_hot[row_idx, labels] = 1.0
        counts = one_hot.sum(axis=0)
        sums = one_hot.T @ A
        new_centers = centers.copy()
        nonempty = counts > 0
        new_centers[nonempty] = sums[nonempty] / counts[nonempty, None]
        if np.allclose(new_centers, centers, atol=1e-7, rtol=1e-7):
            centers = new_centers
            break
        centers = new_centers
    return centers


class AttnMapBLS(BLS):
    """Broad Learning System with anchor-attention mapping features.

    Extra parameters (all base BLS parameters are supported unchanged):
    attention_stages : str or iterable, default ``"both"``
        ``"both"``/``"all"``, ``"mapping"``, ``"enhancement"``, ``"none"``
        or an iterable of stage names.
    attention_anchor_mode : str, default ``"both"``
        Anchor source: ``"prototype"`` (per-class training means),
        ``"kmeans"`` (training k-means centers) or ``"both"``.
    attention_n_anchors : int, default 32
        Maximum number of attention anchors per stage.
    attention_rank : int, default 64
        Number of PCA components kept for the attention projection.
    attention_value_dim : int, default 64
        Width of the random nonlinear anchor value bank (``0`` disables the
        value aggregation component).
    attention_temperature : float, default 1.0
        Softmax temperature ``tau`` (positive).
    attention_whiten : bool, default True
        Whether to whiten the PCA projection used for attention scores.
    attention_kmeans_iters : int, default 15
        Lloyd iterations for k-means anchor construction.
    attention_projection : {"pca", "fisher"}, default "pca"
        Projection used for attention queries/keys. ``"fisher"`` builds a
        supervised between/within-class Fisher (LDA) subspace from the training
        labels, aligning attention directions with class-discriminative
        structure instead of unlabeled PCA variance.
    attention_fisher_reg : float, default 0.1
        Relative ridge regularization on the within-class covariance when
        ``attention_projection="fisher"``.
    attention_input_calibration : {"none", "fisher"}, default "none"
        Optional calibration of the random-mapping input. ``"fisher"``
        appends the standardized between/within-class Fisher (LDA) coordinates
        of the training split (at most ``n_classes - 1`` columns) to the
        preprocessed input, so random mapping directions can utilize the
        discriminative subspace without increasing the mapping output width.
        The readout still solves the same closed-form ridge problem.
    attention_input_scale : float, default 0.5
        Scale applied to the appended Fisher coordinates when
        ``attention_input_calibration="fisher"``.
    attention_input_reg : float, default 0.01
        Relative ridge regularization on the within-class covariance used
        when fitting the Fisher coordinates for input calibration. Kept
        separate from ``attention_fisher_reg`` because sharp discriminative
        directions work best for input calibration while attention queries
        often prefer stronger regularization.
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
        attention_stages="both",
        attention_anchor_mode="both",
        attention_n_anchors=32,
        attention_rank=64,
        attention_value_dim=64,
        attention_temperature=1.0,
        attention_whiten=True,
        attention_kmeans_iters=15,
        attention_projection="pca",
        attention_fisher_reg=0.1,
        attention_input_calibration="none",
        attention_input_scale=0.5,
        attention_input_reg=0.01,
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
        super().__init__(
            feature_times=feature_times,
            enhance_times=enhance_times,
            n_classes=n_classes,
            mapping_function=mapping_function,
            enhance_function=enhance_function,
            feature_size=feature_size,
            reg=reg,
            use_sparse=use_sparse,
            enhance_size=enhance_size,
            random_state=random_state,
            input_preprocess=input_preprocess,
            input_representation=input_representation,
            fisher_reg=fisher_reg,
            residual_components=residual_components,
            residual_energy_ratio=residual_energy_ratio,
            supervised_features=supervised_features,
            supervised_epochs=supervised_epochs,
            supervised_batch_size=supervised_batch_size,
            supervised_learning_rate=supervised_learning_rate,
            supervised_weight_decay=supervised_weight_decay,
            supervised_preprocess=supervised_preprocess,
            node_mode=node_mode,
            learnable_nodes=learnable_nodes,
            node_learning_epochs=node_learning_epochs,
            node_learning_batch_size=node_learning_batch_size,
            node_learning_learning_rate=node_learning_learning_rate,
            node_learning_weight_decay=node_learning_weight_decay,
            **kwargs,
        )
        self.attention_stages = attention_stages
        self.attention_anchor_mode = attention_anchor_mode
        self.attention_n_anchors = attention_n_anchors
        self.attention_rank = attention_rank
        self.attention_value_dim = attention_value_dim
        self.attention_temperature = attention_temperature
        self.attention_whiten = attention_whiten
        self.attention_kmeans_iters = attention_kmeans_iters
        self.attention_projection = attention_projection
        self.attention_fisher_reg = attention_fisher_reg
        self.attention_input_calibration = attention_input_calibration
        self.attention_input_scale = attention_input_scale
        self.attention_input_reg = attention_input_reg
        self._init_attention_map_state()

    # ------------------------------------------------------------------
    #  State / validation
    # ------------------------------------------------------------------

    def _init_attention_map_state(self):
        self.attention_stages_ = None
        self._mapping_attention_bank_ = None
        self._enhancement_attention_bank_ = None
        self._mapping_input_mode_ = "none"
        self._fisher_input_mean_ = None
        self._fisher_input_std_ = None
        self._fisher_input_proj_ = None

    def _resolve_attention_stages(self):
        spec = self.attention_stages
        if spec is None:
            return ()
        if isinstance(spec, (bool, np.bool_)):
            return _STAGES if bool(spec) else ()
        if isinstance(spec, str):
            text = spec.strip().lower()
            if text in ("", "none", "off", "false"):
                return ()
            if text in ("both", "all"):
                return _STAGES
            parts = [p.strip() for p in text.replace("+", ",").split(",")
                     if p.strip()]
        else:
            try:
                parts = [str(p).strip().lower() for p in spec]
            except TypeError as exc:
                raise ValueError(
                    "attention_stages must be a string or iterable, got %r"
                    % (spec,)
                ) from exc
        selected = set()
        for part in parts:
            if part not in _STAGES:
                raise ValueError(
                    "Unknown attention stage %r. Available: %s"
                    % (part, ", ".join(_STAGES))
                )
            selected.add(part)
        return tuple(s for s in _STAGES if s in selected)

    @staticmethod
    def _positive_int(name, value):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("%s must be a positive integer." % name)
        try:
            ivalue = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "%s must be a positive integer." % name
            ) from exc
        if ivalue != value or ivalue <= 0:
            raise ValueError("%s must be a positive integer." % name)
        return ivalue

    @staticmethod
    def _non_negative_int(name, value):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("%s must be a non-negative integer." % name)
        try:
            ivalue = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "%s must be a non-negative integer." % name
            ) from exc
        if ivalue != value or ivalue < 0:
            raise ValueError("%s must be a non-negative integer." % name)
        return ivalue

    def _validate_attention_map_hyperparameters(self):
        if not isinstance(self.attention_anchor_mode, str):
            raise ValueError(
                "attention_anchor_mode must be one of %s" % (_ANCHOR_MODES,)
            )
        mode = self.attention_anchor_mode.strip().lower()
        if mode not in _ANCHOR_MODES:
            raise ValueError(
                "Unknown attention_anchor_mode %r. Available: %s"
                % (self.attention_anchor_mode, ", ".join(_ANCHOR_MODES))
            )
        n_anchors = self._positive_int(
            "attention_n_anchors", self.attention_n_anchors
        )
        rank = self._positive_int("attention_rank", self.attention_rank)
        kmeans_iters = self._positive_int(
            "attention_kmeans_iters", self.attention_kmeans_iters
        )
        value_dim = self._non_negative_int(
            "attention_value_dim", self.attention_value_dim
        )
        try:
            tau = float(self.attention_temperature)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "attention_temperature must be numeric."
            ) from exc
        if not np.isfinite(tau) or tau <= 0.0:
            raise ValueError("attention_temperature must be positive.")
        if not isinstance(self.attention_projection, str):
            raise ValueError(
                "attention_projection must be one of %s" % (_PROJECTIONS,)
            )
        projection = self.attention_projection.strip().lower()
        if projection not in _PROJECTIONS:
            raise ValueError(
                "Unknown attention_projection %r. Available: %s"
                % (self.attention_projection, ", ".join(_PROJECTIONS))
            )
        try:
            fisher_reg = float(self.attention_fisher_reg)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "attention_fisher_reg must be numeric."
            ) from exc
        if not np.isfinite(fisher_reg) or fisher_reg < 0.0:
            raise ValueError(
                "attention_fisher_reg must be non-negative."
            )
        if not isinstance(self.attention_input_calibration, str):
            raise ValueError(
                "attention_input_calibration must be one of %s"
                % (_INPUT_CALIBRATIONS,)
            )
        input_calibration = self.attention_input_calibration.strip().lower()
        if input_calibration not in _INPUT_CALIBRATIONS:
            raise ValueError(
                "Unknown attention_input_calibration %r. Available: %s"
                % (
                    self.attention_input_calibration,
                    ", ".join(_INPUT_CALIBRATIONS),
                )
            )
        try:
            input_scale = float(self.attention_input_scale)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "attention_input_scale must be numeric."
            ) from exc
        if not np.isfinite(input_scale) or input_scale <= 0.0:
            raise ValueError("attention_input_scale must be positive.")
        try:
            input_reg = float(self.attention_input_reg)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "attention_input_reg must be numeric."
            ) from exc
        if not np.isfinite(input_reg) or input_reg < 0.0:
            raise ValueError("attention_input_reg must be non-negative.")
        return {
            "anchor_mode": mode,
            "projection": projection,
            "n_anchors": n_anchors,
            "rank": rank,
            "value_dim": value_dim,
            "temperature": tau,
            "kmeans_iters": kmeans_iters,
            "fisher_reg": fisher_reg,
            "input_calibration": input_calibration,
            "input_scale": input_scale,
            "input_reg": input_reg,
        }

    def _validate_hyperparameters(self):
        super()._validate_hyperparameters()
        self._validate_attention_map_hyperparameters()

    # ------------------------------------------------------------------
    #  Anchor bank fitting / attention features
    # ------------------------------------------------------------------

    def _attention_rng(self):
        state = self.random_state
        if isinstance(state, (int, np.integer)):
            return np.random.RandomState(int(state) + 7919)
        rng = check_random_state(state)
        return np.random.RandomState(int(rng.randint(0, 2 ** 31 - 1)))

    @staticmethod
    def _project_block(A, mean, std, proj):
        block = np.asarray(A, dtype=np.float64)
        z = (block - mean[None, :]) / std[None, :]
        return z @ proj

    def _fit_mapping_input_calibration(self, X_pre, Y):
        """Optionally append supervised Fisher coordinates to mapping input."""
        params = self._validate_attention_map_hyperparameters()
        self._mapping_input_mode_ = "none"
        self._fisher_input_mean_ = None
        self._fisher_input_std_ = None
        self._fisher_input_proj_ = None
        if params["input_calibration"] != "fisher":
            return X_pre
        labels = _labels_from_targets(Y)
        if labels is None or len(np.unique(labels)) <= 1:
            return X_pre
        A = np.asarray(X_pre)
        mean, std = _standardize_columns(A)
        proj, _ = self._fit_fisher_projection(
            A,
            mean,
            std,
            labels,
            A.shape[1],
            params["input_reg"],
        )
        self._mapping_input_mode_ = "fisher"
        self._fisher_input_mean_ = mean
        self._fisher_input_std_ = std
        self._fisher_input_proj_ = proj
        return self._apply_mapping_input_calibration(X_pre)

    def _apply_mapping_input_calibration(self, X_pre):
        """Map preprocessed input to the (possibly calibrated) mapping input."""
        if self._mapping_input_mode_ != "fisher":
            return X_pre
        A = np.asarray(X_pre, dtype=DEFAULT_DTYPE)
        n, d = A.shape
        proj = self._fisher_input_proj_
        rank = int(proj.shape[1])
        scale = float(self.attention_input_scale)
        out = np.empty((n, d + rank), dtype=DEFAULT_DTYPE)
        mean = self._fisher_input_mean_
        std = self._fisher_input_std_
        chunk = max(1, min(n, _CHUNK_ELEMENTS // max(1, d + rank)))
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            block = A[start:end]
            q = self._project_block(block, mean, std, proj)
            out[start:end, :d] = block
            out[start:end, d:] = (q * scale).astype(DEFAULT_DTYPE, copy=False)
        return out

    def _fit_fisher_projection(
        self, A, mean, std, labels, max_rank, fisher_reg
    ):
        """Supervised between/within-class Fisher (LDA) projection."""
        n, d = A.shape
        classes = np.unique(labels)
        n_classes = int(classes.max()) + 1
        counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
        sums = np.zeros((n_classes, d), dtype=np.float64)
        chunk = max(1, min(n, _CHUNK_ELEMENTS // max(1, d)))
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            block = np.asarray(A[start:end], dtype=np.float64)
            z = (block - mean[None, :]) / std[None, :]
            block_labels = labels[start:end]
            for c in np.unique(block_labels):
                sums[c] += z[block_labels == c].sum(axis=0)
        class_means = sums / np.maximum(counts[:, None], 1.0)
        global_mean = sums.sum(axis=0) / max(1, n)

        Sb = np.zeros((d, d), dtype=np.float64)
        for c in classes:
            diff = class_means[c] - global_mean
            Sb += counts[c] * np.outer(diff, diff)
        Sw = np.zeros((d, d), dtype=np.float64)
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            block = np.asarray(A[start:end], dtype=np.float64)
            z = (block - mean[None, :]) / std[None, :]
            centered = z - class_means[labels[start:end]]
            Sw += centered.T @ centered
        Sw /= max(1, n)
        Sb /= max(1, n)
        reg = float(fisher_reg) * float(np.trace(Sw)) / max(1, d)
        reg = max(reg, 1e-8)
        Sw_reg = Sw + reg * np.eye(d, dtype=np.float64)
        sw_vals, sw_vecs = np.linalg.eigh(Sw_reg)
        sw_vals = np.maximum(sw_vals, 1e-12)
        whiten = (sw_vecs / np.sqrt(sw_vals)[None, :]) @ sw_vecs.T
        M = whiten @ Sb @ whiten
        evals, evecs = np.linalg.eigh(M)
        order = np.argsort(evals)[::-1]
        max_rank_eff = min(
            int(max_rank), d, max(1, len(classes) - 1),
        )
        keep = order[:max_rank_eff]
        proj = whiten @ evecs[:, keep]

        # Standardize projected coordinates to unit training variance.
        sq = np.zeros(proj.shape[1], dtype=np.float64)
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            block = np.asarray(A[start:end], dtype=np.float64)
            z = (block - mean[None, :]) / std[None, :]
            q = z @ proj
            sq += np.einsum("ij,ij->j", q, q)
        coord_std = np.sqrt(np.maximum(sq / max(1, n), 0.0))
        coord_std = np.where(coord_std < 1e-8, 1.0, coord_std)
        proj = proj / coord_std[None, :]
        return np.asarray(proj, dtype=np.float64), int(proj.shape[1])

    def _fit_stage_bank(self, A, Y, activation_name):
        A = np.asarray(A, dtype=DEFAULT_DTYPE)
        n, d = A.shape
        params = self._validate_attention_map_hyperparameters()
        mean, std = _standardize_columns(A)
        labels = _labels_from_targets(Y)
        rank = int(min(params["rank"], d, max(1, n - 1)))

        if (
            params["projection"] == "fisher"
            and labels is not None
            and len(np.unique(labels)) > 1
        ):
            proj, rank = self._fit_fisher_projection(
                A, mean, std, labels, params["rank"], params["fisher_reg"]
            )
        else:
            # Unsupervised PCA projection on standardized columns.
            cov = np.zeros((d, d), dtype=np.float64)
            chunk = max(1, min(n, _CHUNK_ELEMENTS // max(1, d)))
            for start in range(0, n, chunk):
                block = np.asarray(A[start:start + chunk], dtype=np.float64)
                z = (block - mean[None, :]) / std[None, :]
                cov += z.T @ z
            cov /= max(1, n)
            eigvals, eigvecs = np.linalg.eigh(cov)
            order = np.argsort(eigvals)[::-1][:rank]
            top_vals = np.maximum(eigvals[order], 0.0)
            proj = eigvecs[:, order]
            if bool(self.attention_whiten):
                floor = max(float(top_vals[0]) * 1e-3, 1e-8)
                scale = 1.0 / np.sqrt(np.maximum(top_vals, floor))
                proj = proj * scale[None, :]
            proj = np.asarray(proj, dtype=np.float64)

        # Projected training matrix (used for anchors / k-means).
        q_train = np.empty((n, rank), dtype=np.float64)
        chunk = max(1, min(n, _CHUNK_ELEMENTS // max(1, d + rank)))
        for start in range(0, n, chunk):
            q_train[start:start + chunk] = self._project_block(
                A[start:start + chunk], mean, std, proj
            )

        mode = params["anchor_mode"]
        n_anchors = params["n_anchors"]
        anchor_blocks = []
        max_anchors = int(min(n_anchors, n))
        if mode in ("prototype", "both") and labels is not None:
            classes = np.unique(labels)
            protos = np.vstack([
                q_train[labels == c].mean(axis=0) for c in classes
            ])
            anchor_blocks.append(protos)
        n_remaining = max_anchors - sum(b.shape[0] for b in anchor_blocks)
        if mode in ("kmeans", "both") and n_remaining > 0:
            centers = _kmeans_centers(
                q_train,
                n_remaining,
                self._attention_rng(),
                n_iters=params["kmeans_iters"],
            )
            if centers.shape[0] > 0:
                anchor_blocks.append(centers)
        if anchor_blocks:
            anchors = np.vstack(anchor_blocks)
        else:
            # Degenerate fallback (e.g. prototype mode with non one-hot Y).
            anchors = q_train.mean(axis=0, keepdims=True)
        anchors = np.asarray(anchors[:max_anchors], dtype=np.float64)

        # Fixed random nonlinear value embeddings of the anchors.
        value_dim = params["value_dim"]
        values = None
        if value_dim > 0:
            rng_v = self._attention_rng()
            W_v = rng_v.normal(
                scale=1.0 / np.sqrt(max(1, anchors.shape[1])),
                size=(anchors.shape[1], value_dim),
            )
            b_v = rng_v.uniform(-0.5, 0.5, size=(value_dim,))
            activation = get_activation(activation_name)
            values = np.asarray(
                activation(anchors @ W_v + b_v), dtype=np.float64
            )
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

        return {
            "mean": mean,
            "std": std,
            "proj": proj,
            "anchors": anchors,
            "values": values,
            "rank": int(rank),
            "temperature": float(params["temperature"]),
            "projection": params["projection"],
        }

    def _attention_features(self, A, bank):
        """Compute attention-mapping features for a batch matrix ``A``."""
        A = np.asarray(A)
        if A.ndim != 2:
            raise ValueError("Attention-map input must be a 2-D array.")
        n, m = A.shape
        mean = bank["mean"]
        if m != mean.shape[0]:
            raise ValueError(
                "Attention-map stage expects %d columns, got %d."
                % (mean.shape[0], m)
            )
        std = bank["std"]
        proj = bank["proj"]
        anchors = bank["anchors"]
        values = bank["values"]
        K, rank = anchors.shape
        value_dim = 0 if values is None else values.shape[1]
        out_dim = K + 2 * rank + value_dim
        out = np.empty((n, out_dim), dtype=DEFAULT_DTYPE)
        if n == 0:
            return out
        tau = float(bank.get("temperature", self.attention_temperature))
        score_scale = 1.0 / (np.sqrt(float(max(1, rank))) * tau)
        anchors_T = anchors.T

        chunk = max(1, min(n, _CHUNK_ELEMENTS // max(1, m + rank + K)))
        for start in range(0, n, chunk):
            block = np.asarray(A[start:start + chunk], dtype=np.float64)
            q = self._project_block(block, mean, std, proj)
            scores = (q @ anchors_T) * score_scale
            scores -= scores.max(axis=1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=1, keepdims=True)
            smooth = scores @ anchors
            residual = q - smooth
            parts = [scores, smooth, residual]
            if values is not None:
                parts.append(scores @ values)
            out[start:start + chunk] = np.hstack(parts).astype(
                DEFAULT_DTYPE, copy=False
            )
        return out

    def _fit_attention_banks(self, X_pre, mapping_nodes, Y):
        stages = getattr(self, "attention_stages_", None) or ()
        self._mapping_attention_bank_ = None
        self._enhancement_attention_bank_ = None
        if "mapping" in stages:
            self._mapping_attention_bank_ = self._fit_stage_bank(
                X_pre, Y, self.mapping_function
            )
        if "enhancement" in stages:
            self._enhancement_attention_bank_ = self._fit_stage_bank(
                mapping_nodes, Y, self.enhance_function
            )

    def _stage_features(self, A, stage):
        stages = getattr(self, "attention_stages_", None) or ()
        if stage not in stages:
            return None
        if stage == "mapping":
            bank = self._mapping_attention_bank_
        else:
            bank = self._enhancement_attention_bank_
        if bank is None:
            return None
        return self._attention_features(A, bank)

    def _assemble_design(self, X_pre, mapping_nodes, enhance_nodes):
        parts = [mapping_nodes, enhance_nodes]
        map_feats = self._stage_features(X_pre, "mapping")
        if map_feats is not None:
            parts.append(map_feats)
        enh_feats = self._stage_features(mapping_nodes, "enhancement")
        if enh_feats is not None:
            parts.append(enh_feats)
        return np.hstack(parts).astype(DEFAULT_DTYPE, copy=False)

    # ------------------------------------------------------------------
    #  Learnable-node hooks / pipeline hooks
    # ------------------------------------------------------------------

    def _refresh_variant_node_state_after_learning(
        self, X_in, mapping_nodes, Y
    ):
        self._fit_attention_banks(X_in, mapping_nodes, Y)

    def _transform_nodes(self, X):
        X_pre = self._apply_input_preprocess(X)
        X_map = self._apply_mapping_input_calibration(X_pre)
        mapping_nodes = self.mapping_generator.transform(X_map)
        enhance_nodes = self.enhance_generator.transform(mapping_nodes)
        base_nodes = self._assemble_design(
            X_pre, mapping_nodes, enhance_nodes
        )
        return self._attach_label_aware_features(
            base_nodes, self._transform_label_aware_features(X)
        )

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def fit(self, X, y, sample_weight=None):
        """Fit AttnMapBLS with anchors calibrated on the training split."""
        X = check_array(X, ensure_2d=True, dtype=DEFAULT_DTYPE)
        if X.shape[0] == 0:
            raise ValueError("Empty input data passed to fit().")

        self._validate_hyperparameters()
        stages = self._resolve_attention_stages()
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
        self.attention_stages_ = stages

        X_pre = self._fit_input_preprocess(X, labels=labels)
        X_map = self._fit_mapping_input_calibration(X_pre, Y)

        # 1. Random feature / mapping nodes.
        mapping_nodes = self._generate_mapping_nodes(X_map, feat_size)
        self._mapping_nodes = mapping_nodes
        if self.use_sparse:
            pinvX = self._compute_pinv(X_map)
            self.mapping_generator.spW = pinvX @ mapping_nodes

        # 2. Enhancement nodes.
        enhance_nodes = self._generate_enhance_nodes(
            mapping_nodes, enhance_size
        )

        # 2b. Optional learnable node weights.
        mapping_nodes, enhance_nodes = self._maybe_learn_node_weights(
            X_map, Y, mapping_nodes, enhance_nodes
        )

        # 2c. Calibrate anchor-attention banks on final node geometry.
        self._fit_attention_banks(X_pre, mapping_nodes, Y)

        # 3. Optional label-aware hidden features.
        label_aware_hidden = self._fit_label_aware_features(X, Y)

        # 4. Closed-form ridge readout.
        base_nodes = self._assemble_design(
            X_pre, mapping_nodes, enhance_nodes
        )
        A = self._attach_label_aware_features(
            base_nodes, label_aware_hidden
        )
        A_fit, Y_fit = self._apply_sample_weight(A, Y, weights)
        self.W, self._chol_L = self._ridge_solve(
            A_fit, Y_fit, return_factor=True
        )
        self.feature_dim_ = int(A.shape[1])
        self._A_for_incremental = A
        self._Y_for_incremental = Y
        self.is_fitted = True
        return self

    def add_enhancement_nodes(self, X, y, num_nodes=5, sample_weight=None):
        """Incrementally add orthogonalized enhancement nodes.

        Existing anchor banks are reused so the incremental nodes live in the
        same attention-augmented representation as :meth:`fit`.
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

        X_pre = self._apply_input_preprocess(X)
        X_map = self._apply_mapping_input_calibration(X_pre)
        mapping_nodes = self.mapping_generator.transform(X_map)
        current_enhance = self.enhance_generator.transform(mapping_nodes)
        new_nodes = self.enhance_generator.add_group(
            mapping_nodes, num_nodes, rng=self._ensure_rng()
        )

        A_old_base = self._assemble_design(
            X_pre, mapping_nodes, current_enhance
        )
        A_old = self._attach_label_aware_features(
            A_old_base, self._transform_label_aware_features(X)
        )
        A_old_fit, Y_fit = self._apply_sample_weight(A_old, Y, weights)
        H_new_fit = self._weight_matrix(new_nodes, weights)
        A_new = np.hstack((A_old, new_nodes)).astype(
            DEFAULT_DTYPE, copy=False
        )

        if self._chol_L is not None:
            self.W, self._chol_L = self._incremental_ridge_update(
                A_old_fit,
                H_new_fit,
                np.asarray(Y_fit, dtype=np.float64),
                self._chol_L,
                return_factor=True,
            )
        else:
            A_new_fit = np.hstack((A_old_fit, H_new_fit))
            self.W = self._ridge_solve(A_new_fit, Y_fit)

        self._mapping_nodes = mapping_nodes
        self._A_for_incremental = A_new
        self._Y_for_incremental = Y
        self.feature_dim_ = int(A_new.shape[1])
        return self

    def reset(self):
        """Reset fitted state including attention anchor banks."""
        super().reset()
        self._init_attention_map_state()
