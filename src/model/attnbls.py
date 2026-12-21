"""Attention-enhanced Broad Learning System (AttnBLS).

AttnBLS keeps the closed-form ridge readout of :class:`BLS` and adds
training-calibrated, sample-adaptive attention gates at both mapping layers:

* ``mapping``: X -> Z, gate the input features before ``phi(X W + b)``.
* ``enhancement``: Z -> H, gate the feature nodes before ``xi(Z V + c)``.

For a stage matrix ``A`` (X or Z) with ``M`` columns:

.. math::

    q_j &= \\operatorname{standardize}(\\eta_j^2), \\quad
    \\eta_j^2 = \\frac{\\sum_c (n_c/n)(\\mu_{c,j}-\\mu_j)^2}{\\sigma_j^2} \\\\
    \\alpha_{ij} &= \\operatorname{softmax}_j(\\bar a_{ij} q_j / \\tau) \\\\
    \\tilde A_{ij} &= A_{ij}(1+\\beta q_j)
        \\bigl(1+\\gamma(M\\alpha_{ij}-1)\\bigr)

where ``q`` is a Fisher/correlation-ratio prior calibrated on the training
split, ``alpha`` is the per-sample attention distribution, and ``beta`` /
``gamma`` control the static prior and dynamic gate.  Both factors are
bounded and centred at one, so an uninformative prior or disabled attention
reduces AttnBLS exactly to BLS.  All calibration statistics are stored at fit
time and reused inductively at inference.

Learnable node weights (``node_mode="learn"``) are inherited from
:class:`~src.model.bls.BLS`; AttnBLS overrides the node-learning hooks so
mapping/enhancement attention is applied in the differentiable feature path
and recalibrated after the learned weights are written back.
"""

import numpy as np
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_array

from .bls import BLS, _validate_integer
from .node_generator import DEFAULT_DTYPE


_STAGES = ("mapping", "enhancement")
_QUERIES = ("fisher", "variance", "random")
_CHUNK_ELEMENTS = 2_000_000


def _standardize_prior(score):
    """Return a zero-mean/unit-std prior (zeros if constant)."""
    score = np.nan_to_num(
        np.asarray(score, dtype=np.float64),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    if score.size == 0:
        return score
    centered = score - float(score.mean())
    std = float(centered.std())
    if not np.isfinite(std) or std < 1e-8:
        return np.zeros_like(centered)
    return np.clip(centered / std, -8.0, 8.0)


class AttnBLS(BLS):
    """Broad Learning System with attention-calibrated mapping layers.

    Extra parameters (all base BLS parameters are supported unchanged):
    attention_stages : str or iterable, default ``"both"``
        ``"both"``/``"all"``, ``"mapping"``, ``"enhancement"``, ``"none"`` or
        an iterable of stage names.
    attention_query : str, default ``"fisher"``
        Prior type: ``"fisher"`` (supervised correlation ratio),
        ``"variance"`` (label-free variance) or ``"random"``.
    attention_scale : float, default 0.1
        Dynamic softmax-gate strength ``gamma`` in ``[0, 1]``.
    attention_prior : float, default 0.2
        Static prior strength ``beta`` (non-negative).
    attention_temperature : float, default 2.0
        Softmax temperature ``tau`` (positive).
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
        attention_query="fisher",
        attention_scale=0.1,
        attention_prior=0.2,
        attention_temperature=2.0,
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
        self.attention_query = attention_query
        self.attention_scale = attention_scale
        self.attention_prior = attention_prior
        self.attention_temperature = attention_temperature
        self._init_attention_state()

    # ------------------------------------------------------------------
    #  State / validation
    # ------------------------------------------------------------------

    def _init_attention_state(self):
        self.attention_stages_ = None
        self.input_attention_ = None
        self.feature_attention_ = None
        self._input_attention_mean_ = None
        self._input_attention_std_ = None
        self._feature_attention_mean_ = None
        self._feature_attention_std_ = None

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

    def _validate_attention_hyperparameters(self):
        if not isinstance(self.attention_query, str):
            raise ValueError("attention_query must be one of %s" % (_QUERIES,))
        query = self.attention_query.strip().lower()
        if query not in _QUERIES:
            raise ValueError(
                "Unknown attention_query %r. Available: %s"
                % (self.attention_query, ", ".join(_QUERIES))
            )
        try:
            scale = float(self.attention_scale)
            prior = float(self.attention_prior)
            tau = float(self.attention_temperature)
        except (TypeError, ValueError) as exc:
            raise ValueError("attention hyperparameters must be numeric.") from exc
        if not np.isfinite(scale) or not 0.0 <= scale <= 1.0:
            raise ValueError("attention_scale must be in [0, 1].")
        if not np.isfinite(prior) or prior < 0.0:
            raise ValueError("attention_prior must be finite and non-negative.")
        if not np.isfinite(tau) or tau <= 0.0:
            raise ValueError("attention_temperature must be positive.")
        return query, scale, prior, tau

    def _validate_hyperparameters(self):
        super()._validate_hyperparameters()
        self._validate_attention_hyperparameters()

    # ------------------------------------------------------------------
    #  Attention calibration
    # ------------------------------------------------------------------

    @staticmethod
    def _column_statistics(A):
        A = np.asarray(A)
        n, m = A.shape
        mean = np.zeros(m, dtype=np.float64)
        var = np.zeros(m, dtype=np.float64)
        if n == 0:
            return mean, var
        chunk = max(1, min(n, _CHUNK_ELEMENTS // max(1, m)))
        sums = np.zeros(m, dtype=np.float64)
        sums_sq = np.zeros(m, dtype=np.float64)
        for start in range(0, n, chunk):
            block = np.asarray(A[start:start + chunk], dtype=np.float64)
            sums += block.sum(axis=0)
            sums_sq += np.einsum("ij,ij->j", block, block)
        mean = sums / n
        var = np.maximum(sums_sq / n - mean * mean, 0.0)
        return mean, var

    def _fisher_prior(self, A, Y, mean, var):
        """Standardized per-column class-discriminative prior."""
        A = np.asarray(A)
        Y = np.asarray(Y, dtype=np.float64)
        n, m = A.shape
        if Y.ndim == 1:
            Y = np.eye(int(self.n_classes), dtype=np.float64)[
                Y.astype(np.int64)
            ]
        if Y.shape[0] != n:
            raise ValueError(
                "X and y have inconsistent numbers of samples: %d vs %d."
                % (n, Y.shape[0])
            )
        safe_var = np.maximum(var, 1e-12)
        chunk = max(1, min(n, _CHUNK_ELEMENTS // max(1, m)))
        one_hot = np.all((Y == 0.0) | (Y == 1.0)) and np.allclose(
            Y.sum(axis=1), 1.0
        )
        if one_hot:
            counts = Y.sum(axis=0)
            class_sums = np.zeros((Y.shape[1], m), dtype=np.float64)
            for start in range(0, n, chunk):
                block = np.asarray(A[start:start + chunk], dtype=np.float64)
                class_sums += Y[start:start + chunk].T @ block
            means = class_sums / np.maximum(counts[:, None], 1e-12)
            weights = counts / float(n)
            between = weights @ ((means - mean[None, :]) ** 2)
            eta = np.clip(between / safe_var, 0.0, 1.0)
        else:
            # General 2-D target matrix: use multiple correlation R^2.
            Y_mean = Y.mean(axis=0)
            Y_c = Y - Y_mean[None, :]
            Y_var = np.maximum((Y_c ** 2).sum(axis=0), 1e-12)
            cov = np.zeros((m, Y.shape[1]), dtype=np.float64)
            for start in range(0, n, chunk):
                block = np.asarray(A[start:start + chunk], dtype=np.float64)
                cov += block.T @ Y_c[start:start + chunk]
            corr = cov / np.sqrt(
                np.maximum(var[:, None] * n, 1e-12) * Y_var[None, :]
            )
            eta = np.clip((corr ** 2).sum(axis=1), 0.0, 1.0)
        return _standardize_prior(eta)

    def _compute_prior(self, A, Y, mean, var, query):
        if query == "fisher":
            return self._fisher_prior(A, Y, mean, var)
        if query == "variance":
            return _standardize_prior(np.log1p(var))
        rng = getattr(self, "_rng", None)
        if rng is None:
            rng = np.random.RandomState(0)
        return _standardize_prior(rng.normal(size=A.shape[1]))

    def _prepare_stage_attention(self, stage, A, Y, query):
        stages = getattr(self, "attention_stages_", None) or ()
        if stage not in stages:
            return
        mean, var = self._column_statistics(A)
        std = np.sqrt(var)
        # Constant training columns must not amplify arbitrary test offsets.
        std = np.where(std < 1e-8, 1.0, std)
        prior = self._compute_prior(A, Y, mean, var, query)
        if stage == "mapping":
            self.input_attention_ = prior
            self._input_attention_mean_ = mean
            self._input_attention_std_ = std
        else:
            self.feature_attention_ = prior
            self._feature_attention_mean_ = mean
            self._feature_attention_std_ = std

    def _attention_config(self, stage):
        stages = getattr(self, "attention_stages_", None) or ()
        if stage not in stages:
            return None
        if stage == "mapping":
            prior = self.input_attention_
            mean = self._input_attention_mean_
            std = self._input_attention_std_
        else:
            prior = self.feature_attention_
            mean = self._feature_attention_mean_
            std = self._feature_attention_std_
        if prior is None or mean is None or std is None:
            return None
        if not np.any(prior):
            return None
        query, scale, beta, tau = self._validate_attention_hyperparameters()
        if scale == 0.0 and beta == 0.0:
            return None
        return prior, mean, std, scale, beta, tau

    def _apply_attention(self, A, stage):
        """Apply the calibrated attention gate for ``stage`` to matrix A."""
        config = self._attention_config(stage)
        A = np.asarray(A)
        if config is None:
            return A
        if A.ndim != 2:
            raise ValueError("Attention input must be a 2-D array.")
        prior, mean, std, scale, beta, tau = config
        if A.shape[1] != prior.shape[0]:
            raise ValueError(
                "Attention stage %r expects %d columns, got %d."
                % (stage, prior.shape[0], A.shape[1])
            )
        n, m = A.shape
        out = np.empty((n, m), dtype=DEFAULT_DTYPE)
        chunk = max(1, min(n, _CHUNK_ELEMENTS // max(1, m)))
        static_gate = np.clip(1.0 + beta * prior, 0.25, 2.0)
        low = max(0.0, 1.0 - scale)
        high = 1.0 + scale
        for start in range(0, n, chunk):
            block = np.asarray(A[start:start + chunk], dtype=np.float64)
            z = (block - mean[None, :]) / std[None, :]
            scores = z * (prior[None, :] / tau)
            scores -= scores.max(axis=1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=1, keepdims=True)
            dynamic_gate = 1.0 + scale * (m * scores - 1.0)
            np.clip(dynamic_gate, low, high, out=dynamic_gate)
            gate = dynamic_gate * static_gate[None, :]
            # Preserve each column's training mean: attention modulates the
            # centered signal rather than also rescaling the common offset.
            # This matters for mean-dominated embeddings (e.g. CLIP features).
            centered = block - mean[None, :]
            out[start:start + chunk] = (
                mean[None, :] + centered * gate
            ).astype(DEFAULT_DTYPE, copy=False)
        return out

    def _apply_attention_with_cache(self, A, stage):
        """Forward attention while caching tensors needed for backward.

        This mirrors :meth:`_apply_attention` exactly for the purposes of
        differentiable node learning (batch-sized inputs are expected).
        """
        config = self._attention_config(stage)
        A = np.asarray(A)
        if config is None:
            return A, None
        if A.ndim != 2:
            raise ValueError("Attention input must be a 2-D array.")
        prior, mean, std, scale, beta, tau = config
        if A.shape[1] != prior.shape[0]:
            raise ValueError(
                "Attention stage %r expects %d columns, got %d."
                % (stage, prior.shape[0], A.shape[1])
            )
        n, m = A.shape
        block = np.asarray(A, dtype=np.float64)
        z = (block - mean[None, :]) / std[None, :]
        scores = z * (prior[None, :] / tau)
        scores -= scores.max(axis=1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=1, keepdims=True)
        raw_dynamic = 1.0 + scale * (m * scores - 1.0)
        low = max(0.0, 1.0 - scale)
        high = 1.0 + scale
        dynamic_gate = np.clip(raw_dynamic, low, high)
        static_gate = np.clip(1.0 + beta * prior, 0.25, 2.0)
        gate = dynamic_gate * static_gate[None, :]
        centered = block - mean[None, :]
        out = (
            mean[None, :] + centered * gate
        ).astype(DEFAULT_DTYPE, copy=False)
        cache = {
            "gate": gate,
            "centered": centered,
            "probs": scores,
            "static_gate": static_gate,
            "c": prior / (std * tau),
            "scale_m": float(scale * m),
            "clip_mask": (
                (raw_dynamic >= low) & (raw_dynamic <= high)
            ).astype(np.float64),
        }
        return out, cache

    def _apply_attention_backward(self, grad_out, cache):
        """Exact gradient of the attention gate w.r.t. its input matrix."""
        if cache is None:
            return grad_out
        G = np.asarray(grad_out, dtype=np.float64)
        gate = cache["gate"]
        centered = cache["centered"]
        probs = cache["probs"]
        static_gate = cache["static_gate"]
        c = cache["c"]
        scale_m = cache["scale_m"]
        clip_mask = cache["clip_mask"]
        u = (
            G
            * centered
            * (static_gate[None, :] * scale_m * clip_mask)
        )
        S = np.sum(u * probs, axis=1, keepdims=True)
        grad_a = G * gate + probs * (u - S) * c[None, :]
        return np.asarray(grad_a, dtype=DEFAULT_DTYPE)

    # ------------------------------------------------------------------
    #  Learnable-node hooks
    # ------------------------------------------------------------------

    def _node_learning_input(self, X_in):
        return self._apply_attention(X_in, "mapping")

    def _node_learning_enhance_forward(self, mapping_activation):
        return self._apply_attention_with_cache(
            mapping_activation, "enhancement"
        )

    def _node_learning_enhance_backward(
        self, grad_enhance_input, cache
    ):
        return self._apply_attention_backward(grad_enhance_input, cache)

    def _enhancement_input_for_learning(self, mapping_nodes):
        return self._apply_attention(mapping_nodes, "enhancement")

    def _refresh_variant_node_state_after_learning(
        self, X_in, mapping_nodes, Y
    ):
        stages = getattr(self, "attention_stages_", None) or ()
        if not stages:
            return
        query, _, _, _ = self._validate_attention_hyperparameters()
        self._prepare_stage_attention("mapping", X_in, Y, query)
        self._prepare_stage_attention(
            "enhancement", mapping_nodes, Y, query
        )

    # ------------------------------------------------------------------
    #  Pipeline hooks
    # ------------------------------------------------------------------

    def _generate_mapping_nodes(self, X, feat_size):
        X_in = self._apply_attention(X, "mapping")
        return self.mapping_generator.generate_nodes(
            X_in, feat_size, int(self.feature_times),
            rng=getattr(self, "_rng", None),
        )

    def _generate_enhance_nodes(self, mapping_nodes, enhance_size):
        Z_in = self._apply_attention(mapping_nodes, "enhancement")
        return self.enhance_generator.generate_nodes(
            Z_in, enhance_size, int(self.enhance_times),
            rng=getattr(self, "_rng", None),
        )

    def _transform_nodes(self, X):
        X_pre = self._apply_input_preprocess(X)
        X_in = self._apply_attention(X_pre, "mapping")
        mapping_nodes = self.mapping_generator.transform(X_in)
        Z_in = self._apply_attention(mapping_nodes, "enhancement")
        enhance_nodes = self.enhance_generator.transform(Z_in)
        base_nodes = self._combine_nodes(mapping_nodes, enhance_nodes)
        return self._attach_label_aware_features(
            base_nodes, self._transform_label_aware_features(X)
        )

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def fit(self, X, y, sample_weight=None):
        """Train AttnBLS with attention calibrated on the training data."""
        X = check_array(X, ensure_2d=True, dtype=DEFAULT_DTYPE)
        if X.shape[0] == 0:
            raise ValueError("Empty input data passed to fit().")

        self._validate_hyperparameters()
        stages = self._resolve_attention_stages()
        query, _, _, _ = self._validate_attention_hyperparameters()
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

        # Optional input representation and centering / L2 normalization.
        X_pre = self._fit_input_preprocess(X, labels=labels)

        # 0. Calibrate the input attention on the training split.
        self._prepare_stage_attention("mapping", X_pre, Y, query)

        # 1. Feature / mapping nodes (input attention applied in hook).
        mapping_nodes = self._generate_mapping_nodes(X_pre, feat_size)
        self._mapping_nodes = mapping_nodes

        if self.use_sparse:
            X_in = self._apply_attention(X_pre, "mapping")
            pinvX = self._compute_pinv(X_in)
            self.mapping_generator.spW = pinvX @ mapping_nodes

        # Calibrate the feature-node attention on Z, then generate H.
        self._prepare_stage_attention(
            "enhancement", mapping_nodes, Y, query
        )
        enhance_nodes = self._generate_enhance_nodes(
            mapping_nodes, enhance_size
        )

        # 2b. Optional learnable node weights (attention-aware hooks).
        mapping_nodes, enhance_nodes = self._maybe_learn_node_weights(
            X_pre, Y, mapping_nodes, enhance_nodes
        )

        # Optional label-aware hidden features prepended to the nodes.
        label_aware_hidden = self._fit_label_aware_features(X, Y)

        # 3. Concatenate and solve the ridge readout.
        base_nodes = self._combine_nodes(mapping_nodes, enhance_nodes)
        A = self._attach_label_aware_features(
            base_nodes, label_aware_hidden
        )
        self.feature_dim_ = int(A.shape[1])
        A_fit, Y_fit = self._apply_sample_weight(A, Y, weights)
        self.W, self._chol_L = self._ridge_solve(
            A_fit, Y_fit, return_factor=True
        )
        self._A_for_incremental = A
        self._Y_for_incremental = Y
        self.is_fitted = True
        return self

    def add_enhancement_nodes(self, X, y, num_nodes=5, sample_weight=None):
        """Incrementally add orthogonalized enhancement nodes.

        Uses the same attention transforms and calibration statistics as
        :meth:`fit`, so incremental nodes live in the same representation.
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
        if sample_weight is None:
            weights = self._sample_weight
            if weights is not None and weights.shape[0] != X.shape[0]:
                raise ValueError(
                    "Stored sample_weight has length %d but X has %d samples; "
                    "pass sample_weight explicitly for this data."
                    % (weights.shape[0], X.shape[0])
                )
        else:
            weights = self._prepare_sample_weight(sample_weight, X.shape[0])

        X_pre = self._apply_input_preprocess(X)
        X_in = self._apply_attention(X_pre, "mapping")
        mapping_nodes = self.mapping_generator.transform(X_in)
        mapping_nodes_att = self._apply_attention(
            mapping_nodes, "enhancement"
        )
        current_enhance = self.enhance_generator.transform(mapping_nodes_att)

        rng = getattr(self, "_rng", None)
        if rng is None:
            rng = check_random_state(self.random_state)
            self._rng = rng

        new_nodes = self.enhance_generator.add_group(
            mapping_nodes_att, num_nodes, rng=rng
        )

        base_old = self._combine_nodes(mapping_nodes, current_enhance)
        A_old = self._attach_label_aware_features(
            base_old, self._transform_label_aware_features(X)
        )
        A_old_fit, Y_fit = self._apply_sample_weight(A_old, Y, weights)
        H_new_fit = self._weight_matrix(new_nodes, weights)
        A_new = np.hstack((A_old, new_nodes)).astype(
            DEFAULT_DTYPE, copy=False
        )
        self.feature_dim_ = int(A_new.shape[1])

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
        return self

    def reset(self):
        """Reset fitted state including calibrated attention statistics."""
        super().reset()
        self._init_attention_state()
