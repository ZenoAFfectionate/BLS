"""Transductive Refined Broad Learning System (TRBLS).

TRBLS keeps the closed-form BLS training pipeline and adds a transductive
refinement stage at inference time.  Given a query batch ``X`` (for example
an unlabeled test set), the raw BLS readout scores are refined using only the
query features:

1. **Class-balanced calibration** via Sinkhorn (entropic optimal transport)
   on the temperature-scaled scores, optionally enforcing a class prior.
2. **Graph label propagation** on a cosine k-NN graph built over the query
   features.  Each round aggregates the current assignment distributions of
   the nearest neighbours and adds a damped log-softmax graph term to the
   scores before re-running the calibration.

The refinement is fully batch-dependent: evaluating the full test set yields
the transductive prediction, while evaluating a single sample falls back to
the inductive readout.

The class subclasses :class:`~src.model.bls.BLS`; all node-generation,
weighting, incremental-enhancement and serialization hooks are inherited.
"""

import numpy as np
from sklearn.utils.validation import check_array

from .bls import BLS
from .node_generator import DEFAULT_DTYPE
from .solvers import log_softmax


class TRBLS(BLS):
    """Transductive Refined BLS.

    Parameters
    ----------
    transductive_rounds : int, default 1
        Number of graph propagation rounds.  ``0`` disables graph
        propagation and keeps only the optional Sinkhorn calibration.
    transductive_neighbors : int, default 20
        Number of nearest query neighbours used for graph propagation.
    transductive_bandwidth : float, default 0.08
        Similarity bandwidth used in the graph aggregation kernel.
    transductive_temperature : float, default 0.4
        Temperature applied to standardized readout scores during
        calibration and graph refinement.
    transductive_damping : float, default 0.05
        Strength of the graph term added to the scores each round.
    transductive_sinkhorn_steps : int, default 100
        Number of Sinkhorn iterations.  ``0`` disables class-balanced
        calibration (uniform class prior is not enforced).
    transductive_class_prior : array-like of shape (n_classes,), optional
        Target class proportions for Sinkhorn calibration.  ``None`` uses a
        uniform prior.  Ignored when Sinkhorn calibration is disabled or
        when the query batch has fewer samples than classes.

    Notes
    -----
    Node-learning parameters (``node_mode``, ``learnable_nodes``,
    ``node_learning_*``) and the corresponding learning hooks are inherited
    from :class:`~src.model.bls.BLS`.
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
        transductive_rounds=1,
        transductive_neighbors=20,
        transductive_bandwidth=0.08,
        transductive_temperature=0.4,
        transductive_damping=0.05,
        transductive_sinkhorn_steps=100,
        transductive_class_prior=None,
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
        self.transductive_rounds = transductive_rounds
        self.transductive_neighbors = transductive_neighbors
        self.transductive_bandwidth = transductive_bandwidth
        self.transductive_temperature = transductive_temperature
        self.transductive_damping = transductive_damping
        self.transductive_sinkhorn_steps = transductive_sinkhorn_steps
        self.transductive_class_prior = transductive_class_prior

    # ------------------------------------------------------------------
    #  Validation
    # ------------------------------------------------------------------

    def _validate_transductive_hyperparameters(self):
        rounds = int(self.transductive_rounds)
        if rounds != self.transductive_rounds or rounds < 0:
            raise ValueError(
                "transductive_rounds must be an integer >= 0, got %s"
                % (self.transductive_rounds,)
            )
        neighbors = int(self.transductive_neighbors)
        if neighbors != self.transductive_neighbors or neighbors < 1:
            raise ValueError(
                "transductive_neighbors must be an integer >= 1, got %s"
                % (self.transductive_neighbors,)
            )
        steps = int(self.transductive_sinkhorn_steps)
        if steps != self.transductive_sinkhorn_steps or steps < 0:
            raise ValueError(
                "transductive_sinkhorn_steps must be an integer >= 0, got %s"
                % (self.transductive_sinkhorn_steps,)
            )
        for name, value, allow_zero in (
            ("transductive_bandwidth", self.transductive_bandwidth, False),
            ("transductive_temperature", self.transductive_temperature, False),
            ("transductive_damping", self.transductive_damping, True),
        ):
            parsed = float(value)
            if not np.isfinite(parsed) or (parsed < 0 if allow_zero else parsed <= 0):
                op = ">=" if allow_zero else ">"
                raise ValueError(
                    "%s must be a finite number %s 0, got %s"
                    % (name, op, value)
                )
        prior = self.transductive_class_prior
        if prior is not None:
            prior = np.asarray(prior, dtype=np.float64)
            if prior.ndim != 1 or prior.shape[0] != int(self.n_classes):
                raise ValueError(
                    "transductive_class_prior must have shape (%d,), got %s"
                    % (int(self.n_classes), prior.shape)
                )
            if not np.all(np.isfinite(prior)) or np.any(prior < 0):
                raise ValueError(
                    "transductive_class_prior must contain finite "
                    "non-negative values."
                )
            if float(prior.sum()) <= 0:
                raise ValueError(
                    "transductive_class_prior must have a positive sum."
                )

    def fit(self, X, y, sample_weight=None):
        self._validate_transductive_hyperparameters()
        return super().fit(X, y, sample_weight=sample_weight)

    # ------------------------------------------------------------------
    #  Transductive refinement helpers
    # ------------------------------------------------------------------

    def _class_target(self, n_samples, n_classes):
        prior = self.transductive_class_prior
        if prior is None:
            return np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
        prior = np.asarray(prior, dtype=np.float64)
        return prior / prior.sum()

    @staticmethod
    def _logsumexp_axis(values, axis):
        """Stable logsumexp along an arbitrary axis."""
        max_values = np.max(values, axis=axis, keepdims=True)
        return max_values.squeeze(axis) + np.log(
            np.sum(np.exp(values - max_values), axis=axis)
        )

    def _sinkhorn_log(self, logits, target, steps):
        """Row/column balancing in log space (entropic OT projection)."""
        target = np.asarray(target, dtype=np.float64)
        log_target = np.full(target.shape, -1e9, dtype=np.float64)
        positive = target > 0
        log_target[positive] = np.log(target[positive])

        n_samples = logits.shape[0]
        row_potential = np.zeros(n_samples, dtype=np.float64)
        col_potential = np.zeros(target.shape[0], dtype=np.float64)

        for _ in range(int(steps)):
            row_logits = logits + col_potential[None, :]
            row_potential = -self._logsumexp_axis(row_logits, axis=1)

            col_logits = logits + row_potential[:, None]
            col_potential = log_target - self._logsumexp_axis(col_logits, axis=0)

        refined = logits + row_potential[:, None] + col_potential[None, :]
        # Keep rows normalized; Sinkhorn converges to this up to tiny
        # numerical drift near zero-mass classes.
        return log_softmax(refined, axis=1)

    @staticmethod
    def _unit_rows(X):
        X = np.asarray(X, dtype=DEFAULT_DTYPE)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return np.divide(
            X, norms, out=np.zeros_like(X), where=norms > 1e-12
        )

    def _build_knn_cache(self, X):
        """Build nearest-neighbour indices/values for cosine similarity."""
        queries = self._unit_rows(X)
        n_samples = queries.shape[0]
        if n_samples < 2:
            return None
        k = min(int(self.transductive_neighbors), n_samples - 1)
        if k < 1:
            return None

        values = np.empty((n_samples, k), dtype=np.float32)
        indices = np.empty((n_samples, k), dtype=np.int64)

        # Keep the similarity block around 64 MB regardless of query size.
        max_elements = 16_000_000
        step = max(1, min(n_samples, max_elements // max(1, n_samples)))
        use_partition = k < n_samples - 1

        for start in range(0, n_samples, step):
            end = min(start + step, n_samples)
            similarity = queries[start:end] @ queries.T
            similarity[
                np.arange(end - start), np.arange(start, end)
            ] = -np.inf
            if use_partition:
                part = np.argpartition(similarity, -k, axis=1)[:, -k:]
            else:
                part = np.argsort(-similarity, axis=1)[:, :k]
            part_values = np.take_along_axis(similarity, part, axis=1)
            order = np.argsort(-part_values, axis=1)
            values[start:end] = np.take_along_axis(part_values, order, axis=1)
            indices[start:end] = np.take_along_axis(part, order, axis=1)

        return values, indices

    def _graph_term(self, log_assign, cache):
        """Aggregate neighbour log-assignments with similarity bandwidth."""
        values, indices = cache
        n_samples, k = values.shape
        n_classes = log_assign.shape[1]
        bandwidth = float(self.transductive_bandwidth)
        max_elements = 4_000_000
        step = max(
            1,
            min(
                n_samples,
                max_elements // max(1, k * n_classes),
            ),
        )
        out = np.empty((n_samples, n_classes), dtype=np.float64)
        for start in range(0, n_samples, step):
            end = min(start + step, n_samples)
            logits = (
                values[start:end, :, None].astype(np.float64) / bandwidth
                + log_assign[indices[start:end]]
            )
            out[start:end] = self._logsumexp_axis(logits, axis=1)
        return out

    # ------------------------------------------------------------------
    #  Prediction with batch-dependent transductive refinement
    # ------------------------------------------------------------------

    def _refine_scores(self, raw_scores, X):
        self._validate_transductive_hyperparameters()
        raw_scores = np.asarray(raw_scores, dtype=np.float64)
        n_samples, n_classes = raw_scores.shape
        if n_samples == 0:
            return raw_scores

        rounds = int(self.transductive_rounds)
        steps = int(self.transductive_sinkhorn_steps)
        # A uniform quota cannot be enforced meaningfully on a batch with
        # fewer samples than classes (e.g. a single-sample query).
        use_quota = steps > 0 and n_samples >= n_classes
        if rounds == 0 and not use_quota:
            return raw_scores

        score_mean = float(raw_scores.mean())
        score_std = float(raw_scores.std())
        scaled = (raw_scores - score_mean) / max(score_std, 1e-12)
        temperature = max(float(self.transductive_temperature), 1e-12)

        target = self._class_target(n_samples, n_classes)
        if use_quota:
            log_assign = self._sinkhorn_log(scaled / temperature, target, steps)
        else:
            log_assign = log_softmax(scaled / temperature, axis=1)

        if rounds == 0:
            return log_assign

        cache = self._build_knn_cache(X)
        if cache is None:
            return log_assign

        damping = float(self.transductive_damping)
        refined = scaled.copy()
        for _ in range(rounds):
            graph_term = self._graph_term(log_assign, cache)
            graph_term = log_softmax(graph_term, axis=1)
            refined = refined + damping * graph_term
            if use_quota:
                log_assign = self._sinkhorn_log(
                    refined / temperature, target, steps
                )
            else:
                log_assign = log_softmax(refined / temperature, axis=1)
        return log_assign

    def decision_function(self, X):
        """Return transductively refined class scores for query batch ``X``."""
        self._check_fitted()
        X = check_array(X, ensure_2d=True, dtype=DEFAULT_DTYPE)
        raw_scores = self._transform_nodes(X) @ self.W
        return self._refine_scores(raw_scores, X)


__all__ = ["TRBLS"]
