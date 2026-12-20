"""Numerically robust linear-algebra helpers for BLS-family readouts.

The functions in this module are intentionally free of estimator state so that
they can be reused by ``BLS``, ``AttnBLS`` and future variants without
inheritance or circular imports.
"""

import logging

import numpy as np
from scipy.linalg import cholesky, solve_triangular

logger = logging.getLogger("bls.solver")
DEFAULT_DTYPE = np.float32


def _as_float64(matrix):
    return np.asarray(matrix, dtype=np.float64)


def _check_regularization(reg):
    reg = float(reg)
    if not np.isfinite(reg) or reg < 0:
        raise ValueError(
            "reg must be a finite non-negative number, got %s" % (reg,)
        )
    return reg


def _prepare_rhs(B, n_samples):
    """Return a 2-D float64 right-hand side and whether input was 1-D."""
    B = np.asarray(B)
    if B.ndim == 1:
        if B.shape[0] != n_samples:
            raise ValueError(
                "B has %d rows but A has %d rows." % (B.shape[0], n_samples)
            )
        return _as_float64(B[:, None]), True
    if B.ndim != 2 or B.shape[0] != n_samples:
        raise ValueError(
            "B must have shape (n_samples,) or (n_samples, n_targets); "
            "got %s for n_samples=%d." % (B.shape, n_samples)
        )
    return _as_float64(B), False


def _restore_rhs_shape(result, was_1d):
    return result[:, 0] if was_1d else result


def svd_ridge_solve(A, B, reg):
    """Minimum-norm ridge solution via SVD (float64).

    Solves ``(A^T A + reg I) W = A^T B`` even when the normal equations are
    singular (for example when ``reg == 0`` or the data is rank deficient).
    """
    A64 = _as_float64(A)
    if A64.ndim != 2:
        raise ValueError("A must be a 2-D array, got shape %s." % (A64.shape,))
    n_samples, n_features = A64.shape
    B64, was_1d = _prepare_rhs(B, n_samples)
    lam = _check_regularization(reg)
    if n_features == 0 or n_samples == 0:
        result = np.zeros((n_features, B64.shape[1]), dtype=np.float64)
        return _restore_rhs_shape(result, was_1d)

    U, s, Vt = np.linalg.svd(A64, full_matrices=False)
    denom = s ** 2 + lam
    s_reg = np.divide(s, denom, out=np.zeros_like(s), where=denom > 0)
    result = Vt.T @ (s_reg[:, None] * (U.T @ B64))
    return _restore_rhs_shape(result, was_1d)


def svd_ridge_pinv(A, reg):
    """Ridge pseudo-inverse ``(A^T A + reg I)^-1 A^T`` via SVD."""
    A64 = _as_float64(A)
    if A64.ndim != 2:
        raise ValueError("A must be a 2-D array, got shape %s." % (A64.shape,))
    lam = _check_regularization(reg)
    n_samples, n_features = A64.shape
    if n_samples == 0 or n_features == 0:
        return np.zeros((n_features, n_samples), dtype=np.float64)
    U, s, Vt = np.linalg.svd(A64, full_matrices=False)
    denom = s ** 2 + lam
    s_reg = np.divide(s, denom, out=np.zeros_like(s), where=denom > 0)
    return (Vt.T * s_reg[None, :]) @ U.T


def fit_primal_cholesky(A, reg, dtype=np.float64):
    """Return the primal lower Cholesky factor of ``A^T A + reg I``.

    Returns ``None`` for wide matrices (``n_samples < n_features``) or when
    the matrix is not positive definite, signalling the caller to use SVD.
    """
    A64 = _as_float64(A)
    if A64.ndim != 2:
        raise ValueError("A must be a 2-D array, got shape %s." % (A64.shape,))
    n_samples, n_features = A64.shape
    if n_samples < n_features:
        return None
    lam = _check_regularization(reg)
    if n_features == 0:
        return np.zeros((0, 0), dtype=np.float64)
    M = A64.T @ A64
    M.flat[:: n_features + 1] += lam
    try:
        return cholesky(M, lower=True).astype(dtype, copy=False)
    except np.linalg.LinAlgError:
        return None


def solve_ridge(A, B, reg, dtype=DEFAULT_DTYPE, return_factor=False):
    """Solve ``(A^T A + reg I) W = A^T B`` with primal/dual Cholesky.

    Uses the dual (Gram) form when ``n_samples < n_features`` and falls back
    to SVD if Cholesky factorization fails. When ``return_factor`` is True,
    returns ``(W, primal_cholesky_factor)`` where the factor is ``None`` for
    dual/fallback solutions. This allows callers to cache the factorization
    without computing ``A^T A`` twice.
    """
    A64 = _as_float64(A)
    if A64.ndim != 2:
        raise ValueError("A must be a 2-D array, got shape %s." % (A64.shape,))
    n_samples, n_features = A64.shape
    B64, was_1d = _prepare_rhs(B, n_samples)
    lam = _check_regularization(reg)

    if n_features == 0 or n_samples == 0:
        result = np.zeros((n_features, B64.shape[1]), dtype=dtype)
        factor = (
            np.zeros((0, 0), dtype=np.float64)
            if (return_factor and n_features == 0 and n_samples >= n_features)
            else None
        )
        return (_restore_rhs_shape(result, was_1d), factor) if return_factor else _restore_rhs_shape(result, was_1d)

    if n_samples < n_features:  # dual form: A^T (A A^T + lam I)^-1 B
        M = A64 @ A64.T
        M.flat[:: n_samples + 1] += lam
        try:
            L = cholesky(M, lower=True)
            y = solve_triangular(L, B64, lower=True)
            y = solve_triangular(L.T, y, lower=False)
            result = A64.T @ y
            factor = None
        except np.linalg.LinAlgError:
            logger.debug("Cholesky failed - falling back to SVD (dual).")
            result = svd_ridge_solve(A64, B64, lam)
            factor = None
    else:  # primal form: (A^T A + lam I)^-1 A^T B
        M = A64.T @ A64
        M.flat[:: n_features + 1] += lam
        try:
            L = cholesky(M, lower=True)
            ATB = A64.T @ B64
            y = solve_triangular(L, ATB, lower=True)
            result = solve_triangular(L.T, y, lower=False)
            factor = L if return_factor else None
        except np.linalg.LinAlgError:
            logger.debug("Cholesky failed - falling back to SVD (primal).")
            result = svd_ridge_solve(A64, B64, lam)
            factor = None

    result = result.astype(dtype, copy=False)
    result = _restore_rhs_shape(result, was_1d)
    if return_factor:
        return result, factor
    return result


def ridge_pinv(A, reg, dtype=DEFAULT_DTYPE):
    """Compute the ridge pseudo-inverse ``(A^T A + reg I)^-1 A^T``."""
    A64 = _as_float64(A)
    if A64.ndim != 2:
        raise ValueError("A must be a 2-D array, got shape %s." % (A64.shape,))
    n_samples, n_features = A64.shape
    lam = _check_regularization(reg)
    if n_samples == 0 or n_features == 0:
        result = np.zeros((n_features, n_samples), dtype=np.float64)
        return result.astype(dtype, copy=False)

    if n_samples < n_features:
        M = A64 @ A64.T
        M.flat[:: n_samples + 1] += lam
        try:
            L = cholesky(M, lower=True)
            # Solve M Z = A, then pinv = A^T M^-1 = Z^T.
            Z = solve_triangular(L, A64, lower=True)
            Z = solve_triangular(L.T, Z, lower=False)
            result = Z.T
        except np.linalg.LinAlgError:
            logger.debug("Cholesky failed - falling back to SVD (pinv dual).")
            result = svd_ridge_pinv(A64, lam)
    else:
        M = A64.T @ A64
        M.flat[:: n_features + 1] += lam
        try:
            L = cholesky(M, lower=True)
            result = solve_triangular(L, A64.T, lower=True)
            result = solve_triangular(L.T, result, lower=False)
        except np.linalg.LinAlgError:
            logger.debug("Cholesky failed - falling back to SVD (pinv primal).")
            result = svd_ridge_pinv(A64, lam)

    return result.astype(dtype, copy=False)


def incremental_ridge_update(
    A_old,
    H_new,
    Y,
    W_old,
    reg,
    chol_L,
    dtype=DEFAULT_DTYPE,
    return_factor=False,
):
    """Update a ridge solution after appending columns ``H_new``.

    Uses a Schur-complement update with the cached primal Cholesky factor
    ``chol_L`` of ``A_old^T A_old + reg I``. Returns ``(W_new, L_new)`` when
    ``return_factor`` is True, where ``L_new`` is the updated primal factor.
    Falls back to a full ridge solve if the factor is missing or the update
    cannot be stably factorized.
    """
    A64 = _as_float64(A_old)
    H64 = _as_float64(H_new)
    if A64.ndim != 2 or H64.ndim != 2:
        raise ValueError("A_old and H_new must be 2-D arrays.")
    if A64.shape[0] != H64.shape[0]:
        raise ValueError(
            "A_old and H_new must have the same number of rows: %d vs %d."
            % (A64.shape[0], H64.shape[0])
        )
    B64, was_1d = _prepare_rhs(Y, A64.shape[0])
    lam = _check_regularization(reg)
    m_old = A64.shape[1]
    k_new = H64.shape[1]

    if not return_factor and was_1d:
        pass  # W_old/return handled below in 2-D form
    W_old64 = _as_float64(W_old)
    if W_old64.ndim == 1:
        W_old64 = W_old64[:, None]
    if W_old64.shape != (m_old, B64.shape[1]):
        raise ValueError(
            "W_old has shape %s but expected (%d, %d)."
            % (W_old64.shape, m_old, B64.shape[1])
        )

    full_A = np.hstack((A64, H64)) if k_new else A64
    if k_new == 0:
        result, factor = solve_ridge(
            A64, B64, lam, dtype=dtype, return_factor=True
        )
        if return_factor:
            return _restore_rhs_shape(result, was_1d), factor
        return _restore_rhs_shape(result, was_1d)

    use_chol = (
        chol_L is not None
        and hasattr(chol_L, "shape")
        and tuple(chol_L.shape) == (m_old, m_old)
    )
    if use_chol:
        try:
            L = _as_float64(chol_L)
            ATH = A64.T @ H64
            Z = solve_triangular(L, ATH, lower=True)
            V = solve_triangular(L.T, Z, lower=False)
            S = H64.T @ H64 + lam * np.eye(k_new, dtype=np.float64)
            S -= H64.T @ (A64 @ V)
            L_s = cholesky(S, lower=True)
            rhs = H64.T @ (B64 - A64 @ W_old64)
            W2 = solve_triangular(L_s, rhs, lower=True)
            W2 = solve_triangular(L_s.T, W2, lower=False)
            W1 = W_old64 - V @ W2
            result = np.vstack((W1, W2)).astype(dtype, copy=False)
            if return_factor:
                L_new = np.zeros(
                    (m_old + k_new, m_old + k_new), dtype=np.float64
                )
                L_new[:m_old, :m_old] = L
                L_new[m_old:, :m_old] = Z.T
                L_new[m_old:, m_old:] = L_s
                return _restore_rhs_shape(result, was_1d), L_new
            return _restore_rhs_shape(result, was_1d)
        except np.linalg.LinAlgError:
            logger.debug(
                "Incremental Schur update failed - falling back to full solve."
            )

    result, factor = solve_ridge(
        full_A, B64, lam, dtype=dtype, return_factor=True
    )
    result = _restore_rhs_shape(result, was_1d)
    if return_factor:
        return result, factor
    return result


def softmax(logits, axis=-1):
    """Numerically stable softmax as float64."""
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=axis, keepdims=True)


def log_softmax(logits, axis=-1):
    """Numerically stable log-softmax as float64."""
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - np.max(values, axis=axis, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_sum_exp


__all__ = [
    "DEFAULT_DTYPE",
    "svd_ridge_solve",
    "svd_ridge_pinv",
    "fit_primal_cholesky",
    "solve_ridge",
    "ridge_pinv",
    "incremental_ridge_update",
    "softmax",
    "log_softmax",
]
