"""Principal-component estimation for static factor models."""

import numpy as np


def estimate_panel_factors(X, r):
    """Estimate common factors using principal components.

    Parameters
    ----------
    X : ndarray
        Panel of shape ``(T, N)``, with observations in rows and series in columns.
    r : int
        Number of factors to estimate.

    Returns
    -------
    factor : ndarray
        Estimated common factors of shape ``(T, r)``.
    lambda_ : ndarray
        Estimated factor loadings of shape ``(N, r)``.
    VNT : ndarray
        Diagonal matrix of eigenvalues with shape ``(r, r)``.

    Notes
    -----
    If ``T < N``, the factors satisfy ``factor.T @ factor / T = I`` up to
    numerical precision. If ``T >= N``, the loadings instead satisfy
    ``lambda_.T @ lambda_ / N = I``; the factors are not generally normalized
    to have an identity second-moment matrix.
    """

    T, N = X.shape

    if T < N:
        XX = (X @ X.T) / (N * T)
        Fhat0, S, _ = np.linalg.svd(XX, full_matrices=True)

        factor = Fhat0[:, :r] * np.sqrt(T)
        lambda_ = (X.T @ factor) / T

        VNT = np.diag(S[:r])

    else:
        XX = (X.T @ X) / (N * T)
        Fhat0, S, _ = np.linalg.svd(XX, full_matrices=True)

        lambda_ = Fhat0[:, :r] * np.sqrt(N)
        factor = (X @ lambda_) / N
        VNT = np.diag(S[:r])

    return factor, lambda_, VNT
