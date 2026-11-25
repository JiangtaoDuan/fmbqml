"""Eigenvalue sorting helpers for multiple-break estimation."""

import numpy as np
from scipy.sparse.linalg import eigs


def eig_sort(X, r):

    """
    Decompose a square matrix and return up to ``r`` sorted eigenpairs.

    If all eigenvalues are numerically real, they are sorted by value
    in descending order. Otherwise, all selected eigenpairs are sorted
    by the magnitude of their eigenvalues. For a non-Hermitian matrix
    with ``r < n - 1``, the sparse solver first selects ``r`` eigenpairs
    by magnitude before this sorting step.

    Parameters
    ----------
    X : array-like, shape (n, n)
        Input square matrix.
    r : int
        Number of eigenpairs to retain, capped at the matrix dimension.

    Returns
    -------
    Us : ndarray, shape (n, min(r, n))
        Selected eigenvectors after sorting.
    Ds : ndarray, shape (min(r, n), min(r, n))
        Diagonal matrix containing the corresponding eigenvalues.
    """

    X = np.asarray(X)

    if X.ndim != 2 or X.shape[0] != X.shape[1]:
        raise ValueError("X must be a square matrix.")

    n = X.shape[0]
    r = int(r)

    if r <= 0:
        raise ValueError("r must be positive.")

    r = min(r, n)

    if np.allclose(X, X.T.conj(), rtol=1e-10, atol=1e-12):
        eigvals, eigvecs = np.linalg.eigh(X)

    else:
        if r >= n - 1:
            eigvals, eigvecs = np.linalg.eig(X)
        else:
            eigvals, eigvecs = eigs(X, k=r)

    if np.max(np.abs(np.imag(eigvals))) < 1e-10:
        eigvals_real = np.real(eigvals)
        eigvecs_real = np.real(eigvecs)

        idx = np.argsort(eigvals_real)[::-1][:r]

        Ds = np.diag(eigvals_real[idx])
        Us = eigvecs_real[:, idx]

    else:
        idx = np.argsort(np.abs(eigvals))[::-1][:r]

        Ds = np.diag(eigvals[idx])
        Us = eigvecs[:, idx]

    return Us, Ds
