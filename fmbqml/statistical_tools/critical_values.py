"""Critical-value simulation and HAC helpers for factor-model LR tests.

The single-break and joint multiple-break tests share the same HAC estimator
for the long-run covariance of ``vec(F_t F_t' - I)`` but have different
limiting sup-LR statistics.  Consequently, this module provides separate
simulation routines:

``simulate_single_sup_lr_critical_values``
    Maximizes over one candidate break fraction.
``joint_sup_lr_cv``
    Jointly optimizes a partition with a prespecified number of breaks.

``critical_value_lr_hac_m`` is the high-level single-break convenience
function used by :class:`~fmbqml.single_break.SingleBreakQML`.  The
multiple-break test estimates the HAC matrix itself and passes it to
``joint_sup_lr_cv``. Both tests use the default HAC estimate without the
optional positive-semidefinite projection.
"""

import logging
import warnings
from numbers import Integral, Real

import numpy as np
from joblib import Parallel, delayed

from fmbqml._utils.breakpoint_utils import ceil_fraction
from fmbqml._utils.partition import optimize_additive_partition
from fmbqml.statistical_tools.brownian import simulate_brownian_motion
from fmbqml.statistical_tools.hac import hac_newey_west_94

_logger = logging.getLogger(__name__)

DEFAULT_CRITICAL_LEVELS = (0.90, 0.95, 0.99)
_SINGLE_LR_GRID_SIZE = 2000


def _validate_n_jobs(n_jobs):
    """Validate joblib worker count; -1 or a positive integer is supported.

    Raise TypeError for invalid types and ValueError for out-of-range integers.
    """
    if isinstance(n_jobs, (bool, np.bool_)) or not isinstance(n_jobs, Integral):
        raise TypeError("n_jobs must be -1 or a positive integer.")
    if n_jobs != -1 and n_jobs < 1:
        raise ValueError("n_jobs must be -1 or a positive integer.")
    return int(n_jobs)


def factor_product_deviations(F_hat: np.ndarray) -> np.ndarray:
    """Construct centered factor-product vectors for HAC estimation.

    Parameters
    ----------
    F_hat : ndarray of shape (T, r)
        Estimated factors, with observations in rows.

    Returns
    -------
    ndarray of shape (T, r**2)
        Row ``t`` contains ``vec(F_t F_t' - I_r)`` under the package's
        column-wise vectorization convention.

    Raises
    ------
    ValueError
        If ``F_hat`` is not two-dimensional.
    """
    F_hat = np.asarray(F_hat, dtype=float)
    if F_hat.ndim != 2:
        raise ValueError("F_hat must be a 2D array.")

    T, r = F_hat.shape
    products = F_hat[:, :, None] * F_hat[:, None, :] - np.eye(r)
    return products.reshape(T, r * r, order="F")


def orient_factors(F_hat: np.ndarray) -> np.ndarray:
    """Fix the sign of each estimated factor.

    Principal-component factors are identified only up to sign, and the sign
    returned by the SVD depends on the linear-algebra library of the platform.
    Each column is multiplied by -1 when necessary so that its entry with the
    largest absolute value is positive.

    Parameters
    ----------
    F_hat : ndarray
        Estimated factors of shape ``(T, r)``, with observations in rows.

    Returns
    -------
    ndarray
        Sign-normalized copy of ``F_hat``, with shape ``(T, r)``.
    """
    F_hat = np.asarray(F_hat, dtype=float)
    if F_hat.ndim != 2:
        raise ValueError("F_hat must be a 2D array.")
    if F_hat.shape[0] == 0 or F_hat.shape[1] == 0:
        return F_hat.copy()
    columns = np.arange(F_hat.shape[1])
    anchors = F_hat[np.argmax(np.abs(F_hat), axis=0), columns]
    return F_hat * np.where(anchors < 0.0, -1.0, 1.0)


def factor_long_run_covariance(
    F_hat: np.ndarray, project_psd: bool = False
) -> np.ndarray:
    """Estimate the HAC long-run covariance of factor-product deviations.

    The Newey-West (1994) automatic bandwidth is not invariant to the signs
    of the factors, because flipping one factor changes the sign of its cross
    products ``F_it F_jt``. The factors are therefore sign-normalized with
    :func:`orient_factors` before the HAC estimate is computed, so that the
    resulting critical values do not depend on the SVD routine of the
    platform.

    Parameters
    ----------
    F_hat : ndarray
        Estimated factors of shape ``(T, r)``.
    project_psd : bool, default=False
        If True, replace negative eigenvalues of the symmetrized HAC estimate
        by zero. The single-break and joint multiple-break tests use the
        default value False.

    Returns
    -------
    ndarray
        Symmetric Newey-West HAC estimate of shape ``(r**2, r**2)`` for
        ``vec(F_t F_t' - I_r)`` computed from the sign-normalized factors.
    """
    vectorized = factor_product_deviations(orient_factors(F_hat))
    T = vectorized.shape[0]
    omega = hac_newey_west_94(
        vectorized,
        np.ones((T, 1)),
        0,
        1,
        4,
        0,
        1,
        1,
        1.5,
    )
    omega = 0.5 * (omega + omega.T)

    if project_psd:
        eigenvalues, eigenvectors = np.linalg.eigh(omega)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        omega = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

    return omega


def _validate_n_sim(n_sim: int) -> int:
    if (
        isinstance(n_sim, (bool, np.bool_))
        or not isinstance(n_sim, Integral)
        or n_sim <= 0
    ):
        raise ValueError("n_sim must be a positive integer.")
    return int(n_sim)


def _critical_values_from_simulated(
    simulated: np.ndarray,
    levels=DEFAULT_CRITICAL_LEVELS,
) -> np.ndarray:
    """Select empirical order statistics using the ceiling rank rule."""
    ordered = np.sort(np.asarray(simulated, dtype=float))
    n_sim = len(ordered)
    indices = []
    for level in levels:
        raw_index = np.ceil(level * n_sim)
        indices.append(max(0, int(raw_index) - 1))
    return ordered[indices]


def simulate_single_sup_lr_critical_values(
    omega: np.ndarray,
    trim_ratio: float,
    n_sim: int = 5000,
    grid_size: int = _SINGLE_LR_GRID_SIZE,
    random_state: int | None = None,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the limiting single-break sup-LR distribution.

    For every Monte Carlo draw, the routine constructs a Brownian bridge and
    maximizes its LR quadratic form over break fractions in
    ``[trim_ratio, 1 - trim_ratio]``.  This is the one-break distribution; it
    does not optimize over multiple-segment partitions.

    Parameters
    ----------
    omega : ndarray of shape (d, d)
        HAC long-run covariance matrix of the factor-product deviations.
    trim_ratio : float
        Fraction trimmed from each end of the unit interval.
    n_sim : int, default=5000
        Number of Monte Carlo replications.
    grid_size : int, default=2000
        Number of intervals used to approximate the unit interval.
    random_state : int or None, default=None
        Seed for reproducible simulation.

    n_jobs : int, default=-1
        Number of parallel workers. -1 uses all available CPUs.

    Returns
    -------
    critical_values : ndarray of shape (3,)
        Simulated 10%, 5%, and 1% significance-level critical values, in that
        order.
    simulated_statistics : ndarray of shape (n_sim,)
        Sup-LR statistic from every Monte Carlo replication.
    """
    n_sim = _validate_n_sim(n_sim)
    n_jobs = _validate_n_jobs(n_jobs)
    omega = np.asarray(omega, dtype=float)
    dimension = omega.shape[0]
    base_rng = np.random.default_rng(random_state)
    seeds = base_rng.integers(
        0,
        np.iinfo(np.uint32).max,
        size=n_sim,
        dtype=np.uint32,
    ).tolist()

    h_grid = ceil_fraction(grid_size, trim_ratio)
    j_min = h_grid
    j_max = grid_size - h_grid
    fractions = np.arange(j_min, j_max + 1) / grid_size

    def monte_carlo_iteration(seed):
        rng = np.random.default_rng(int(seed))
        motion = simulate_brownian_motion(1, grid_size, dimension, rng=rng)
        terminal = motion[:, grid_size - 1]
        bridges = motion[:, j_min - 1 : j_max] - np.outer(terminal, fractions)
        quadratic = np.einsum("ij,ik,kj->j", bridges, omega, bridges, optimize=True)
        return float(np.max(quadratic / (2 * fractions * (1 - fractions))))

    simulated = np.asarray(
        Parallel(n_jobs=n_jobs)(delayed(monte_carlo_iteration)(seed) for seed in seeds),
        dtype=float,
    )
    critical_values = _critical_values_from_simulated(simulated)
    return critical_values, simulated


def critical_value_lr_hac_m(
    F_hat,
    trim_ratio,
    n_sim=5000,
    random_state=None,
    debug=False,
    n_jobs=-1,
):
    """Compute HAC-based critical values for the single-break LR test.

    This is the public high-level helper used by
    :meth:`~fmbqml.single_break.SingleBreakQML.lr_test`.  It estimates the HAC
    matrix from ``F_hat`` and then calls the internal single-break
    critical-value simulator.  It is intentionally
    single-break-specific; joint tests with ``n_breaks > 1`` must use
    :func:`joint_sup_lr_cv`.

    Parameters
    ----------
    F_hat : array_like
        Estimated factors of shape ``(T, r)``.
    trim_ratio : float
        Fraction excluded from each end of the candidate-break range.
    n_sim : int, default=5000
        Number of Monte Carlo replications.
    random_state : int or None, default=None
        Seed for reproducible simulation.
    debug : bool, default=False
        Deprecated and ignored. HAC eigenvalue diagnostics and the simulated
        critical values are logged at DEBUG level under ``fmbqml``.
    n_jobs : int, default=-1
        Number of parallel workers in the Monte Carlo simulation.

    Returns
    -------
    list of float
        Critical values for significance levels 10%, 5%, and 1%, in that
        order.

    Raises
    ------
    ValueError
        If ``F_hat`` is not two-dimensional or ``n_sim`` is not a positive
        integer.
    """
    n_jobs = _validate_n_jobs(n_jobs)
    F_hat = np.asarray(F_hat, dtype=float)
    if F_hat.ndim != 2:
        raise ValueError("F_hat must be a 2D array.")

    omega_hat = factor_long_run_covariance(F_hat)

    if debug:
        warnings.warn(
            "debug is deprecated and has no effect; diagnostics are emitted "
            "through the 'fmbqml' logger at DEBUG level, e.g. "
            "logging.getLogger('fmbqml').setLevel(logging.DEBUG).",
            DeprecationWarning,
            stacklevel=2,
        )

    if _logger.isEnabledFor(logging.DEBUG):
        eig_omega = np.linalg.eigvalsh(omega_hat)
        _logger.debug("Omega_hat eigenvalues: %s", eig_omega)
        _logger.debug(
            "Omega_hat min eigenvalue %.6g, max eigenvalue %.6g, trace %.6g",
            np.min(eig_omega),
            np.max(eig_omega),
            np.trace(omega_hat),
        )

    critical_values, _ = simulate_single_sup_lr_critical_values(
        omega_hat,
        trim_ratio,
        n_sim=n_sim,
        grid_size=_SINGLE_LR_GRID_SIZE,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    _logger.debug("Critical values [10%%, 5%%, 1%%]: %s", critical_values)

    return critical_values.tolist()


def bridge_score_matrix(
    bridge: np.ndarray,
    omega: np.ndarray,
    min_length: int,
    denominator_scale: float = 2.0,
) -> np.ndarray:
    """Score all admissible Brownian-bridge segment increments.

    The returned upper-triangular matrix is consumed by the dynamic-programming
    partition optimizer in :func:`joint_sup_lr_cv`.  Inadmissible intervals
    retain a score of negative infinity.

    Parameters
    ----------
    bridge : ndarray of shape (d, grid_size + 1)
        Brownian bridge evaluated on a grid including both endpoints.
    omega : ndarray of shape (d, d)
        HAC long-run covariance matrix.
    min_length : int
        Minimum admissible segment length measured in grid intervals.
    denominator_scale : float, default=2.0
        Scale in the denominator of each segment score.

    Returns
    -------
    ndarray of shape (grid_size + 1, grid_size + 1)
        Entry ``[start, end]`` is the LR contribution of that segment.
    """
    grid_size = bridge.shape[1] - 1
    # Compute segment quadratic forms using a Gram matrix.
    gram = bridge.T @ (omega @ bridge)
    gram = 0.5 * (gram + gram.T)
    diagonal = np.diag(gram)
    quadratic = diagonal[:, None] + diagonal[None, :] - 2.0 * gram
    points = np.arange(grid_size + 1)
    lengths = points[None, :] - points[:, None]
    admissible = lengths >= min_length
    scores = np.full((grid_size + 1, grid_size + 1), -np.inf)
    scores[admissible] = quadratic[admissible] / (
        denominator_scale * lengths[admissible] / grid_size
    )
    return scores


def joint_sup_lr_cv(
    omega: np.ndarray,
    n_breaks: int,
    trim_ratio: float,
    n_sim: int,
    grid_size: int,
    random_state: int | None,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the limiting joint multiple-break sup-LR distribution.

    Each replication constructs a Brownian bridge, scores every admissible
    segment, and uses dynamic programming to find the best partition into
    ``n_breaks + 1`` regimes.  Thus the critical values depend on the
    prespecified number of breaks.  For ``n_breaks=1`` the statistic reduces
    to the one-break form up to numerical implementation details, but this
    routine preserves one consistent partition-based path for all joint tests.

    Parameters
    ----------
    omega : ndarray of shape (d, d)
        HAC long-run covariance matrix of the factor-product deviations.
    n_breaks : int
        Prespecified number of breaks under the alternative.
    trim_ratio : float
        Minimum regime length as a fraction of the unit interval.
    n_sim : int
        Number of Monte Carlo replications.
    grid_size : int
        Number of intervals used to approximate the unit interval.
    random_state : int or None
        Seed for reproducible simulation.

    n_jobs : int, default=-1
        Number of parallel workers. -1 uses all available CPUs.

    Returns
    -------
    critical_values : ndarray of shape (3,)
        Simulated 10%, 5%, and 1% significance-level critical values, in that
        order.
    simulated_statistics : ndarray of shape (n_sim,)
        Optimized joint sup-LR statistic from every replication.

    Notes
    -----
    This function receives ``omega`` rather than estimating it from factors.
    It validates ``n_sim`` and ``n_jobs``; the caller is responsible for
    validating the remaining arguments.
    """
    n_sim = _validate_n_sim(n_sim)
    n_jobs = _validate_n_jobs(n_jobs)
    omega = np.asarray(omega, dtype=float)
    dimension = omega.shape[0]
    min_length = max(1, ceil_fraction(grid_size, trim_ratio))
    n_segments = n_breaks + 1

    # The trimming rule must leave enough grid intervals for every regime.
    if n_segments * min_length > grid_size:
        raise ValueError(
            "The requested number of breaks and trimming condition "
            "do not admit a feasible partition."
        )

    fractions = np.arange(grid_size + 1) / grid_size
    base_rng = np.random.default_rng(random_state)
    seeds = base_rng.integers(
        0,
        np.iinfo(np.uint32).max,
        size=n_sim,
        dtype=np.uint32,
    ).tolist()

    def monte_carlo_iteration(seed):
        rng = np.random.default_rng(int(seed))
        motion = simulate_brownian_motion(
            t=1.0,
            n=grid_size,
            dim=dimension,
            rng=rng,
        )
        motion = np.column_stack([np.zeros(dimension), motion])
        bridge = motion - motion[:, -1, None] * fractions
        scores = bridge_score_matrix(bridge, omega, min_length)
        statistic, _ = optimize_additive_partition(
            scores,
            n_segments,
            min_length,
            maximize=True,
        )
        return statistic

    simulated = np.asarray(
        Parallel(n_jobs=n_jobs)(delayed(monte_carlo_iteration)(seed) for seed in seeds),
        dtype=float,
    )

    critical_values = _critical_values_from_simulated(simulated)
    return critical_values, simulated


def select_critical_value(cv, alpha: float) -> float:
    """Select the critical value corresponding to a significance level.

    Parameters
    ----------
    cv : array_like
        Critical values ordered for significance levels 10%, 5%, and 1%.
    alpha : {0.10, 0.05, 0.01}
        Requested significance level.

    Returns
    -------
    float
        Selected critical value.

    Raises
    ------
    TypeError
        If ``alpha`` is not a real number.
    ValueError
        If ``alpha`` is not a supported significance level.
    """
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real):
        raise TypeError("alpha must be a real number.")

    alpha_map = {0.10: 0, 0.05: 1, 0.01: 2}

    alpha = float(alpha)

    if alpha not in alpha_map:
        raise ValueError("alpha must be one of 0.10, 0.05, or 0.01.")

    values = np.asarray(cv, dtype=float).reshape(-1)

    return float(values[alpha_map[alpha]])


__all__ = [
    "critical_value_lr_hac_m",
    "factor_long_run_covariance",
    "joint_sup_lr_cv",
    "orient_factors",
]
