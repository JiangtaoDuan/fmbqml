"""Simple data generators for high-dimensional factor models with breaks."""

import itertools

import numpy as np

from .._utils.validation import (
    validate_break_dimensions,
    validate_mixed_break_types,
    validate_rotation_matrix,
    validate_simulation_dimensions,
    validate_simulation_method,
    validate_simulation_random_state,
    validate_simulation_rho,
    validate_simulation_scale,
    validate_tau,
)


def _draw_errors(
    rng, n_samples, n_features, noise_std, default_std, *, standard_default=False
):
    if noise_std is None and standard_default:
        return rng.standard_normal((n_samples, n_features))
    scale = default_std if noise_std is None else noise_std
    return rng.normal(0.0, scale, size=(n_samples, n_features))


def _get_rng(random_state):
    """Return a NumPy random-number generator after validating its input."""
    random_state = validate_simulation_random_state(random_state)
    if isinstance(random_state, (np.random.Generator, np.random.RandomState)):
        return random_state
    return np.random.default_rng(random_state)


def _stationary_factors(n_samples, n_factors, rho, rng):
    """Generate stationary Gaussian AR(1) factors."""
    innovations = rng.normal(0.0, np.sqrt(1.0 - rho**2), size=(n_samples, n_factors))
    factors = np.zeros((n_samples, n_factors))
    factors[0] = rng.normal(0.0, 1.0, size=n_factors)
    for t in range(1, n_samples):
        factors[t] = rho * factors[t - 1] + innovations[t]
    return factors


def _independent_factors(n_samples, n_factors, rho, rng):
    """Generate stationary AR(1) factors with unit-variance innovations."""
    innovations = rng.standard_normal((n_samples, n_factors))
    factors = np.zeros((n_samples, n_factors))
    factors[0] = innovations[0] / np.sqrt(1.0 - rho**2)
    for t in range(1, n_samples):
        factors[t] = rho * factors[t - 1] + innovations[t]
    return factors


def _rotation_matrix(n_factors, rng):
    """Generate a nonsingular lower-triangular loading transformation."""
    transform = np.zeros((n_factors, n_factors))

    transform[np.diag_indices(n_factors)] = np.linspace(0.5, 2.5, n_factors)
    for i in range(n_factors):
        for j in range(i):
            transform[i, j] = rng.standard_normal()

    return transform


def _assemble_data(factors, loadings, errors, boundaries):
    """Construct the observed panel using regime-specific loadings."""
    n_samples, n_features = errors.shape
    X = np.empty((n_samples, n_features))

    for j, (start, end) in enumerate(itertools.pairwise(boundaries)):
        X[start:end] = factors[start:end] @ loadings[j].T + errors[start:end]
    return X


# ---------------------------------------------------------------------
# 1. Singular loading changes
# ---------------------------------------------------------------------


def _simulate_singular(
    n_samples=300,
    n_features=100,
    n_factors=3,
    *,
    tau=0.5,
    method="shift",
    rho=0.5,
    shift_std=1.0,
    noise_std=None,
    random_state=None,
):
    """Generate a factor panel with singular loading changes.

    Parameters
    ----------
    n_samples : int, default=300
        Number of time observations; must be at least 2.

    n_features : int, default=100
        Positive number of cross-sectional units.

    n_factors : int, default=3
        Positive number of common factors, at most ``n_features``. With
        breaks, it must be strictly smaller than ``n_features``.

    tau : float, list, tuple, ndarray, or None, default=0.5
        Increasing break fractions in ``(0, 1)``. Each position is computed
        as ``floor(n_samples * tau)`` and every regime must contain at least
        two observations. ``None`` or an empty collection generates no breaks.

    method : {'shift', 'independent'}, default='shift'
        ``'shift'`` perturbs the previous regime's loadings and uses
        unit-variance stationary factors. ``'independent'`` draws independent
        regime loadings and uses unit-variance AR(1) innovations.

    rho : float, default=0.5
        AR(1) coefficient of the common factors, strictly between -1 and 1.
        Values with absolute magnitude at least 0.999 raise a warning.

    shift_std : float, default=1.0
        Positive standard deviation of loading perturbations for the shift
        method. It is ignored when ``method='independent'``.

    noise_std : float or None, default=None
        Nonnegative standard deviation of idiosyncratic errors. If ``None``,
        it is set to ``sqrt(n_factors)`` for ``method='shift'`` and to 1 for
        ``method='independent'``.

    random_state : int, numpy.random.Generator, numpy.random.RandomState, or None, default=None
        Nonnegative seed or random-number generator. ``None`` creates a new
        generator; a supplied generator is advanced in place.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        Simulated panel, with observations in rows.

    bkps : list of int
        Break positions excluding the sample endpoint. A position ``k``
        separates the first ``k`` observations from the remainder.


    Raises
    ------
    TypeError
        If a parameter has an invalid type.
    ValueError
        If a parameter is outside its allowed range or a regime is too short.

    Notes
    -----
    With ``method='shift'``, using the same integer seed for a one-break panel
    and a no-break panel pairs their factors, initial loadings, and errors.
    """
    T, N, r = validate_simulation_dimensions(n_samples, n_features, n_factors)
    boundaries = validate_tau(tau, T)
    rho = validate_simulation_rho(rho)
    rng = _get_rng(random_state)
    validate_simulation_method(method)
    if method == "shift":
        shift_std = validate_simulation_scale("shift_std", shift_std)
    noise_std = validate_simulation_scale(
        "noise_std", noise_std, allow_zero=True, allow_none=True
    )
    n_breaks = len(boundaries) - 2
    validate_break_dimensions(N, r, bool(n_breaks))

    if method == "shift":
        # Stationary AR(1) factors, initial loadings and loading changes.
        factors = _stationary_factors(T, r, rho, rng)
        first_loading = rng.normal(0.0, 1.0, size=(N, r))
        # Draw one shift even without a break to preserve paired controls.
        shifts = [
            rng.normal(0.0, shift_std, size=(N, r)) for _ in range(max(1, n_breaks))
        ]

        errors = _draw_errors(rng, T, N, noise_std, np.sqrt(r))
        loadings = [first_loading]
        for j in range(n_breaks):
            loadings.append(loadings[-1] + shifts[j])

    else:
        # Preserve the stationary initialization of the Section 5.1 DGP.
        factors = _independent_factors(T, r, rho, rng)

        # Draw errors before independent regime-specific loadings.
        errors = _draw_errors(rng, T, N, noise_std, 1.0, standard_default=True)
        loadings = [
            rng.normal(scale=np.sqrt(1.0 / r), size=(N, r)) for _ in range(n_breaks + 1)
        ]

    # Assemble each regime's observations using its loading matrix.
    X = _assemble_data(factors, loadings, errors, boundaries)
    return X, boundaries[1:-1]


def sim_singular_shift(
    n_samples=300,
    n_features=100,
    n_factors=3,
    *,
    tau=0.5,
    rho=0.5,
    shift_std=1.0,
    noise_std=None,
    random_state=None,
):
    """Generate singular breaks by perturbing the previous regime's loadings.

    Parameters
    ----------
    n_samples : int, default=300
        Number of time observations.
    n_features : int, default=100
        Number of cross-sectional units.
    n_factors : int, default=3
        Number of common factors.
    tau : float, list, tuple, ndarray, or None, default=0.5
        Increasing break fractions. ``None`` generates no breaks.
    rho : float, default=0.5
        Stationary AR(1) coefficient, strictly between -1 and 1.
    shift_std : float, default=1.0
        Positive standard deviation of each loading perturbation.
    noise_std : float or None, default=None
        Nonnegative standard deviation of the idiosyncratic errors. If
        ``None``, it is set to ``sqrt(n_factors)``.
    random_state : int, numpy.random.Generator, numpy.random.RandomState, or None, default=None
        Random seed or generator. A supplied generator is advanced in place.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        Simulated panel, with observations in rows.
    bkps : list of int
        True break positions, excluding the sample endpoint.
    """
    return _simulate_singular(
        n_samples,
        n_features,
        n_factors,
        tau=tau,
        method="shift",
        rho=rho,
        shift_std=shift_std,
        noise_std=noise_std,
        random_state=random_state,
    )


def sim_singular_indep(
    n_samples=300,
    n_features=100,
    n_factors=3,
    *,
    tau=0.5,
    rho=0.5,
    noise_std=None,
    random_state=None,
):
    """Generate singular breaks using independently drawn regime loadings.

    Parameters
    ----------
    n_samples : int, default=300
        Number of time observations.
    n_features : int, default=100
        Number of cross-sectional units.
    n_factors : int, default=3
        Number of common factors.
    tau : float, list, tuple, ndarray, or None, default=0.5
        Increasing break fractions. ``None`` generates no breaks.
    rho : float, default=0.5
        Stationary AR(1) coefficient, strictly between -1 and 1.
    noise_std : float or None, default=None
        Nonnegative standard deviation of the idiosyncratic errors. If
        ``None``, it is set to 1.
    random_state : int, numpy.random.Generator, numpy.random.RandomState, or None, default=None
        Random seed or generator. A supplied generator is advanced in place.
    Notes
    -----
    Factor innovations have unit variance, and loading entries have variance
    ``1 / n_factors``. These settings define this independent-loading DGP.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        Simulated panel, with observations in rows.
    bkps : list of int
        True break positions, excluding the sample endpoint.
    """
    return _simulate_singular(
        n_samples,
        n_features,
        n_factors,
        tau=tau,
        method="independent",
        rho=rho,
        shift_std=1.0,
        noise_std=noise_std,
        random_state=random_state,
    )


# ---------------------------------------------------------------------
# 2. Rotational loading changes
# ---------------------------------------------------------------------


def sim_rotational(
    n_samples=300,
    n_features=100,
    n_factors=3,
    *,
    tau=0.5,
    rho=0.5,
    rotation_matrix=None,
    noise_std=None,
    random_state=None,
):
    """Generate a factor panel with rotational loading changes.

    Parameters
    ----------
    n_samples : int, default=300
        Number of time observations; must be at least 2.
    n_features : int, default=100
        Positive number of cross-sectional units.
    n_factors : int, default=3
        Positive number of common factors, at most ``n_features``. With
        breaks, it must be strictly smaller than ``n_features``.
    tau : float, list, tuple, ndarray, or None, default=0.5
        Increasing break fractions in ``(0, 1)``. Positions use
        ``floor(n_samples * tau)`` and each regime must contain at least two
        observations. ``None`` or an empty collection produces no breaks.
    rho : float, default=0.5
        Factor AR(1) coefficient, strictly between -1 and 1. Values with
        absolute magnitude at least 0.999 raise a warning.
    rotation_matrix : array-like of shape (n_factors, n_factors), optional
        A finite, nonsingular loading transformation. The same matrix is
        applied at each breakpoint: ``loading_after = loading_before @
        rotation_matrix.T``. It need not be orthogonal. If omitted, a new
        nonsingular transformation is generated internally at each breakpoint.
        An identity matrix is rejected when a break is requested. The matrix
        is ignored when there are no breaks.
    noise_std : float or None, default=None
        Nonnegative standard deviation of idiosyncratic errors. If ``None``,
        it is set to ``sqrt(n_factors)``.
    random_state : int, numpy.random.Generator, numpy.random.RandomState, or None, default=None
        Nonnegative seed or random-number generator. ``None`` creates a new
        generator; a supplied generator is advanced in place.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        Simulated panel, with observations in rows.
    bkps : list of int
        Break positions excluding the sample endpoint. A position ``k``
        separates the first ``k`` observations from the remainder.

    Raises
    ------
    TypeError
        If a parameter has an invalid type.
    ValueError
        If a parameter or transformation is invalid, or a regime is too short.

    Examples
    --------
    >>> X, breakpoints = sim_rotational(
    ...     n_factors=2, rotation_matrix=[[1.0, 0.0], [0.5, 2.0]],
    ...     random_state=42,
    ... )
    """
    T, N, r = validate_simulation_dimensions(n_samples, n_features, n_factors)
    boundaries = validate_tau(tau, T)
    rho = validate_simulation_rho(rho)
    rng = _get_rng(random_state)
    noise_std = validate_simulation_scale(
        "noise_std", noise_std, allow_zero=True, allow_none=True
    )

    n_breaks = len(boundaries) - 2

    validate_break_dimensions(N, r, bool(n_breaks))
    rotation_matrix = validate_rotation_matrix(rotation_matrix, r, bool(n_breaks))

    # Generate stationary factors, initial loadings and errors.
    factors = _stationary_factors(T, r, rho, rng)
    first_loading = rng.normal(0.0, 1.0, size=(N, r))
    errors = _draw_errors(rng, T, N, noise_std, np.sqrt(r))
    loadings = [first_loading]
    # Apply a transformation at each rotational break.
    for _ in range(n_breaks):
        transform = (
            _rotation_matrix(r, rng) if rotation_matrix is None else rotation_matrix
        )
        loadings.append(loadings[-1] @ transform.T)

    X = _assemble_data(factors, loadings, errors, boundaries)
    return X, boundaries[1:-1]


# ---------------------------------------------------------------------
# 3. Mixed loading changes
# ---------------------------------------------------------------------


def sim_mixed(
    n_samples=300,
    n_features=100,
    n_factors=3,
    *,
    tau,
    break_types,
    method="shift",
    rho=0.5,
    shift_std=1.0,
    rotation_matrix=None,
    noise_std=None,
    random_state=None,
):
    """Generate a factor panel with both singular and rotational breaks.

    Parameters
    ----------
    n_samples : int, default=300
        Number of time observations; must be at least 2.
    n_features : int, default=100
        Positive number of cross-sectional units; must exceed ``n_factors``.
    n_factors : int, default=3
        Positive number of common factors.
    tau : list, tuple, or ndarray of float
        At least two strictly increasing break fractions in ``(0, 1)``.
        Positions use ``floor(n_samples * tau)`` and each regime must contain
        at least two observations.

    break_types : list or tuple of {'singular', 'rotational'}
        Type of each break, in the same order as ``tau``. Both types must
        appear at least once.

    method : {'shift', 'independent'}, default='shift'
        ``'shift'`` perturbs the previous loadings; ``'independent'`` draws
        new independent loadings at each singular break. The independent
        method uses unit-variance AR(1) innovations, unit-variance errors by
        default, and loadings with entry variance ``1 / n_factors``, matching
        ``sim_singular_indep()``.
    rho : float, default=0.5
        Factor AR(1) coefficient, strictly between -1 and 1. Values with
        absolute magnitude at least 0.999 raise a warning.
    shift_std : float, default=1.0
        Positive standard deviation of loading perturbations for the shift
        method. It is ignored when ``method='independent'``.
    rotation_matrix : array-like of shape (n_factors, n_factors), optional
        Finite, real, nonsingular loading transformation applied at each
        rotational break as ``loading_after = loading_before @ rotation_matrix.T``.
        It need not be orthogonal. If omitted, a new nonsingular
        transformation is generated internally at each rotational break. An identity
        matrix is rejected.
    noise_std : float or None, default=None
        Nonnegative standard deviation of idiosyncratic errors. If ``None``,
        it is set to ``sqrt(n_factors)`` for ``method='shift'`` and to 1 for
        ``method='independent'``.
    random_state : int, numpy.random.Generator, numpy.random.RandomState, or None, default=None
        Nonnegative seed or random-number generator. ``None`` creates a new
        generator; a supplied generator is advanced in place.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        Simulated panel, with observations in rows.
    bkps : list of int
        Break positions excluding the sample endpoint. A position ``k``
        separates the first ``k`` observations from the remainder.

    Raises
    ------
    TypeError
        If a parameter has an invalid type.
    ValueError
        If break types, parameter values, or regime lengths are invalid.
    """
    T, N, r = validate_simulation_dimensions(n_samples, n_features, n_factors)
    boundaries = validate_tau(tau, T)
    rho = validate_simulation_rho(rho)
    rng = _get_rng(random_state)
    n_breaks = len(boundaries) - 2

    validate_mixed_break_types(break_types, n_breaks)
    validate_simulation_method(method)
    if method == "shift":
        shift_std = validate_simulation_scale("shift_std", shift_std)
    noise_std = validate_simulation_scale(
        "noise_std", noise_std, allow_zero=True, allow_none=True
    )
    validate_break_dimensions(N, r, bool(n_breaks))
    rotation_matrix = validate_rotation_matrix(rotation_matrix, r, True)

    # Generate factors, initial loadings and errors for the chosen DGP.
    if method == "shift":
        factors = _stationary_factors(T, r, rho, rng)
        first_loading = rng.normal(0.0, 1.0, size=(N, r))
        errors = _draw_errors(rng, T, N, noise_std, np.sqrt(r))
    else:
        factors = _independent_factors(T, r, rho, rng)
        errors = _draw_errors(rng, T, N, noise_std, 1.0, standard_default=True)
        first_loading = rng.normal(scale=np.sqrt(1.0 / r), size=(N, r))
    loadings = [first_loading]
    # Generate regime-specific loading matrices.
    for kind in break_types:
        if kind == "singular":
            if method == "shift":
                next_loading = loadings[-1] + rng.normal(0.0, shift_std, size=(N, r))
            else:
                next_loading = rng.normal(scale=np.sqrt(1.0 / r), size=(N, r))
        else:
            transform = (
                _rotation_matrix(r, rng) if rotation_matrix is None else rotation_matrix
            )
            next_loading = loadings[-1] @ transform.T

        loadings.append(next_loading)

    X = _assemble_data(factors, loadings, errors, boundaries)
    return X, boundaries[1:-1]
