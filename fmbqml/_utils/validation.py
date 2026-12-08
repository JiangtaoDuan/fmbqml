"""Argument validation shared by public estimators and tests."""

import warnings
from numbers import Integral, Real

import numpy as np


def validate_trim_ratio(trim_ratio: float) -> float:
    """
    Validate trimming ratio.
    """
    if (
        isinstance(trim_ratio, bool)
        or not isinstance(trim_ratio, Real)
        or not (0 < trim_ratio < 0.5)
    ):
        raise ValueError(
            f"trim_ratio must be a real number in (0, 0.5). "
            f"Got trim_ratio={trim_ratio}."
        )

    return float(trim_ratio)


def validate_alpha(alpha: float) -> float:
    """Validate the LR-test significance level (0.01, 0.05, or 0.1)."""
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError(
            f"Significance level 'alpha' must be one of (0.01, 0.05, 0.1). Got {alpha}."
        )

    alpha = float(alpha)

    if alpha not in (0.01, 0.05, 0.1):
        raise ValueError(
            f"Significance level 'alpha' must be one of (0.01, 0.05, 0.1). Got {alpha}."
        )

    return alpha


def validate_boolean(value, name: str) -> bool:
    """Validate a public Boolean option and normalize NumPy Boolean scalars."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a Boolean (True or False). Got {value!r}.")
    return bool(value)


def validate_positive_integer(value, name: str) -> int:
    """
    Validate a strictly positive integer.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer. Got {name}={value}.")

    return int(value)


def validate_nonnegative_integer(value, name: str) -> int:
    """
    Validate a non-negative integer.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer. Got {name}={value}.")

    return int(value)


def validate_random_state(random_state):
    """Validate a public random-state argument and return an integer seed.

    Accepted values are ``None``, a non-negative integer (including NumPy
    integer scalars), a :class:`numpy.random.Generator`, a
    :class:`numpy.random.SeedSequence`, or a legacy
    :class:`numpy.random.RandomState`. Generator-type inputs are converted to
    an integer seed by drawing a single value from them, so the seed that was
    actually used can be stored in the result object and reused to reproduce
    the computation. Boolean values are rejected explicitly because ``bool``
    is a subclass of ``int``.
    """
    if random_state is None:
        return None

    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**32))
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, 2**32, dtype=np.int64))
    if isinstance(random_state, np.random.SeedSequence):
        return int(random_state.generate_state(1, dtype=np.uint32)[0])

    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, Integral)
        or random_state < 0
    ):
        raise ValueError(
            "random_state must be None, a non-negative integer, or a NumPy "
            "Generator, SeedSequence or RandomState. "
            f"Got random_state={random_state!r}."
        )

    return int(random_state)


def _get_max_factor_dim(T: int, N: int) -> int:
    """
    Return the maximum admissible number of factors.

    The number of factors must be smaller than min(T, N),
    so that at least one residual dimension is left.
    """
    max_factor_dim = min(T, N) - 1

    if max_factor_dim < 1:
        raise ValueError(
            "The panel dimensions are too small for factor estimation. "
            f"Require min(T, N) >= 2, got T={T}, N={N}."
        )

    return max_factor_dim


def validate_max_factors(max_factors: int, T: int, N: int) -> int:
    """Validate the maximum factor count against the panel dimensions."""
    max_factors = validate_positive_integer(max_factors, "max_factors")

    max_factor_dim = _get_max_factor_dim(T, N)

    if max_factors > max_factor_dim:
        raise ValueError(
            f"Parameter 'max_factors' is too large relative to sample size. "
            f"Require max_factors <= min(T, N) - 1 = {max_factor_dim}, "
            f"got max_factors={max_factors}."
        )

    return max_factors


# ---------------------------------------------------------------------
# Simulation input validation
# ---------------------------------------------------------------------


def validate_simulation_dimensions(n_samples, n_features, n_factors):
    """Validate the dimensions used by the simulation functions.

    Parameters
    ----------
    n_samples : int
        Number of observations; must be at least 2.
    n_features : int
        Number of observed variables; must be at least 1.
    n_factors : int
        Number of factors; must be at least 1 and no greater than
        ``n_features``.

    Returns
    -------
    tuple of int
        Validated values of ``(n_samples, n_features, n_factors)``.

    Raises
    ------
    TypeError
        If any dimension is not an integer.
    ValueError
        If a dimension is below its minimum or ``n_factors`` exceeds
        ``n_features``.
    """
    for name, value, minimum in (
        ("n_samples", n_samples, 2),
        ("n_features", n_features, 1),
        ("n_factors", n_factors, 1),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer.")
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}.")

    if n_factors > n_features:
        raise ValueError("n_factors cannot exceed n_features.")

    return int(n_samples), int(n_features), int(n_factors)


def validate_tau(tau, n_samples):
    """Validate break fractions and return regime boundaries.

    Parameters
    ----------
    tau : float, list, tuple, ndarray, or None
        Break fractions in strictly increasing order. ``None`` represents
        a no-break design.
    n_samples : int
        Total number of observations.

    Returns
    -------
    list of int
        Regime boundaries, including 0 and ``n_samples``. Each regime
        contains at least two observations.

    Raises
    ------
    TypeError
        If ``tau`` or any break fraction has an unsupported type.
    ValueError
        If ``tau`` is not one-dimensional, a fraction is non-finite or
        outside (0, 1), fractions are not strictly increasing, or a
        resulting regime contains fewer than two observations.
    """
    if tau is None:
        fractions = []
    elif isinstance(tau, Real) and not isinstance(tau, (bool, np.bool_)):
        fractions = [tau]
    elif isinstance(tau, (list, tuple, np.ndarray)):
        fractions = list(tau)
        if np.asarray(tau, dtype=object).ndim != 1:
            raise ValueError("tau must be one-dimensional.")
    else:
        raise TypeError("tau must be a fraction, list, tuple, ndarray, or None.")

    checked = []
    for value in fractions:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError("Each tau value must be a real number.")
        value = float(value)
        if not np.isfinite(value) or not 0 < value < 1:
            raise ValueError("Each tau value must be finite and between 0 and 1.")
        if checked and value <= checked[-1]:
            raise ValueError("tau values must be strictly increasing and unique.")
        checked.append(value)

    boundaries = [0] + [int(np.floor(n_samples * x)) for x in checked] + [n_samples]
    if np.any(np.diff(boundaries) < 2):
        raise ValueError("Each regime must contain at least two observations.")
    return boundaries


def validate_simulation_rho(rho):
    """Validate the AR(1) coefficient used in simulated factors."""
    if isinstance(rho, (bool, np.bool_)) or not isinstance(rho, Real):
        raise TypeError("rho must be a real number.")
    rho = float(rho)
    if not np.isfinite(rho) or not -1 < rho < 1:
        raise ValueError("rho must be finite and strictly between -1 and 1.")
    if abs(rho) >= 0.999:
        warnings.warn(
            "rho is close to a unit root; simulated factors may be highly persistent.",
            RuntimeWarning,
            stacklevel=3,
        )
    return rho


def validate_simulation_scale(name, value, *, allow_zero=False, allow_none=False):
    """Validate a finite positive or nonnegative simulation scale.

    Set ``allow_zero`` to permit zero and ``allow_none`` to permit ``None``.
    """
    if value is None and allow_none:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        suffix = " or None" if allow_none else ""
        raise TypeError(f"{name} must be a real number{suffix}.")
    value = float(value)
    if not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        requirement = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {requirement}.")
    return value


def validate_simulation_method(method):
    """Validate the loading-generation method."""
    if method not in ("shift", "independent"):
        raise ValueError("method must be 'shift' or 'independent'.")


def validate_break_dimensions(n_features, n_factors, has_break):
    """Check the dimensional condition required for loading changes."""
    if has_break and n_features <= n_factors:
        raise ValueError("Loading changes require n_features > n_factors.")


def validate_mixed_break_types(break_types, n_breaks):
    """Validate the ordered break types used by the mixed DGP."""
    if n_breaks < 2:
        raise ValueError("sim_mixed requires at least two breakpoints.")
    if not isinstance(break_types, (list, tuple)) or len(break_types) != n_breaks:
        raise ValueError("break_types must have the same length as tau.")
    if any(kind not in ("singular", "rotational") for kind in break_types):
        raise ValueError("break_types entries must be 'singular' or 'rotational'.")
    if set(break_types) != {"singular", "rotational"}:
        raise ValueError(
            "break_types must include at least one singular and one rotational break."
        )


def validate_rotation_matrix(rotation_matrix, n_factors, has_rotational_break):
    """Validate an optional nonsingular real loading transformation.

    Parameters
    ----------
    rotation_matrix : array-like or None
        Real-valued transformation matrix. It must be square with
        dimension ``n_factors`` and nonsingular when required.
    n_factors : int
        Number of factors.
    has_rotational_break : bool
        Whether the simulation includes a rotational break.

    Returns
    -------
    ndarray or None
        Validated transformation matrix, or ``None`` if no matrix is
        needed for the requested simulation.

    Raises
    ------
    ValueError
        If the supplied matrix is complex, cannot be converted to a
        real-valued array, has an invalid shape, contains non-finite
        values, is singular, or is the identity matrix when a
        rotational break is requested.
    """
    if rotation_matrix is None or not has_rotational_break:
        return None
    if np.iscomplexobj(rotation_matrix):
        raise ValueError("rotation_matrix must contain real numbers.")
    try:
        matrix = np.asarray(rotation_matrix, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("rotation_matrix must contain real numbers.") from exc
    if matrix.shape != (n_factors, n_factors):
        raise ValueError("rotation_matrix must have shape (n_factors, n_factors).")
    if not np.isfinite(matrix).all():
        raise ValueError("rotation_matrix must contain only finite values.")
    if np.linalg.matrix_rank(matrix) < n_factors:
        raise ValueError("rotation_matrix must be nonsingular.")
    if np.array_equal(matrix, np.eye(n_factors)):
        raise ValueError(
            "rotation_matrix must not be the identity when a rotational break is requested."
        )
    return matrix


def validate_simulation_random_state(random_state):
    """Validate a simulation seed or accept an existing NumPy RNG unchanged."""
    if isinstance(random_state, (np.random.Generator, np.random.RandomState)):
        return random_state
    if random_state is None:
        return None
    if isinstance(random_state, (bool, np.bool_)) or not isinstance(
        random_state, Integral
    ):
        raise TypeError(
            "random_state must be None, a nonnegative integer, "
            "or a NumPy random generator."
        )
    if random_state < 0:
        raise ValueError("random_state must be nonnegative.")
    return int(random_state)
