"""
FRED-MD preprocessing implemented from published statistical definitions.

This module is an independently organized NumPy implementation of:
- the seven FRED-MD transformation-code rules described by McCracken and Ng;
- the 10-IQR outlier rule used in the FRED-MD empirical workflow;
- Bai and Ng's IC2 criterion for selecting the number of static factors;
- principal-component reconstruction by singular-value decomposition;
- iterative PCA/EM completion of missing observations.

No MATLAB or third-party FRED-MD source file is imported or executed.

Main interface
--------------
prepare_fred_md(raw_data, transform_codes, ...)

Parameters
----------
raw_data : array-like, shape (T, N)
    Original monthly observations, excluding the transformation-code row.
transform_codes : array-like, shape (N,)
    FRED-MD transformation codes, integers 1 through 7.

Returns
-------
panel : ndarray, shape (T - drop_initial, N)
    Transformed, cleaned, EM-completed, and optionally standardized panel.
diagnostics : dict
    Intermediate arrays and EM/outlier diagnostics.

References
----------
McCracken, M. W., and Ng, S. (2016). FRED-MD: A Monthly Database
for Macroeconomic Research. Journal of Business & Economic Statistics,
34(4), 574-589.

Bai, J., and Ng, S. (2002). Determining the Number of Factors in
Approximate Factor Models. Econometrica, 70(1), 191-221.

Important
---------
This implementation is based on the published transformations and
statistical definitions. It is not a claim of bit-for-bit equivalence
to any particular MATLAB or third-party Python implementation.
"""

from __future__ import annotations

import numpy as np


def _as_panel(data, *, name="data"):
    """Convert input to a finite-or-missing two-dimensional float array."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array.")
    if x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"{name} must have at least one row and one column.")
    x = x.copy()
    x[~np.isfinite(x)] = np.nan
    return x


def apply_transformations(raw_data, transform_codes):
    """Apply the seven published FRED-MD transformation-code rules."""
    x = _as_panel(raw_data, name="raw_data")
    codes = np.asarray(transform_codes, dtype=int).reshape(-1)

    if x.shape[1] != codes.size:
        raise ValueError(
            "The number of columns in raw_data must equal the number "
            "of transformation codes."
        )
    if not np.isin(codes, np.arange(1, 8)).all():
        raise ValueError("FRED-MD transformation codes must be integers 1--7.")

    t, n = x.shape
    transformed = np.full((t, n), np.nan, dtype=float)
    small = 1e-6

    for j, code in enumerate(codes):
        series = x[:, j]

        if code == 1:
            result = series.copy()

        elif code == 2:
            result = np.full(t, np.nan)
            result[1:] = series[1:] - series[:-1]

        elif code == 3:
            result = np.full(t, np.nan)
            result[2:] = (
                series[2:] - 2.0 * series[1:-1] + series[:-2]
            )

        elif code == 4:
            result = np.full(t, np.nan)
            observed = series[np.isfinite(series)]
            if observed.size and np.min(observed) > small:
                result = np.log(series)

        elif code == 5:
            result = np.full(t, np.nan)
            observed = series[np.isfinite(series)]
            if observed.size and np.min(observed) > small:
                logged = np.log(series)
                result[1:] = logged[1:] - logged[:-1]

        elif code == 6:
            result = np.full(t, np.nan)
            observed = series[np.isfinite(series)]
            if observed.size and np.min(observed) > small:
                logged = np.log(series)
                result[2:] = (
                    logged[2:] - 2.0 * logged[1:-1] + logged[:-2]
                )

        else:  # code == 7: first difference of the simple percentage change
            percentage_change = np.full(t, np.nan)
            previous = series[:-1]
            current = series[1:]
            valid = (
                np.isfinite(previous)
                & np.isfinite(current)
                & (np.abs(previous) > small)
            )
            change = np.full(t - 1, np.nan)
            change[valid] = current[valid] / previous[valid] - 1.0
            percentage_change[1:] = change

            result = np.full(t, np.nan)
            result[2:] = (
                percentage_change[2:] - percentage_change[1:-1]
            )

        result[~np.isfinite(result)] = np.nan
        transformed[:, j] = result

    return transformed


def replace_extreme_observations(data, multiplier=10.0):
    """Mark observations beyond multiplier times the IQR from the median."""
    x = _as_panel(data)
    if multiplier <= 0:
        raise ValueError("multiplier must be positive.")

    with np.errstate(all="ignore"):
        median = np.nanmedian(x, axis=0)
        q25, q75 = np.nanpercentile(x, [25.0, 75.0], axis=0)

    iqr = q75 - q25
    distance = np.abs(x - median[None, :])
    outlier_mask = (
        np.isfinite(x)
        & np.isfinite(median[None, :])
        & np.isfinite(iqr[None, :])
        & (distance > multiplier * iqr[None, :])
    )

    cleaned = x.copy()
    cleaned[outlier_mask] = np.nan
    counts = np.sum(outlier_mask, axis=0).astype(int)
    return cleaned, counts


def _center_and_scale(panel, method=2):
    """Center and scale columns using the selected convention."""
    x = _as_panel(panel)
    t, n = x.shape

    if np.isnan(x).any():
        raise ValueError("Centering/scaling requires a completed panel.")

    if method == 0:
        location = np.zeros((1, n))
        scale = np.ones((1, n))
    elif method == 1:
        location = np.mean(x, axis=0, keepdims=True)
        scale = np.ones((1, n))
    elif method == 2:
        location = np.mean(x, axis=0, keepdims=True)
        scale = np.std(x, axis=0, ddof=1, keepdims=True)
    elif method == 3:
        location = np.cumsum(x, axis=0) / np.arange(1, t + 1)[:, None]
        scale = np.std(x, axis=0, ddof=1, keepdims=True)
    else:
        raise ValueError("demean_method must be 0, 1, 2, or 3.")

    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError(
            "At least one series has zero or invalid scale; "
            "inspect constant or insufficiently observed columns."
        )

    return (x - location) / scale, location, scale


def _pca_low_rank(panel, n_factors):
    """Compute the rank-k least-squares PCA reconstruction using SVD."""
    x = _as_panel(panel)
    if np.isnan(x).any():
        raise ValueError("PCA input must not contain missing values.")

    maximum_rank = min(x.shape)
    if not isinstance(n_factors, (int, np.integer)):
        raise TypeError("n_factors must be an integer.")
    if n_factors < 0 or n_factors > maximum_rank:
        raise ValueError(
            f"n_factors must lie between 0 and {maximum_rank}."
        )
    if n_factors == 0:
        return np.zeros_like(x)

    left, singular_values, right_transpose = np.linalg.svd(
        x, full_matrices=False
    )
    return (
        left[:, :n_factors]
        * singular_values[:n_factors][None, :]
    ) @ right_transpose[:n_factors, :]


def _bai_ng_ic2(panel, max_factors):
    """Evaluate Bai-Ng IC2 for k=0,...,max_factors."""
    x = _as_panel(panel)
    if np.isnan(x).any():
        raise ValueError("IC2 input must not contain missing values.")

    t, n = x.shape
    upper = min(int(max_factors), min(t, n))
    if upper < 0:
        raise ValueError("max_factors must be nonnegative.")

    penalty_per_factor = ((n + t) / (n * t)) * np.log(min(n, t))
    values = []
    residual_variances = []

    for k in range(upper + 1):
        fitted = _pca_low_rank(x, k)
        residual_variance = float(np.mean((x - fitted) ** 2))
        residual_variance = max(residual_variance, np.finfo(float).tiny)
        criterion_value = (
            np.log(residual_variance) + k * penalty_per_factor
        )
        residual_variances.append(residual_variance)
        values.append(float(criterion_value))

    selected = int(np.argmin(values))
    return selected, {
        "factor_counts": np.arange(upper + 1, dtype=int),
        "ic2": np.asarray(values, dtype=float),
        "residual_variances": np.asarray(residual_variances, dtype=float),
    }


def complete_missing_em(
    data,
    max_factors=8,
    criterion=2,
    demean_method=2,
    tolerance=1e-6,
    max_iter=200,
    verbose=False,
):
    """Complete missing entries by iterative PCA reconstruction.

    Missing cells are initialized with their column means. At each iteration,
    the completed panel is centered/scaled, the factor count is selected by
    Bai-Ng IC2 (or IC1/IC3), and a low-rank PCA reconstruction is computed.
    Only cells that were missing in the original input are updated.
    """
    original = _as_panel(data)
    if np.any(np.all(np.isnan(original), axis=0)):
        bad = np.flatnonzero(np.all(np.isnan(original), axis=0)).tolist()
        raise ValueError(f"Entirely missing columns cannot be imputed: {bad}")
    if np.any(np.all(np.isnan(original), axis=1)):
        bad = np.flatnonzero(np.all(np.isnan(original), axis=1)).tolist()
        raise ValueError(f"Entirely missing rows cannot be imputed: {bad}")

    if criterion not in (1, 2, 3):
        raise ValueError("criterion must be 1, 2, or 3.")
    if max_iter < 1 or tolerance <= 0:
        raise ValueError("max_iter and tolerance must be positive.")

    t, n = original.shape
    max_factors = min(int(max_factors), min(t, n))
    if max_factors < 0:
        raise ValueError("max_factors must be nonnegative.")

    missing_mask = np.isnan(original)
    column_means = np.nanmean(original, axis=0)
    completed = original.copy()
    if missing_mask.any():
        row_indices, col_indices = np.where(missing_mask)
        completed[row_indices, col_indices] = column_means[col_indices]

    previous_reconstruction = None
    final_error = 0.0
    selected_factors = 0
    ic_diagnostics = None
    iterations = 0

    # Iterate at least once so the factor count and diagnostics are available.
    for iteration in range(1, max_iter + 1):
        standardized, location, scale = _center_and_scale(
            completed, method=demean_method
        )

        if criterion == 2:
            selected_factors, ic_diagnostics = _bai_ng_ic2(
                standardized, max_factors
            )
        else:
            # Bai-Ng IC1 and IC3 use the same PCA residual variance with
            # their respective published penalty functions.
            selected_factors, ic_diagnostics = _select_bai_ng_general(
                standardized, max_factors, criterion
            )

        reconstruction = _pca_low_rank(standardized, selected_factors)

        if previous_reconstruction is None:
            final_error = np.inf
        else:
            difference = reconstruction - previous_reconstruction
            denominator = float(np.sum(previous_reconstruction ** 2))
            denominator = max(denominator, np.finfo(float).eps)
            final_error = float(np.sum(difference ** 2) / denominator)

        reconstructed_original_scale = reconstruction * scale + location
        if missing_mask.any():
            completed[missing_mask] = reconstructed_original_scale[missing_mask]

        iterations = iteration
        if verbose:
            print(
                f"EM iteration {iteration:03d}: "
                f"relative change={final_error:.8g}, "
                f"selected factors={selected_factors}"
            )

        if not missing_mask.any():
            final_error = 0.0
            break
        if previous_reconstruction is not None and final_error <= tolerance:
            break

        previous_reconstruction = reconstruction.copy()

    if not np.isfinite(completed).all():
        raise RuntimeError("EM completion did not produce a fully finite panel.")

    # Re-evaluate the final factor count on the final completed panel.
    final_standardized, _, _ = _center_and_scale(
        completed, method=demean_method
    )
    if criterion == 2:
        selected_factors, ic_diagnostics = _bai_ng_ic2(
            final_standardized, max_factors
        )
    else:
        selected_factors, ic_diagnostics = _select_bai_ng_general(
            final_standardized, max_factors, criterion
        )

    return {
        "completed": completed,
        "selected_factors": selected_factors,
        "iterations": iterations,
        "final_error": float(final_error),
        "ic": ic_diagnostics,
        "missing_count": int(missing_mask.sum()),
    }


def _select_bai_ng_general(panel, max_factors, criterion):
    """Select factors using one of Bai-Ng IC1, IC2, or IC3."""
    x = _as_panel(panel)
    t, n = x.shape
    upper = min(int(max_factors), min(t, n))
    m = min(n, t)
    if criterion == 1:
        penalty = ((n + t) / (n * t)) * np.log((n * t) / (n + t))
    elif criterion == 2:
        penalty = ((n + t) / (n * t)) * np.log(m)
    elif criterion == 3:
        penalty = np.log(m) / m
    else:
        raise ValueError("criterion must be 1, 2, or 3.")

    ic_values = []
    residual_variances = []
    for k in range(upper + 1):
        fitted = _pca_low_rank(x, k)
        variance = max(
            float(np.mean((x - fitted) ** 2)),
            np.finfo(float).tiny,
        )
        residual_variances.append(variance)
        ic_values.append(float(np.log(variance) + k * penalty))

    selected = int(np.argmin(ic_values))
    return selected, {
        "factor_counts": np.arange(upper + 1, dtype=int),
        "ic": np.asarray(ic_values, dtype=float),
        "residual_variances": np.asarray(residual_variances, dtype=float),
        "criterion": f"IC{criterion}",
    }


def prepare_fred_md(
    raw_data,
    transform_codes,
    max_factors=8,
    criterion=2,
    demean_method=2,
    drop_initial=2,
    standardize=True,
    outlier_multiplier=10.0,
    tolerance=1e-6,
    max_iter=200,
    verbose=False,
):
    """Run transformations, initial trimming, outlier treatment, and EM."""
    transformed_all = apply_transformations(raw_data, transform_codes)

    if not isinstance(drop_initial, (int, np.integer)) or drop_initial < 0:
        raise ValueError("drop_initial must be a nonnegative integer.")
    if drop_initial >= transformed_all.shape[0]:
        raise ValueError("drop_initial removes all observations.")

    transformed = transformed_all[drop_initial:, :]

    if np.any(np.all(np.isnan(transformed), axis=0)):
        bad = np.flatnonzero(np.all(np.isnan(transformed), axis=0)).tolist()
        raise ValueError(
            "Some variables contain no usable observations after "
            f"transformation and trimming: column indices {bad}."
        )

    cleaned, outlier_counts = replace_extreme_observations(
        transformed, multiplier=outlier_multiplier
    )

    em = complete_missing_em(
        cleaned,
        max_factors=max_factors,
        criterion=criterion,
        demean_method=demean_method,
        tolerance=tolerance,
        max_iter=max_iter,
        verbose=verbose,
    )
    completed = em["completed"]

    if standardize:
        means = np.mean(completed, axis=0, keepdims=True)
        standard_deviations = np.std(
            completed, axis=0, ddof=1, keepdims=True
        )
        if np.any(~np.isfinite(standard_deviations)) or np.any(
            standard_deviations <= 0
        ):
            raise ValueError(
                "Cannot standardize one or more constant or invalid series."
            )
        panel = (completed - means) / standard_deviations
    else:
        panel = completed.copy()

    diagnostics = {
        "transformed": transformed,
        "cleaned": cleaned,
        "outlier_counts": outlier_counts,
        "em": em,
        "transformation_codes": np.asarray(transform_codes, dtype=int).copy(),
        "drop_initial": int(drop_initial),
    }
    return panel, diagnostics


