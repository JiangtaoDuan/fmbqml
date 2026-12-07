"""Utilities for validating and labeling breakpoint locations."""

import math
from collections.abc import Iterable
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd


def ceil_fraction(n: int, fraction: float) -> int:
    """Return the ceiling of a product, accounting for floating-point rounding."""
    value = n * fraction
    nearest = round(value)
    if nearest > 0 and abs(value - nearest) <= 4 * math.ulp(value):
        return int(nearest)
    return math.ceil(value)


def calculate_break_range(T: int, trim_ratio: float) -> tuple[int, int]:
    """
    Compute and validate the admissible breakpoint search range.

    Parameters
    ----------
    T : int
        Sample size.
    trim_ratio : float
        Trimming ratio. Must satisfy 0 < trim_ratio < 0.5.

    Returns
    -------
    tuple
        (t_min, t_max), the lower and upper bounds of the breakpoint
        search interval.
    """
    if isinstance(T, bool) or not isinstance(T, Integral) or T <= 0:
        raise ValueError(f"T must be a positive integer. Got T={T}.")

    if (
        isinstance(trim_ratio, bool)
        or not isinstance(trim_ratio, Real)
        or not (0 < trim_ratio < 0.5)
    ):
        raise ValueError(
            f"trim_ratio must be a real number in (0, 0.5). "
            f"Got trim_ratio={trim_ratio}."
        )

    h = compute_min_segment_length(T, trim_ratio)

    t_min = h
    t_max = T - h

    if t_min > t_max:
        raise ValueError(
            f"Invalid break search range: ({t_min}, {t_max}). "
            f"Check trim_ratio={trim_ratio} or sample size T={T}."
        )

    return t_min, t_max


def compute_min_segment_length(T: int, trim_ratio: float) -> int:
    """
    Compute the minimum segment length implied by trim_ratio.

    Parameters
    ----------
    T : int
        Sample size.
    trim_ratio : float
        Trimming ratio for breakpoint search.
        Must satisfy 0 < trim_ratio < 0.5.

    Returns
    -------
    int
        Minimum segment length, computed using ceil(T * trim_ratio), with
        near-integer floating-point products corrected for rounding.
    """
    if isinstance(T, bool) or not isinstance(T, Integral) or T <= 0:
        raise ValueError(f"T must be a positive integer. Got T={T}.")

    if (
        isinstance(trim_ratio, bool)
        or not isinstance(trim_ratio, Real)
        or not (0 < trim_ratio < 0.5)
    ):
        raise ValueError(
            f"trim_ratio must be a real number in (0, 0.5). "
            f"Got trim_ratio={trim_ratio}."
        )

    # Every admissible segment must contain at least T * trim_ratio observations.
    min_segment_length = ceil_fraction(T, trim_ratio)

    if min_segment_length < 1:
        raise ValueError(
            "The minimum segment length is less than 1. "
            f"Got T={T}, trim_ratio={trim_ratio}, "
            f"min_segment_length={min_segment_length}."
        )

    return min_segment_length


def map_breakpoint_to_label(breakpoint: int | None, index) -> Any | None:
    """
    Map a 1-indexed breakpoint position to the corresponding index label.

    Parameters
    ----------
    breakpoint : int or None
        One-indexed breakpoint position.
    index : index-like or None
        Original observation index used to retrieve the corresponding label.

    Returns
    -------
    Any or None
        Corresponding index label, or None if the breakpoint or label is
        missing, the index is unavailable, or the breakpoint is out of range.
    """
    if breakpoint is None or index is None:
        return None

    idx = int(breakpoint) - 1

    if idx < 0 or idx >= len(index):
        return None

    label = index[idx]
    if label is None or (np.ndim(label) == 0 and pd.isna(label)):
        return None
    return label


def map_breakpoints_to_labels(breakpoints: Iterable[int], index) -> list[Any]:
    """
    Map 1-indexed breakpoint positions to corresponding index labels.

    Parameters
    ----------
    breakpoints : iterable of int
        One-indexed breakpoint positions.
    index : index-like or None
        Original observation index used to retrieve the corresponding labels.

    Returns
    -------
    list
        Corresponding index labels in the input breakpoint order. A missing
        or out-of-range breakpoint and any missing label has a None placeholder.
        Returns an empty list if ``breakpoints`` or ``index`` is None.
    """
    if breakpoints is None or index is None:
        return []

    return [map_breakpoint_to_label(breakpoint, index) for breakpoint in breakpoints]
