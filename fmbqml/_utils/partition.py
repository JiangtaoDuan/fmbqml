"""Generic dynamic-programming tools for additive partitions."""

from numbers import Integral

import numpy as np


def optimize_additive_partition(
    values: np.ndarray,
    n_segments: int,
    min_length: int,
    maximize: bool = False,
) -> tuple[float, list[int]]:
    """Optimize an additive criterion over exactly ``n_segments`` segments.

    ``values[start, end]`` is the score of the half-open segment
    ``[start, end)``. Dynamic programming enforces ``min_length``
    and backtracks the optimal internal endpoints. Infinite scores
    can be used to mark inadmissible segments: use positive infinity
    when minimizing and negative infinity when maximizing. If no
    finite complete partition exists, a ``RuntimeError`` is raised.

    Parameters
    ----------
    values : ndarray of shape (T + 1, T + 1)
        Segment-score matrix. ``values[start, end]`` contains the
        score associated with the half-open segment ``[start, end)``.
    n_segments : int
        Exact number of segments in the partition.
    min_length : int
        Minimum number of observations required in each segment.
    maximize : bool, default=False
        Whether to maximize the additive criterion. If False, the
        criterion is minimized.

    Returns
    -------
    optimum : float
        Optimal value of the additive criterion.
    breakpoints : list of int
        Internal segment boundaries in ascending order, using
        zero-based indexing.

    Raises
    ------
    TypeError
        If ``n_segments`` or ``min_length`` is not an integer, or if
        ``values`` cannot be converted to a floating-point array.
    ValueError
        If ``values`` is not a square matrix, contains NaN, the integer
        arguments are not positive, or no feasible partition exists
        under the minimum segment length.
    RuntimeError
        If no finite complete partition is found.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("values must be a square matrix.")
    if np.isnan(values).any():
        raise ValueError("values must not contain NaN.")
    for name, value in (("n_segments", n_segments), ("min_length", min_length)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a positive integer.")
        if value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    n_segments, min_length = int(n_segments), int(min_length)

    final_point = values.shape[0] - 1
    if n_segments * min_length > final_point:
        raise ValueError("No feasible partition exists under min_length.")

    initial = -np.inf if maximize else np.inf
    dynamic = np.full((n_segments + 1, final_point + 1), initial)
    previous = np.full((n_segments + 1, final_point + 1), -1, dtype=int)
    dynamic[0, 0] = 0.0

    for segment in range(1, n_segments + 1):
        earliest_end = segment * min_length
        latest_end = final_point - (n_segments - segment) * min_length
        ends = np.arange(earliest_end, latest_end + 1)
        starts = np.arange((segment - 1) * min_length, latest_end - min_length + 1)

        # Columns preserve candidate order, including the first optimum on ties.
        admissible = starts[:, None] <= ends[None, :] - min_length
        candidates = np.full(admissible.shape, initial)
        np.add(
            dynamic[segment - 1, starts, None],
            values[np.ix_(starts, ends)],
            out=candidates,
            where=admissible,
        )
        indices = (
            np.argmax(candidates, axis=0)
            if maximize
            else np.argmin(candidates, axis=0)
        )
        dynamic[segment, ends] = candidates[indices, np.arange(len(ends))]
        previous[segment, ends] = starts[indices]

    optimum = float(dynamic[n_segments, final_point])
    if not np.isfinite(optimum):
        raise RuntimeError("No feasible partition was found.")

    breakpoints = []
    end = final_point
    for segment in range(n_segments, 0, -1):
        start = int(previous[segment, end])
        if segment > 1:
            breakpoints.append(start)
        end = start
    breakpoints.reverse()
    return optimum, breakpoints


__all__ = ["optimize_additive_partition"]
