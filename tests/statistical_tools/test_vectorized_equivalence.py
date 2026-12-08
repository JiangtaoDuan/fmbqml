"""Vectorized simulation code must reproduce the original scalar loops."""

import numpy as np
import pytest

from fmbqml.statistical_tools.brownian import simulate_brownian_motion
from fmbqml.statistical_tools.critical_values import (
    bridge_score_matrix,
    simulate_single_sup_lr_critical_values,
)
from fmbqml._utils.partition import optimize_additive_partition


def _loop_brownian(t, n, dim, rng):
    grid_points = round(t * n)
    path = np.zeros((dim, grid_points))
    path[:, 0] = rng.standard_normal(dim) / np.sqrt(n)
    for step in range(1, grid_points):
        path[:, step] = path[:, step - 1] + rng.standard_normal(dim) / np.sqrt(n)
    return path


def _loop_bridge_scores(bridge, omega, min_length, denominator_scale=2.0):
    grid_size = bridge.shape[1] - 1
    scores = np.full((grid_size + 1, grid_size + 1), -np.inf)
    for start in range(grid_size):
        ends = np.arange(start + min_length, grid_size + 1)
        increments = (bridge[:, ends] - bridge[:, start, None]).T
        quadratic = np.einsum("ij,jk,ik->i", increments, omega, increments)
        scores[start, ends] = quadratic / (
            denominator_scale * (ends - start) / grid_size
        )
    return scores


def _loop_partition(values, n_segments, min_length, maximize):
    final_point = values.shape[0] - 1
    initial = -np.inf if maximize else np.inf
    dynamic = np.full((n_segments + 1, final_point + 1), initial)
    previous = np.full((n_segments + 1, final_point + 1), -1, dtype=int)
    dynamic[0, 0] = 0.0
    for segment in range(1, n_segments + 1):
        latest_end = final_point - (n_segments - segment) * min_length
        for end in range(segment * min_length, latest_end + 1):
            starts = np.arange((segment - 1) * min_length, end - min_length + 1)
            candidates = dynamic[segment - 1, starts] + values[starts, end]
            index = int(np.argmax(candidates) if maximize else np.argmin(candidates))
            dynamic[segment, end] = candidates[index]
            previous[segment, end] = starts[index]
    breakpoints, end = [], final_point
    for segment in range(n_segments, 0, -1):
        start = int(previous[segment, end])
        if segment > 1:
            breakpoints.append(start)
        end = start
    return float(dynamic[n_segments, final_point]), breakpoints[::-1]


def _omega(dimension, seed):
    a = np.random.default_rng(seed).standard_normal((dimension, dimension))
    return a @ a.T


@pytest.mark.parametrize("seed", range(5))
def test_brownian_motion_matches_step_recursion_exactly(seed):
    vectorized = simulate_brownian_motion(1, 500, 9, rng=np.random.default_rng(seed))
    looped = _loop_brownian(1, 500, 9, np.random.default_rng(seed))
    assert np.array_equal(vectorized, looped)


@pytest.mark.parametrize("min_length", [1, 5, 50])
def test_bridge_scores_match_segment_loop(min_length):
    rng = np.random.default_rng(3)
    motion = np.column_stack([np.zeros(4), np.cumsum(rng.standard_normal((4, 200)), 1)])
    bridge = motion - motion[:, -1, None] * np.arange(201) / 200
    omega = _omega(4, 4)
    vectorized = bridge_score_matrix(bridge, omega, min_length)
    looped = _loop_bridge_scores(bridge, omega, min_length)
    assert np.array_equal(np.isinf(vectorized), np.isinf(looped))
    finite = np.isfinite(looped)
    np.testing.assert_allclose(vectorized[finite], looped[finite], rtol=1e-10)


@pytest.mark.parametrize("maximize", [True, False])
def test_partition_matches_scalar_recursion_including_ties(maximize):
    rng = np.random.default_rng(11)
    for _ in range(100):
        size = int(rng.integers(8, 40))
        min_length = int(rng.integers(1, 4))
        n_segments = int(rng.integers(1, 4))
        if n_segments * min_length > size:
            continue
        values = rng.integers(0, 4, (size + 1, size + 1)).astype(float)
        for start in range(size + 1):
            values[start, : start + min_length] = -np.inf if maximize else np.inf
        assert optimize_additive_partition(
            values, n_segments, min_length, maximize=maximize
        ) == _loop_partition(values, n_segments, min_length, maximize)


def test_single_break_simulation_matches_reference_loop():
    omega = _omega(4, 8)
    trim_ratio, grid_size = 0.3, 200
    _, simulated = simulate_single_sup_lr_critical_values(
        omega, trim_ratio, n_sim=20, grid_size=grid_size, random_state=1, n_jobs=1
    )
    seeds = np.random.default_rng(1).integers(
        0, np.iinfo(np.uint32).max, size=20, dtype=np.uint32
    )
    h_grid = int(np.ceil(grid_size * trim_ratio))
    for value, seed in zip(simulated, seeds):
        motion = _loop_brownian(1, grid_size, 4, np.random.default_rng(int(seed)))
        terminal = motion[:, -1]
        reference = max(
            float(
                (motion[:, j - 1] - j / grid_size * terminal)
                @ omega
                @ (motion[:, j - 1] - j / grid_size * terminal)
            )
            / (2 * j / grid_size * (1 - j / grid_size))
            for j in range(h_grid, grid_size - h_grid + 1)
        )
        assert value == pytest.approx(reference, rel=1e-12)
