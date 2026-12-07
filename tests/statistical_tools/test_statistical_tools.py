"""Tests for statistical_tools test_statistical_tools."""

import logging

import numpy as np
import pytest

import fmbqml.statistical_tools.critical_values as critical_module
import fmbqml.statistical_tools.hac as hac_module
from fmbqml.statistical_tools import select_critical_value
from fmbqml.statistical_tools.brownian import simulate_brownian_motion
from fmbqml.statistical_tools.critical_values import (
    bridge_score_matrix,
    joint_sup_lr_cv,
    simulate_single_sup_lr_critical_values,
)
from fmbqml.statistical_tools.hac import hac_newey_west_94


def test_brownian_reproducibility_and_original_rng_sequence():
    seed = 121
    n, d = 8, 3
    got = simulate_brownian_motion(1.0, n, d, np.random.default_rng(seed))
    ref_rng = np.random.default_rng(seed)
    increments = np.column_stack([ref_rng.standard_normal(d) for _ in range(n)])
    expected = np.cumsum(increments / np.sqrt(n), axis=1)
    np.testing.assert_array_equal(got, expected)


def test_brownian_rejects_a_grid_with_no_points():
    with pytest.raises(ValueError, match="no simulation points"):
        simulate_brownian_motion(0.01, 1, 1)


def test_hac_prewhitening_preserves_original_inverse_path(monkeypatch):
    X = np.arange(24, dtype=float).reshape(8, 3)
    e = np.ones((8, 1))
    betahat = 0.25 * np.eye(3)
    residuals = X.copy()
    monkeypatch.setattr(
        hac_module,
        "fit_var",
        lambda data, p_min, p_max, cons: (betahat, residuals),
    )

    result = hac_module.hac_newey_west_94(
        X, e, cons=0, kernel=0, a=4, pw=1, p_min=1, p_max=1, m=1.5
    )
    V = residuals.T @ residuals / residuals.shape[0]
    D = np.eye(3) - betahat
    expected = np.linalg.inv(D) @ V @ np.linalg.inv(D.T)
    np.testing.assert_array_equal(result, expected)


def test_hac_prewhitening_rejects_singular_matrix(monkeypatch):
    X = np.arange(16, dtype=float).reshape(8, 2)
    e = np.ones((8, 1))
    betahat = np.eye(2)
    residuals = X.copy()
    monkeypatch.setattr(
        hac_module,
        "fit_var",
        lambda data, p_min, p_max, cons: (betahat, residuals),
    )

    with pytest.raises(np.linalg.LinAlgError, match="[Ss]ingular"):
        hac_module.hac_newey_west_94(
            X, e, cons=0, kernel=0, a=4, pw=1, p_min=1, p_max=1, m=1.5
        )


def test_hac_four_cons_pw_combinations_real_var_path():
    rng = np.random.default_rng(20261110)
    T = 160
    z = rng.standard_normal((T, 2))
    x = np.empty_like(z)
    x[0] = z[0]
    for t in range(1, T):
        x[t] = np.array([[0.25, 0.03], [-0.02, -0.13]]) @ x[t - 1] + z[t]
    e = np.ones(T)
    outputs = []
    for cons in (0, 1):
        for pw in (0, 1):
            hac = hac_newey_west_94(x, e, cons, 1, 4, pw, 1, 1, 1.5)
            assert hac.shape == (2, 2)
            np.testing.assert_allclose(hac, hac.T, atol=1e-12)
            assert np.all(np.isfinite(hac))
            outputs.append(hac)
    assert len(outputs) == 4


def test_select_critical_value_function():
    cv = np.array([1.0, 2.0, 3.0])

    assert select_critical_value(cv, 0.10) == 1.0
    assert select_critical_value(cv, 0.05) == 2.0
    assert select_critical_value(cv, 0.01) == 3.0

    with pytest.raises(ValueError, match="alpha"):
        select_critical_value(cv, 0.2)


def test_critical_value_diagnostics_use_logging(monkeypatch, caplog, capsys):
    monkeypatch.setattr(
        critical_module, "factor_long_run_covariance", lambda _: np.eye(2)
    )
    monkeypatch.setattr(
        critical_module,
        "simulate_single_sup_lr_critical_values",
        lambda *args, **kwargs: (np.array([1.0, 2.0, 3.0]), np.array([1.0])),
    )
    with caplog.at_level(logging.DEBUG, logger="fmbqml"):
        result = critical_module.critical_value_lr_hac_m(np.ones((5, 1)), 0.2)
    assert result == [1.0, 2.0, 3.0]
    assert "Omega_hat eigenvalues:" in caplog.text
    assert "Critical values [10%, 5%, 1%]:" in caplog.text
    assert capsys.readouterr().out == ""

    with (
        caplog.at_level(logging.WARNING, logger="fmbqml"),
        pytest.warns(DeprecationWarning, match="debug is deprecated"),
    ):
        critical_module.critical_value_lr_hac_m(np.ones((5, 1)), 0.2, debug=True)
    assert capsys.readouterr().out == ""


def test_bridge_scores_accept_singular_psd_covariance():
    grid = np.array([0.0, 0.1, -0.3, 0.2, 0.0])
    bridge = np.vstack((grid, grid))
    scores = bridge_score_matrix(bridge, np.array([[1.0, 1.0], [1.0, 1.0]]), 1)
    assert np.isfinite(scores[0, 1])
    assert scores[0, 1] >= 0
    assert np.isneginf(scores[0, 0])


def test_bridge_scores_match_segment_by_segment_reference():
    rng = np.random.default_rng(64)
    bridge = rng.normal(size=(3, 21))
    omega = np.array([[2.0, 0.4, -0.1], [0.2, 1.5, 0.3], [-0.1, 0.3, 1.0]])
    expected = np.full((21, 21), -np.inf)
    for start in range(20):
        for end in range(start + 3, 21):
            increment = bridge[:, end] - bridge[:, start]
            expected[start, end] = (increment @ omega @ increment) / (
                2.0 * (end - start) / 20
            )
    np.testing.assert_allclose(bridge_score_matrix(bridge, omega, 3), expected)


def test_single_simulation_matches_grid_by_grid_reference():
    omega = np.array([[1.0, 0.2], [0.2, 1.5]])
    grid_size, n_sim, seed = 30, 7, 91
    _, simulated = simulate_single_sup_lr_critical_values(
        omega, 0.2, n_sim=n_sim, grid_size=grid_size, random_state=seed, n_jobs=1
    )
    seeds = np.random.default_rng(seed).integers(
        0, np.iinfo(np.uint32).max, size=n_sim, dtype=np.uint32
    )
    expected = []
    for draw_seed in seeds:
        motion = simulate_brownian_motion(
            1, grid_size, 2, rng=np.random.default_rng(int(draw_seed))
        )
        values = []
        for j in range(6, 25):
            fraction = j / grid_size
            bridge = motion[:, j - 1] - fraction * motion[:, -1]
            values.append((bridge @ omega @ bridge) / (2 * fraction * (1 - fraction)))
        expected.append(max(values))
    np.testing.assert_allclose(simulated, expected, rtol=1e-12, atol=1e-12)


def test_simulation_trim_grid_handles_near_integer_product(monkeypatch):
    motion = np.zeros((1, 100))
    motion[0, 19] = 1.0
    monkeypatch.setattr(
        critical_module, "simulate_brownian_motion", lambda *a, **k: motion
    )
    _, simulated = simulate_single_sup_lr_critical_values(
        np.eye(1), 0.20000000000000004, n_sim=1, grid_size=100, n_jobs=1
    )
    assert simulated[0] == pytest.approx(1 / (2 * 0.2 * 0.8))

    actual_score = critical_module.bridge_score_matrix
    lengths = []

    def capture_length(bridge, omega, min_length):
        lengths.append(min_length)
        return actual_score(bridge, omega, min_length)

    monkeypatch.setattr(critical_module, "bridge_score_matrix", capture_length)
    joint_sup_lr_cv(np.eye(1), 1, 0.20000000000000004, 1, 100, 1, n_jobs=1)
    assert lengths == [20]


def test_critical_value_simulators_reproducible():
    omega = np.eye(1)
    first, draws1 = simulate_single_sup_lr_critical_values(
        omega, 0.2, n_sim=6, grid_size=20, random_state=91
    )
    second, draws2 = simulate_single_sup_lr_critical_values(
        omega, 0.2, n_sim=6, grid_size=20, random_state=91
    )
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(draws1, draws2)
    j1, d1 = joint_sup_lr_cv(omega, 1, 0.2, 4, 12, 5)
    j2, d2 = joint_sup_lr_cv(omega, 1, 0.2, 4, 12, 5)
    np.testing.assert_array_equal(j1, j2)
    np.testing.assert_array_equal(d1, d2)


@pytest.mark.parametrize("joint", [False, True])
def test_critical_value_simulators_apply_ceiling_rank(joint):
    if joint:
        values, draws = joint_sup_lr_cv(np.eye(1), 1, 0.2, 11, 20, 91, n_jobs=1)
    else:
        values, draws = simulate_single_sup_lr_critical_values(
            np.eye(1), 0.2, n_sim=11, grid_size=20, random_state=91, n_jobs=1
        )

    np.testing.assert_array_equal(values, np.sort(draws)[[9, 10, 10]])
