"""Sign invariance of the HAC-based critical values.

Principal-component factors are identified only up to sign, and the sign
returned by the SVD depends on the platform's linear-algebra library. The
Newey-West (1994) bandwidth is not sign invariant, so the factors are
oriented before the long-run covariance is estimated. These tests check that
flipping the sign of any factor leaves the HAC estimate (up to the
corresponding sign conjugation) and the critical values unchanged.
"""

import itertools

import numpy as np
import pytest

from fmbqml.multiple_break.joint_testing import _run_joint_sup_lr
from fmbqml.statistical_tools import factor_long_run_covariance, orient_factors
from fmbqml.statistical_tools.critical_values import critical_value_lr_hac_m


def _factors(T=120, r=3, seed=7):
    rng = np.random.default_rng(seed)
    F = np.empty((T, r))
    F[0] = rng.standard_normal(r)
    for t in range(1, T):
        F[t] = 0.5 * F[t - 1] + rng.standard_normal(r)
    return F


def _sign_patterns(r):
    return [np.array(p, dtype=float) for p in itertools.product((1.0, -1.0), repeat=r)]


def test_orient_factors_makes_largest_entry_positive():
    F = _factors()
    oriented = orient_factors(F)
    columns = np.arange(F.shape[1])
    anchors = oriented[np.argmax(np.abs(oriented), axis=0), columns]
    assert np.all(anchors > 0)
    np.testing.assert_allclose(np.abs(oriented), np.abs(F))


def test_orient_factors_is_invariant_to_sign_flips():
    F = _factors()
    reference = orient_factors(F)
    for signs in _sign_patterns(F.shape[1]):
        np.testing.assert_array_equal(orient_factors(F * signs), reference)


def test_orient_factors_does_not_modify_input():
    F = _factors()
    original = F.copy()
    orient_factors(-F)
    np.testing.assert_array_equal(F, original)


def test_orient_factors_rejects_non_matrix_input():
    with pytest.raises(ValueError, match="2D"):
        orient_factors(np.ones(5))


def test_long_run_covariance_is_sign_invariant():
    F = _factors()
    reference = factor_long_run_covariance(F)
    for signs in _sign_patterns(F.shape[1]):
        np.testing.assert_allclose(
            factor_long_run_covariance(F * signs), reference, rtol=0, atol=1e-12
        )


def test_single_break_critical_values_are_sign_invariant():
    F = _factors(T=100)
    reference = critical_value_lr_hac_m(F, 0.3, n_sim=40, random_state=11, n_jobs=1)
    for signs in _sign_patterns(F.shape[1])[1:]:
        got = critical_value_lr_hac_m(
            F * signs, 0.3, n_sim=40, random_state=11, n_jobs=1
        )
        np.testing.assert_allclose(got, reference, rtol=1e-10)


def test_joint_sup_lr_is_sign_invariant():
    F = _factors(T=150, r=2, seed=3)
    kwargs = {
        "n_breaks": 2,
        "trim_ratio": 0.15,
        "alpha": 0.05,
        "n_sim": 30,
        "grid_size": 100,
        "random_state": 5,
        "n_jobs": 1,
    }
    reference = _run_joint_sup_lr(F, **kwargs)
    for signs in _sign_patterns(F.shape[1])[1:]:
        got = _run_joint_sup_lr(F * signs, **kwargs)
        assert got["test_statistic"] == pytest.approx(reference["test_statistic"])
        assert got["critical_value"] == pytest.approx(reference["critical_value"])
