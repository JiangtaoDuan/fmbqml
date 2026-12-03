"""Checks for the simulated panel generators."""

import numpy as np
import pytest

from fmbqml.datasets import (
    sim_mixed,
    sim_rotational,
    sim_singular_indep,
    sim_singular_shift,
)


@pytest.mark.parametrize(
    "generator, options, expected",
    [
        (sim_singular_shift, {"tau": None}, []),
        (sim_singular_indep, {"tau": 0.5}, [30]),
        (sim_rotational, {"tau": None}, []),
        (sim_rotational, {"tau": [0.25, 0.75]}, [15, 45]),
        (
            sim_mixed,
            {"tau": [0.25, 0.75], "break_types": ["singular", "rotational"]},
            [15, 45],
        ),
    ],
)
def test_simulated_panels_return_breaks_and_reproduce(generator, options, expected):
    X, breakpoints = generator(60, 8, 2, random_state=42, **options)
    repeated, _ = generator(60, 8, 2, random_state=42, **options)

    assert X.shape == (60, 8)
    assert np.isfinite(X).all()
    assert breakpoints == expected
    np.testing.assert_array_equal(X, repeated)


def test_singular_no_break_panel_is_paired_with_break_panel():
    changed, breakpoints = sim_singular_shift(60, 8, 2, tau=0.5, random_state=42)
    control, _ = sim_singular_shift(60, 8, 2, tau=None, random_state=42)

    breakpoint = breakpoints[0]
    np.testing.assert_allclose(changed[:breakpoint], control[:breakpoint])
    assert not np.allclose(changed[breakpoint:], control[breakpoint:])


@pytest.mark.parametrize(
    "generator, options",
    [
        (sim_singular_shift, {}),
        (sim_singular_indep, {}),
        (sim_rotational, {}),
        (
            sim_mixed,
            {
                "tau": [0.25, 0.75],
                "break_types": ["singular", "rotational"],
                "method": "shift",
            },
        ),
        (
            sim_mixed,
            {
                "tau": [0.25, 0.75],
                "break_types": ["singular", "rotational"],
                "method": "independent",
            },
        ),
    ],
)
def test_noise_std_scales_errors_without_changing_signal(generator, options):
    panels = [
        generator(60, 8, 2, noise_std=std, random_state=42, **options)[0]
        for std in (0, 1, 2)
    ]
    np.testing.assert_allclose(
        panels[2] - panels[0], 2 * (panels[1] - panels[0]), atol=1e-12
    )


@pytest.mark.parametrize(
    "noise_std, error", [(-1, ValueError), (np.nan, ValueError), (True, TypeError)]
)
def test_noise_std_rejects_invalid_values(noise_std, error):
    with pytest.raises(error, match="noise_std"):
        sim_singular_shift(60, 8, 2, noise_std=noise_std)


def test_mixed_uses_supplied_rotation_matrix():
    options = {
        "tau": [0.25, 0.5, 0.75],
        "break_types": ["singular", "rotational", "rotational"],
        "random_state": 42,
    }
    baseline, positions = sim_mixed(
        60, 8, 2, rotation_matrix=1.5 * np.eye(2), **options
    )
    scaled, _ = sim_mixed(60, 8, 2, rotation_matrix=2 * np.eye(2), **options)
    tripled, _ = sim_mixed(60, 8, 2, rotation_matrix=3 * np.eye(2), **options)

    assert positions == [15, 30, 45]
    np.testing.assert_array_equal(baseline[:30], scaled[:30])
    assert not np.allclose(baseline[30:45], scaled[30:45])
    assert not np.allclose(baseline[45:], scaled[45:])
    np.testing.assert_allclose(
        tripled[30:45] - baseline[30:45],
        3 * (scaled[30:45] - baseline[30:45]),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        tripled[45:] - baseline[45:],
        (27 / 7) * (scaled[45:] - baseline[45:]),
        atol=1e-12,
    )


@pytest.mark.parametrize("generator", [sim_rotational, sim_mixed])
@pytest.mark.parametrize(
    "matrix", [np.eye(3), [[1, 0], [0, 0]], [[1, np.nan], [0, 1]], [[1j, 0], [0, 1]]]
)
def test_simulators_reject_invalid_rotation_matrices(generator, matrix):
    options = {"tau": [0.25, 0.75], "random_state": 42, "rotation_matrix": matrix}
    if generator is sim_mixed:
        options["break_types"] = ["singular", "rotational"]

    with pytest.raises(ValueError, match="rotation_matrix"):
        generator(60, 8, 2, **options)


@pytest.mark.parametrize(
    "tau, break_types, method, message",
    [
        (0.5, ["singular"], "shift", "at least two"),
        ([0.25, 0.75], ["singular"], "shift", "same length"),
        ([0.25, 0.75], ["singular", "other"], "shift", "entries"),
        ([0.25, 0.75], ["singular", "singular"], "shift", "at least one"),
        ([0.25, 0.75], ["singular", "rotational"], "other", "method"),
    ],
)
def test_mixed_rejects_invalid_break_configuration(tau, break_types, method, message):
    with pytest.raises(ValueError, match=message):
        sim_mixed(60, 8, 2, tau=tau, break_types=break_types, method=method)


def test_singular_break_requires_more_features_than_factors():
    with pytest.raises(ValueError, match="n_features > n_factors"):
        sim_singular_shift(60, 2, 2, tau=0.5)
    with pytest.raises(ValueError, match="n_features > n_factors"):
        sim_mixed(60, 2, 2, tau=[0.25, 0.75], break_types=["singular", "rotational"])
    X, breaks = sim_singular_shift(60, 2, 2, tau=None, random_state=42)
    assert X.shape == (60, 2) and breaks == []


def test_rotational_break_requires_more_features_than_factors():
    with pytest.raises(ValueError, match="n_features > n_factors"):
        sim_rotational(60, 2, 2, tau=0.5)
    X, breaks = sim_rotational(
        60, 2, 2, tau=None, rotation_matrix=np.eye(2), random_state=42
    )
    assert X.shape == (60, 2) and breaks == []


@pytest.mark.parametrize("generator", [sim_rotational, sim_mixed])
def test_rotation_identity_is_rejected_when_break_requested(generator):
    options = {"tau": [0.25, 0.75], "random_state": 42}
    if generator is sim_mixed:
        options["break_types"] = ["singular", "rotational"]
    with pytest.raises(ValueError, match="identity"):
        generator(60, 8, 2, rotation_matrix=np.eye(2), **options)
    generator(60, 8, 2, rotation_matrix=np.eye(2) * (1 + 1e-9), **options)
    generator(60, 8, 2, rotation_matrix=np.diag([1.0, 1e-11]), **options)


def test_extreme_simulation_parameters_warn():
    with pytest.warns(RuntimeWarning, match="unit root"):
        sim_rotational(60, 8, 2, rho=0.999999, random_state=42)


def test_unused_options_are_not_validated():
    X, breaks = sim_rotational(
        60, 8, 2, tau=None, rotation_matrix="unused", random_state=42
    )
    assert X.shape == (60, 8) and breaks == []
    sim_singular_indep(60, 8, 2, random_state=42)
    sim_mixed(
        60,
        8,
        2,
        tau=[0.25, 0.75],
        break_types=["singular", "rotational"],
        method="independent",
        shift_std=-1,
        random_state=42,
    )
    with pytest.raises(ValueError, match="shift_std"):
        sim_singular_shift(60, 8, 2, shift_std=-1, random_state=42)


def test_mixed_independent_uses_same_dgp_as_singular_independent():
    tau = [0.25, 0.75]
    options = {"tau": tau, "method": "independent", "rho": 0.5, "random_state": 42}
    singular, _ = sim_singular_indep(60, 8, 2, tau=tau, rho=0.5, random_state=42)
    mixed, breaks = sim_mixed(
        60,
        8,
        2,
        break_types=["singular", "rotational"],
        rotation_matrix=2 * np.eye(2),
        **options,
    )

    rng = np.random.default_rng(42)
    innovations = rng.standard_normal((60, 2))
    factors = np.zeros((60, 2))
    factors[0] = innovations[0] / np.sqrt(1 - 0.5**2)
    for t in range(1, 60):
        factors[t] = 0.5 * factors[t - 1] + innovations[t]
    errors = rng.standard_normal((60, 8))
    first_loading = rng.normal(scale=np.sqrt(1 / 2), size=(8, 2))
    second_loading = rng.normal(scale=np.sqrt(1 / 2), size=(8, 2))

    assert breaks == [15, 45]
    np.testing.assert_allclose(mixed[:15], factors[:15] @ first_loading.T + errors[:15])
    np.testing.assert_allclose(
        mixed[15:45], factors[15:45] @ second_loading.T + errors[15:45]
    )
    np.testing.assert_allclose(
        mixed[45:], factors[45:] @ (2 * second_loading).T + errors[45:]
    )
    np.testing.assert_allclose(mixed[:45], singular[:45])
