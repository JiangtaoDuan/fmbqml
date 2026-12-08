"""Tests for multiple_break test_joint_estimation."""

import numpy as np
import pandas as pd
import pytest

import fmbqml.multiple_break.model as mqml_module
from fmbqml import MultiBreakQML, MultiBreakResults
from fmbqml.datasets import sim_singular_shift
from fmbqml.multiple_break.qml_optimization import build_qml_cost_matrix, find_min_qml

from ._helpers import (
    generate_panel_data,
    make_fake_classify_breakpoint_result,
    make_fake_ic_path,
)


def test_joint_feasibility_accounts_for_estimated_factor_count():
    X, _ = sim_singular_shift(
        n_samples=20,
        n_features=12,
        n_factors=4,
        tau=0.5,
        random_state=33,
    )
    model = MultiBreakQML(
        X,
        max_break=5,
        max_factors=4,
        factor_criterion="IC1",
        trim_ratio=0.05,
    )

    with pytest.warns(RuntimeWarning, match="4 estimated factors"):
        result = model.estimate_breaks_jointly(classify=False)
    assert result.estimated_factors == 4
    assert result.ic_path["m"].tolist() == [0, 1, 2, 3, 4]

    with pytest.raises(ValueError, match="min_break=5 is infeasible"):
        model.estimate_breaks_jointly(min_break=5, classify=False)
    assert model._last_result["test_type"] == "mqml_joint"
    assert MultiBreakResults(model._last_result).breakpoints == result.breakpoints

    with pytest.raises(ValueError, match="infeasible with 4 estimated factors"):
        model.joint_sup_lr_test(n_breaks=5, n_sim=2, classify=False, n_jobs=1)


def test_find_min_qml_rejects_factor_dimension_infeasibility():
    factors = np.random.default_rng(22).normal(size=(20, 4))
    with pytest.raises(
        ValueError, match="infeasible for the estimated factor dimension"
    ):
        find_min_qml(factors, T=20, h=1, m=5)


def test_joint_estimate_min_break_infeasible_raises():
    X = generate_panel_data(T=20, N=12)
    model = MultiBreakQML(X, max_break=10, max_factors=3, trim_ratio=0.2)

    with pytest.raises(ValueError, match="infeasible"):
        model.estimate_breaks_jointly(
            min_break=5,
            classify=False,
        )


def test_joint_estimate_warns_when_max_break_too_large(monkeypatch):
    X = generate_panel_data(T=20, N=12)
    model = MultiBreakQML(X, max_break=15, max_factors=3)

    def fake_joint_estimation(
        X,
        min_segment_length,
        max_factors,
        max_break,
        min_break,
        factor_criterion,
    ):
        return [], 0, make_fake_ic_path()

    monkeypatch.setattr(mqml_module, "joint_estimation", fake_joint_estimation)

    with pytest.warns(RuntimeWarning, match="max_break"):
        result = model.estimate_breaks_jointly(
            min_break=0,
            classify=False,
        )

    assert isinstance(result, MultiBreakResults)
    result = result._results

    assert result["breakpoints"] == []
    assert result["n_breaks"] == 0


def test_joint_estimate_runs_and_returns_result(monkeypatch):
    X = generate_panel_data(T=80, N=12)
    model = MultiBreakQML(X, max_break=2, max_factors=3, factor_criterion=1)

    def fake_joint_estimation(
        X,
        min_segment_length,
        max_factors,
        max_break,
        min_break,
        factor_criterion,
    ):
        return [15, 40], 2, make_fake_ic_path()

    monkeypatch.setattr(mqml_module, "joint_estimation", fake_joint_estimation)

    result = model.estimate_breaks_jointly(
        min_break=0,
        classify=False,
    )
    assert isinstance(result, MultiBreakResults)
    result = result._results

    assert isinstance(result, dict)
    assert result["test_type"] == "mqml_joint"
    assert result["breakpoints"] == [15, 40]
    assert "break_labels" not in result
    assert result["n_breaks"] == 2
    assert result["factor_criterion"] == "IC2"
    assert result["ic_path"] == make_fake_ic_path()
    assert model._last_result["test_type"] == "mqml_joint"


def test_joint_estimate_dataframe_break_labels(monkeypatch):
    index = pd.date_range("2000-01-31", periods=80, freq="MS")
    X = pd.DataFrame(generate_panel_data(T=80, N=12), index=index)
    model = MultiBreakQML(X, max_break=2, max_factors=3, factor_criterion=1)

    def fake_joint_estimation(
        X,
        min_segment_length,
        max_factors,
        max_break,
        min_break,
        factor_criterion,
    ):
        return [20, 50], 2, make_fake_ic_path()

    monkeypatch.setattr(mqml_module, "joint_estimation", fake_joint_estimation)

    result = model.estimate_breaks_jointly(
        min_break=0,
        classify=False,
    )
    assert isinstance(result, MultiBreakResults)
    result = result._results

    assert result["break_labels"] == [index[19], index[49]]


def test_joint_estimate_no_breakpoint_string(monkeypatch):
    X = generate_panel_data(T=80, N=12)
    model = MultiBreakQML(X, max_break=2, max_factors=3, factor_criterion=1)

    def fake_joint_estimation(
        X,
        min_segment_length,
        max_factors,
        max_break,
        min_break,
        factor_criterion,
    ):
        return np.array(["no breakpoint"], dtype=object), 0, make_fake_ic_path()

    monkeypatch.setattr(mqml_module, "joint_estimation", fake_joint_estimation)

    result = model.estimate_breaks_jointly(
        min_break=0,
        classify=True,
    )
    assert isinstance(result, MultiBreakResults)
    result = result._results

    assert result["breakpoints"] == []
    assert "break_labels" not in result
    assert result["n_breaks"] == 0
    assert "break_types" not in result


def test_plot_ic_path_after_joint_estimation(monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")

    X = generate_panel_data(T=80, N=12)
    model = MultiBreakQML(X, max_break=2, max_factors=3, factor_criterion=1)

    def fake_joint_estimation(
        X,
        min_segment_length,
        max_factors,
        max_break,
        min_break,
        factor_criterion,
    ):
        return [20, 50], 2, make_fake_ic_path()

    monkeypatch.setattr(mqml_module, "joint_estimation", fake_joint_estimation)

    model.estimate_breaks_jointly(
        min_break=0,
        classify=False,
    )

    fig, ax = MultiBreakResults(model._last_result).plot_ic_path(show=False)

    assert fig is not None
    assert ax is not None
    assert ax.get_xlabel() == "Number of breaks"
    assert "MQML" in ax.get_title()

    plt.close(fig)


def test_joint_estimate_with_classification(monkeypatch):
    X = generate_panel_data(T=80, N=12)
    model = MultiBreakQML(X, max_break=2, max_factors=4, factor_criterion=2)

    def fake_joint_estimation(
        X,
        min_segment_length,
        max_factors,
        max_break,
        min_break,
        factor_criterion,
    ):
        return [20, 50], 2, make_fake_ic_path()

    monkeypatch.setattr(mqml_module, "joint_estimation", fake_joint_estimation)
    monkeypatch.setattr(
        mqml_module,
        "classify_breakpoint_result",
        make_fake_classify_breakpoint_result(
            expected_breakpoints=[20, 50],
            expected_trim_ratio=0.1,
            expected_min_regime_length=None,
            expected_factor_criterion="IC3",
            T=80,
        ),
    )

    result = model.estimate_breaks_jointly(
        min_break=0,
        classify=True,
    )
    assert isinstance(result, MultiBreakResults)
    result = result._results

    assert result["breakpoints"] == [20, 50]
    assert result["break_types"] == ["Type 1 (Singular)", "Type 2 (Rotational)"]
    assert result["break_type_summary"]["type1_count"] == 1
    assert result["break_type_summary"]["type2_count"] == 1
    assert result["break_type_summary"]["other_count"] == 0


def test_summary_after_joint_estimation(monkeypatch):
    X = generate_panel_data(T=80, N=12)
    model = MultiBreakQML(X, max_break=2, max_factors=4, factor_criterion=5)

    def fake_joint_estimation(
        X,
        min_segment_length,
        max_factors,
        max_break,
        min_break,
        factor_criterion,
    ):
        return [20, 50], 2, make_fake_ic_path()

    monkeypatch.setattr(mqml_module, "joint_estimation", fake_joint_estimation)
    monkeypatch.setattr(
        mqml_module,
        "classify_breakpoint_result",
        make_fake_classify_breakpoint_result(
            expected_breakpoints=[20, 50],
            expected_trim_ratio=0.1,
            expected_factor_criterion="PC3",
            T=80,
        ),
    )

    model.estimate_breaks_jointly(
        min_break=0,
        classify=True,
    )

    text = str(MultiBreakResults(model._last_result).summary())

    assert isinstance(text, str)
    assert "MultiBreakQML Joint Estimation Results" in text
    assert "Estimated breakpoints:" in text
    assert "Type 1 (Singular)" in text
    assert "Type 2 (Rotational)" in text
    assert "epsilon=" not in text
    assert "Factor criterion:" in text
    assert "Break Classification" in text
    ic_table = MultiBreakResults(model._last_result).format_ic_path_table()
    assert "Estimated breakpoints" in ic_table


def test_joint_estimation_failure_preserves_previous_results(monkeypatch):
    X = generate_panel_data(T=80, N=12)
    model = MultiBreakQML(X, max_break=2, max_factors=3)

    # Simulate results from a previous successful estimation.
    model._last_result = {
        "test_type": "mqml_joint",
        "breakpoints": [20, 50],
        "n_breaks": 2,
        "ic_path": make_fake_ic_path(),
    }

    # Simulate a failure during the new estimation.
    def fake_joint_estimation(*args, **kwargs):
        raise RuntimeError("Simulated estimation failure")

    monkeypatch.setattr(
        mqml_module,
        "joint_estimation",
        fake_joint_estimation,
    )

    with pytest.raises(RuntimeError, match="Simulated estimation failure"):
        model.estimate_breaks_jointly(
            min_break=0,
            classify=False,
        )

    # A failed computation leaves the previous successful state intact.
    assert model._last_result["test_type"] == "mqml_joint"
    assert model._last_result["breakpoints"] == [20, 50]


def test_joint_estimation_builds_qml_cost_matrix_once(monkeypatch):
    """All candidate break counts reuse the same segment-cost matrix."""
    import fmbqml.multiple_break.joint_estimation as joint_module

    original_builder = joint_module.build_qml_cost_matrix
    calls = []

    def counted_builder(F_hat, min_length):
        calls.append((F_hat.shape, min_length))
        return original_builder(F_hat, min_length)

    monkeypatch.setattr(joint_module, "build_qml_cost_matrix", counted_builder)
    monkeypatch.setattr(
        joint_module, "_select_factor_number", lambda *args, **kwargs: 2
    )

    X = generate_panel_data(T=90, N=12, seed=918)
    model = MultiBreakQML(
        X,
        max_break=3,
        trim_ratio=0.15,
        max_factors=3,
        factor_criterion="IC2",
    )
    model.estimate_breaks_jointly(classify=False)

    assert len(calls) == 1
    assert calls[0][0][0] == X.shape[0]


def test_spectral_radius_uses_maximum_eigenvalue_modulus():
    from fmbqml.multiple_break.joint_estimation import (
        _estimate_factor_var_spectral_radius,
    )

    phi = np.diag([-0.9, 0.2])
    factors = np.zeros((20, 2))
    factors[0] = [1.0, 1.0]
    for t in range(1, 20):
        factors[t] = phi @ factors[t - 1]

    assert _estimate_factor_var_spectral_radius(factors) == pytest.approx(0.9)


def test_ic_losses_match_joint_lr_objectives(monkeypatch):
    import fmbqml.multiple_break.joint_estimation as joint_module
    import fmbqml.multiple_break.joint_testing as testing_module
    from fmbqml._utils.safe_logdet import safe_logdet

    rng = np.random.default_rng(987)
    factors = rng.normal(size=(60, 2))
    factors[30:] *= 2
    factors = testing_module._normalize_factors(factors)
    # Force estimation and testing to use the same normalized factors.
    monkeypatch.setattr(joint_module, "_select_factor_number", lambda *a, **k: 2)
    monkeypatch.setattr(
        joint_module,
        "eig_sort",
        lambda *a: (factors / np.sqrt(60), np.diag([2.0, 1.0])),
    )
    monkeypatch.setattr(
        joint_module, "_estimate_factor_var_spectral_radius", lambda f: 0.0
    )
    monkeypatch.setattr(
        testing_module, "factor_long_run_covariance", lambda f: np.eye(3)
    )
    monkeypatch.setattr(
        testing_module,
        "joint_sup_lr_cv",
        lambda *a, **k: (np.array([1.0, 2.0, 3.0]), np.zeros(2)),
    )

    _, _, path = joint_module.joint_estimation(rng.normal(size=(60, 4)), 12, 2, 2, 0, 0)
    assert path[0]["loss"] == pytest.approx(
        60 * safe_logdet(factors.T @ factors / 60), abs=1e-12
    )
    for m in (1, 2):
        test = testing_module._run_joint_sup_lr(
            factors, m, trim_ratio=0.2, n_sim=2, grid_size=30
        )
        assert path[m]["loss"] == pytest.approx(
            test["alternative_objective"], abs=1e-10
        )
        assert path[m]["loss"] == path[m]["raw_find_min_qml_value"]
        assert test["test_statistic"] == pytest.approx(
            max(0.0, path[0]["loss"] - path[m]["loss"]), abs=1e-10
        )
        assert path[m]["IC"] == pytest.approx(
            path[m]["loss"] + m * path[m]["penalty_per_break"]
        )


def test_zero_break_loss_is_full_sample_objective(monkeypatch):
    import fmbqml.multiple_break.joint_estimation as joint_module
    from fmbqml._utils.safe_logdet import safe_logdet

    factors = np.random.default_rng(3).normal(size=(30, 2)) * 3
    monkeypatch.setattr(joint_module, "_select_factor_number", lambda *a, **k: 2)
    monkeypatch.setattr(
        joint_module,
        "eig_sort",
        lambda *a: (factors / np.sqrt(30), np.diag([2.0, 1.0])),
    )
    monkeypatch.setattr(
        joint_module, "_estimate_factor_var_spectral_radius", lambda f: 0.0
    )
    _, _, path = joint_module.joint_estimation(np.ones((30, 4)), 5, 2, 0, 0, 0)
    assert path[0]["loss"] == pytest.approx(30 * safe_logdet(factors.T @ factors / 30))
    assert path[0]["raw_find_min_qml_value"] is None


def test_classify_joint_breaks_rejects_empty_estimated_breakpoint_set():
    model = MultiBreakQML(
        np.arange(80, dtype=float).reshape(20, 4),
        max_break=2,
        max_factors=2,
    )
    model._last_result = {"breakpoints": []}

    with pytest.raises(ValueError, match="No estimated breakpoints"):
        model.classify_joint_breaks()


def test_qml_cost_matches_direct_segment_products():
    factors = np.random.default_rng(12).normal(size=(12, 3))
    costs = build_qml_cost_matrix(factors, 2)
    for start in range(12):
        for end in range(start + 1, 13):
            length = end - start
            if length < 3:
                assert np.isposinf(costs[start, end])
            else:
                segment = factors[start:end]
                expected = length * np.linalg.slogdet(segment.T @ segment / length)[1]
                assert costs[start, end] == pytest.approx(expected)


def test_find_min_qml_respects_minimum_regime_length():
    factors = np.random.default_rng(71).normal(size=(12, 2))
    value, breaks = find_min_qml(factors, 12, 3, 2)
    assert np.isfinite(value)
    assert len(breaks) == 2
    assert np.diff([0, *breaks, 12]).min() >= 3


@pytest.mark.parametrize("T", [True, 4.0, 0, -1])
def test_find_min_qml_rejects_invalid_sample_size(T):
    with pytest.raises(ValueError, match="T"):
        find_min_qml(np.ones((4, 1)), T, 1, 0)
