"""Tests for the public model/result interface introduced in version 0.2.0."""

import pickle

import numpy as np
import pandas as pd
import pytest

from fmbqml import MultiBreakQML, MultiBreakResults, SingleBreakQML, SingleBreakResults
from fmbqml._base import _BaseBreakModel, _BaseBreakResults
from fmbqml.datasets import sim_rotational


@pytest.fixture(scope="module")
def panel():
    X, _ = sim_rotational(
        n_samples=200, n_features=40, n_factors=2, tau=0.5, rho=0.5, random_state=3
    )
    index = pd.date_range("2000-01-01", periods=200, freq="MS")
    return pd.DataFrame(X, index=index)


# ----------------------------------------------------------------------
# Class hierarchy
# ----------------------------------------------------------------------
def test_models_and_results_share_base_classes():
    assert issubclass(SingleBreakQML, _BaseBreakModel)
    assert issubclass(MultiBreakQML, _BaseBreakModel)
    assert issubclass(SingleBreakResults, _BaseBreakResults)
    assert issubclass(MultiBreakResults, _BaseBreakResults)


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
@pytest.mark.parametrize("cls", [SingleBreakQML, MultiBreakQML])
def test_get_params_reports_criterion_name(panel, cls):
    model = cls(panel, factor_criterion=1)
    assert model.factor_criterion == "IC2"
    assert model.get_params()["factor_criterion"] == "IC2"
    assert list(model.get_params()) == list(cls._CONFIG_SETTINGS)


@pytest.mark.parametrize("cls", [SingleBreakQML, MultiBreakQML])
def test_set_params_round_trip_and_unknown_name(panel, cls):
    model = cls(panel)
    params = model.get_params()
    model.set_params(max_factors=4, factor_criterion="pc1")
    assert model.max_factors == 4 and model.factor_criterion == "PC1"
    model.set_params(**params)
    assert model.get_params() == params
    with pytest.raises(TypeError, match="Unknown setting"):
        model.set_params(alpha=0.05)


@pytest.mark.parametrize("cls", [SingleBreakQML, MultiBreakQML])
def test_set_params_failure_keeps_state(panel, cls):
    model = cls(panel)
    _ = model.factors  # populate the cache
    with pytest.raises(ValueError):
        model.set_params(trim_ratio=0.9)
    assert model._F_hat is not None


# ----------------------------------------------------------------------
# Deprecated names
# ----------------------------------------------------------------------
@pytest.mark.parametrize("cls", [SingleBreakQML, MultiBreakQML])
def test_deprecated_aliases_warn_and_work(panel, cls):
    model = cls(panel)
    with pytest.warns(FutureWarning, match="get_params"):
        assert model.get_parameters() == model.get_params()
    with pytest.warns(FutureWarning, match="set_params"):
        model.set_parameters(max_factors=5)
    assert model.max_factors == 5
    with pytest.warns(FutureWarning, match="factors"):
        np.testing.assert_array_equal(model.factors_, model.factors)
    with pytest.warns(FutureWarning, match="factor_loadings"):
        np.testing.assert_array_equal(model.factor_loadings_, model.factor_loadings)


def test_deprecated_state_flags(panel):
    single = SingleBreakQML(panel)
    single.lr_test(n_sim=20, random_state=0, n_jobs=1)
    with pytest.warns(FutureWarning):
        assert single.is_tested is True

    multi = MultiBreakQML(panel, max_break=2)
    multi.estimate_breaks_jointly(classify=False)
    with pytest.warns(FutureWarning):
        assert multi.joint_estimated is True
    with pytest.warns(FutureWarning):
        assert multi.joint_tested is False


# ----------------------------------------------------------------------
# Factors
# ----------------------------------------------------------------------
@pytest.mark.parametrize("cls", [SingleBreakQML, MultiBreakQML])
def test_factor_properties_are_copies(panel, cls):
    model = cls(panel)
    F = model.factors
    L = model.factor_loadings
    assert F.shape[0] == model.T and L.shape[0] == model.N
    F[:] = 0.0
    assert not np.allclose(model.factors, 0.0)


# ----------------------------------------------------------------------
# Classification of an explicit result
# ----------------------------------------------------------------------
def test_classify_break_accepts_result_object(panel):
    model = SingleBreakQML(panel)
    estimate = model.estimate_breakpoint(classify=False)
    model.lr_test(n_sim=20, random_state=0, n_jobs=1, classify=False)

    classified = model.classify_break(result=estimate)
    assert classified.test_type == "estimate_breakpoint"
    assert classified.breakpoint == estimate.breakpoint
    assert classified.break_type is not None
    assert estimate.break_type is None  # the original snapshot is unchanged


def test_classify_joint_breaks_accepts_result_object(panel):
    model = MultiBreakQML(panel, max_break=2)
    estimate = model.estimate_breaks_jointly(classify=False)
    classified = model.classify_joint_breaks(result=estimate)
    assert classified.breakpoints == estimate.breakpoints
    assert len(classified.break_types) == len(estimate.breakpoints)


def test_classify_rejects_incompatible_result(panel):
    other = SingleBreakQML(panel.iloc[:150]).estimate_breakpoint(classify=False)
    model = SingleBreakQML(panel)
    with pytest.raises(ValueError, match="different data dimensions or settings"):
        model.classify_break(result=other)

    configured = SingleBreakQML(panel, max_factors=6)
    estimate = configured.estimate_breakpoint(classify=False)
    with pytest.raises(ValueError, match="max_factors"):
        SingleBreakQML(panel).classify_break(result=estimate)

    with pytest.raises(TypeError, match="SingleBreakResults"):
        model.classify_break(result=MultiBreakResults({}))


def test_classify_without_any_result_raises(panel):
    with pytest.raises(ValueError, match="No analysis result"):
        SingleBreakQML(panel).classify_break()
    with pytest.raises(ValueError, match="No analysis result"):
        MultiBreakQML(panel).classify_joint_breaks()


# ----------------------------------------------------------------------
# Result export
# ----------------------------------------------------------------------
def test_single_result_to_frame_and_regimes(panel):
    result = SingleBreakQML(panel).estimate_breakpoint()
    frame = result.to_frame()
    assert list(frame.columns) == [
        "break",
        "breakpoint",
        "label",
        "break_type",
        "factors_before",
        "factors_after",
        "factors_combined",
    ]
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["breakpoint"] == result.breakpoint
    assert row["label"] == panel.index[result.breakpoint - 1]
    assert row["break_type"] == result.break_type
    assert result.regime_boundaries == [0, result.breakpoint, panel.shape[0]]
    assert result.n_regimes == 2
    assert [row["factors_before"], row["factors_after"]] == result.regime_factors
    assert (
        row["factors_combined"]
        == (result.classification_criteria[0]["factors_combined"])
    )


def test_result_frame_preserves_type_after_copy_and_slice(panel):
    result = SingleBreakQML(panel).estimate_breakpoint()
    frame = result.to_frame()

    assert isinstance(frame.copy(), type(frame))
    assert isinstance(frame.iloc[:1], type(frame))


def test_multi_result_to_frame(panel):
    result = MultiBreakQML(panel, max_break=3).estimate_breaks_jointly()
    frame = result.to_frame()
    assert frame["breakpoint"].tolist() == result.breakpoints
    assert frame["break_type"].tolist() == result.break_types
    assert len(result.regime_factors) == len(result.breakpoints) + 1
    assert result.classification_criteria
    assert frame["factors_combined"].tolist() == [
        item["factors_combined"] for item in result.classification_criteria
    ]


def test_to_frame_is_empty_without_reported_break(panel):
    rng = np.random.default_rng(0)
    factors = rng.standard_normal((150, 2))
    loadings = rng.standard_normal((30, 2))
    stable = factors @ loadings.T + rng.standard_normal((150, 30))
    result = SingleBreakQML(stable).lr_test(n_sim=200, random_state=1, n_jobs=1)
    if result.reject_null:
        pytest.skip("Simulated noise panel rejected the null.")
    frame = result.to_frame()
    assert frame.empty and "breakpoint" in frame.columns


def test_to_dict_is_independent_and_public(panel):
    result = SingleBreakQML(panel).lr_test(n_sim=20, random_state=0, n_jobs=1)
    data = result.to_dict()
    assert not any(key.startswith("_") for key in data)
    assert data["factor_criterion"] == "IC1"
    assert data["test_statistic"] == result.test_statistic
    data["lr_profile"][:] = 0.0
    assert not np.allclose(result.lr_profile["lr_statistic"], 0.0)


def test_result_factor_criterion_is_name(panel):
    result = SingleBreakQML(panel, factor_criterion="IC2").estimate_breakpoint()
    assert result.factor_criterion == "IC2"


# ----------------------------------------------------------------------
# random_state
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "make_state",
    [
        lambda: np.random.default_rng(7),
        lambda: np.random.SeedSequence(7),
        lambda: np.random.RandomState(7),
    ],
)
def test_random_state_accepts_numpy_generators(panel, make_state):
    model = SingleBreakQML(panel)
    first = model.lr_test(n_sim=20, random_state=make_state(), n_jobs=1)
    second = model.lr_test(n_sim=20, random_state=make_state(), n_jobs=1)
    assert isinstance(first.random_state, int)
    assert first.critical_value == second.critical_value
    replay = model.lr_test(n_sim=20, random_state=first.random_state, n_jobs=1)
    assert replay.critical_value == first.critical_value


def test_joint_test_accepts_generator(panel):
    model = MultiBreakQML(panel, max_break=2)
    a = model.joint_sup_lr_test(
        n_breaks=1, n_sim=10, random_state=np.random.default_rng(1), n_jobs=1
    )
    b = model.joint_sup_lr_test(
        n_breaks=1, n_sim=10, random_state=a.random_state, n_jobs=1
    )
    assert a.critical_value == b.critical_value


@pytest.mark.parametrize("bad", [-1, 1.5, "1", True])
def test_random_state_rejects_invalid_values(panel, bad):
    with pytest.raises(ValueError, match="random_state"):
        SingleBreakQML(panel).lr_test(n_sim=10, random_state=bad, n_jobs=1)


# ----------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------
def test_models_and_results_round_trip_through_pickle(panel):
    model = SingleBreakQML(panel)
    result = model.lr_test(n_sim=20, random_state=0, n_jobs=1)
    model2 = pickle.loads(pickle.dumps(model))
    result2 = pickle.loads(pickle.dumps(result))
    assert result2.to_dict().keys() == result.to_dict().keys()
    assert model2.lr_test(n_sim=20, random_state=0, n_jobs=1).critical_value == (
        result.critical_value
    )


# ----------------------------------------------------------------------
# Public low-level layer
# ----------------------------------------------------------------------
def test_documented_low_level_functions_are_importable():
    from fmbqml.factor_tools import normalize_factor_criterion
    from fmbqml.multiple_break import build_qml_cost_matrix, compute_min_segment_length
    from fmbqml.single_break import (
        calculate_break_range,
        compute_single_break_qml_profile,
    )
    from fmbqml.statistical_tools import orient_factors, safe_logdet

    assert normalize_factor_criterion("IC1") == 0
    assert calculate_break_range(100, 0.3)[0] > 0
    assert callable(build_qml_cost_matrix) and callable(compute_min_segment_length)
    assert callable(compute_single_break_qml_profile)
    assert callable(orient_factors) and callable(safe_logdet)


# ----------------------------------------------------------------------
# to_dict
# ----------------------------------------------------------------------
INTERNAL_KEYS = {
    "classify",
    "classification_completed",
    "combined_factors",
    "classification_r_full",
    "classification_factor_criterion",
    "classification_full_sample_standardize",
    "classification_segment_standardize",
    "break_type_summary",
    "min_regime_length",
    "candidate_breaks",
}


@pytest.fixture(scope="module")
def all_results(panel):
    single = SingleBreakQML(panel)
    multi = MultiBreakQML(panel, max_break=3)
    return [
        single.lr_test(n_sim=20, random_state=0, n_jobs=1),
        single.estimate_breakpoint(),
        multi.estimate_breaks_jointly(),
        multi.joint_sup_lr_test(n_breaks=1, n_sim=10, random_state=0, n_jobs=1),
    ]


def test_to_dict_contains_documented_fields_only(all_results):
    for result in all_results:
        data = result.to_dict()
        assert set(data) <= set(type(result)._PUBLIC_FIELDS)
        assert not set(data) & INTERNAL_KEYS
        assert list(data) == [k for k in type(result)._PUBLIC_FIELDS if k in data]
        for key, value in data.items():
            expected = getattr(result, key)
            if isinstance(value, pd.DataFrame):
                pd.testing.assert_frame_equal(value, expected)
            elif isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, expected)
            else:
                assert value == expected, key


def test_to_dict_omits_fields_that_do_not_apply(all_results):
    estimate = all_results[1].to_dict()
    for key in ("test_statistic", "critical_value", "reject_null", "random_state"):
        assert key not in estimate
    assert "lr_profile" not in estimate and "qml_profile" in estimate


def test_classification_criteria_are_plain_factor_counts(all_results):
    for result in all_results:
        criteria = result.classification_criteria
        if criteria is None:
            continue
        for record in criteria:
            assert set(record) == {
                "breakpoint",
                "break_type",
                "factors_before",
                "factors_after",
                "factors_combined",
            }
        assert [r["break_type"] for r in criteria] == result.break_types


def test_to_dict_with_diagnostics_returns_everything(all_results):
    for result in all_results:
        public = result.to_dict()
        full = result.to_dict(include_diagnostics=True)
        assert list(full)[: len(public)] == list(public)
        for key, expected in public.items():
            value = full[key]
            if isinstance(expected, pd.DataFrame):
                pd.testing.assert_frame_equal(value, expected)
            elif isinstance(expected, np.ndarray):
                np.testing.assert_array_equal(value, expected)
            else:
                assert value == expected, key
    full = all_results[2].to_dict(include_diagnostics=True)
    assert isinstance(full, dict)
    assert "classification_full_sample_standardize" in full
    assert "condition" in full["classification_records"][0]
    with pytest.raises(TypeError):
        all_results[2].to_dict(include_diagnostics="yes")


def test_to_dict_display_is_compact(all_results):
    for result in all_results:
        text = repr(result.to_dict())
        assert all(len(line) <= 80 for line in text.splitlines()), text
        assert "array([" not in text and "Timestamp(" not in text
        assert "condition" not in text
    text = repr(all_results[0].to_dict())
    assert "'lr_profile': DataFrame(" in text
    assert "'break_label': " + str(all_results[0].break_label.date()) in text


def test_to_dict_with_diagnostics_display_is_compact(all_results):
    for result in all_results:
        full = result.to_dict(include_diagnostics=True)
        text = repr(full)
        assert "array([" not in text and "Timestamp(" not in text
        assert "\n" in text and text.count("\n") >= len(full)
        for value in full.values():
            if isinstance(value, np.ndarray):
                assert value.size >= 1  # complete arrays are stored
