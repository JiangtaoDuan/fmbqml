"""Tests for test workflows."""

import numpy as np
import pandas as pd
import pytest

from fmbqml import MultiBreakQML, SingleBreakQML


@pytest.mark.parametrize("model_class", [SingleBreakQML, MultiBreakQML])
def test_model_accepts_panel_and_preserves_input(model_class, loading_break_panel):
    original = loading_break_panel.copy()
    model = model_class(loading_break_panel, max_factors=3)
    np.testing.assert_array_equal(model.get_data(), original)
    assert not model.X.flags.writeable
    np.testing.assert_array_equal(loading_break_panel, original)


@pytest.mark.parametrize("model_class", [SingleBreakQML, MultiBreakQML])
def test_model_preserves_original_integer_input_and_replacement(model_class):
    original = (np.arange(60, dtype=np.int64) + 2**53).reshape(12, 5)
    model = model_class(original, max_factors=2)
    actual = model.get_data()
    assert actual.dtype == original.dtype
    np.testing.assert_array_equal(actual, original)
    actual[0, 1] = 0
    assert model.get_data()[0, 1] == original[0, 1]

    replacement = original + 100
    model.set_data(replacement)
    replacement[0, 1] = 0
    assert model.get_data()[0, 1] == original[0, 1] + 100
    assert model.get_data().dtype == original.dtype


@pytest.mark.parametrize("model_class", [SingleBreakQML, MultiBreakQML])
def test_model_preserves_unmasked_array_input(model_class):
    original = np.ma.array(np.arange(60).reshape(12, 5), mask=False)
    actual = model_class(original, max_factors=2).get_data()
    assert np.ma.isMaskedArray(actual)
    np.testing.assert_array_equal(actual, original)
    assert not np.ma.getmaskarray(actual).any()


def test_single_break_recovers_known_loading_change(loading_break_panel):
    model = SingleBreakQML(
        loading_break_panel,
        trim_ratio=0.15,
        max_factors=3,
        factor_criterion="IC2",
    )
    result = model.estimate_breakpoint(classify=False)
    assert abs(result.breakpoint - 50) <= 2
    assert 1 <= result.estimated_factors <= 3
    assert "50" in str(result.summary())
    assert model.get_data().shape == loading_break_panel.shape


def test_multiple_break_recovers_known_loading_change(loading_break_panel):
    model = MultiBreakQML(
        loading_break_panel,
        max_break=2,
        trim_ratio=0.15,
        max_factors=3,
        factor_criterion="IC2",
    )
    result = model.estimate_breaks_jointly(classify=False)
    assert result.breakpoints == [50]
    assert result.n_breaks == 1
    assert result.ic_path is not None
    assert "50" in str(result.summary())


def test_dataframe_labels_are_preserved(loading_break_panel):
    index = pd.date_range("2020-01-01", periods=100, freq="D")
    panel = pd.DataFrame(loading_break_panel, index=index)
    model = SingleBreakQML(
        panel, trim_ratio=0.15, max_factors=3, factor_criterion="IC2"
    )
    result = model.estimate_breakpoint(classify=False)
    assert result.breakpoint == 50
    assert result.break_label == index[49]
    pd.testing.assert_frame_equal(model.get_data(), panel)


def test_default_dataframe_index_is_preserved_but_hidden(loading_break_panel):
    panel = pd.DataFrame(loading_break_panel)
    model = SingleBreakQML(
        panel, trim_ratio=0.15, max_factors=3, factor_criterion="IC2"
    )
    result = model.estimate_breakpoint(classify=False)
    assert result.breakpoint == 50
    assert result.break_label == 49
    assert result.candidate_break_label == 49
    assert "Breakpoint label:" not in str(result)
    assert "Breakpoint label:" not in str(result.summary())


def test_multiple_break_default_index_is_preserved_but_hidden(loading_break_panel):
    panel = pd.DataFrame(loading_break_panel)
    model = MultiBreakQML(
        panel, max_break=2, trim_ratio=0.15, max_factors=3, factor_criterion="IC2"
    )
    result = model.estimate_breaks_jointly(classify=False)
    assert result.breakpoints == [50]
    assert result.break_labels == [49]
    assert "Breakpoint labels:" not in str(result)
    assert "Breakpoint labels:" not in str(result.summary())


@pytest.mark.parametrize("model_class", [SingleBreakQML, MultiBreakQML])
def test_model_rejects_invalid_panel_at_boundary(model_class, loading_break_panel):
    invalid = loading_break_panel.copy()
    invalid[10, 3] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        model_class(invalid, max_factors=3)


def test_invalid_set_data_does_not_change_existing_panel(loading_break_panel):
    model = MultiBreakQML(loading_break_panel, max_factors=3, max_break=2)
    before = model.get_data()
    with pytest.raises(ValueError, match="time variation"):
        model.set_data(np.ones_like(before))
    np.testing.assert_array_equal(model.get_data(), before)
