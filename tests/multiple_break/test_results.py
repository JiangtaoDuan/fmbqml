"""Tests for multiple-break result objects and reporting."""

import ast
import re

import numpy as np
import pandas as pd
import pytest

from fmbqml import MultiBreakQML, MultiBreakResults

from ._helpers import generate_panel_data, make_fake_ic_path


def test_missing_breakpoint_labels_keep_their_positions_in_display():
    result = MultiBreakResults(
        {
            "test_type": "mqml_joint",
            "n_breaks": 4,
            "breakpoints": [2, 4, 6, 8],
            "break_labels": ["A", " ", pd.NA, "C"],
        }
    )
    assert "Breakpoint labels: A, None, None, C" in str(result)
    assert "['A', None, None, 'C']" in str(result.summary())
    assert result.break_labels == ["A", " ", pd.NA, "C"]


def test_all_missing_breakpoint_labels_are_not_displayed():
    result = MultiBreakResults(
        {"test_type": "mqml_joint", "breakpoints": [2, 4], "break_labels": [None, " "]}
    )
    assert "Breakpoint labels:" not in str(result)
    assert "Breakpoint labels:" not in str(result.summary())


def test_summary_wraps_long_breakpoint_fields():
    breakpoints = [119, 287, 592, 613, 732, 810, 925, 1032, 1145, 1260, 1380, 1492]
    labels = [f"{year}-01" for year in range(2000, 2012)]
    result = MultiBreakResults(
        {
            "test_type": "mqml_joint",
            "T": 1600,
            "N": 10,
            "n_breaks": len(breakpoints),
            "breakpoints": breakpoints,
            "break_labels": labels,
        }
    )
    lines = str(result.summary()).splitlines()

    for field, expected in (
        ("Estimated breakpoints:", breakpoints),
        ("Breakpoint labels:", labels),
    ):
        start = next(i for i, line in enumerate(lines) if field in line)
        value_column = lines[start].index("[")
        field_lines = [lines[start]]
        while not field_lines[-1].endswith("]"):
            field_lines.append(lines[start + len(field_lines)])
        assert len(field_lines) > 1
        assert all(len(line) <= 80 for line in field_lines)
        assert all(line.startswith(" " * value_column) for line in field_lines[1:])
        value_text = " ".join(line[value_column:] for line in field_lines)
        if field == "Breakpoint labels:":
            assert value_text == "[" + ", ".join(expected) + "]"
        else:
            assert ast.literal_eval(value_text) == expected

    assert result.breakpoints == breakpoints
    assert result.break_labels == labels


def test_multiple_break_result_getters_return_nested_copies():
    model = MultiBreakQML(
        np.arange(80, dtype=float).reshape(20, 4),
        max_break=2,
        max_factors=2,
    )
    model.joint_estimated = True
    model.joint_tested = True
    model._joint_results = {
        "breakpoints": [5, 10],
        "ic_path": [{"estimated_breakpoints": [5]}],
    }
    model._joint_test_results = {"joint_lr_profile": np.array([1.0, 2.0])}

    estimated = MultiBreakResults(model._joint_results)
    tested = MultiBreakResults(model._joint_test_results)
    estimated.breakpoints[0] = 999
    estimated.ic_path.at[0, "estimated_breakpoints"][0] = 999
    tested._results["joint_lr_profile"][0] = 999.0

    assert model._joint_results["breakpoints"] == [5, 10]
    assert model._joint_results["ic_path"][0]["estimated_breakpoints"] == [5]
    np.testing.assert_array_equal(
        model._joint_test_results["joint_lr_profile"],
        np.array([1.0, 2.0]),
    )


def test_multiple_break_result_print_is_compact_and_summary_is_detailed():
    result = MultiBreakResults(
        {
            "test_type": "joint_sup_lr",
            "T": 600,
            "N": 100,
            "factor_criterion": 0,
            "estimated_factors": 12,
            "n_breaks": 3,
            "test_statistic": 13228.7429,
            "critical_value": 3921.1606,
            "significance_level": 0.05,
            "reject_null": True,
            "candidate_breakpoints": [150, 300, 450],
            "breakpoints": [150, 300, 450],
            "break_types": ["Type 1 (Singular)"] * 3,
            "regime_factors": [3, 3, 3, 3],
            "combined_factors": [6, 6, 6],
            "monte_carlo_replications": 1000,
        }
    )

    printed = str(result)
    detailed = str(result.summary())

    assert "MultiBreakQML Joint LR Test" in printed
    assert "LR statistic: 13228.7429" in printed
    assert "Accepted breakpoints: 150, 300, 450" in printed
    assert "Breakpoint types:" in printed
    assert printed.count("Type 1 (Singular)") == 3
    assert "\n\nLR statistic:" in printed
    assert "\n\nAccepted breakpoints:" in printed
    assert "Alternative:" not in printed
    assert "Accepted breakpoints: 150, 300, 450" in printed
    assert "Break Classification" not in printed
    assert "Model Information" in detailed
    assert "Hypothesis Test" in detailed
    assert "Break Classification" in detailed
    headings = [
        "Model Information",
        "Hypothesis Test",
        "Breakpoint Estimation",
        "Break Classification",
        "Notes",
    ]
    positions = [detailed.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert "Prespecified number of breaks" not in detailed
    assert "Candidate breakpoints under H1: [150, 300, 450]" in detailed
    assert "Accepted breakpoints:" in detailed and "[150, 300, 450]" in detailed
    assert "Estimated breakpoints:" not in detailed
    assert str(result) == repr(result)


def test_multiple_break_result_summary_distinguishes_unaccepted_candidates():
    result = MultiBreakResults(
        {
            "test_type": "joint_sup_lr",
            "T": 100,
            "N": 20,
            "n_breaks": 2,
            "test_statistic": 10.0,
            "critical_value": 12.0,
            "significance_level": 0.05,
            "reject_null": False,
            "candidate_breakpoints": [30, 70],
            "breakpoints": [],
        }
    )

    detailed = str(result.summary())
    printed = str(result)

    assert "Candidate breakpoints under H1: [30, 70]" in detailed
    assert "Accepted breakpoints:" in detailed and "None" in detailed
    assert "Accepted breakpoints: None" in printed
    assert "Breakpoint types:" not in printed
    assert result.candidate_breakpoints == [30, 70]


def test_multiple_break_estimation_print_is_compact():
    result = MultiBreakResults(
        {
            "test_type": "mqml_joint",
            "T": 80,
            "N": 12,
            "factor_criterion": 5,
            "estimated_factors": 3,
            "n_breaks": 2,
            "breakpoints": [20, 50],
            "break_types": ["Type 1 (Singular)", "Type 2 (Rotational)"],
            "regime_factors": [2, 2, 2],
            "combined_factors": [3, 2],
        }
    )

    printed = str(result)
    detailed = str(result.summary())

    assert "MultiBreakQML Joint Estimation" in printed
    assert "Number of breaks: 2" in printed
    assert "Estimated breakpoints: [20, 50]" in printed
    assert "Breakpoint types: Type 1 (Singular), Type 2 (Rotational)" in printed
    assert "\n\nNumber of breaks: 2" in printed
    assert "Break Classification" not in printed
    assert "Break Classification" in detailed


@pytest.mark.parametrize(
    "breakpoints, expected",
    [
        ([], "None"),
        ([60], "[60]"),
        ([20, 50], "[20, 50]"),
    ],
)
def test_estimation_breakpoint_display_matches_summary(breakpoints, expected):
    result = MultiBreakResults(
        {
            "test_type": "mqml_joint",
            "T": 100,
            "N": 10,
            "n_breaks": len(breakpoints),
            "breakpoints": breakpoints,
        }
    )
    for output in (str(result), str(result.summary())):
        assert re.search(rf"Number of breaks:\s*{len(breakpoints)}\b", output)
        assert re.search(r"Estimated breakpoints:\s*" + re.escape(expected), output)


def test_result_constructor_requires_dictionary():
    with pytest.raises(TypeError, match="dictionary"):
        MultiBreakResults([])


def test_ic_path_property_returns_dataframe_and_independent_copy():
    X = generate_panel_data(T=80, N=12)
    model = MultiBreakQML(X, max_break=2, max_factors=3)

    model.joint_estimated = True
    model._joint_results = {"ic_path": make_fake_ic_path()}

    ic_path = MultiBreakResults(model._joint_results).ic_path

    assert isinstance(ic_path, pd.DataFrame)
    assert len(ic_path) == 3
    assert list(ic_path["m"]) == [0, 1, 2]
    assert list(ic_path["IC"]) == [10.0, 8.0, 6.0]

    assert ic_path.loc[2, "estimated_breakpoints"] == [20, 50]

    # Modify the returned DataFrame.
    ic_path.at[0, "IC"] = 999.0
    ic_path.at[2, "estimated_breakpoints"] = [999]

    # The original cached results must remain unchanged.
    assert model._joint_results["ic_path"][0]["IC"] == 10.0
    assert model._joint_results["ic_path"][2]["estimated_breakpoints"] == [20, 50]

    # A subsequent call should return the original values.
    new_ic_path = MultiBreakResults(model._joint_results).ic_path
    assert new_ic_path.loc[0, "IC"] == 10.0
    assert new_ic_path.loc[2, "estimated_breakpoints"] == [20, 50]


def test_ic_path_preserves_missing_and_small_values():
    result = MultiBreakResults(
        {
            "test_type": "mqml_joint",
            "ic_path": [
                {"m": 0, "IC": np.nan, "loss": None},
                {"m": 1, "IC": 1e-9, "loss": -1e-9},
                {"m": 2, "IC": 1e-8, "loss": -1e-8},
            ],
        }
    )
    path = result.ic_path
    assert pd.isna(path.loc[0, "IC"])
    assert pd.isna(path.loc[0, "loss"])
    assert path.loc[1, "IC"] == 1e-9
    assert path.loc[1, "loss"] == -1e-9
    assert path.loc[2, "IC"] == 1e-8
    assert path.loc[2, "loss"] == -1e-8
    assert np.isnan(result._results["ic_path"][0]["IC"])
    assert result._results["ic_path"][1]["IC"] == 1e-9


def test_ic_path_table_rounds_display_without_changing_values():
    result = MultiBreakResults(
        {
            "test_type": "mqml_joint",
            "ic_path": [
                {"m": 0, "IC": 1e-9, "loss": -1e-9},
                {"m": 1, "IC": 0.123456, "loss": -0.987654},
                {"m": 2, "IC": np.nan, "loss": np.nan},
            ],
        }
    )
    text = str(result.format_ic_path_table())
    assert "0.0000" in text
    assert "-0.0000" not in text
    assert "0.1235" in text and "-0.9877" in text
    assert "NaN" in text
    assert result.ic_path.loc[0, "IC"] == 1e-9
    assert result.ic_path.loc[0, "loss"] == -1e-9
    assert pd.isna(result.ic_path.loc[2, "IC"])


def test_ic_path_table_aligns_columns_and_breakpoint_lists():
    result = MultiBreakResults(
        {
            "test_type": "mqml_joint",
            "ic_path": [
                {"m": 0, "IC": 0.0, "loss": 0.0, "estimated_breakpoints": []},
                {
                    "m": 1,
                    "IC": -555.2476,
                    "loss": -1018.9409,
                    "estimated_breakpoints": [556],
                },
                {
                    "m": 2,
                    "IC": -533.4126,
                    "loss": -1460.7992,
                    "estimated_breakpoints": [554, 732],
                },
            ],
        }
    )
    assert str(result.format_ic_path_table()) == (
        "m IC        Loss       Estimated breakpoints\n"
        "0 0.0000    0.0000     []\n"
        "1 -555.2476 -1018.9409 [556]\n"
        "2 -533.4126 -1460.7992 [554, 732]"
    )


def test_ic_path_table_wraps_long_breakpoint_lists_at_column_start():
    breakpoints = list(range(100, 260, 5))
    result = MultiBreakResults(
        {
            "test_type": "mqml_joint",
            "ic_path": [
                {"m": 0, "IC": 0.0, "loss": 0.0, "estimated_breakpoints": []},
                {
                    "m": len(breakpoints),
                    "IC": -555.2476,
                    "loss": -1018.9409,
                    "estimated_breakpoints": breakpoints,
                },
            ],
        }
    )
    lines = str(result.format_ic_path_table()).splitlines()
    breakpoint_column = lines[0].index("Estimated breakpoints")
    assert len(lines) > 3
    assert all(len(line) <= 85 for line in lines)
    assert lines[1][breakpoint_column:] == "[]"
    assert lines[2][breakpoint_column:].startswith("[")
    assert all(line.startswith(" " * breakpoint_column) for line in lines[3:])
    wrapped_list = " ".join(line[breakpoint_column:].strip() for line in lines[2:])
    assert wrapped_list == str(breakpoints)
    assert result.ic_path.loc[1, "estimated_breakpoints"] == breakpoints


def test_plot_ic_path_uses_original_values():
    import matplotlib.pyplot as plt

    result = MultiBreakResults(
        {
            "test_type": "mqml_joint",
            "ic_path": [
                {"m": 0, "IC": 1e-9, "loss": -1e-9},
                {"m": 1, "IC": 2e-8, "loss": -2e-8},
            ],
        }
    )
    fig, ax = result.plot_ic_path(show=False)
    try:
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [1e-9, 2e-8])
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(), [-1e-9, -2e-8])
    finally:
        plt.close(fig)


def test_ic_path_accepts_columns_containing_only_missing_values():
    result = MultiBreakResults({"ic_path": [{"m": 0, "IC": None, "loss": None}]})
    path = result.ic_path
    assert pd.isna(path.loc[0, "IC"])
    assert pd.isna(path.loc[0, "loss"])


def test_formatted_ic_path_displays_as_written():
    result = MultiBreakResults(
        {
            "test_type": "mqml_joint",
            "ic_path": [
                {"m": 0, "IC": 0.0, "loss": 0.0},
                {"m": 1, "IC": 1.0, "loss": 2.0},
            ],
        }
    )
    assert repr(result.format_ic_path_table()) == str(result.format_ic_path_table())
