"""Regression tests for shared compact result formatting."""

import pytest

from fmbqml import MultiBreakResults, SingleBreakResults


@pytest.mark.parametrize(
    "result_class, test_type, title, breakpoint_fields, expected_breakpoints",
    [
        (
            SingleBreakResults,
            "lr_test",
            "SingleBreakQML LR Test",
            {"breakpoint": 42},
            "Accepted breakpoint: 42",
        ),
        (
            MultiBreakResults,
            "joint_sup_lr",
            "MultiBreakQML Joint LR Test",
            {"breakpoints": [20, 50]},
            "Accepted breakpoints: 20, 50",
        ),
    ],
)
def test_compact_lr_output_and_summary(
    result_class, test_type, title, breakpoint_fields, expected_breakpoints
):
    result = result_class(
        {
            "test_type": test_type,
            "T": 100,
            "N": 20,
            "estimated_factors": 3,
            "factor_criterion": 1,
            "test_statistic": 12.3,
            "critical_value": 5.0,
            "significance_level": 0.05,
            "reject_null": True,
            **breakpoint_fields,
        }
    )
    expected = "\n".join(
        [
            title,
            "-" * len(title),
            "Sample size: T = 100, N = 20",
            "Estimated factors: 3 (IC2)",
            "",
            "LR statistic: 12.3000",
            "Critical value (5%): 5.0000",
            "Decision: Reject H0",
            "",
            expected_breakpoints,
        ]
    )
    assert str(result) == expected
    assert repr(result) == expected
    assert result.summary() is not None
