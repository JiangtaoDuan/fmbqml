"""Tests for rich and plain summary representations."""

from fmbqml._utils.formatting import Summary


def test_summary_pairs_align_with_compact_spacing():
    summary = Summary("Test")
    summary.add_pairs(
        "Model Information",
        [
            (("Sample size", "T = 300, N = 100"), ("Factor criterion", "IC2")),
            (("Max factors", 10), ("Trimming ratio", 0.3)),
            (("Search range", "(90, 210)"), ("Estimated factors", 3)),
        ],
    )

    lines = summary.as_text().splitlines()[3:]
    assert lines[0].startswith("  Sample size:  T = 300, N = 100")
    assert lines[1].startswith("  Max factors:  10")
    assert lines[2].startswith("  Search range: (90, 210)")
    assert (
        len(
            {
                line.index(label)
                for line, label in zip(
                    lines,
                    ("Factor criterion:", "Trimming ratio:", "Estimated factors:"),
                )
            }
        )
        == 1
    )
    assert "  Factor criterion:  IC2" in lines[0]


def test_summary_notebook_representations():
    summary = Summary("Test & report")
    summary.add_fields("Results", [("Statistic", 1.25)])

    assert summary._repr_html_() == summary.as_html()
    assert "Test &amp; report" in summary._repr_html_()
    assert "<td>1.25</td>" in summary._repr_html_()
    assert summary._repr_latex_() == summary.as_latex()
    assert r"Test \& report" in summary._repr_latex_()
    assert "1.25" in summary._repr_latex_()
    assert str(summary) == repr(summary) == summary.as_text()
