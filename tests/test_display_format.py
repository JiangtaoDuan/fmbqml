"""Terminal readability of printed models, results and summaries."""

import re

import numpy as np
import pandas as pd
import pytest

from fmbqml import MultiBreakQML, MultiBreakResults, SingleBreakQML, SingleBreakResults
from fmbqml.datasets import sim_rotational

PYTHON_LITERALS = re.compile(r"\b(None|True|False)\b|[\[\]{}]")


@pytest.mark.parametrize(
    "result_class, test_type",
    [(SingleBreakResults, "lr_test"), (MultiBreakResults, "joint_sup_lr")],
)
@pytest.mark.parametrize("reject", [None, True])
def test_missing_breakpoint_does_not_imply_non_rejection(
    result_class, test_type, reject
):
    result = result_class({"test_type": test_type, "reject_null": reject})
    assert "H0 not rejected" not in str(result)
    assert "H0 not rejected" not in str(result.summary())


@pytest.fixture(scope="module")
def dated_panel():
    X, _ = sim_rotational(
        n_samples=300,
        n_features=60,
        n_factors=3,
        tau=[0.3, 0.65],
        rho=0.5,
        random_state=2,
    )
    return pd.DataFrame(X, index=pd.date_range("1960-01-01", periods=300, freq="MS"))


@pytest.fixture(scope="module")
def stable_panel():
    rng = np.random.default_rng(0)
    F = rng.standard_normal((200, 2))
    L = rng.standard_normal((50, 2))
    return F @ L.T + rng.standard_normal((200, 50))


@pytest.fixture(scope="module")
def outputs(dated_panel, stable_panel):
    single = SingleBreakQML(dated_panel)
    multi = MultiBreakQML(dated_panel, max_break=3)
    results = {
        "single_lr": single.lr_test(n_sim=100, random_state=0, n_jobs=1),
        "single_est": single.estimate_breakpoint(),
        "single_lr_not_rejected": SingleBreakQML(stable_panel).lr_test(
            n_sim=200, random_state=1, n_jobs=1
        ),
        "multi_est": multi.estimate_breaks_jointly(),
        "multi_lr": multi.joint_sup_lr_test(
            n_breaks=2, n_sim=50, random_state=0, n_jobs=1
        ),
        "multi_lr_not_rejected": MultiBreakQML(
            stable_panel, max_break=2
        ).joint_sup_lr_test(n_breaks=1, n_sim=100, random_state=1, n_jobs=1),
    }
    texts = {}
    for name, result in results.items():
        texts[f"{name}/print"] = str(result)
        texts[f"{name}/summary"] = str(result.summary())
    texts["single/model"] = str(single)
    texts["multi/model"] = str(multi)
    return results, texts


def test_outputs_fit_an_80_column_terminal(outputs):
    _, texts = outputs
    for name, text in texts.items():
        too_long = [line for line in text.splitlines() if len(line) > 80]
        assert not too_long, (name, too_long)


def test_reports_contain_no_python_literals(outputs):
    _, texts = outputs
    for name, text in texts.items():
        if name.endswith("/model"):
            continue  # the model repr is a constructor-like expression
        assert not PYTHON_LITERALS.search(text), (name, text)


def test_classification_table_shows_labels_and_plain_headers(outputs):
    results, texts = outputs
    summary = texts["multi_est/summary"]
    header = next(line for line in summary.splitlines() if "Location" in line)
    assert header.split() == [
        "Break",
        "Location",
        "Label",
        "Type",
        "r(j)",
        "r(j+1)",
        "r(j,j+1)",
    ]
    for label in results["multi_est"].break_labels:
        assert str(label.date()) in summary
    assert "r_{" not in summary


def test_non_rejection_is_stated_in_words(outputs):
    _, texts = outputs
    for name in ("single_lr_not_rejected", "multi_lr_not_rejected"):
        result, _ = outputs
        if result[name].reject_null:
            pytest.skip("Simulated stable panel rejected the null.")
        assert "none (H0 not rejected)" in texts[f"{name}/print"]
        assert "none (H0 not rejected)" in texts[f"{name}/summary"]
        assert "under H1:" in texts[f"{name}/print"]


def test_search_range_and_trim_ratio_formatting(outputs):
    results, texts = outputs
    start, end = results["single_lr"].search_range
    assert f"Search range: {start} to {end}" in texts["single_lr/summary"]
    assert "Trimming ratio:    0.3" in texts["single_lr/summary"]
    assert "trim_ratio=0.3)" in texts["single/model"]
    assert "0.3000" not in texts["single/model"]


def test_other_renderings_still_work(outputs):
    results, _ = outputs
    report = results["multi_est"].summary()
    assert "r(j+1)" in report.as_html()
    assert "r(j+1)" in report.as_latex()
