"""Diagnostics are written to the logger, not printed."""

import logging

import numpy as np
import pytest

from fmbqml.statistical_tools.critical_values import critical_value_lr_hac_m


def _factors():
    return np.random.default_rng(0).standard_normal((80, 2))


def test_diagnostics_go_to_logger_not_stdout(capsys, caplog):
    with caplog.at_level(logging.DEBUG, logger="fmbqml"):
        critical_value_lr_hac_m(_factors(), 0.3, n_sim=5, random_state=1, n_jobs=1)
    assert capsys.readouterr().out == ""
    assert "Omega_hat" in caplog.text and "Critical values" in caplog.text


def test_debug_argument_is_deprecated(capsys):
    with pytest.warns(DeprecationWarning, match="logger"):
        critical_value_lr_hac_m(
            _factors(), 0.3, n_sim=5, random_state=1, n_jobs=1, debug=True
        )
    assert capsys.readouterr().out == ""
