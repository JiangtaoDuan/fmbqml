"""Tests for preserving masked-array input semantics."""

import numpy as np
import pytest

from fmbqml.multiple_break.model import MultiBreakQML
from fmbqml.single_break.model import SingleBreakQML
from fmbqml._utils.data_input import validate_real_input


def test_validate_real_input_rejects_masked_entries():
    data = np.ma.array([[1.0, 2.0], [3.0, 4.0]], mask=[[0, 1], [0, 0]])
    with pytest.raises(ValueError, match="panel contains masked values"):
        validate_real_input(data, name="panel")


def test_validate_real_input_accepts_masked_array_without_masked_entries():
    data = np.ma.array([[1.0, 2.0], [3.0, 4.0]], mask=False)
    np.testing.assert_array_equal(validate_real_input(data), data.data)


@pytest.mark.parametrize("model_class", [SingleBreakQML, MultiBreakQML])
def test_models_reject_masked_array_input(model_class):
    values = np.random.default_rng(2026).normal(size=(40, 20))
    mask = np.zeros_like(values, dtype=bool)
    mask[0, 0] = True
    data = np.ma.array(values, mask=mask)
    with pytest.raises(ValueError, match="masked values"):
        model_class(data, max_factors=3)
