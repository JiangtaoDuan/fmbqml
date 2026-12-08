"""Estimation and testing of a single structural break.

Besides the :class:`SingleBreakQML` interface, the low-level building blocks
:func:`compute_single_break_qml_profile` and :func:`calculate_break_range`
are public for users who work directly with estimated factors.
"""

from fmbqml._utils.breakpoint_utils import calculate_break_range

from .model import SingleBreakQML
from .qml_profile import compute_single_break_qml_profile
from .results import SingleBreakResults

__all__ = [
    "SingleBreakQML",
    "SingleBreakResults",
    "calculate_break_range",
    "compute_single_break_qml_profile",
]
