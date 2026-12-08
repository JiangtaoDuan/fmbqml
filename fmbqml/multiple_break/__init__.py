"""Joint estimation and testing of multiple structural breaks.

Besides the :class:`MultiBreakQML` interface, the low-level building blocks
:func:`build_qml_cost_matrix`, :func:`compute_min_segment_length` and
:func:`find_min_qml` are public for users who work directly with estimated
factors.
"""

from fmbqml._utils.breakpoint_utils import compute_min_segment_length

from .model import MultiBreakQML
from .qml_optimization import build_qml_cost_matrix, find_min_qml
from .results import MultiBreakResults

__all__ = [
    "MultiBreakQML",
    "MultiBreakResults",
    "build_qml_cost_matrix",
    "compute_min_segment_length",
    "find_min_qml",
]
