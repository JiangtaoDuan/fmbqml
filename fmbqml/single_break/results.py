"""Result object for single_break QML."""

from copy import deepcopy
from os import PathLike
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

import fmbqml._utils as U
from fmbqml._base import _BaseBreakResults
from fmbqml._utils.formatting import _format_observation_label
from fmbqml._utils.result_formatting import compact_header, compact_lr_lines

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class SingleBreakResults(_BaseBreakResults):
    """Result of a single-break analysis.

    Result objects are snapshots: they are not changed by later calls on the
    model. Quantities are available as attributes, the full content through
    :meth:`to_dict`, the reported breakpoints as a data frame through
    :meth:`to_frame`, and a formatted report through :meth:`summary`.
    """

    _PUBLIC_FIELDS = (
        "test_type",
        "test_statistic",
        "critical_value",
        "significance_level",
        "reject_null",
        "breakpoint",
        "break_label",
        "candidate_breakpoint",
        "candidate_break_label",
        "break_type",
        "regime_boundaries",
        "regime_factors",
        "n_regimes",
        "classification_criteria",
        "search_range",
        "lr_profile",
        "qml_profile",
        "estimated_factors",
        "factor_criterion",
        "max_factors",
        "trim_ratio",
        "T",
        "N",
        "monte_carlo_replications",
        "random_state",
        "grid_size",
        "runtime_seconds",
    )

    def _reported_breakpoints(self) -> list[int]:
        value = self._get("breakpoint")
        return [] if value is None else [int(value)]

    def _reported_break_labels(self) -> list[Any]:
        return [] if self._get("breakpoint") is None else [self._get("break_label")]


    @property
    def breakpoint(self) -> int | None:
        """Accepted breakpoint from an LR test, or a direct QML estimate.

        For an LR test, this is None when the null hypothesis is not rejected.
        """
        return self._get("breakpoint")

    @property
    def candidate_breakpoint(self) -> int | None:
        """Candidate breakpoint location.

        For an LR test, this is the profile maximizer regardless of the test
        decision. For direct QML estimation, it is the estimated breakpoint.
        """
        return self._get("candidate_breakpoint")

    @property
    def break_type(self) -> str | None:
        """Classification label for the reported single breakpoint, when available."""
        typ = self._get("break_type")
        if typ is None:
            types = self._get("break_types")
            if types is not None and len(types):
                typ = types[0]
        return typ

    @property
    def search_range(self) -> Any:
        """Range of candidate breakpoint locations evaluated by the estimator."""
        return deepcopy(self._get("search_range"))

    @property
    def lr_profile(self) -> pd.DataFrame | None:
        """LR profile with candidate-breakpoint and statistic columns (independent copy)."""
        breaks, values = self._get("candidate_breaks"), self._get("lr_profile")
        if breaks is None or values is None:
            return None
        return pd.DataFrame(
            {"candidate_break": deepcopy(breaks), "lr_statistic": deepcopy(values)}
        )

    @property
    def qml_profile(self) -> pd.DataFrame | None:
        """QML objective by candidate breakpoint (independent copy)."""
        breaks, values = self._get("candidate_breaks"), self._get("qml_profile")
        if breaks is None or values is None:
            return None
        return pd.DataFrame(
            {"candidate_break": deepcopy(breaks), "qml_objective": deepcopy(values)}
        )

    @property
    def candidate_breaks(self) -> np.ndarray | None:
        """Candidate breakpoint locations evaluated in the profile search."""
        return deepcopy(self._get("candidate_breaks"))

    @property
    def break_label(self) -> Any:
        """Original observation label for the accepted/estimated breakpoint.

        For DataFrame input, this includes labels from a default RangeIndex.
        Default positional indices are omitted from formatted output. Returns
        None when no observation label is available.
        """
        return deepcopy(self._get("break_label"))

    @property
    def candidate_break_label(self) -> Any:
        """Original observation label for the candidate breakpoint.

        For DataFrame input, this includes labels from a default RangeIndex.
        Default positional indices are omitted from formatted output. Returns
        None when no observation label is available.
        """
        return deepcopy(self._get("candidate_break_label"))

    def _compact_text(self) -> str:
        """Return a concise overview; use ``summary()`` for the full report."""
        is_lr = self._get("test_type") == "lr_test"
        title = (
            "SingleBreakQML LR Test"
            if is_lr
            else "SingleBreakQML Breakpoint Estimation"
        )
        lines = compact_header(
            title,
            self._get("T"),
            self._get("N"),
            self._get("estimated_factors"),
            self._get("factor_criterion"),
        )

        if is_lr:
            # Match the multiple-break output: model details, test results,
            # and the accepted breakpoint are separated into clear blocks.
            if len(lines) > 2:
                lines.append("")

            reject = self._get("reject_null")
            lines.extend(
                compact_lr_lines(
                    self._get("test_statistic"),
                    self._get("critical_value"),
                    self._get("significance_level", self._get("alpha")),
                    reject,
                )
            )

            # Show the candidate when no breakpoint can be reported as accepted.
            if reject is not None and bool(reject):
                breakpoint = self._get("breakpoint")
                if breakpoint is None:
                    breakpoint = self._get("candidate_breakpoint")
                breakpoint_label = "Accepted breakpoint"
            else:
                breakpoint = None
                breakpoint_label = "Accepted breakpoint"

            lines.append("")
            if breakpoint is not None:
                lines.append(f"{breakpoint_label}: {breakpoint}")
            else:
                status = (
                    "none (H0 not rejected)"
                    if reject is not None and not bool(reject)
                    else "none"
                )
                lines.append(f"{breakpoint_label}: {status}")
                candidate = self._get("candidate_breakpoint")
                if candidate is not None:
                    lines.append(f"Candidate breakpoint under H1: {candidate}")
        else:
            if len(lines) > 2:
                lines.append("")
            breakpoint = self._get("breakpoint")
            lines.append(
                f"Estimated breakpoint: "
                f"{breakpoint if breakpoint is not None else 'none'}"
            )

        if breakpoint is not None and self._get("_display_break_labels", True):
            label = _format_observation_label(self._get("break_label"))
            if label is not None:
                lines.append(f"Breakpoint label: {label}")

        # Classification is available only for an accepted LR-test break,
        # or for a breakpoint returned by the standalone QML estimator.
        show_break_type = not is_lr or (
            self._get("reject_null") is not None and bool(self._get("reject_null"))
        )
        if breakpoint is not None and show_break_type:
            break_type = self._get("break_type")
            if break_type is None:
                break_types = self._get("break_types")
                if isinstance(break_types, (list, tuple, np.ndarray)) and len(
                    break_types
                ):
                    break_type = break_types[0]
            if break_type:
                lines.append(f"Breakpoint type: {break_type}")

        return "\n".join(lines)

    def summary(self, include_labels: bool = True) -> U.Summary:
        """Return a structured summary of the stored QML estimate or LR test.

        Parameters
        ----------
        include_labels : bool, default=True
            Whether to include meaningful observation labels for reported and
            candidate breakpoints. Default positional indices are omitted.

        Returns
        -------
        Summary
            Structured statistical report.
        """
        result = self._results.copy()
        if not include_labels or not self._get("_display_break_labels", True):
            for key in (
                "break_label",
                "candidate_break_label",
                "break_labels",
                "candidate_break_labels",
            ):
                result.pop(key, None)
        return deepcopy(U.format_single_break_result_summary(result))

    def plot_lr_profile(
        self,
        true_break: int | None = None,
        figsize: tuple[int, int] = (8, 4),
        save_path: str | PathLike[str] | None = None,
        show: bool = True,
    ) -> tuple["Figure", "Axes"]:
        """Plot the stored single-break LR profile without recomputation.

        Available for results returned by ``lr_test()``. The marked candidate
        is the LR-profile maximizer, regardless of the test decision.

        Parameters
        ----------
        true_break : int or None, default=None
            Optional known breakpoint location to mark on the plot.
        figsize : tuple of int, default=(8, 4)
            Figure width and height in inches.
        save_path : str or path-like or None, default=None
            Destination for the figure; no file is written when None.
        show : bool, default=True
            Whether to call ``matplotlib.pyplot.show()``. When False, the
            figure can still be saved and is returned without being displayed.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Created figure.
        ax : matplotlib.axes.Axes
            Axes containing the LR profile.

        Raises
        ------
        ValueError
            If the result was not produced by ``lr_test()``.
        """
        if self._get("test_type") != "lr_test":
            raise ValueError("plot_lr_profile() requires a result from lr_test().")
        return U.plot_lr_profile(
            result=self._results,
            true_break=true_break,
            figsize=figsize,
            save_path=save_path,
            show=show,
        )

    def plot_qml_profile(
        self,
        true_break: int | None = None,
        figsize: tuple[int, int] = (8, 4),
        save_path: str | PathLike[str] | None = None,
        show: bool = True,
    ) -> tuple["Figure", "Axes"]:
        """Plot the saved QML objective profile without re-estimation.

        Available after either ``estimate_breakpoint()`` or ``lr_test()``.

        Parameters
        ----------
        true_break : int or None, default=None
            Optional known breakpoint location to mark on the plot.
        figsize : tuple of int, default=(8, 4)
            Figure width and height in inches.
        save_path : str or path-like or None, default=None
            Destination for the figure; no file is written when None.
        show : bool, default=True
            Whether to call ``matplotlib.pyplot.show()``. When False, the
            figure can still be saved and is returned without being displayed.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Created figure.
        ax : matplotlib.axes.Axes
            Axes containing the QML objective profile.

        Raises
        ------
        ValueError
            If the result is not from a single-break estimation or LR test.
        """
        if self._get("test_type") not in {"lr_test", "estimate_breakpoint"}:
            raise ValueError("plot_qml_profile() requires a single-break result.")
        return U.plot_qml_profile(
            result=self._results,
            true_break=true_break,
            figsize=figsize,
            save_path=save_path,
            show=show,
        )
