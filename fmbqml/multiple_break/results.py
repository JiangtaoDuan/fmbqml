"""Result object for multiple_break QML."""

import textwrap
from copy import deepcopy
from os import PathLike
from typing import TYPE_CHECKING, Any

import pandas as pd

import fmbqml.utils as U
from fmbqml.utils.formatting import _format_observation_labels
from fmbqml.utils.result_formatting import compact_header, compact_lr_lines

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class MultiBreakResults:
    """Statistical result object with attribute-based access."""

    def __init__(self, results: dict[str, Any]) -> None:
        if not isinstance(results, dict):
            raise TypeError("results must be a dictionary of computed statistics.")
        self._results: dict[str, Any] = deepcopy(results)

    def _get(self, key: str, default: Any = None) -> Any:
        """Return a stored result value."""
        return self._results.get(key, default)

    @property
    def test_type(self) -> str | None:
        """Analysis type that produced this result."""
        return self._get("test_type")

    @property
    def test_statistic(self) -> float | None:
        """Observed likelihood-ratio test statistic, when available."""
        return self._get("test_statistic")

    @property
    def critical_value(self) -> float | None:
        """Simulated critical value at the requested significance level."""
        return self._get("critical_value")

    @property
    def reject_null(self) -> bool | None:
        """Whether the null hypothesis is rejected; None when no test was performed."""
        return self._get("reject_null")

    @property
    def estimated_factors(self) -> int | None:
        """Number of pseudo-factors used in the analysis."""
        return self._get("estimated_factors")

    @property
    def factor_criterion(self) -> Any:
        """Criterion used to select the number of pseudo-factors."""
        return self._get("factor_criterion")

    @property
    def max_factors(self) -> int | None:
        """Maximum candidate number of pseudo-factors."""
        return self._get("max_factors")

    @property
    def trim_ratio(self) -> float | None:
        """Trimming proportion used to define the breakpoint search region."""
        return self._get("trim_ratio")

    @property
    def significance_level(self) -> float | None:
        """Significance level used for the hypothesis test, when available."""
        return self._get("significance_level", self._get("alpha"))

    @property
    def runtime_seconds(self) -> float | None:
        """Wall-clock runtime of the analysis, in seconds."""
        return self._get("runtime_seconds")

    @property
    def T(self) -> int | None:
        """Number of time observations in the input panel."""
        return self._get("T")

    @property
    def N(self) -> int | None:
        """Number of cross-sectional series in the input panel."""
        return self._get("N")

    @property
    def break_types(self) -> Any:
        """Classification labels for the reported breakpoints, when available."""
        return deepcopy(self._get("break_types"))

    @property
    def classification_criteria(self) -> Any:
        """Factor-count comparisons used to classify the breakpoints."""
        return deepcopy(self._get("classification_criteria"))

    @property
    def candidate_breakpoints(self) -> list[int] | None:
        """Breakpoints selected under the alternative in a joint sup-LR test."""
        values = self._get("candidate_breakpoints")
        return None if values is None else deepcopy(list(values))

    @property
    def candidate_break_labels(self) -> Any:
        """Original observation labels for candidate breakpoints under H1.

        DataFrame index labels remain accessible, including default RangeIndex
        values, which are omitted from formatted output. Missing index values
        are represented by None. Labels may be None or empty when no labels
        or candidate breakpoints are available.
        """
        return deepcopy(self._get("candidate_break_labels"))

    @property
    def breakpoints(self) -> list[int]:
        """Accepted breakpoints from a joint LR test, or joint QML estimates.

        The list is empty when no breakpoints are accepted or selected.
        """
        values = self._get("breakpoints")
        return [] if values is None else deepcopy(list(values))

    @property
    def n_breaks(self) -> int | None:
        """Number of breaks selected by joint QML estimation or specified for testing."""
        return self._get("n_breaks")

    @property
    def max_break(self) -> int | None:
        """Configured maximum number of breaks requested for joint estimation."""
        return self._get("max_break")

    @property
    def min_break(self) -> int | None:
        """Minimum number of breaks considered by the joint estimator."""
        return self._get("min_break")

    @property
    def ic_path(self) -> pd.DataFrame | None:
        """Public IC path with the statistics relevant to model comparison.

        Diagnostic fields remain in the internal result dictionary, but are
        intentionally excluded from this user-facing DataFrame. IC and loss
        values, including missing values, retain their stored values. The
        returned DataFrame is an independent copy.
        """
        value = self._get("ic_path")
        if value is None:
            return None

        table = pd.DataFrame(deepcopy(value))
        columns = ("m", "IC", "loss", "estimated_breakpoints")
        table = table.loc[:, [key for key in columns if key in table.columns]].copy()

        return table

    def format_ic_path_table(self) -> str:
        """Format the public IC path with fixed-point IC and loss values.

        The returned text is displayed as a table both with ``print()`` and
        when the call is evaluated on its own in an interactive session.
        """
        if self._get("test_type") != "mqml_joint":
            raise ValueError(
                "An information-criterion path requires joint QML estimation."
            )

        table = self.ic_path
        if table is None or table.empty:
            return U.DisplayText("No information-criterion path available.")

        headings = {"loss": "Loss", "estimated_breakpoints": "Estimated breakpoints"}

        def format_value(column, value):
            if column in ("IC", "loss"):
                if pd.isna(value):
                    return "NaN"
                text = f"{value:.4f}"
                return "0.0000" if text == "-0.0000" else text
            return str(value)

        columns = list(table.columns)
        headers = [headings.get(column, column) for column in columns]
        rows = [
            [format_value(column, value) for column, value in zip(columns, row)]
            for row in table.itertuples(index=False, name=None)
        ]
        widths = [
            max(len(header), *(len(row[i]) for row in rows))
            for i, header in enumerate(headers)
        ]

        def format_row(values):
            return " ".join(
                value.ljust(width) for value, width in zip(values, widths)
            ).rstrip()

        header = format_row(headers)
        if columns[-1] == "estimated_breakpoints":
            formatted_rows = []
            for row in rows:
                prefix = " ".join(
                    value.ljust(width) for value, width in zip(row[:-1], widths[:-1])
                )
                if prefix:
                    prefix += " "
                formatted_rows.append(
                    textwrap.fill(
                        row[-1],
                        width=max(85, len(prefix) + 1),
                        initial_indent=prefix,
                        subsequent_indent=" " * len(prefix),
                        break_long_words=False,
                        break_on_hyphens=False,
                    )
                )
        else:
            formatted_rows = [format_row(row) for row in rows]
        return U.DisplayText("\n".join([header, *formatted_rows]))

    @property
    def break_labels(self) -> Any:
        """Original observation labels for accepted or estimated breakpoints.

        DataFrame index labels remain accessible, including default RangeIndex
        values, which are omitted from formatted output. Missing index values
        are represented by None. Labels may be None or empty when no labels
        or breakpoints are available.
        """
        return deepcopy(self._get("break_labels"))

    @property
    def min_segment_length(self) -> int | None:
        """Minimum segment length implied by the trimming requirement."""
        return self._get("min_segment_length")

    @staticmethod
    def _compact_breakpoint_values(values: Any) -> list[Any]:
        """Normalize breakpoint values without relying on array truthiness."""
        if values is None:
            return []
        if isinstance(values, (str, bytes)):
            return [values]
        try:
            return list(values)
        except TypeError:
            return [values]

    @classmethod
    def _format_compact_breakpoints(cls, values: Any) -> str:
        """Format breakpoint locations for the compact string representation."""
        values = cls._compact_breakpoint_values(values)
        if not values:
            return "None"
        return ", ".join(str(value) for value in values)

    def _compact_text(self) -> str:
        """Return a concise overview; use ``summary()`` for the full report."""
        test_type = str(self._get("test_type") or "").lower()
        is_lr = (
            "joint_sup_lr" in test_type
            or self._get("test_statistic") is not None
            or self._get("critical_value") is not None
        )
        title = (
            "MultiBreakQML Joint LR Test" if is_lr else "MultiBreakQML Joint Estimation"
        )
        lines = compact_header(
            title,
            self._get("T"),
            self._get("N"),
            self._get("estimated_factors"),
            self._get("factor_criterion"),
        )

        if is_lr:
            # Compact output reports accepted breakpoints only. Candidate
            # locations under H1 remain available in summary(); when H0 is
            # not rejected, the accepted-breakpoint list is empty.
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

            if reject is not None and bool(reject):
                breakpoints = self._compact_breakpoint_values(
                    self._get("breakpoints", [])
                )
                if not breakpoints:
                    breakpoints = self._compact_breakpoint_values(
                        self._get("candidate_breakpoints")
                    )
                breakpoint_label = "Accepted breakpoints"
            else:
                breakpoints = []
                breakpoint_label = "Accepted breakpoints"

            lines.append("")
            lines.append(
                f"{breakpoint_label}: {self._format_compact_breakpoints(breakpoints)}"
            )
        else:
            if len(lines) > 2:
                lines.append("")
            breakpoints = self._compact_breakpoint_values(self._get("breakpoints", []))
            n_breaks = self._get("n_breaks")
            if n_breaks is None:
                n_breaks = len(breakpoints)
            lines.append(f"Number of breaks: {n_breaks}")
            formatted_breakpoints = (
                f"[{self._format_compact_breakpoints(breakpoints)}]"
                if breakpoints
                else "None"
            )
            lines.append(f"Estimated breakpoints: {formatted_breakpoints}")

        if breakpoints and self._get("_display_break_labels", True):
            labels = _format_observation_labels(self._get("break_labels"))
            if any(label is not None for label in labels):
                lines.append(
                    "Breakpoint labels: " + ", ".join(str(label) for label in labels)
                )

        # Only show types for accepted LR-test breaks, or QML estimates.
        reported_breakpoints = (
            breakpoints
            if (
                not is_lr
                or (
                    self._get("reject_null") is not None
                    and bool(self._get("reject_null"))
                )
            )
            else []
        )
        break_types = self._get("break_types")
        if break_types is None:
            break_type = self._get("break_type")
            break_types = [] if break_type is None else [break_type]
        elif isinstance(break_types, str):
            break_types = [break_types]
        else:
            try:
                break_types = list(break_types)
            except TypeError:
                break_types = [break_types]

        if reported_breakpoints and break_types:
            lines.append(
                "Breakpoint types: " + ", ".join(str(value) for value in break_types)
            )

        return "\n".join(lines)

    def __str__(self) -> str:
        """Display a concise overview; call ``summary()`` for full details."""
        return self._compact_text()

    def __repr__(self) -> str:
        """Use the concise overview in interactive Python sessions as well."""
        return self._compact_text()

    @property
    def random_state(self) -> Any:
        """Stored simulation setting, if available."""
        return deepcopy(self._get("random_state"))

    @property
    def monte_carlo_replications(self) -> Any:
        """Stored simulation setting, if available."""
        return deepcopy(self._get("monte_carlo_replications"))

    @property
    def grid_size(self) -> Any:
        """Stored simulation setting, if available."""
        return deepcopy(self._get("grid_size"))

    def summary(self, include_labels: bool = True) -> U.Summary:
        """Return a structured result summary without recomputing estimates.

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
        return deepcopy(U.format_multi_break_result_summary(result))

    def plot_ic_path(
        self,
        figsize: tuple[int, int] = (8, 4),
        plot_loss: bool = True,
        save_path: str | PathLike[str] | None = None,
        show: bool = True,
    ) -> tuple["Figure", "Axes"]:
        """Plot the saved joint-QML information-criterion path.

        Parameters
        ----------
        figsize : tuple of int, default=(8, 4)
            Figure width and height in inches.
        plot_loss : bool, default=True
            Whether to plot the QML loss on a secondary vertical axis when
            the loss is available.
        save_path : str or path-like or None, default=None
            Destination for the figure; no file is written when None.
        show : bool, default=True
            Whether to call ``matplotlib.pyplot.show()``. When False, the
            figure can still be saved and is returned without being displayed.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Created figure, including the secondary loss axis when shown.
        ax : matplotlib.axes.Axes
            Primary axes containing the information-criterion path.

        Raises
        ------
        ValueError
            If the result was not produced by joint QML estimation or the
            information-criterion path is unavailable.
        """
        if self._get("test_type") != "mqml_joint":
            raise ValueError(
                "plot_ic_path() requires a result from estimate_breaks_jointly()."
            )
        return U.plot_ic_path(
            result=self._results,
            figsize=figsize,
            plot_loss=plot_loss,
            save_path=save_path,
            show=show,
        )
