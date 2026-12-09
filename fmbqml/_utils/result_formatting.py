"""Shared formatting helpers for compact result displays."""

from typing import Any, ClassVar

import pandas as pd

from fmbqml._utils.criteria import CRITERION_NAMES


class _ResultFrame(pd.DataFrame):
    """Data frame with compact terminal and notebook displays."""

    _metadata: ClassVar[list[str]] = ["_show_labels"]

    @property
    def _constructor(self):
        return _ResultFrame

    def _display_frame(self) -> pd.DataFrame:
        display = pd.DataFrame(self)
        if not getattr(self, "_show_labels", True) and "label" in display:
            display = display.drop(columns="label")
        return display

    def __repr__(self) -> str:
        display = self._display_frame().apply(lambda column: column.map(str))
        if display.empty:
            return (
                "Empty DataFrame\nColumns: ["
                + ", ".join(map(str, display.columns))
                + "]"
            )
        formatters = {}
        for name in display.columns:
            width = max([len(str(name)), *(len(value) for value in display[name])])
            formatters[name] = lambda value, width=width: value.ljust(width)
        return display.to_string(
            index=False,
            justify="left",
            formatters=formatters,
            max_rows=pd.get_option("display.max_rows"),
            max_cols=pd.get_option("display.max_columns"),
        )

    def _repr_html_(self) -> str:
        return self._display_frame().to_html(
            index=False,
            border=0,
            justify="left",
            max_rows=pd.get_option("display.max_rows"),
            max_cols=pd.get_option("display.max_columns"),
        )


def format_compact_value(value: Any, digits: int = 4) -> str:
    """Format a scalar for a compact result display."""
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if pd.isna(number):
        return "N/A"
    return f"{number:.{digits}f}"


def compact_header(
    title: str, T: Any, N: Any, n_factors: Any, criterion: Any
) -> list[str]:
    """Build the shared title and model information lines."""
    lines = [title, "-" * len(title)]
    if T is not None or N is not None:
        lines.append(
            f"Sample size: T = {T if T is not None else 'N/A'}, "
            f"N = {N if N is not None else 'N/A'}"
        )
    if n_factors is not None:
        factor_text = f"Estimated factors: {n_factors}"
        if criterion is not None:
            factor_text += f" ({CRITERION_NAMES.get(criterion, criterion)})"
        lines.append(factor_text)
    return lines


def compact_lr_lines(
    statistic: Any, critical: Any, alpha: Any, reject: Any
) -> list[str]:
    """Build the shared LR statistic, critical value, and decision lines."""
    lines = [f"LR statistic: {format_compact_value(statistic)}"]
    if alpha is not None:
        try:
            alpha_text = f"{float(alpha) * 100:g}%"
        except (TypeError, ValueError):
            alpha_text = str(alpha)
        lines.append(f"Critical value ({alpha_text}): {format_compact_value(critical)}")
    elif critical is not None:
        lines.append(f"Critical value: {format_compact_value(critical)}")
    decision = (
        "Not available"
        if reject is None
        else "Reject H0"
        if bool(reject)
        else "Do not reject H0"
    )
    lines.append(f"Decision: {decision}")
    return lines
