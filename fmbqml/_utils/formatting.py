"""Formatting helpers for user-facing estimation and test summaries."""

import textwrap
from reprlib import recursive_repr
from typing import Any

import numpy as np
import pandas as pd

from fmbqml._utils.criteria import CRITERION_NAMES


def _format_nested_value(
    value: Any, indent: int, prefix_width: int, seen: set[int]
) -> str:
    """Wrap long containers while keeping short values and strings intact."""
    text = repr(value)
    if (
        not isinstance(value, (dict, list, tuple))
        or not value
        or ("\n" not in text and indent + prefix_width + len(text) <= 100)
        or id(value) in seen
    ):
        return text

    seen.add(id(value))
    try:
        child_indent = indent + 4
        if isinstance(value, dict):
            entries = []
            for key, item in value.items():
                prefix = f"{key!r}: "
                entries.append(
                    prefix + _format_nested_value(item, child_indent, len(prefix), seen)
                )
            opening, closing = "{", "}"
        else:
            entries = [
                _format_nested_value(item, child_indent, 0, seen) for item in value
            ]
            opening, closing = ("[", "]") if isinstance(value, list) else ("(", ")")
            if isinstance(value, tuple) and len(value) == 1:
                entries[0] += ","
        separator = ",\n" + " " * child_indent
        return (
            opening
            + "\n"
            + " " * child_indent
            + separator.join(entries)
            + "\n"
            + " " * indent
            + closing
        )
    finally:
        seen.remove(id(value))


class _DisplayDict(dict):
    """A dictionary displayed with one top-level entry per line."""

    @recursive_repr(fillvalue="{...}")
    def __repr__(self) -> str:
        if not self:
            return "{}"
        entries = []
        for key, value in self.items():
            prefix = f"{key!r}: "
            entries.append(
                prefix + _format_nested_value(value, 4, len(prefix), {id(self)})
            )
        return "{\n    " + ",\n    ".join(entries) + "\n}"

    __str__ = __repr__

    def _repr_pretty_(self, printer, cycle):
        printer.text("{...}" if cycle else repr(self))


class _FactorEstimatesDict(_DisplayDict):
    """Display factor arrays by shape and a short sample of their values."""

    @recursive_repr(fillvalue="{...}")
    def __repr__(self) -> str:
        if not self:
            return "{}"
        entries = []
        for key, value in self.items():
            prefix = f"{key!r}: "
            if isinstance(value, np.ndarray):
                text = _render_result_value(value, 4, used=4 + len(prefix))
            else:
                text = _format_nested_value(value, 4, len(prefix), {id(self)})
            entries.append(prefix + text)
        return "{\n    " + ",\n    ".join(entries) + "\n}"

    __str__ = __repr__


class _ResultDict(_DisplayDict):
    """Result dictionary displayed compactly for a terminal.

    The stored values are unchanged; only the display summarizes them.
    Arrays and data frames are shown by shape, observation labels such as
    dates as text, and floating-point numbers with at most four decimal places.
    ``trim_ratio`` uses the summary format, and ``runtime_seconds`` uses two
    decimal places. A comment separates diagnostic fields.
    """

    _diagnostics_start = None

    @recursive_repr(fillvalue="{...}")
    def __repr__(self) -> str:
        if not self:
            return "{}"
        lines = []
        for key, value in self.items():
            if key == self._diagnostics_start:
                lines.append("    # internal diagnostics")
            prefix = f"    {key!r}: "
            if key == "trim_ratio" and isinstance(value, (float, np.floating)):
                rendered = _ratio(value)
            else:
                rendered = _render_result_value(
                    value,
                    4,
                    used=len(prefix),
                    precision=2 if key == "runtime_seconds" else 4,
                )
            lines.append(prefix + rendered + ",")
        lines[-1] = lines[-1][:-1]
        return "{\n" + "\n".join(lines) + "\n}"

    __str__ = __repr__


def _render_result_value(
    value: Any, indent: int, used: int = 0, precision: int = 4
) -> str:
    """Render one value of a result dictionary for terminal display."""
    if isinstance(value, np.ndarray):
        items = [
            _render_result_value(item, indent, precision=precision)
            for item in value.flat[:3]
        ]
        for count in range(len(items), -1, -1):
            sample = ", ".join(items[:count])
            if value.size > count:
                sample += ", ..." if sample else "..."
            text = f"array(shape={value.shape}, first=[{sample}])"
            if max(used, indent) + len(text) <= 79 or count == 0:
                return text
    if isinstance(value, pd.DataFrame):
        rows = len(value)
        return f"DataFrame({rows} rows; columns: {', '.join(map(str, value.columns))})"
    if isinstance(value, (pd.Timestamp, np.datetime64)) or hasattr(value, "isoformat"):
        return str(_format_observation_label(value))
    if isinstance(value, (float, np.floating)) and not isinstance(value, bool):
        number = float(value)
        if precision == 2:
            return f"{number:.2f}"
        if np.isfinite(number) and 0 < abs(number) < 0.0001:
            return f"{number:.4e}"
        return f"{number:.{precision}f}".rstrip("0").rstrip(".")
    if isinstance(value, np.generic):
        return repr(value.item())
    if isinstance(value, (list, tuple, dict)):
        if isinstance(value, dict):
            items = [
                f"{key!r}: "
                + _render_result_value(
                    item, indent + 4, used=indent + 6 + len(repr(key))
                )
                for key, item in value.items()
            ]
            opening, closing = "{", "}"
        else:
            items = [
                _render_result_value(item, indent + 4, used=indent + 4)
                for item in value
            ]
            opening, closing = ("[", "]") if isinstance(value, list) else ("(", ")")
        inline = opening + ", ".join(items) + closing
        if "\n" not in inline and max(used, indent) + len(inline) <= 79:
            return inline
        pad = " " * (indent + 4)
        return (
            opening
            + "\n"
            + pad
            + (",\n" + pad).join(items)
            + "\n"
            + " " * indent
            + closing
        )
    return repr(value)


def _format_observation_label(value: Any) -> Any:
    """Format datetime-like index labels without inferring missing dates."""
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            return None
        if timestamp.time() == pd.Timestamp(0).time():
            return timestamp.strftime("%Y-%m-%d")
        return timestamp.isoformat(sep=" ")
    if value is None or (np.ndim(value) == 0 and pd.isna(value)):
        return None
    return value


def _format_observation_labels(values: Any) -> list:
    """Return observation labels as a display-friendly independent list."""
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    else:
        try:
            values = list(values)
        except TypeError:
            values = [values]
    labels = []
    for value in values:
        label = _format_observation_label(value)
        if label is None or (isinstance(label, str) and not label.strip()):
            labels.append(None)
        else:
            labels.append(label)
    return labels


class DisplayText(str):
    """Text displayed as written when evaluated in an interactive console.

    Multi-line text has the same appearance when printed or evaluated on its
    own, rather than showing escaped newline characters.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return str.__str__(self)


class Summary:
    """A structured, display-ready statistical summary.

    Sections retain semantic labels and tabular data; text, HTML, and LaTeX
    representations are generated from the same stored content.
    """

    def __init__(self, title):
        self.title = str(title)
        self.sections = []

    def add_pairs(self, heading, rows):
        """Add a section of paired label-value fields."""
        self.sections.append((heading, "pairs", list(rows)))

    def add_fields(self, heading, rows):
        """Add label-value fields, omitting empty breakpoint labels."""
        # Omit absent observation labels in every output format.
        rows = [
            (name, value)
            for name, value in rows
            if not (
                "breakpoint label" in name.lower()
                and (
                    value is None
                    or (isinstance(value, str) and value in ("None", "N/A", ""))
                    or (isinstance(value, (list, tuple)) and not value)
                )
            )
        ]
        self.sections.append((heading, "fields", rows))

    def add_table(self, heading, headers, rows):
        """Add a table with column headers and rows."""
        self.sections.append(
            (heading, "table", (list(headers), [list(r) for r in rows]))
        )

    def add_notes(self, notes):
        """Add a notes section when notes are present."""
        if notes:
            self.sections.append(("Notes", "notes", list(notes)))

    def as_text(self):
        """Render the summary as plain text."""
        lines = [self.title]
        for heading, kind, content in self.sections:
            lines.extend(["", heading])
            if kind == "pairs":
                left_width = (
                    max((len(str(left[0])) for left, _ in content), default=0) + 2
                )
                right_width = (
                    max(
                        (
                            len(str(right[0]))
                            for _, right in content
                            if right is not None
                        ),
                        default=0,
                    )
                    + 2
                )
                left_column_width = (
                    max(
                        (
                            2 + left_width + len(_display(left[1]))
                            for left, _ in content
                        ),
                        default=0,
                    )
                    + 2
                )
                for row in content:
                    left, right = row
                    ll, lv = left
                    left_text = f"  {ll + ':':<{left_width}}{_display(lv)}"
                    if right is not None:
                        rl, rv = right
                        right_text = f"{rl + ':':<{right_width}}{_display(rv)}"
                        lines.append(f"{left_text:<{left_column_width}}{right_text}")
                    else:
                        lines.append(left_text)
            elif kind == "fields":
                label_width = max((len(str(k)) for k, _ in content), default=0) + 2
                for label, value in content:
                    prefix = f"  {label + ':':<{label_width}}"
                    value_text = _display(value)
                    if len(prefix) + len(value_text) <= 80:
                        lines.append(prefix + value_text)
                    else:
                        lines.extend(
                            textwrap.fill(
                                value_text,
                                width=80,
                                initial_indent=prefix,
                                subsequent_indent=" " * len(prefix),
                                break_long_words=False,
                                break_on_hyphens=False,
                            ).splitlines()
                            or [prefix + value_text]
                        )
            elif kind == "table":
                headers, rows = content
                str_rows = [[_display(value) for value in r] for r in rows]
                widths = [
                    max(len(str(h)), *(len(r[i]) for r in str_rows))
                    if str_rows
                    else len(str(h))
                    for i, h in enumerate(headers)
                ]

                def fmt(r, column_widths=widths):
                    return (
                        "  "
                        + "  ".join(
                            str(x).ljust(w) for x, w in zip(r, column_widths)
                        ).rstrip()
                    )

                header_text = fmt(headers)
                row_texts = [fmt(row) for row in str_rows]
                line_width = max(len(line) for line in [header_text, *row_texts])
                lines.append(header_text)
                lines.append("  " + "-" * (line_width - 2))
                lines.extend(row_texts)
            else:
                lines.extend("  " + note for note in content)
        return "\n".join(lines)

    def as_html(self):
        """Render the summary as HTML."""
        from html import escape

        h = escape
        parts = [f"<h3>{h(self.title)}</h3>"]
        for heading, kind, content in self.sections:
            parts.append(f"<h4>{h(heading)}</h4>")
            if kind == "table":
                headers, rows = content
                parts.append(
                    "<table><thead><tr>"
                    + "".join(f"<th>{h(str(x))}</th>" for x in headers)
                    + "</tr></thead><tbody>"
                )
                for row in rows:
                    parts.append(
                        "<tr>"
                        + "".join(f"<td>{h(_display(x))}</td>" for x in row)
                        + "</tr>"
                    )
                parts.append("</tbody></table>")
            elif kind == "notes":
                parts.append("<p>" + " ".join(h(str(x)) for x in content) + "</p>")
            else:
                parts.append("<table>")
                for row in content:
                    fields = (
                        [row] if kind == "fields" else [x for x in row if x is not None]
                    )
                    parts.append(
                        "<tr>"
                        + "".join(
                            f"<th>{h(str(k))}</th><td>{h(_display(v))}</td>"
                            for k, v in fields
                        )
                        + "</tr>"
                    )
                parts.append("</table>")
        return "\n".join(parts)

    def as_latex(self):
        """Render the summary as LaTeX."""

        def esc(x):
            mapping = {
                "\\": r"\textbackslash{}",
                "&": r"\&",
                "%": r"\%",
                "_": r"\_",
                "#": r"\#",
                "$": r"\$",
                "{": r"\{",
                "}": r"\}",
                "^": r"\textasciicircum{}",
                "~": r"\textasciitilde{}",
            }
            return "".join(mapping.get(ch, ch) for ch in str(x))

        lines = [
            r"\begin{center}",
            r"\textbf{" + esc(self.title) + "}",
            r"\end{center}",
        ]
        for heading, kind, content in self.sections:
            lines.append(r"\paragraph{" + esc(heading) + "}")
            if kind == "table":
                headers, rows = content
                lines.append(r"\begin{tabular}{" + "l" * len(headers) + "}")
                lines.append(" & ".join(esc(x) for x in headers) + " " + "\\" * 2)
                lines.append(r"\hline")
                lines.extend(
                    " & ".join(esc(_display(x)) for x in row) + " " + "\\" * 2
                    for row in rows
                )
                lines.append(r"\end{tabular}")
            elif kind == "notes":
                lines.extend(esc(x) + r"\\" for x in content)
            else:
                lines.append(
                    r"\begin{tabular}{ll}"
                    if kind == "fields"
                    else r"\begin{tabular}{llll}"
                )
                for row in content:
                    vals = [row] if kind == "fields" else [row[0], row[1]]
                    cells = []
                    for field in vals:
                        if field is None:
                            cells.extend(["", ""])
                        else:
                            cells.extend(
                                [esc(str(field[0]) + ":"), esc(_display(field[1]))]
                            )
                    lines.append(" & ".join(cells) + " " + "\\" * 2)
                lines.append(r"\end{tabular}")
        return "\n".join(lines)

    def _repr_html_(self):
        """Return the HTML representation for notebook frontends."""
        return self.as_html()

    def _repr_latex_(self):
        """Return the LaTeX representation for notebook frontends."""
        return self.as_latex()

    def __str__(self):
        return self.as_text()

    def __repr__(self):
        return self.as_text()


def _display(value):
    """Render a value for human-readable reports.

    ``None`` becomes ``"none"``, booleans become ``"yes"``/``"no"``, and
    sequences are written as comma-separated values without brackets.
    """
    if value is None:
        return "none"
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple, np.ndarray)):
        items = [_display(item) for item in value]
        return ", ".join(items) if items else "none"
    return str(value)


def _labels(values):
    """Observation labels for display, with missing labels shown as N/A."""
    return ["N/A" if value is None else value for value in values]


def _ratio(value):
    return "N/A" if value is None else f"{float(value):g}"


def _range(value):
    """Render a (start, end) search range as ``start to end``."""
    if value is None:
        return "N/A"
    try:
        start, end = value
    except (TypeError, ValueError):
        return _display(value)
    return f"{_display(start)} to {_display(end)}"


def _rank_triplets(data, n):
    """Return recorded rank triplets without inferring missing statistics."""
    records = data.get("classification_criteria")
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, (list, tuple)):
        records = []
    reg = data.get("regime_factors")
    joint = data.get("combined_factors")
    try:
        reg = np.asarray(reg).reshape(-1).tolist() if reg is not None else []
        joint = np.asarray(joint).reshape(-1).tolist() if joint is not None else []
    except (ValueError, TypeError):
        reg, joint = [], []
    out = []
    for i in range(n):
        record = records[i] if i < len(records) and isinstance(records[i], dict) else {}
        norm = {
            str(k).lower().replace(" ", "").replace("-", "_"): v
            for k, v in record.items()
        }

        def pick(*keys, normalized=norm):
            for key in keys:
                v = normalized.get(key)
                if v is not None:
                    return v
            return None

        r0 = pick("r_j", "rj")
        r1 = pick("r_j+1", "r_j1", "r_j_plus_1", "rj1")
        rc = pick("r_j,j+1", "r_j_j+1", "r_jj1", "r_j_j1", "r_joint", "combined_rank")
        if r0 is None and i < len(reg):
            r0 = reg[i]
        if r1 is None and i + 1 < len(reg):
            r1 = reg[i + 1]
        if rc is None and i < len(joint):
            rc = joint[i]
        if n == 1:
            r0 = r0 if r0 is not None else data.get("r_j", data.get("rj"))
            r1 = r1 if r1 is not None else data.get("r_j+1", data.get("r_j1"))
            rc = (
                rc if rc is not None else data.get("r_j,j+1", data.get("combined_rank"))
            )
        out.append((r0, r1, rc))
    return out


def _types(data, n):
    values = data.get("break_types")
    if values is None:
        values = [data.get("break_type")] if n == 1 else []
    if isinstance(values, str):
        values = [values]
    try:
        values = np.asarray(values, dtype=object).reshape(-1).tolist()
    except (TypeError, ValueError):
        values = []
    return values if len(values) == n else [None] * n


def _criterion(data):
    value = data.get("factor_criterion")
    if value is None:
        return "N/A"
    if isinstance(value, (int, np.integer)):
        return CRITERION_NAMES.get(int(value), str(value))
    return value


def _sample_size(data):
    T, N = data.get("T"), data.get("N")
    return f"T = {'N/A' if T is None else T}, N = {'N/A' if N is None else N}"


def _num(value):
    return "N/A" if value is None else f"{float(value):.4f}"


def _percent(value):
    return f"{float(value) * 100:g}%" if value is not None else "N/A"


def _class_table(summary, data, locations, multiple=False, labels=None):
    if (
        not data.get("classify", True)
        and not data.get("classification_completed", False)
    ) or not locations:
        return
    types = _types(data, len(locations))
    ranks = _rank_triplets(data, len(locations))
    if not any(t is not None for t in types):
        return
    labels = list(labels) if labels is not None else []
    show_labels = len(labels) == len(locations) and any(
        label is not None for label in labels
    )
    headers = (
        (["Break"] if multiple else [])
        + ["Location"]
        + (["Label"] if show_labels else [])
        + ["Type", "r(j)", "r(j+1)", "r(j,j+1)"]
    )
    rows = []
    for i, loc in enumerate(locations):
        rank = ["N/A" if x is None else x for x in ranks[i]]
        row = (
            ([i + 1] if multiple else [])
            + [loc]
            + ([labels[i] if labels[i] is not None else "N/A"] if show_labels else [])
            + [types[i] or "N/A", *rank]
        )
        rows.append(row)
    summary.add_table("Break Classification", headers, rows)


def _format_break_classification(data, locations):
    """Render the same classification section used in result summaries."""
    multiple = (
        "breakpoints" in data
        or "joint" in str(data.get("test_type", "")).lower()
        or len(locations) > 1
    )
    labels = []
    if data.get("_display_break_labels", True):
        if multiple:
            labels = _format_observation_labels(data.get("break_labels"))
        else:
            labels = [_format_observation_label(data.get("break_label"))]
    report = Summary("")
    _class_table(report, data, locations, multiple=multiple, labels=labels)
    if not report.sections:
        return "No breakpoint classification available."
    return report.as_text().lstrip("\n")


def _add_summary_notes(summary, n_sim=None):
    notes = [
        "Estimated factors: Number of pseudo-factors selected for the full sample."
    ]
    if any(heading == "Break Classification" for heading, _, _ in summary.sections):
        notes.extend(
            [
                "r(j), r(j+1): Effective numbers of factors in adjacent regimes.",
                "r(j,j+1): Number of pseudo-factors in the combined adjacent regimes.",
            ]
        )
    if n_sim is not None:
        notes.append(f"Critical value computed using {n_sim} Monte Carlo replications.")
    summary.add_notes(notes)


def format_single_break_result_summary(result: dict[str, Any]) -> Summary:
    """Build a compact, structured single-break report from stored results."""
    test = result.get("test_type") == "lr_test"
    report = Summary(
        "SingleBreakQML LR Test Results"
        if test
        else "SingleBreakQML Estimation Results"
    )
    trim = result.get("trim_ratio")
    report.add_pairs(
        "Model Information",
        [
            (
                ("Sample size", _sample_size(result)),
                ("Factor criterion", _criterion(result)),
            ),
            (
                ("Max factors", result.get("max_factors")),
                ("Trimming ratio", _ratio(trim)),
            ),
            (
                ("Search range", _range(result.get("search_range"))),
                ("Estimated factors", result.get("estimated_factors")),
            ),
        ],
    )
    if test:
        reject = result.get("reject_null")
        candidate_breakpoint = result.get("candidate_breakpoint")
        if candidate_breakpoint is None and reject is not None and bool(reject):
            candidate_breakpoint = result.get("breakpoint")
        accepted_breakpoint = (
            result.get("breakpoint") if reject is not None and bool(reject) else None
        )
        breakpoint_fields = [
            (
                "Candidate breakpoint under H1",
                candidate_breakpoint if candidate_breakpoint is not None else "none",
            ),
        ]
        candidate_label = (
            _format_observation_label(result.get("candidate_break_label"))
            if candidate_breakpoint is not None
            else None
        )
        if candidate_label is not None:
            breakpoint_fields.append(("Candidate breakpoint label", candidate_label))
        breakpoint_fields.append(
            (
                "Accepted breakpoint",
                accepted_breakpoint
                if accepted_breakpoint is not None
                else "none (H0 not rejected)"
                if reject is not None and not bool(reject)
                else "none",
            )
        )
        accepted_label = (
            _format_observation_label(result.get("break_label"))
            if accepted_breakpoint is not None
            else None
        )
        if accepted_label is not None:
            breakpoint_fields.append(("Accepted breakpoint label", accepted_label))
        decision = (
            "Not available"
            if reject is None
            else "Reject H0"
            if bool(reject)
            else "Do not reject H0"
        )
        report.add_fields(
            "Hypothesis Test",
            [
                ("Null hypothesis", "No structural break"),
                ("Alternative hypothesis", "One structural break"),
                ("LR statistic", _num(result.get("test_statistic"))),
                (
                    f"Critical value ({_percent(result.get('significance_level'))})",
                    _num(result.get("critical_value")),
                ),
                ("Decision", decision),
            ],
        )
        report.add_fields("Breakpoint Estimation", breakpoint_fields)
    else:
        breakpoint_fields = [
            ("Estimated breakpoint", result.get("breakpoint")),
        ]
        breakpoint_label = _format_observation_label(result.get("break_label"))
        if breakpoint_label is not None:
            breakpoint_fields.append(("Breakpoint label", breakpoint_label))
        report.add_fields("Breakpoint Estimation", breakpoint_fields)

    loc = result.get("breakpoint")
    if test and not bool(result.get("reject_null")):
        loc = None
    if loc is not None:
        label = (
            _format_observation_label(result.get("break_label"))
            if result.get("_display_break_labels", True)
            else None
        )
        _class_table(report, result, [loc], labels=[label])
    n_sim = result.get("monte_carlo_replications") if test else None
    _add_summary_notes(report, n_sim)
    return report


def format_multi_break_result_summary(result: dict[str, Any]) -> Summary:
    """Build a compact joint-QML or joint sup-LR report from stored results."""
    test_type = str(result.get("test_type", "")).lower()
    if "joint_sup_lr_profile" in test_type:
        raise ValueError("A joint LR profile is not a hypothesis-test result.")
    is_lr = (
        "joint_sup_lr" in test_type
        or result.get("test_statistic") is not None
        or result.get("critical_value") is not None
    )
    report = Summary(
        "MultiBreakQML Joint LR Test Results"
        if is_lr
        else "MultiBreakQML Joint Estimation Results"
    )
    trim = result.get("trim_ratio")
    report.add_pairs(
        "Model Information",
        [
            (
                ("Sample size", _sample_size(result)),
                ("Factor criterion", _criterion(result)),
            ),
            (
                ("Max factors", result.get("max_factors")),
                ("Trimming ratio", _ratio(trim)),
            ),
            (
                ("Max breaks", result.get("max_break")),
                ("Estimated factors", result.get("estimated_factors")),
            ),
        ],
    )

    def _as_list(value: Any) -> list:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        try:
            return np.asarray(value, dtype=object).reshape(-1).tolist()
        except (TypeError, ValueError):
            return []

    accepted_locations = _as_list(result.get("breakpoints"))
    accepted_labels = _format_observation_labels(_as_list(result.get("break_labels")))
    n_breaks = result.get("n_breaks")
    n_sim = None

    if is_lr:
        candidate_locations = _as_list(
            result.get("candidate_breakpoints", result.get("breakpoints"))
        )
        if n_breaks is None:
            n_breaks = len(candidate_locations)
        alpha = result.get("significance_level", result.get("alpha"))
        reject = result.get("reject_null")
        decision = (
            "Not available"
            if reject is None
            else "Reject H0"
            if bool(reject)
            else "Do not reject H0"
        )
        alternative_hypothesis = (
            f"Exactly {n_breaks} structural {'break' if n_breaks == 1 else 'breaks'}"
        )
        report.add_fields(
            "Hypothesis Test",
            [
                ("Null hypothesis", "No structural break"),
                ("Alternative hypothesis", alternative_hypothesis),
                ("LR statistic", _num(result.get("test_statistic"))),
                (
                    f"Critical value ({_percent(alpha)})",
                    _num(result.get("critical_value")),
                ),
                ("Decision", decision),
            ],
        )
        # Candidate is the H1-optimal partition. Accepted is populated only
        # when the joint LR test rejects the null hypothesis.
        accepted_for_report = (
            accepted_locations if reject is not None and bool(reject) else []
        )
        candidate_labels = _format_observation_labels(
            _as_list(result.get("candidate_break_labels"))
        )
        accepted_labels_for_report = accepted_labels if accepted_for_report else None
        breakpoint_fields = [
            (
                "Candidate breakpoints under H1",
                candidate_locations if candidate_locations else "none",
            ),
        ]
        if any(label is not None for label in candidate_labels) and candidate_locations:
            breakpoint_fields.append(
                ("Candidate breakpoint labels", _labels(candidate_labels))
            )
        breakpoint_fields.append(
            (
                "Accepted breakpoints",
                accepted_for_report
                if accepted_for_report
                else "none (H0 not rejected)"
                if reject is not None and not bool(reject)
                else "none",
            )
        )
        if accepted_labels_for_report and any(
            label is not None for label in accepted_labels_for_report
        ):
            breakpoint_fields.append(
                ("Accepted breakpoint labels", _labels(accepted_labels_for_report))
            )
        report.add_fields("Breakpoint Estimation", breakpoint_fields)
        if accepted_for_report:
            _class_table(
                report,
                result,
                accepted_for_report,
                multiple=True,
                labels=accepted_labels_for_report,
            )
        n_sim = result.get("monte_carlo_replications")
    else:
        if n_breaks is None:
            n_breaks = len(accepted_locations)
        breakpoint_fields = [
            ("Number of breaks", n_breaks),
            (
                "Estimated breakpoints",
                accepted_locations if accepted_locations else "none",
            ),
        ]
        if any(label is not None for label in accepted_labels):
            breakpoint_fields.append(("Breakpoint labels", _labels(accepted_labels)))
        report.add_fields("Breakpoint Estimation", breakpoint_fields)
        _class_table(
            report, result, accepted_locations, multiple=True, labels=accepted_labels
        )
    _add_summary_notes(report, n_sim)
    return report
