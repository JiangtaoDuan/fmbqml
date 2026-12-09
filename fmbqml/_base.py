"""Shared base classes for the single- and multiple-break interfaces.

The public classes :class:`fmbqml.SingleBreakQML` and
:class:`fmbqml.MultiBreakQML` follow a model/result design similar to
``statsmodels``: a model object holds the panel and its configuration, and
each analysis method returns an independent result object. The code that both
interfaces share lives here.
"""

import logging
import warnings
from copy import deepcopy
from typing import Any, ClassVar

import numpy as np
import pandas as pd

import fmbqml._utils as U
from fmbqml._utils.formatting import (
    _DisplayDict,
    _FactorEstimatesDict,
    _format_observation_labels,
    _ResultDict,
)
from fmbqml._utils.result_formatting import _ResultFrame
from fmbqml.factor_tools import bai_ng_factor_count

_logger = logging.getLogger("fmbqml")


def _warn_deprecated(old: str, new: str, stacklevel: int = 3) -> None:
    """Issue a uniform deprecation warning for a renamed public name."""
    warnings.warn(
        f"{old} is deprecated and will be removed in a future release; "
        f"use {new} instead.",
        FutureWarning,
        stacklevel=stacklevel,
    )


class _BaseBreakModel:
    """Common data handling, configuration and factor estimation.

    Subclasses define ``_CONFIG_SETTINGS`` (the ordered configuration names),
    ``_RESULTS_CLASS``, :meth:`_validate_config` and :meth:`_estimate_factors`.
    """

    _CONFIG_SETTINGS: ClassVar[tuple[str, ...]] = ()
    _RESULTS_CLASS: ClassVar[type] = object
    CRITERION_NAMES = U.CRITERION_NAMES

    # ------------------------------------------------------------------
    # Attribute protection
    # ------------------------------------------------------------------
    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_X" and "_X" in self.__dict__:
            raise AttributeError(
                "Internal panel data cannot be replaced directly; use set_data()."
            )
        if name in self._CONFIG_SETTINGS and name in self.__dict__:
            self.set_params(**{name: value})
            return
        if name in ("T", "N") and name in self.__dict__:
            raise AttributeError(f"{name} is read-only; use set_data() instead.")
        super().__setattr__(name, value)

    # ------------------------------------------------------------------
    # Hooks implemented by subclasses
    # ------------------------------------------------------------------
    def _validate_config(self, config: dict[str, Any], T: int, N: int) -> dict:
        """Return a validated and normalized copy of a complete configuration."""
        raise NotImplementedError

    def _estimate_factors(self, X: np.ndarray, n_factors: int):
        """Return ``(F_hat, L_hat, VNT)`` for ``n_factors`` factors."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Construction and data
    # ------------------------------------------------------------------
    def _initialize(self, X: np.ndarray | pd.DataFrame, config: dict) -> None:
        """Validate the panel and configuration, then set the initial state."""
        array, original, row_index, columns, is_dataframe = U.prepare_multi_input_data(
            X
        )
        T, N = array.shape
        config = self._validate_config(config, T, N)

        self._set_input_array(array)
        self._original_data = original
        self._row_index = row_index
        self._columns = columns
        self._is_dataframe = is_dataframe
        self.T, self.N = T, N
        for name in self._CONFIG_SETTINGS:
            object.__setattr__(self, name, config[name])
        self._reset_state()

    @property
    def X(self) -> np.ndarray:
        """Read-only view of the panel used in estimation."""
        view = self._X.view()
        view.setflags(write=False)
        return view

    def _set_input_array(self, array: np.ndarray) -> None:
        """Store a private, independent, non-writeable panel array."""
        values = np.ascontiguousarray(array, dtype=float)
        # Immutable bytes backing prevents re-enabling WRITEABLE through _X.
        frozen = np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(
            values.shape
        )
        object.__setattr__(self, "_X", frozen)

    def get_data(self) -> np.ndarray | pd.DataFrame:
        """Return a copy of the input data in its original format.

        Returns
        -------
        ndarray or pandas.DataFrame
            Copy of the panel supplied by the user.
        """
        return self._original_data.copy()

    def set_data(self, new_data: np.ndarray | pd.DataFrame):
        """Replace the panel data and clear all cached results.

        Result objects returned earlier remain unchanged.

        Parameters
        ----------
        new_data : ndarray or pandas.DataFrame
            New panel with observations in rows and variables in columns.

        Returns
        -------
        self
            The updated instance, enabling method chaining.

        Raises
        ------
        TypeError
            If ``new_data`` cannot be converted to a real-valued numeric array.
        ValueError
            If the new panel contains invalid values, has an invalid shape,
            lacks time variation, or is incompatible with the current settings.
        """
        array, original, row_index, columns, is_dataframe = U.prepare_multi_input_data(
            new_data
        )
        new_T, new_N = array.shape
        config = self._validate_config(self._current_config(), new_T, new_N)

        self._set_input_array(array)
        self._original_data = original
        self._row_index = row_index
        self._columns = columns
        self._is_dataframe = is_dataframe
        object.__setattr__(self, "T", new_T)
        object.__setattr__(self, "N", new_N)
        for name in self._CONFIG_SETTINGS:
            object.__setattr__(self, name, config[name])
        self._reset_state()
        _logger.info(
            "Updated %s input data (T=%d, N=%d); cleared cached state.",
            type(self).__name__,
            self.T,
            self.N,
        )
        return self

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    def _current_config(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self._CONFIG_SETTINGS}

    def get_params(self) -> dict[str, Any]:
        """Return a new dictionary with the current model configuration.

        These are user-chosen settings, not estimated quantities; estimates
        are available from the result objects and from
        :meth:`get_factor_estimates`.
        """
        return _DisplayDict(self._current_config())

    def set_params(self, **params: Any):
        """Update configuration settings and clear all cached results.

        Only the supplied settings change; a value of ``None`` keeps the
        current setting. Result objects returned earlier remain unchanged.
        Settings may also be changed by attribute assignment, for example
        ``model.trim_ratio = 0.2``, which is validated in the same way.

        Parameters
        ----------
        **params
            Any of the configuration names listed by :meth:`get_params`.

        Returns
        -------
        self
            The updated instance, enabling method chaining.

        Raises
        ------
        TypeError
            If an unknown setting name is supplied.
        ValueError
            If a supplied value is invalid for the current panel.
        """
        unknown = sorted(set(params) - set(self._CONFIG_SETTINGS))
        if unknown:
            raise TypeError(
                f"Unknown setting(s) for {type(self).__name__}: {unknown}. "
                f"Valid settings are {list(self._CONFIG_SETTINGS)}."
            )
        config = self._current_config()
        config.update({k: v for k, v in params.items() if v is not None})
        config = self._validate_config(config, self.T, self.N)
        for name in self._CONFIG_SETTINGS:
            object.__setattr__(self, name, config[name])
        self._reset_state()
        _logger.info(
            "Updated %s settings (%s); cleared cached state.",
            type(self).__name__,
            ", ".join(f"{k}={v!r}" for k, v in config.items()),
        )
        return self

    def get_parameters(self) -> dict[str, Any]:
        """Deprecated alias of :meth:`get_params`."""
        _warn_deprecated("get_parameters()", "get_params()")
        return self.get_params()

    def set_parameters(self, **params: Any):
        """Deprecated alias of :meth:`set_params`."""
        _warn_deprecated("set_parameters()", "set_params()")
        return self.set_params(**params)

    @property
    def _criterion_index(self) -> int:
        return U.normalize_factor_criterion(self.factor_criterion)

    def __repr__(self) -> str:
        """Return a one-line representation of the model configuration."""
        fields = [f"T={self.T}", f"N={self.N}"]
        for name in self._REPR_ORDER:
            fields.append(f"{name}={getattr(self, name)!r}")
        opening = f"{type(self).__name__}("
        text = opening + ", ".join(fields) + ")"
        if len(text) <= 80:
            return text
        # Wrap long representations so they fit an 80-column terminal.
        indent = " " * len(opening)
        lines, current = [], opening
        for i, field in enumerate(fields):
            piece = field + (")" if i == len(fields) - 1 else ",")
            at_line_start = current in (opening, indent)
            if not at_line_start and len(current) + 1 + len(piece) > 80:
                lines.append(current)
                current, at_line_start = indent, True
            current += piece if at_line_start else " " + piece
        lines.append(current)
        return "\n".join(lines)

    __str__ = __repr__

    # ------------------------------------------------------------------
    # Factor estimation and cached state
    # ------------------------------------------------------------------
    def _reset_state(self) -> None:
        self._F_hat = None
        self._L_hat = None
        self._VNT = None
        self._n_factors = None
        self._last_result = None

    def _estimate_factor_count(self) -> int:
        """Number of factors selected by the configured Bai--Ng criterion."""
        result = bai_ng_factor_count(self.X, self.max_factors)
        return int(result["khat"][self._criterion_index])

    def _calculate_factors(self, *, recalculate: bool = False):
        """Return cached factors or estimate them when needed."""
        if not recalculate and self._F_hat is not None:
            return self._n_factors, self._F_hat

        # Update the cache only after the complete estimation has succeeded.
        n_factors = self._estimate_factor_count()
        if n_factors <= 0:
            raise ValueError(
                "Estimated number of factors is zero. "
                f"{type(self).__name__} requires at least one factor."
            )
        F_hat, L_hat, VNT = self._estimate_factors(self.X, n_factors)

        self._n_factors = n_factors
        self._F_hat = F_hat
        self._L_hat = L_hat
        self._VNT = VNT
        return n_factors, F_hat

    def get_factor_estimates(self, recalculate: bool = False) -> dict[str, Any]:
        """Return the estimated full-sample factors and loadings.

        Parameters
        ----------
        recalculate : bool, default=False
            If True, re-estimate the factors even if cached values exist.

        Returns
        -------
        dict
            Dictionary with entries

            - ``F_hat`` : estimated factor matrix of shape (T, r)
            - ``L_hat`` : estimated loading matrix of shape (N, r)
            - ``VNT`` : (r, r) diagonal matrix of leading eigenvalues
            - ``estimated_factors`` : number of factors r
            - ``factor_criterion`` : Bai--Ng criterion used to select r

            All arrays are independent copies.

        Notes
        -----
        For ``SingleBreakQML``, ``F_hat.T @ F_hat / T`` is the identity
        matrix up to numerical precision. ``MultiBreakQML`` uses a different
        principal-component scaling: when ``T < N``, its estimated factors
        have the same normalization; when ``T >= N``, its loadings are
        normalized instead, so ``F_hat.T @ F_hat / T`` is not generally the
        identity matrix.

        The multiple-break joint LR test normalizes the estimated factors
        internally. Joint breakpoint estimation constructs its own normalized
        factors from the panel, separately from this cached estimate. Neither
        procedure changes the factors returned here.
        """
        recalculate = U.validate_boolean(recalculate, "recalculate")
        self._calculate_factors(recalculate=recalculate)
        return _FactorEstimatesDict(
            {
                "F_hat": self._F_hat.copy(),
                "L_hat": self._L_hat.copy(),
                "VNT": self._VNT.copy() if hasattr(self._VNT, "copy") else self._VNT,
                "estimated_factors": self._n_factors,
                "factor_criterion": self.factor_criterion,
            }
        )

    @property
    def factors(self) -> np.ndarray:
        """Estimated full-sample factor matrix of shape (T, r).

        Computed on first access and cached; a copy is returned.

        ``SingleBreakQML`` uses factor normalization. For ``MultiBreakQML``,
        the factors are normalized when ``T < N`` but are not generally
        normalized when ``T >= N``. The joint LR test normalizes factors
        internally, while joint breakpoint estimation constructs separate
        normalized factors. See :meth:`get_factor_estimates` for details.
        """
        return self.get_factor_estimates()["F_hat"]

    @property
    def factor_loadings(self) -> np.ndarray:
        """Estimated full-sample loading matrix of shape (N, r).

        Computed on first access and cached; a copy is returned.
        """
        return self.get_factor_estimates()["L_hat"]

    @property
    def factors_(self) -> np.ndarray:
        """Deprecated alias of :attr:`factors`."""
        _warn_deprecated("factors_", "factors")
        return self.factors

    @property
    def factor_loadings_(self) -> np.ndarray:
        """Deprecated alias of :attr:`factor_loadings`."""
        _warn_deprecated("factor_loadings_", "factor_loadings")
        return self.factor_loadings

    # ------------------------------------------------------------------
    # Result handling
    # ------------------------------------------------------------------
    def _store_result(self, result: dict[str, Any]) -> None:
        """Keep the most recent successful result for later classification."""
        self._last_result = result

    def _result_for_classification(self, result) -> dict[str, Any]:
        """Return the result dictionary that a classification call refers to.

        ``result=None`` selects the latest analysis run on this model.
        Otherwise ``result`` must be a result object produced by a model with
        the same panel dimensions and settings.
        """
        if result is None:
            if self._last_result is None:
                raise ValueError(
                    "No analysis result is available. Run an estimation or "
                    "test method first, or pass its result via result=."
                )
            return deepcopy(self._last_result)

        if not isinstance(result, self._RESULTS_CLASS):
            raise TypeError(
                f"result must be a {self._RESULTS_CLASS.__name__} object; "
                f"got {type(result).__name__}."
            )
        stored = result._results
        mismatched = [
            name
            for name, current in (
                ("T", self.T),
                ("N", self.N),
                ("trim_ratio", self.trim_ratio),
                ("max_factors", self.max_factors),
            )
            if stored.get(name) is not None and stored.get(name) != current
        ]
        stored_criterion = stored.get("factor_criterion")
        if (
            stored_criterion is not None
            and U.normalize_factor_criterion(stored_criterion) != self._criterion_index
        ):
            mismatched.append("factor_criterion")
        if mismatched:
            raise ValueError(
                "The supplied result was produced with different data dimensions "
                f"or settings ({', '.join(mismatched)}) than this model."
            )
        return deepcopy(stored)


class _BaseBreakResults:
    """Common storage, accessors and export methods for result objects.

    A result object is an immutable snapshot of one analysis. All accessors
    return independent copies.
    """

    _PUBLIC_FIELDS: ClassVar[tuple[str, ...]] = ()
    _LABEL_FIELDS: ClassVar[tuple[str, ...]] = (
        "break_label",
        "candidate_break_label",
        "break_labels",
        "candidate_break_labels",
    )

    def __init__(self, results: dict[str, Any]) -> None:
        if not isinstance(results, dict):
            raise TypeError("results must be a dictionary of computed statistics.")
        self._results: dict[str, Any] = deepcopy(results)

    def _get(self, key: str, default: Any = None) -> Any:
        """Internal lookup for display methods; not a public mapping API."""
        return self._results.get(key, default)

    # ------------------------------------------------------------------
    # Test and configuration information
    # ------------------------------------------------------------------
    @property
    def test_type(self) -> str | None:
        """Name of the procedure that produced this result."""
        return self._get("test_type")

    @property
    def test_statistic(self) -> float | None:
        """Test statistic, when the procedure is a test."""
        return self._get("test_statistic")

    @property
    def critical_value(self) -> float | None:
        """Simulated critical value at the chosen significance level."""
        return self._get("critical_value")

    @property
    def reject_null(self) -> bool | None:
        """Whether the null hypothesis of no break is rejected."""
        return self._get("reject_null")

    @property
    def significance_level(self) -> float | None:
        """Significance level of the test."""
        return self._get("significance_level")

    @property
    def estimated_factors(self) -> int | None:
        """Number of full-sample factors selected by the Bai--Ng criterion."""
        return self._get("estimated_factors")

    @property
    def factor_criterion(self) -> str | None:
        """Name of the Bai--Ng criterion used to select the number of factors."""
        value = self._get("factor_criterion")
        if value is None:
            return None
        return U.CRITERION_NAMES[U.normalize_factor_criterion(value)]

    @property
    def max_factors(self) -> int | None:
        """Maximum number of factors considered."""
        return self._get("max_factors")

    @property
    def trim_ratio(self) -> float | None:
        """Trimming ratio used for the break search."""
        return self._get("trim_ratio")

    @property
    def runtime_seconds(self) -> float | None:
        """Wall-clock time of the analysis in seconds."""
        return self._get("runtime_seconds")

    @property
    def T(self) -> int | None:
        """Number of time periods in the panel."""
        return self._get("T")

    @property
    def N(self) -> int | None:
        """Number of cross-sectional units in the panel."""
        return self._get("N")

    @property
    def random_state(self) -> int | None:
        """Integer seed used for the critical-value simulation, if any."""
        return deepcopy(self._get("random_state"))

    @property
    def monte_carlo_replications(self) -> int | None:
        """Number of Monte Carlo replications for the critical value, if any."""
        return deepcopy(self._get("monte_carlo_replications"))

    @property
    def grid_size(self) -> int | None:
        """Grid size used in the critical-value simulation, if any."""
        return deepcopy(self._get("grid_size"))

    # ------------------------------------------------------------------
    # Classification and regimes
    # ------------------------------------------------------------------
    @property
    def break_types(self) -> list[str] | None:
        """Classification label of each reported breakpoint, when available."""
        return deepcopy(self._get("break_types"))

    @property
    def classification_criteria(self) -> list[dict] | None:
        """Factor counts used to classify each breakpoint.

        One dictionary per classified breakpoint with the entries
        ``breakpoint``, ``break_type``, ``factors_before`` (r(j)),
        ``factors_after`` (r(j+1)) and ``factors_combined`` (r(j,j+1)).
        """
        records = self._get("classification_criteria")
        if records is None:
            return None
        cleaned = []
        for record in records:
            record = record if isinstance(record, dict) else {}
            cleaned.append(
                {
                    "breakpoint": record.get("break_index"),
                    "break_type": record.get("type"),
                    "factors_before": record.get("r_j"),
                    "factors_after": record.get("r_j1"),
                    "factors_combined": record.get("r_j_j1"),
                }
            )
        return deepcopy(cleaned)

    @property
    def regime_boundaries(self) -> list[int] | None:
        """Regime boundaries ``[0, k_1, ..., k_m, T]`` used in classification."""
        return deepcopy(self._get("regime_boundaries"))

    @property
    def regime_factors(self) -> list[int] | None:
        """Number of factors estimated within each regime, when classified."""
        return deepcopy(self._get("regime_factors"))

    @property
    def n_regimes(self) -> int | None:
        """Number of regimes implied by the reported breakpoints, when classified."""
        return self._get("n_regimes")

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def _reported_breakpoints(self) -> list[int]:
        raise NotImplementedError

    def _reported_break_labels(self) -> list[Any]:
        raise NotImplementedError

    def to_dict(self, include_diagnostics: bool = False) -> dict[str, Any]:
        """Return the result as a new dictionary.

        Parameters
        ----------
        include_diagnostics : bool, default=False
            If False, return the documented result fields only. Their keys are
            the attribute names of this object and their values equal the
            corresponding attributes; fields that do not apply to this
            analysis (value ``None``) and labels hidden in the result display
            are left out. If True, append stored non-private diagnostics
            without changing the documented fields. The original classification
            records are included under ``classification_records``. These
            internal details are intended for debugging and reproducibility
            checks, rather than routine reporting.

        Returns
        -------
        dict
            Independent copy of the requested fields. Printing either
            dictionary shows compact representations of arrays and data
            frames; their stored values remain complete.
        """
        include_diagnostics = U.validate_boolean(
            include_diagnostics, "include_diagnostics"
        )
        out = _ResultDict()
        for name in self._PUBLIC_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            if name in self._LABEL_FIELDS:
                values = value if isinstance(value, list) else [value]
                if not self._get("_display_break_labels", True) or all(
                    item is None for item in values
                ):
                    continue
            out[name] = value
        if include_diagnostics:
            for key, value in self._results.items():
                if key.startswith("_"):
                    continue
                diagnostic_key = (
                    "classification_records"
                    if key == "classification_criteria"
                    else key
                )
                if diagnostic_key in out:
                    continue
                if out._diagnostics_start is None:
                    out._diagnostics_start = diagnostic_key
                out[diagnostic_key] = deepcopy(value)
        return out

    def to_frame(self) -> pd.DataFrame:
        """Return the reported breakpoints as a tidy data frame.

        Each row is one reported breakpoint, with its position, its original
        observation label (``None`` for array input), its classified type and
        the numbers of factors in the regimes before and after it and in the
        combined adjacent regimes, when the break has been classified. The
        frame is empty if no breakpoint is reported, for example after a
        non-rejected test. Terminal and notebook displays hide the index and
        omit labels when none are meaningful. All columns and the index remain
        accessible in the data frame. Copies and row slices retain this display
        behavior.
        """
        breaks = self._reported_breakpoints()
        labels = self._reported_break_labels()
        if labels is None or len(labels) != len(breaks):
            labels = [None] * len(breaks)
        types = self._get("break_types") or []
        regime_factors = self._get("regime_factors") or []
        classified = (
            len(types) == len(breaks) and len(regime_factors) == len(breaks) + 1
        )
        combined_by_breakpoint = {
            int(record["breakpoint"]): record["factors_combined"]
            for record in (self.classification_criteria or [])
            if record.get("breakpoint") is not None
        }

        rows = []
        for j, (k, label) in enumerate(zip(breaks, labels)):
            rows.append(
                {
                    "break": j + 1,
                    "breakpoint": int(k),
                    "label": label,
                    "break_type": types[j] if classified else None,
                    "factors_before": regime_factors[j] if classified else None,
                    "factors_after": regime_factors[j + 1] if classified else None,
                    "factors_combined": combined_by_breakpoint.get(int(k))
                    if classified
                    else None,
                }
            )
        columns = [
            "break",
            "breakpoint",
            "label",
            "break_type",
            "factors_before",
            "factors_after",
            "factors_combined",
        ]
        frame = _ResultFrame(rows, columns=columns)
        frame._show_labels = self._get("_display_break_labels", True) and any(
            label is not None for label in _format_observation_labels(labels)
        )
        return frame

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    def _compact_text(self) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        """Display a concise overview; call ``summary()`` for full details."""
        return self._compact_text()

    def __repr__(self) -> str:
        """Use the concise overview in interactive Python sessions as well."""
        return self._compact_text()

    def _summary_input(self, include_labels: bool) -> dict[str, Any]:
        result = self._results.copy()
        if not include_labels or not self._get("_display_break_labels", True):
            for key in (
                "break_label",
                "candidate_break_label",
                "break_labels",
                "candidate_break_labels",
            ):
                result.pop(key, None)
        return result
