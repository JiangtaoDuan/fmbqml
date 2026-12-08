"""Object-oriented interface for single-break QML procedures."""

import logging
from copy import deepcopy
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

import fmbqml._utils as U
from fmbqml._base import _BaseBreakModel, _warn_deprecated
from fmbqml.break_tools import classify_breakpoint_result
from fmbqml.factor_tools import estimate_panel_factor_norm
from fmbqml.single_break.qml_profile import compute_single_break_qml_profile
from fmbqml.statistical_tools import critical_value_lr_hac_m
from fmbqml.statistical_tools.critical_values import (
    _SINGLE_LR_GRID_SIZE,
    _validate_n_jobs,
    select_critical_value,
)

from .results import SingleBreakResults

_logger = logging.getLogger(__name__)


class SingleBreakQML(_BaseBreakModel):
    """
    Detect and estimate a single structural break in an approximate factor model.

    The model holds a validated panel and its configuration. The analysis
    methods :meth:`lr_test` and :meth:`estimate_breakpoint` return independent
    :class:`SingleBreakResults` objects; :meth:`classify_break` classifies the
    breakpoint of such a result. Settings can be read with :meth:`get_params`
    and changed with :meth:`set_params`.

    Parameters
    ----------
    X : ndarray or pandas.DataFrame
        Panel of shape (T, N) with observations in rows. Row labels of a
        DataFrame (for example dates) are used to label breakpoints.
    trim_ratio : float, default=0.30
        Trimming fraction defining the admissible break search range.
        Must satisfy ``0 < trim_ratio < 0.5``.
    max_factors : int, default=10
        Maximum number of factors considered when estimating the factor
        dimension. Must satisfy ``1 <= max_factors <= min(T, N) - 1``.
    factor_criterion : str, default="IC1"
        Bai--Ng criterion for the number of factors, one of
        ``"IC1"``, ``"IC2"``, ``"IC3"``, ``"PC1"``, ``"PC2"``, ``"PC3"``,
        ``"AIC3"`` or ``"BIC3"``. Integer codes 0--7 are accepted for
        backward compatibility.
    """

    _CONFIG_SETTINGS = ("trim_ratio", "max_factors", "factor_criterion")
    _REPR_ORDER = ("max_factors", "factor_criterion", "trim_ratio")
    _RESULTS_CLASS = SingleBreakResults

    def __init__(
        self,
        X: np.ndarray | pd.DataFrame,
        trim_ratio: float = 0.30,
        max_factors: int = 10,
        factor_criterion: str | int = "IC1",
    ) -> None:
        self._initialize(
            X,
            {
                "trim_ratio": trim_ratio,
                "max_factors": max_factors,
                "factor_criterion": factor_criterion,
            },
        )
        _logger.debug(
            "Initialized SingleBreakQML (T=%d, N=%d, trim_ratio=%s, max_factors=%d).",
            self.T,
            self.N,
            self.trim_ratio,
            self.max_factors,
        )

    def _validate_config(self, config: dict[str, Any], T: int, N: int) -> dict:
        trim_ratio = U.validate_trim_ratio(config["trim_ratio"])
        max_factors = U.validate_max_factors(config["max_factors"], T, N)
        criterion = U.get_criterion_name(config["factor_criterion"])
        U.calculate_break_range(T, trim_ratio)
        return {
            "trim_ratio": trim_ratio,
            "max_factors": max_factors,
            "factor_criterion": criterion,
        }

    def _estimate_factors(self, X: np.ndarray, n_factors: int):
        return estimate_panel_factor_norm(X, n_factors)

    @property
    def is_tested(self) -> bool:
        """Deprecated. Whether the latest analysis on this model was an LR test."""
        _warn_deprecated("is_tested", "the result object returned by lr_test()")
        return (
            self._last_result is not None
            and self._last_result.get("test_type") == "lr_test"
        )

    def classify_break(
        self, verbose: bool = False, *, result: SingleBreakResults | None = None
    ) -> SingleBreakResults:
        """Classify the breakpoint of an estimation or test result.

        Users cannot supply an arbitrary breakpoint location. After an LR
        non-rejection, the candidate breakpoint is not treated as an
        accepted breakpoint for classification.

        Parameters
        ----------
        verbose : bool, default=False
            If True, print the breakpoint classification table.
        result : SingleBreakResults or None, default=None
            Result whose breakpoint is classified. It must come from a model
            with the same data dimensions and settings. If None, the latest
            analysis run on this model is used.

        Returns
        -------
        SingleBreakResults
            Updated result object containing the breakpoint classification.

        Raises
        ------
        ValueError
            If no estimated or accepted breakpoint is available.
        """
        verbose = U.validate_boolean(verbose, "verbose")
        result = self._result_for_classification(result)
        breakpoint = result.get("breakpoint")

        if breakpoint is None:
            raise ValueError(
                "No estimated breakpoint is available for classification. "
                "Run estimate_breakpoint() or obtain an accepted LR-test result first."
            )

        breakpoints = [breakpoint]

        min_regime_length = U.compute_min_segment_length(self.T, self.trim_ratio)
        full_sample_factor_number = result.get("estimated_factors", None)

        updated_result, _ = classify_breakpoint_result(
            X=self.X,
            breakpoints=breakpoints,
            result_dict=result,
            max_factors=self.max_factors,
            factor_criterion=self.factor_criterion,
            full_sample_factor_number=full_sample_factor_number,
            T=self.T,
            min_regime_length=min_regime_length,
            full_sample_standardize=False,
            segment_standardize=True,
            verbose=verbose,
        )

        self._store_result(updated_result)
        return SingleBreakResults(deepcopy(updated_result))

    def lr_test(
        self,
        alpha: float = 0.01,
        classify: bool = True,
        n_sim: int = 5000,
        random_state: Any = None,
        n_jobs: int = -1,
    ) -> SingleBreakResults:
        """
        Perform the likelihood ratio (LR) test for a structural break.

        Parameters
        ----------
        alpha : float, default=0.01
            Significance level. Must be one of 0.01, 0.05, or 0.10.
        classify : bool, default=True
            If True and the null of no break is rejected, classify the
            estimated breakpoint.
        n_sim : int, default=5000
            Number of Monte Carlo replications used to compute critical values.
        random_state : int, numpy.random.Generator, numpy.random.SeedSequence, numpy.random.RandomState, or None, default=None
            Seed for the Monte Carlo simulation. NumPy random-state objects are
            converted to an integer seed, which is stored in the result.
        n_jobs : int, default=-1
            Number of parallel Monte Carlo workers; -1 uses all CPUs.

        Returns
        -------
        SingleBreakResults
            Result object providing attribute-based access to the LR test statistics.
            Printing the result displays a concise overview. Call
            ``result.summary()`` for the complete statistical report.
            The LR and QML profiles remain available through result attributes.

        Notes
        -----
        ``breakpoint`` is reported only when the null hypothesis is rejected,
        whereas ``candidate_breakpoint`` is the maximizer of the LR profile
        regardless of the rejection decision.

        Critical values are computed by ``critical_value_lr_hac_m``, which
        estimates the HAC long-run covariance from the factors and simulates
        the single-break Brownian-bridge supremum. The joint multiple-break LR
        test uses a separate partition-based critical-value simulator.

        If validation or any stage of the computation fails, the most recent
        successfully completed result remains available on the model.
        """
        # Validate all user-controlled arguments before doing any work or
        # touching the previously committed result state.
        alpha = U.validate_alpha(alpha)
        classify = U.validate_boolean(classify, "classify")
        n_sim = U.validate_positive_integer(n_sim, "n_sim")
        random_state = U.validate_random_state(random_state)
        n_jobs = _validate_n_jobs(n_jobs)

        start_time = perf_counter()
        _logger.info(
            "Starting single-break LR test (T=%d, N=%d, alpha=%s).",
            self.T,
            self.N,
            alpha,
        )

        T_min, T_max = U.calculate_break_range(self.T, self.trim_ratio)

        nbhat_r, F_hat = self._calculate_factors()

        cv = critical_value_lr_hac_m(
            F_hat,
            self.trim_ratio,
            n_sim=n_sim,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        qml_profile = compute_single_break_qml_profile(
            F_hat=F_hat,
            T=self.T,
            t_min=T_min,
            t_max=T_max,
            n_factors=nbhat_r,
        )

        candidate_breaks = np.arange(T_min, T_max + 1)

        hatSigma0 = F_hat.T @ F_hat / self.T
        logdet0 = U.safe_logdet(hatSigma0)

        lr_profile = self.T * logdet0 - qml_profile
        lr_profile = np.asarray(lr_profile, dtype=float)
        lr_profile[~np.isfinite(lr_profile)] = np.nan

        hatk = int(candidate_breaks[np.nanargmax(lr_profile)])

        lr_stat = float(np.nanmax(lr_profile))

        level = select_critical_value(cv, alpha)

        result_rej = lr_stat > level

        # ``breakpoint`` stores the accepted location only when the LR test
        # rejects the null hypothesis.
        breakpoint = hatk if result_rej else None

        # ``candidate_breakpoint`` stores the LR-profile maximizer under H1,
        # regardless of whether the null hypothesis is rejected.
        candidate_breakpoint = hatk

        break_label = U.map_breakpoint_to_label(breakpoint, self._row_index)
        candidate_break_label = U.map_breakpoint_to_label(
            candidate_breakpoint, self._row_index
        )

        test_results = {
            "test_type": "lr_test",
            "_display_break_labels": U.has_meaningful_row_labels(self._row_index),
            "breakpoint": breakpoint,
            "candidate_breakpoint": candidate_breakpoint,
            "break_label": break_label,
            "candidate_break_label": candidate_break_label,
            "reject_null": result_rej,
            "test_statistic": lr_stat,
            "critical_value": level,
            "significance_level": alpha,
            "estimated_factors": nbhat_r,
            "factor_criterion": self.factor_criterion,
            "search_range": (T_min, T_max),
            "candidate_breaks": candidate_breaks,
            "lr_profile": lr_profile,
            "qml_profile": qml_profile,
            "monte_carlo_replications": n_sim,
            "grid_size": _SINGLE_LR_GRID_SIZE,
            "random_state": random_state,
            "classify": bool(classify),
            "max_factors": self.max_factors,
            "trim_ratio": self.trim_ratio,
            "T": self.T,
            "N": self.N,
        }

        # Classification is part of this analysis transaction.  Work on the
        # local result so a classification failure cannot partially replace
        # the last successful model result.
        if classify and breakpoint is not None:
            min_regime_length = U.compute_min_segment_length(self.T, self.trim_ratio)
            test_results, _ = classify_breakpoint_result(
                X=self.X,
                breakpoints=[breakpoint],
                result_dict=test_results,
                max_factors=self.max_factors,
                factor_criterion=self.factor_criterion,
                full_sample_factor_number=test_results.get("estimated_factors"),
                T=self.T,
                min_regime_length=min_regime_length,
                full_sample_standardize=False,
                segment_standardize=True,
                verbose=False,
            )

        # Commit only after estimation, simulation, and optional classification
        # have all completed successfully.
        test_results["runtime_seconds"] = perf_counter() - start_time
        self._store_result(test_results)
        _logger.info(
            "Completed single-break LR test (LR=%.6g, reject_null=%s, runtime=%.3fs).",
            test_results["test_statistic"],
            test_results["reject_null"],
            test_results["runtime_seconds"],
        )

        return SingleBreakResults(deepcopy(test_results))

    def estimate_breakpoint(self, classify: bool = True) -> SingleBreakResults:
        """
        Estimate the structural breakpoint using the SingleBreakQML criterion.

        Parameters
        ----------
        classify : bool, default=True
            If True, classify the estimated breakpoint.

        Returns
        -------
        SingleBreakResults
            Result object containing the estimated breakpoint, its label when
            available, the estimated number of factors, factor criterion,
            search range, candidate break locations, QML objective profile,
            and optional breakpoint classification results.

        Notes
        -----
        If estimation or optional classification fails, the most recent
        successfully completed result remains available on the model.
        """
        classify = U.validate_boolean(classify, "classify")
        start_time = perf_counter()
        _logger.info(
            "Starting single-break QML estimation (T=%d, N=%d).",
            self.T,
            self.N,
        )

        T_min, T_max = U.calculate_break_range(self.T, self.trim_ratio)

        nbhat_r, F_hat = self._calculate_factors()

        qml_profile = compute_single_break_qml_profile(
            F_hat=F_hat,
            T=self.T,
            t_min=T_min,
            t_max=T_max,
            n_factors=nbhat_r,
        )

        candidate_breaks = np.arange(T_min, T_max + 1)

        breakpoint = int(candidate_breaks[np.argmin(qml_profile)])
        break_label = U.map_breakpoint_to_label(breakpoint, self._row_index)

        estimation_results = {
            "test_type": "estimate_breakpoint",
            "_display_break_labels": U.has_meaningful_row_labels(self._row_index),
            "breakpoint": breakpoint,
            "candidate_breakpoint": breakpoint,
            "break_label": break_label,
            "candidate_break_label": break_label,
            "reject_null": None,
            "test_statistic": None,
            "critical_value": None,
            "significance_level": None,
            "estimated_factors": nbhat_r,
            "factor_criterion": self.factor_criterion,
            "search_range": (T_min, T_max),
            "candidate_breaks": candidate_breaks,
            "qml_profile": qml_profile,
            "max_factors": self.max_factors,
            "trim_ratio": self.trim_ratio,
            "T": self.T,
            "N": self.N,
            "classify": bool(classify),
        }

        if classify and breakpoint is not None:
            min_regime_length = U.compute_min_segment_length(self.T, self.trim_ratio)
            estimation_results, _ = classify_breakpoint_result(
                X=self.X,
                breakpoints=[breakpoint],
                result_dict=estimation_results,
                max_factors=self.max_factors,
                factor_criterion=self.factor_criterion,
                full_sample_factor_number=estimation_results.get("estimated_factors"),
                T=self.T,
                min_regime_length=min_regime_length,
                full_sample_standardize=False,
                segment_standardize=True,
                verbose=False,
            )

        estimation_results["runtime_seconds"] = perf_counter() - start_time
        self._store_result(estimation_results)
        _logger.info(
            "Completed single-break QML estimation (breakpoint=%s, runtime=%.3fs).",
            estimation_results.get("breakpoint"),
            estimation_results["runtime_seconds"],
        )

        return SingleBreakResults(deepcopy(estimation_results))
