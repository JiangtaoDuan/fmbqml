"""Object-oriented interface for multiple-break QML procedures."""

import logging
import warnings
from copy import deepcopy
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

import fmbqml._utils as U
from fmbqml._base import _BaseBreakModel, _warn_deprecated
from fmbqml.break_tools import classify_breakpoint_result
from fmbqml.factor_tools import estimate_panel_factors
from fmbqml.multiple_break.joint_estimation import joint_estimation
from fmbqml.multiple_break.joint_testing import _run_joint_sup_lr
from fmbqml.statistical_tools.critical_values import _validate_n_jobs

from .results import MultiBreakResults

_logger = logging.getLogger(__name__)


class MultiBreakQML(_BaseBreakModel):
    """
    Joint estimation and testing of multiple structural breaks in
    high-dimensional factor models.

    The model holds a validated panel and its configuration. The analysis
    methods :meth:`estimate_breaks_jointly` and :meth:`joint_sup_lr_test`
    return independent :class:`MultiBreakResults` objects;
    :meth:`classify_joint_breaks` classifies the breakpoints of such a result.
    Settings can be read with :meth:`get_params` and changed with
    :meth:`set_params`.

    Parameters
    ----------
    X : ndarray or pandas.DataFrame
        Panel of shape (T, N) with observations in rows. Row labels of a
        DataFrame (for example dates) are used to label breakpoints.
    max_break : int, default=5
        Maximum number of structural breaks allowed. Must satisfy
        ``max_break >= 0``.
    max_factors : int, default=10
        Maximum number of factors considered when estimating the factor
        dimension. Must satisfy ``1 <= max_factors <= min(T, N) - 1``.
    factor_criterion : str, default="IC1"
        Bai--Ng criterion for the number of factors, one of
        ``"IC1"``, ``"IC2"``, ``"IC3"``, ``"PC1"``, ``"PC2"``, ``"PC3"``,
        ``"AIC3"`` or ``"BIC3"``. Integer codes 0--7 are accepted for
        backward compatibility.
    trim_ratio : float, default=0.1
        Minimum regime-length ratio used by joint estimation, joint sup-LR
        testing, and breakpoint classification.
    """

    _CONFIG_SETTINGS = ("max_break", "max_factors", "factor_criterion", "trim_ratio")
    _REPR_ORDER = ("max_break", "max_factors", "factor_criterion", "trim_ratio")
    _RESULTS_CLASS = MultiBreakResults

    def __init__(
        self,
        X: np.ndarray | pd.DataFrame,
        max_break: int = 5,
        max_factors: int = 10,
        factor_criterion: str | int = "IC1",
        trim_ratio: float = 0.1,
    ) -> None:
        self._initialize(
            X,
            {
                "max_break": max_break,
                "max_factors": max_factors,
                "factor_criterion": factor_criterion,
                "trim_ratio": trim_ratio,
            },
        )
        _logger.debug(
            "Initialized MultiBreakQML (T=%d, N=%d, max_break=%d, trim_ratio=%s).",
            self.T,
            self.N,
            self.max_break,
            self.trim_ratio,
        )

    def _validate_config(self, config: dict[str, Any], T: int, N: int) -> dict:
        return {
            "max_break": U.validate_nonnegative_integer(
                config["max_break"], "max_break"
            ),
            "max_factors": U.validate_max_factors(config["max_factors"], T, N),
            "factor_criterion": U.get_criterion_name(config["factor_criterion"]),
            "trim_ratio": U.validate_trim_ratio(config["trim_ratio"]),
        }

    def _estimate_factors(self, X: np.ndarray, n_factors: int):
        return estimate_panel_factors(X, n_factors)

    @property
    def joint_estimated(self) -> bool:
        """Deprecated. Whether the latest analysis was a joint estimation."""
        _warn_deprecated(
            "joint_estimated", "the result object returned by estimate_breaks_jointly()"
        )
        return (
            self._last_result is not None
            and self._last_result.get("test_type") == "mqml_joint"
        )

    @property
    def joint_tested(self) -> bool:
        """Deprecated. Whether the latest analysis was a joint sup-LR test."""
        _warn_deprecated(
            "joint_tested", "the result object returned by joint_sup_lr_test()"
        )
        return (
            self._last_result is not None
            and self._last_result.get("test_type") == "joint_sup_lr"
        )

    def _classify_breakpoints(
        self,
        breakpoints: list[int],
        result_dict: dict[str, Any],
        trim_ratio: float | None = None,
        min_regime_length: int | None = None,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """
        Shared breakpoint classification logic for joint-estimation results.
        """
        updated_result, _ = classify_breakpoint_result(
            X=self.X,
            breakpoints=breakpoints,
            result_dict=result_dict,
            max_factors=self.max_factors,
            factor_criterion=self.factor_criterion,
            full_sample_factor_number=result_dict.get("estimated_factors"),
            T=self.T,
            trim_ratio=trim_ratio,
            min_regime_length=min_regime_length,
            full_sample_standardize=False,
            segment_standardize=True,
            verbose=verbose,
        )

        return updated_result.copy()

    def classify_joint_breaks(
        self, verbose: bool = False, *, result: MultiBreakResults | None = None
    ) -> MultiBreakResults:
        """Classify the breakpoints of a joint estimation or test result.

        Parameters
        ----------
        verbose : bool, default=False
            If True, print the breakpoint classification table.
        result : MultiBreakResults or None, default=None
            Result whose breakpoints are classified. It must come from a model
            with the same data dimensions and settings. If None, the latest
            analysis run on this model is used. For a joint sup-LR test, only
            breakpoints accepted by the test are classified.

        Returns
        -------
        MultiBreakResults
            Copy of the result with breakpoint classifications added.

        Raises
        ------
        ValueError
            If no analysis has been run or the result contains no reported
            breakpoints.
        """
        verbose = U.validate_boolean(verbose, "verbose")
        result = self._result_for_classification(result)

        breakpoints = result.get("breakpoints", [])
        if not breakpoints:
            raise ValueError(
                "No estimated breakpoints are available for classification."
            )

        updated_result = self._classify_breakpoints(
            breakpoints=breakpoints,
            result_dict=result,
            trim_ratio=self.trim_ratio,
            min_regime_length=None,
            verbose=verbose,
        )

        self._store_result(updated_result)
        return MultiBreakResults(deepcopy(updated_result))

    def joint_sup_lr_test(
        self,
        n_breaks: int,
        alpha: float = 0.01,
        n_sim: int = 2000,
        random_state: Any = None,
        classify: bool = True,
        n_jobs: int = -1,
    ) -> MultiBreakResults:
        """Test no structural change against exactly ``n_breaks`` changes.

        This implements the joint sup-LR statistic for covariance changes. The
        observed partition is optimized on the sample grid, while the limiting
        Brownian-bridge supremum is approximated internally.

        Parameters
        ----------
        n_breaks : int
            Prespecified number of changes under the alternative.
        alpha : {0.10, 0.05, 0.01}, default=0.01
            Significance level.
        n_sim : int, default=2000
            Number of Brownian-bridge Monte Carlo replications.
        random_state : int, numpy.random.Generator, numpy.random.SeedSequence, numpy.random.RandomState, or None, default=None
            Seed for the critical-value simulation. NumPy random-state objects
            are converted to an integer seed, which is stored in the result.
        classify : bool, default=True
            If True, classify the estimated breakpoints only when the test
            rejects the null hypothesis of no structural break.
        n_jobs : int, default=-1
            Number of parallel Monte Carlo workers; -1 uses all CPUs.

        Returns
        -------
        MultiBreakResults
            Result object containing the joint LR statistic, candidate
            breakpoints, simulated critical value, rejection decision,
            factor metadata, and optional breakpoint classifications.

        Notes
        -----
        The critical-value distribution is simulated for the specified
        ``n_breaks`` using the joint partition-based routine
        ``joint_sup_lr_cv``. It is not obtained from the single-break helper
        ``critical_value_lr_hac_m``. When ``n_breaks=1``, the limiting
        statistic reduces to the single-break form, subject to differences in
        simulation grids and other numerical conventions.

        If validation or any stage of the computation fails, the most recent
        successfully completed joint LR result remains available on the model.
        Each observed regime must contain at least as many observations as
        estimated factors as well as satisfy the trimming requirement.
        """
        start_time = perf_counter()
        _logger.info(
            "Starting joint sup-LR test (T=%d, N=%d, n_breaks=%s, alpha=%s).",
            self.T,
            self.N,
            n_breaks,
            alpha,
        )

        # Validate every public argument before factor estimation or any
        # change to the previously committed result state.
        n_breaks = U.validate_positive_integer(n_breaks, "n_breaks")
        classify = U.validate_boolean(classify, "classify")
        n_sim = U.validate_positive_integer(n_sim, "n_sim")
        random_state = U.validate_random_state(random_state)
        n_jobs = _validate_n_jobs(n_jobs)
        if n_breaks > self.max_break:
            raise ValueError(
                f"n_breaks must be <= max_break={self.max_break}. "
                f"Got n_breaks={n_breaks}."
            )
        alpha = U.validate_alpha(alpha)

        factors = self.get_factor_estimates(recalculate=False)
        result = _run_joint_sup_lr(
            F_hat=factors["F_hat"],
            n_breaks=n_breaks,
            trim_ratio=self.trim_ratio,
            alpha=alpha,
            n_sim=n_sim,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        result.update(
            {
                "_display_break_labels": U.has_meaningful_row_labels(self._row_index),
                "estimated_factors": factors["estimated_factors"],
                "factor_criterion": self.factor_criterion,
                "max_break": self.max_break,
                "max_factors": self.max_factors,
                "T": self.T,
                "N": self.N,
                "classify": bool(classify),
                "monte_carlo_replications": n_sim,
            }
        )
        # Preserve the partition selected under H1 separately from the
        # breakpoints accepted after the joint sup-LR test.
        raw_candidate_breakpoints = result.get("breakpoints", [])
        if raw_candidate_breakpoints is None:
            raw_candidate_breakpoints = []
        else:
            raw_candidate_breakpoints = (
                np.asarray(raw_candidate_breakpoints, dtype=object).reshape(-1).tolist()
            )
            if (
                len(raw_candidate_breakpoints) == 1
                and str(raw_candidate_breakpoints[0]).lower() == "no breakpoint"
            ):
                raw_candidate_breakpoints = []
        candidate_breakpoints = [int(value) for value in raw_candidate_breakpoints]
        candidate_break_labels = U.map_breakpoints_to_labels(
            candidate_breakpoints, self._row_index
        )
        reject_null = bool(result.get("reject_null", False))
        accepted_breakpoints = candidate_breakpoints if reject_null else []
        accepted_break_labels = candidate_break_labels if reject_null else []

        result["candidate_breakpoints"] = candidate_breakpoints
        result["candidate_break_labels"] = candidate_break_labels
        result["breakpoints"] = accepted_breakpoints
        result["break_labels"] = accepted_break_labels

        if classify and reject_null and accepted_breakpoints:
            result = self._classify_breakpoints(
                breakpoints=accepted_breakpoints,
                result_dict=result,
                trim_ratio=self.trim_ratio,
                min_regime_length=None,
                verbose=False,
            )

        result["runtime_seconds"] = perf_counter() - start_time

        self._store_result(result)
        _logger.info(
            "Completed joint sup-LR test (LR=%.6g, reject_null=%s, runtime=%.3fs).",
            result.get("test_statistic", float("nan")),
            result.get("reject_null"),
            result["runtime_seconds"],
        )

        return MultiBreakResults(deepcopy(result))

    def estimate_breaks_jointly(
        self, min_break: int = 0, classify: bool = True
    ) -> MultiBreakResults:
        """
        Jointly estimate structural breakpoints via global QML optimization.

        Parameters
        ----------
        min_break : int, default=0
            Minimum number of breaks allowed.
        classify : bool, default=True
            If True, classify the detected breakpoints into structural
            breakpoint types after joint estimation.
        Returns
        -------
        MultiBreakResults
            Joint-estimation result, including detected breakpoints, the
            selected number of breaks, and the information criterion path.

        Notes
        -----
        If optimization or optional classification fails, the most recent
        successfully completed joint-estimation result remains available.
        Each regime must satisfy the trimming requirement and contain at least
        as many observations as estimated factors. If the configured maximum
        is infeasible, the search is restricted and a warning is issued.
        """
        classify = U.validate_boolean(classify, "classify")
        start_time = perf_counter()
        _logger.info(
            "Starting joint multiple-break estimation (T=%d, N=%d, max_break=%d, min_break=%s).",
            self.T,
            self.N,
            self.max_break,
            min_break,
        )

        min_break = U.validate_nonnegative_integer(min_break, "min_break")

        if min_break > self.max_break:
            raise ValueError(
                f"min_break must be <= max_break. Got min_break={min_break}, "
                f"max_break={self.max_break}."
            )

        min_segment_length = U.compute_min_segment_length(self.T, self.trim_ratio)

        # With m breaks there are m + 1 regimes. Each regime must contain
        # at least h observations, so (m + 1) * h <= T.
        max_feasible_breaks = max(0, self.T // min_segment_length - 1)

        if min_break > max_feasible_breaks:
            raise ValueError(
                f"min_break={min_break} is infeasible under the current "
                f"minimum segment length={min_segment_length}. "
                f"At most {max_feasible_breaks} breaks can be accommodated "
                f"when T={self.T} and trim_ratio={self.trim_ratio}."
            )

        effective_max_break = min(self.max_break, max_feasible_breaks)

        if self.max_break > max_feasible_breaks:
            warnings.warn(
                f"max_break={self.max_break} exceeds the feasible upper "
                f"bound under the current minimum segment length "
                f"{min_segment_length}. "
                f"The search is restricted to at most "
                f"{effective_max_break} breaks.",
                RuntimeWarning,
                stacklevel=2,
            )

        breakpoints, break_number, ic_path = joint_estimation(
            self.X,
            min_segment_length,
            self.max_factors,
            effective_max_break,
            min_break,
            self.factor_criterion,
        )

        if breakpoints is None:
            breakpoints = []
        else:
            flat_breaks = np.asarray(breakpoints).flatten()

            if len(flat_breaks) == 0 or (
                len(flat_breaks) == 1 and str(flat_breaks[0]) == "no breakpoint"
            ):
                breakpoints = []
            else:
                breakpoints = sorted({int(b) for b in flat_breaks})

        break_number = len(breakpoints)

        break_labels = U.map_breakpoints_to_labels(breakpoints, self._row_index)
        estimated_factors = None
        if ic_path:
            for row in ic_path:
                if int(row.get("m", -1)) == break_number:
                    estimated_factors = row.get("n_factors")
                    break
            if estimated_factors is None:
                estimated_factors = ic_path[0].get("n_factors")

        joint_results = {
            "test_type": "mqml_joint",
            "_display_break_labels": U.has_meaningful_row_labels(self._row_index),
            "breakpoints": breakpoints,
            "n_breaks": break_number,
            "max_break": self.max_break,
            "min_break": min_break,
            "factor_criterion": self.factor_criterion,
            "max_factors": self.max_factors,
            "estimated_factors": estimated_factors,
            "trim_ratio": self.trim_ratio,
            "min_segment_length": min_segment_length,
            "T": self.T,
            "N": self.N,
            "ic_path": ic_path,
            "classify": bool(classify),
        }

        if break_labels:
            joint_results["break_labels"] = break_labels

        if classify and len(breakpoints) > 0:
            # Classify the in-progress result before it is stored on the model.
            joint_results = self._classify_breakpoints(
                breakpoints=breakpoints,
                result_dict=joint_results,
                trim_ratio=self.trim_ratio,
                min_regime_length=None,
                verbose=False,
            )

        joint_results["runtime_seconds"] = perf_counter() - start_time

        # Commit the new estimation only after optimization and optional
        # classification have both completed successfully.
        self._store_result(joint_results)
        _logger.info(
            "Completed joint multiple-break estimation "
            "(n_breaks=%d, breakpoints=%s, runtime=%.3fs).",
            joint_results["n_breaks"],
            joint_results["breakpoints"],
            joint_results["runtime_seconds"],
        )

        return MultiBreakResults(deepcopy(joint_results))
