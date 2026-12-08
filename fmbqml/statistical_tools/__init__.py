"""Statistical tools shared by single- and multiple-break procedures."""

from fmbqml._utils.safe_logdet import safe_logdet

from .brownian import simulate_brownian_motion
from .critical_values import (
    critical_value_lr_hac_m,
    factor_long_run_covariance,
    joint_sup_lr_cv,
    orient_factors,
)
from .hac import hac_newey_west_94

__all__ = [
    "critical_value_lr_hac_m",
    "factor_long_run_covariance",
    "hac_newey_west_94",
    "joint_sup_lr_cv",
    "orient_factors",
    "safe_logdet",
    "simulate_brownian_motion",
]
