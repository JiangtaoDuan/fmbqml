"""Multiple-break estimation and joint LR testing with fmbqml.

Demonstrates:
- Joint estimation of the number and locations of breakpoints
- Information-criterion (IC) path inspection
- Joint sup-LR testing

Related paper section: Section 5.1.
"""

# Standalone example for multiple-break analysis.
# Requires fmbqml and numpy.
# Run: python examples/multiple_break.py

from pathlib import Path

import numpy as np

from fmbqml import MultiBreakQML
from fmbqml.datasets import (
    sim_mixed,
    sim_rotational,
    sim_singular_indep,
)

FIGURE_DIR = Path(__file__).resolve().parent / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 72)
print("Multiple-break estimation and joint LR testing with fmbqml")
print("=" * 72)

# 5.1. Generate the multiple-break panel
print("\n[1/5] Generating the multiple-break panel...")

rng=np.random.RandomState(42)
X, breakpoints= sim_singular_indep(
    n_samples=600, n_features=100, n_factors=3,
    tau=[0.25, 0.50, 0.75], rho=0.7,
    random_state=rng,
)
print(f"True breakpoints: {breakpoints} (number of breaks: {len(breakpoints)})")

# 5.1. Jointly estimate the number and locations of breakpoints
print("\n[2/5] Jointly estimating the number and locations of breakpoints...")

multi_model = MultiBreakQML(
    X,
    max_break=5,
    max_factors=15,
    factor_criterion="IC1",
    trim_ratio=0.10,
)

# Display the model configuration used for joint estimation and testing.
print("Model parameters:")
print(multi_model.get_parameters())

joint_results = multi_model.estimate_breaks_jointly(
    min_break=0,
    classify=True,
)
print(joint_results.summary())

# 5.1. Extract the joint-estimation results

print("\nJoint-estimation results:")
print("Number of breaks:")
print(joint_results.n_breaks)

print("Breakpoints:")
print(joint_results.breakpoints)

print("Breakpoint types:")
print(joint_results.break_types)

# 5.1. Display the information-criterion path
print("\n[3/5] Displaying the information-criterion path...")

print("Information-criterion values across candidate break counts:")
print(joint_results.format_ic_path_table())

# 5.1. Test no breaks against exactly three breaks
print("\n[4/5] Performing the joint sup-LR test for three breaks...")


joint_lr_result = multi_model.joint_sup_lr_test(
    n_breaks=3,
    alpha=0.05,
    classify=False,
    n_sim=1000,
    random_state=123,
)
print(joint_lr_result.summary())

# Appendix B. Figure 5: Multiple-break IC and QML-loss profiles
print("\n[5/5] Displaying the multiple-break diagnostic profiles...")

path = FIGURE_DIR / "figure5_ic_path.png"
joint_results.plot_ic_path(save_path=path, show=True)



# ---------------------------------------------------------------------
# Additional example 1: multiple rotational breaks
# ---------------------------------------------------------------------
print("\nAdditional example: multiple rotational breaks")

X_rot, rotational_breakpoints = sim_rotational(
    n_samples=600,
    n_features=100,
    n_factors=3,
    tau=[1/3, 2/3],
    rho=0.7,
    noise_std=1.0,
    random_state=2025,
)

print(
    f"True rotational breakpoints: {rotational_breakpoints} "
    f"(number of breaks: {len(rotational_breakpoints)})"
)

rotational_multi_model = MultiBreakQML(
    X_rot,
    max_break=5,
    max_factors=15,
    factor_criterion="IC1",
    trim_ratio=0.10,
)

rotational_multi_result = rotational_multi_model.estimate_breaks_jointly(
    min_break=0,
    classify=True,
)
print(rotational_multi_result.summary())


# ---------------------------------------------------------------------
# Additional example 2: mixed singular and rotational breaks
# ---------------------------------------------------------------------
print("\nAdditional example: mixed singular and rotational breaks")

X_mixed, mixed_breakpoints = sim_mixed(
    n_samples=1200,
    n_features=100,
    n_factors=3,
    tau=[1/3, 2/3],
    break_types=["singular", "rotational"],
    method="shift",
    rho=0.7,
    shift_std=1.0,
    noise_std=1.0,
    random_state=2026,
)

print(
    f"True mixed breakpoints: {mixed_breakpoints} "
    f"(number of breaks: {len(mixed_breakpoints)})"
)
print("True break types: ['singular', 'rotational']")

mixed_multi_model = MultiBreakQML(
    X_mixed,
    max_break=5,
    max_factors=15,
    factor_criterion="IC2",
    trim_ratio=0.10,
)

mixed_multi_result = mixed_multi_model.estimate_breaks_jointly(
    min_break=0,
    classify=True,
)
print(mixed_multi_result.summary())
