"""Single-break estimation and testing with fmbqml.

Demonstrates:
- Single-break likelihood-ratio (LR) testing
- QML breakpoint estimation
- A no-break control

Related paper section: Section 4.1.
"""

# Standalone example for single-break analysis.
# Requires fmbqml and numpy.
# Run: python examples/single_break.py

from pathlib import Path

from fmbqml import SingleBreakQML
from fmbqml.datasets import sim_singular_shift

FIGURE_DIR = Path(__file__).resolve().parent / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 72)
print("Single-break estimation and testing with fmbqml")
print("=" * 72)

# 4.1. Generate the single-break panel
print("\n[1/7] Generating the single-break panel...")

X, breakpoints = sim_singular_shift(
    n_samples=300, n_features=100, n_factors=3,
    tau=1/3, rho=0.5, random_state=2024,
)
print(f"True breakpoints: {breakpoints} (number of breaks: {len(breakpoints)})")
true_breakpoint = breakpoints[0]

# 4.1. Initialize `SingleBreakQML` and perform the LR test
print("\n[2/7] Performing the single-break LR test (Monte Carlo critical value)...")

model = SingleBreakQML(
    X,
    trim_ratio=0.30,
    max_factors=10,
    factor_criterion="IC2",
)

# Display the model configuration used for the LR test.
print("Model parameters:")
print(model.get_parameters())

lr_result = model.lr_test(
    alpha=0.01,
    classify=True,
    n_sim=5000,
    random_state=12345,
)
print(lr_result.summary())

# 4.1. Extract the LR-test results

print("\nLR-test results:")
print("LR statistic:")
print(f"{lr_result.test_statistic:.4f}")

print("Critical value:")
print(f"{lr_result.critical_value:.4f}")

print("Reject no-break null:")
print(lr_result.reject_null)

print("Breakpoint:")
print(lr_result.breakpoint)

print("Breakpoint type:")
print(lr_result.break_type)

# 4.1. Figure 1: LR profile
print("\n[3/7] Displaying the LR profile...")

path = FIGURE_DIR / "figure1_lr_profile.png"
lr_result.plot_lr_profile(true_break=true_breakpoint, save_path=path, show=True)

# 4.1. Direct QML breakpoint estimation
print("\n[4/7] Estimating the breakpoint directly using QML...")

qml_result = model.estimate_breakpoint(classify=True)
print(qml_result.summary())

# 4.1. Construct the no-break control panel
print("\n[5/7] Constructing the no-break control panel...")

# Reuse the seed to pair factors, initial loadings and errors with the break panel.
X_null, null_breakpoints = sim_singular_shift(
    n_samples=300, n_features=100, n_factors=3,
    tau=None, rho=0.5, random_state=2024,
)

# 4.1. Test the no-break control panel
print("\n[6/7] Testing the no-break control panel...")

null_model = SingleBreakQML(
    X_null,
    trim_ratio=0.30,
    max_factors=10,
    factor_criterion="IC2",
)
null_result = null_model.lr_test(
    alpha=0.01,
    classify=False,
    n_sim=5000,
    random_state=12345,
)
print(null_result.summary())

# Appendix A. Figure 3: QML objective profile for the single-break example
print("\n[7/7] Displaying the appendix diagnostic profiles...")

path = FIGURE_DIR / "figure3_qml_profile.png"
qml_result.plot_qml_profile(
    true_break=true_breakpoint,
    save_path=path,
    show=True,
)

# Appendix A. Figure 4: LR profile for the no-break control

path = FIGURE_DIR / "figure4_no_break_lr_profile.png"
null_result.plot_lr_profile(save_path=path, show=True)

# ---------------------------------------------------------------------
# Additional example: Type 2 (rotational) single break
# ---------------------------------------------------------------------
print("\nAdditional example: single rotational break")
print("Generating a panel with one rotational loading change...")

from fmbqml.datasets import sim_rotational

X_rot, rotational_breakpoints = sim_rotational(
    n_samples=600,
    n_features=100,
    n_factors=3,
    tau=1/2,
    rho=0.5,
    noise_std=1.0,
    random_state=2025,
)

print(
    f"True rotational breakpoints: {rotational_breakpoints} "
    f"(number of breaks: {len(rotational_breakpoints)})"
)

rotational_model = SingleBreakQML(
    X_rot,
    trim_ratio=0.30,
    max_factors=10,
    factor_criterion="IC2",
)

rotational_result = rotational_model.estimate_breakpoint(classify=True)
print(rotational_result.summary())
