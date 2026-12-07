"""Reproduce the FRED-MD empirical application and paper tables in Section 5.5 and Appendix C.

The script uses the December 2025 FRED-MD vintage and the preprocessing
routines in the ``fred_md`` directory next to this script.

The script reproduces the manuscript-facing FRED-MD outputs:
- Table 10: Sensitivity analysis with respect to ``max_break``.
- Table 12: Breakpoint classification under the extended candidate range.

The information-criterion paths are displayed in the console but are not
exported as separate supporting files.

Run from the repository root:

    python examples/fred_md/run_fred_md_example.py

The tables are saved under ``examples/replication/output/tables/`` by
default. Set the ``FMBQML_REPLICATION_OUTPUT_DIR`` environment variable to
choose a different output root.
"""

import os
import sys
from pathlib import Path

import pandas as pd

from examples.fred_md.download_data import download_and_preprocess
from fmbqml import MultiBreakQML


def _find_archive_root():
    """Locate the replication archive containing the ``fred_md`` directory."""
    script_dir = Path(__file__).resolve().parent
    working_dir = Path.cwd().resolve()

    candidates = (
        script_dir.parent,
        script_dir,
        working_dir,
        working_dir.parent,
    )

    for candidate in candidates:
        if (candidate / "fred_md").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not locate the replication archive root. Place this script "
        "in the archive's replication/ directory and keep fred_md/ at the archive root."
    )


def main():
    """Run the Section 5.5 FRED-MD empirical application."""
    project_root = _find_archive_root()

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # ------------------------------------------------------------------
    # 1. Download and preprocess the December 2025 FRED-MD vintage.
    # ------------------------------------------------------------------
    # The empirical script is self-contained: running it automatically
    # executes the fixed-vintage download and the prepare_data.py pipeline.

    print("Section 5.5: FRED-MD empirical application")
    print("Vintage: 2025-12")
    print("Downloading and preprocessing FRED-MD...")

    qml_panel = download_and_preprocess().copy()

    if qml_panel.empty:
        raise ValueError("The preprocessed FRED-MD panel is empty.")

    if not isinstance(qml_panel.index, pd.DatetimeIndex):
        raise TypeError("The preprocessed panel must contain a monthly date index.")

    if qml_panel.index.has_duplicates:
        raise ValueError("The preprocessed FRED-MD panel has duplicate dates.")

    qml_panel = qml_panel.apply(pd.to_numeric, errors="raise")
    qml_panel = qml_panel.sort_index()

    if qml_panel.isna().any().any():
        raise ValueError(
            "The preprocessed FRED-MD panel still contains missing values."
        )

    sample_size, num_series = qml_panel.shape
    calendar_labels = qml_panel.index.strftime("%Y-%m").tolist()
    qml_panel.index = calendar_labels

    print(
        f"Preprocessed panel: T={sample_size}, N={num_series}, "
        f"period={calendar_labels[0]} to {calendar_labels[-1]}"
    )

    # ------------------------------------------------------------------
    # 3. Baseline joint estimation: Section 5.5.
    # ------------------------------------------------------------------
    min_segment_length, max_breaks, max_factors = 20, 5, 8

    model = MultiBreakQML(
        qml_panel,
        max_break=max_breaks,
        max_factors=max_factors,
        factor_criterion="IC2",
        trim_ratio=min_segment_length / len(qml_panel),
    )

    result = model.estimate_breaks_jointly(
        min_break=0,
        classify=True,
    )

    print("\nBaseline joint-estimation results:")
    print(result.summary())

    # Display the baseline information-criterion path in the console.
    print("\nBaseline information-criterion path:")
    ic_path_table = result.format_ic_path_table()
    print(ic_path_table)

    default_output_root = project_root / "replication" / "output"
    output_root = Path(
        os.environ.get(
            "FMBQML_REPLICATION_OUTPUT_DIR",
            default_output_root,
        )
    ).resolve()
    output_dir = output_root / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 4. Sensitivity to the maximum candidate number of breaks.
    # ------------------------------------------------------------------
    sensitivity_grid = (4, 5, 6, 7)
    sensitivity_rows = []
    extended_fred_result = None

    for candidate_max_break in sensitivity_grid:
        if candidate_max_break == max_breaks:
            # Reuse the baseline fit rather than estimating it again.
            candidate_result = result
        else:
            sensitivity_model = MultiBreakQML(
                qml_panel,
                max_break=candidate_max_break,
                max_factors=max_factors,
                factor_criterion="IC2",
                trim_ratio=min_segment_length / len(qml_panel),
            )

            # Appendix C needs the classified result for max_break=7.
            classify_for_appendix = candidate_max_break == 7
            candidate_result = sensitivity_model.estimate_breaks_jointly(
                min_break=0,
                classify=classify_for_appendix,
            )
            if classify_for_appendix:
                extended_fred_result = candidate_result

        sensitivity_rows.append(
            {
                "max_break": candidate_max_break,
                "Selected number of breaks": candidate_result.n_breaks,
                "Estimated breakpoints": candidate_result.breakpoints,
                "Estimated break dates": candidate_result.break_labels,
            }
        )

    sensitivity_table = pd.DataFrame(sensitivity_rows)

    # Table 10: max_break sensitivity reported in Section 5.5.
    table10 = sensitivity_table[
        ["max_break", "Selected number of breaks", "Estimated break dates"]
    ].copy()
    table10 = table10.rename(columns={"max_break": "Maximum candidate breaks"})

    print("\nTable 10. Sensitivity of FRED-MD break estimates to max_break")
    print(table10.to_string(index=False))
    table10.to_csv(output_dir / "table10_fred_md_sensitivity.csv", index=False)

    print(f"\nSection 5.5 outputs saved to: {output_dir}")

    # ------------------------------------------------------------------
    # 5. Appendix C: Extended FRED-MD information-criterion path.
    # ------------------------------------------------------------------
    print("\nAppendix C: Extended FRED-MD information-criterion path")

    # Reuse the classified max_break=7 fit from the Section 5.5
    # sensitivity analysis when available, avoiding an unnecessary refit.
    if extended_fred_result is not None:
        fred_results = extended_fred_result
    else:
        fred_model = MultiBreakQML(
            qml_panel,
            max_break=7,
            max_factors=8,
            factor_criterion="IC2",
            trim_ratio=min_segment_length / len(qml_panel),
        )
        fred_results = fred_model.estimate_breaks_jointly(
            min_break=0,
            classify=True,
        )

    print(fred_results.summary())

    print("\nExtended information-criterion path (m = 0,...,7):")
    print(fred_results.format_ic_path_table())

    appendix_breakpoints = fred_results.breakpoints or []
    appendix_labels = fred_results.break_labels or []
    appendix_types = fred_results.break_types or []

    print("\nSelected model under the extended candidate range:")
    print("  Number of breaks:", fred_results.n_breaks)
    print("  Breakpoints:", appendix_breakpoints if appendix_breakpoints else "None")
    print("  Break dates:", appendix_labels if appendix_labels else "None")

    # Table 12: breakpoint classification under the extended m=0,...,7 search.
    # The full IC path is also saved as a supplementary Appendix C output.
    table12_rows = []
    for index, breakpoint in enumerate(appendix_breakpoints):
        criterion = (
            fred_results.classification_criteria[index]
            if fred_results.classification_criteria
            and index < len(fred_results.classification_criteria)
            else {}
        )
        table12_rows.append(
            {
                "Break": index + 1,
                "Location": int(breakpoint),
                "Label": appendix_labels[index] if index < len(appendix_labels) else "",
                "r_j": criterion.get("r_j", ""),
                "r_{j+1}": criterion.get("r_j1", ""),
                "r_{j,j+1}": criterion.get("r_j_j1", ""),
                "Type": appendix_types[index] if index < len(appendix_types) else "",
            }
        )

    table12 = pd.DataFrame(
        table12_rows,
        columns=[
            "Break",
            "Location",
            "Label",
            "r_j",
            "r_{j+1}",
            "r_{j,j+1}",
            "Type",
        ],
    )
    print(
        "\nTable 12. FRED-MD breakpoint classification under the extended candidate range"
    )
    if table12.empty:
        print("No breakpoints were selected; Table 12 contains no breakpoint rows.")
    else:
        print(table12.to_string(index=False))
    table12.to_csv(
        output_dir / "table12_fred_md_classification.csv",
        index=False,
    )

    print(f"\nTable 10 and Table 12 saved to: {output_dir}")

    return result, table10, fred_results, table12


if __name__ == "__main__":
    main()
