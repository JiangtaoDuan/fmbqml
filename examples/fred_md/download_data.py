"""
Load the December 2025 FRED-MD vintage and preprocess it for fmbqml.

The data can be obtained in two ways (see DATA_SOURCE below):

* "url":   download the original CSV from the Federal Reserve Bank of
           St. Louis into memory (internet access required).
* "local": read a CSV that you have downloaded manually from the same URL
           and saved as examples/fred_md/data/FRED-MD_2025_12.csv.
           The repository does not include this file.

Both refer to the same vintage and go through the same preprocessing.

This script:
1. Reads the original FRED-MD CSV, including its McCracken-Ng
   transformation-code row.
2. Calls prepare_fred_md() from the accompanying prepare_data.py.
3. Returns the preprocessed panel with its monthly date index.
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

# Fixed vintage: December 2025. Do not replace with current.csv.
URL = (
    "https://www.stlouisfed.org/-/media/project/"
    "frbstl/stlouisfed/research/fred-md/"
    "monthly/2025-12-md.csv"
)

SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_CSV_PATH = SCRIPT_DIR / "data" / "FRED-MD_2025_12.csv"

# ---- Choose the data source ------------------------------------------------
# Keep exactly one of the two lines below active; comment out the other.
# This setting is used when download_and_preprocess() is called without a
# `source` argument, e.g. by `python examples/fred_md/download_data.py`.
DATA_SOURCE = "url"      # Option 1: download from the official URL
# DATA_SOURCE = "local"  # Option 2: use examples/fred_md/data/FRED-MD_2025_12.csv
# ----------------------------------------------------------------------------

# Keep these settings consistent with the FRED-MD empirical application.
MAX_FACTORS = 8
CRITERION = 2  # Bai-Ng IC2
DEMEAN_METHOD = 2
DROP_INITIAL = 2
STANDARDIZE = True
VERBOSE = True


def _load_preprocessing_function():
    """Import prepare_fred_md from prepare_data.py in the same folder."""
    if __package__:
        from .prepare_data import prepare_fred_md
    else:
        from prepare_data import prepare_fred_md
    return prepare_fred_md


def download_and_preprocess(source: str | None = None) -> pd.DataFrame:
    """Load the 2025-12 FRED-MD vintage and return the preprocessed panel.

    Parameters
    ----------
    source : {"url", "local"} or None, default None
        "url" downloads the CSV from the official URL; "local" reads a
        manually downloaded copy saved as
        examples/fred_md/data/FRED-MD_2025_12.csv. None uses the
        module-level DATA_SOURCE.
    """
    if source is None:
        source = DATA_SOURCE
    source = str(source).strip().lower()
    if source not in {"url", "local"}:
        raise ValueError(f"source must be 'url' or 'local', got {source!r}.")

    if source == "local":
        print("[1/3] Reading the fixed FRED-MD vintage (2025-12) from a local CSV")
        if not LOCAL_CSV_PATH.is_file():
            raise FileNotFoundError(
                f"The local FRED-MD file was not found: {LOCAL_CSV_PATH}\n"
                f"Download the December 2025 vintage manually from\n    {URL}\n"
                "and save it under this name, or use source=\"url\"."
            )
        source = LOCAL_CSV_PATH
        print(f"      File: {source}")
    else:
        print("[1/3] Downloading the fixed FRED-MD vintage: 2025-12")
        print(f"      URL: {URL}")
        try:
            with urllib.request.urlopen(URL, timeout=180) as response:
                source = BytesIO(response.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise ConnectionError(
                f"FRED-MD download failed from {URL}: {exc}\n"
                "Alternatively, download the file manually and use "
                "source=\"local\" (see examples/fred_md/README.md)."
            ) from exc
        print("      Original CSV downloaded into memory.")

    # Read the original file without dropping the transformation-code row.
    print("[2/3] Reading the original data and extracting transformation codes")
    try:
        raw = pd.read_csv(source, encoding="utf-8-sig")
    except pd.errors.ParserError as exc:
        preview = source.getvalue()[:500].decode("utf-8-sig", errors="replace")
        raise ValueError(
            "The downloaded file could not be parsed as a CSV. "
            "Check whether the URL returned an HTML error page or a "
            f"different file format. File preview:\n{preview}"
        ) from exc

    if raw.empty or raw.shape[1] < 2:
        raise ValueError(f"The downloaded file has an unexpected shape: {raw.shape}")

    date_column = raw.columns[0]
    if str(date_column).strip().lower() not in {"sasdate", "date"}:
        raise ValueError(
            "Unexpected first column in FRED-MD CSV: "
            f"{date_column!r}. Expected 'sasdate'."
        )

    # The first data row contains transformation codes, not observations.
    transform_codes = (
        pd.to_numeric(raw.iloc[0, 1:], errors="raise").astype(int).to_numpy()
    )

    if not np.isin(transform_codes, np.arange(1, 8)).all():
        raise ValueError("The transformation-code row contains values outside 1--7.")

    # Remaining rows are the original monthly observations.
    observations = raw.iloc[1:].copy()
    date_values = pd.to_datetime(
        observations.iloc[:, 0],
        format="%m/%d/%Y",
        errors="coerce",
    )

    raw_data = (
        observations.iloc[:, 1:]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )

    if raw_data.shape[1] != transform_codes.size:
        raise ValueError(
            "The number of data columns does not match the number "
            "of transformation codes."
        )

    if date_values.isna().any():
        bad_count = int(date_values.isna().sum())
        raise ValueError(f"Could not parse {bad_count} date value(s) in the raw CSV.")

    # Apply the existing project preprocessing implementation.
    print("[3/3] Applying prepare_fred_md()")
    prepare_fred_md = _load_preprocessing_function()

    panel_array, diagnostics = prepare_fred_md(
        raw_data,
        transform_codes,
        max_factors=MAX_FACTORS,
        criterion=CRITERION,
        demean_method=DEMEAN_METHOD,
        drop_initial=DROP_INITIAL,
        standardize=STANDARDIZE,
        verbose=VERBOSE,
    )

    # Align dates with the observations removed by drop_initial.
    retained_dates = date_values.iloc[DROP_INITIAL:].reset_index(drop=True)

    if len(retained_dates) != panel_array.shape[0]:
        raise ValueError(
            "Date and preprocessed-panel lengths do not match: "
            f"{len(retained_dates)} dates versus {panel_array.shape[0]} rows."
        )

    processed = pd.DataFrame(
        panel_array,
        index=pd.DatetimeIndex(retained_dates, name="date"),
        columns=observations.columns[1:],
    )

    em_info = diagnostics["em"]
    outlier_total = int(np.asarray(diagnostics["outlier_counts"]).sum())

    print("\nPreprocessing completed successfully.")
    print("  Vintage: 2025-12")
    print(f"  Raw observations: {raw_data.shape[0]:,}")
    print(f"  Number of series: {raw_data.shape[1]:,}")
    print(f"  Preprocessed panel: {processed.shape[0]:,} x {processed.shape[1]:,}")
    print(f"  Sample: {processed.index.min():%Y-%m} to {processed.index.max():%Y-%m}")
    print(f"  Outliers replaced: {outlier_total:,}")
    print(f"  IC2-selected factors in EM: {em_info['selected_factors']}")
    print(f"  EM iterations: {em_info['iterations']}")
    print(f"  Final EM objective: {em_info['final_error']:.12g}")
    print("  Preprocessed panel is available in memory.")

    return processed


if __name__ == "__main__":
    try:
        download_and_preprocess()
    except ConnectionError as exc:
        sys.exit(f"Network error downloading FRED-MD: {exc}")
    except FileNotFoundError as exc:
        sys.exit(str(exc))
