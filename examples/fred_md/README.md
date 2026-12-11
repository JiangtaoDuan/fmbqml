# FRED-MD Empirical Example

## Data Source

The empirical application in Section 5.5 uses the December 2025 vintage of the FRED-MD monthly database (McCracken and Ng, 2016), covering observations through November 2025. The data are published by the Federal Reserve Bank of St. Louis; further information is available on the official [FRED-MD database website](https://www.stlouisfed.org/research/economists/mccracken/fred-databases). The December 2025 vintage can be downloaded from:

<https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/2025-12-md.csv>

The data file is not included in this repository. The example either downloads it automatically or reads a copy that you have downloaded manually; see [Choosing the data source](#choosing-the-data-source).

## Running the Empirical Application

From the project root, after installing `fmbqml`, run:

```bash
python examples/fred_md/run_fred_md_example.py
```

The script loads and preprocesses the data and performs multiple-break analysis. By default it downloads the data from the official URL, which requires internet access. The data and preprocessed panel are kept in memory.

## Choosing the data source

The FRED-MD data can be obtained in two ways. Both refer to the same December 2025 vintage and go through the same preprocessing, so they give identical results.

1. **Download from the official URL** (default). The CSV is downloaded from the Federal Reserve Bank of St. Louis into memory. Internet access is required; if the download fails, an error is raised.
2. **Use a manually downloaded CSV.** Download the file from <https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/2025-12-md.csv> and save it as:

   ```text
   examples/fred_md/data/FRED-MD_2025_12.csv
   ```

   Create the `data/` folder if it does not exist. The script then reads this file and does not need internet access.

To switch, keep one line active and put `#` in front of the other. In `examples/fred_md/run_fred_md_example.py`:

```python
qml_panel = download_and_preprocess(source="url").copy()      # Option 1: download from the official URL
# qml_panel = download_and_preprocess(source="local").copy()  # Option 2: use examples/fred_md/data/FRED-MD_2025_12.csv
```

When `examples/fred_md/download_data.py` is run on its own, the source is set by the `DATA_SOURCE` lines near the top of that file:

```python
DATA_SOURCE = "url"      # Option 1: download from the official URL
# DATA_SOURCE = "local"  # Option 2: use examples/fred_md/data/FRED-MD_2025_12.csv
``` The information-criterion paths and result tables are printed to the console; no CSV files are saved.

## Data Preprocessing

The `examples/fred_md/prepare_data.py` module provides a Python implementation of FRED-MD data preprocessing based on the methodological descriptions in McCracken and Ng (2016).

The preprocessing procedure includes:

- **Data transformation:** Applying the prescribed transformation codes to the original series.
- **Outlier treatment:** Identifying and treating outliers using an interquartile-range-based procedure.
- **Missing-value imputation:** Handling missing observations using an iterative expectation-maximization (EM) procedure based on principal component analysis (PCA).

To run only the data-loading and preprocessing steps, use:

```bash
python examples/fred_md/download_data.py
```

## Reference

McCracken, M. W., and Ng, S. (2016). FRED-MD: A Monthly Database for Macroeconomic Research. *Journal of Business & Economic Statistics*, 34(4), 574–589.
