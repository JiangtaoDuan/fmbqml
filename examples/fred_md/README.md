# FRED-MD Empirical Example

## Data Source

The empirical application in Section 5.5 uses the December 2025 vintage of the FRED-MD monthly database (McCracken and Ng, 2016), covering observations through November 2025. The code downloads the [December 2025 CSV vintage](https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/2025-12-md.csv) directly from the Federal Reserve Bank of St. Louis. Further information is available on the official [FRED-MD database website](https://www.stlouisfed.org/research/economists/mccracken/fred-databases).

## Running the Empirical Application

From the project root, after installing `fmbqml`, run:

```bash
python examples/fred_md/run_fred_md_example.py
```

The script automatically downloads and preprocesses the data and performs multiple-break analysis. Internet access is required. The downloaded data and preprocessed panel are kept in memory. The information-criterion paths and result tables are printed to the console; no CSV files are saved.

## Data Preprocessing

The `examples/fred_md/prepare_data.py` module provides a Python implementation of FRED-MD data preprocessing based on the methodological descriptions in McCracken and Ng (2016).

The preprocessing procedure includes:

- **Data transformation:** Applying the prescribed transformation codes to the original series.
- **Outlier treatment:** Identifying and treating outliers using an interquartile-range-based procedure.
- **Missing-value imputation:** Handling missing observations using an iterative expectation-maximization (EM) procedure based on principal component analysis (PCA).

To run only the download and preprocessing steps, use:

```bash
python examples/fred_md/download_data.py
```

## Reference

McCracken, M. W., and Ng, S. (2016). FRED-MD: A Monthly Database for Macroeconomic Research. *Journal of Business & Economic Statistics*, 34(4), 574–589.
