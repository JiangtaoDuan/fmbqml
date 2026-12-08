fmbqml documentation
====================

``fmbqml`` is a Python package for testing and estimating structural breaks
in high-dimensional factor models using quasi-maximum likelihood (QML)
methods. It provides single-break likelihood-ratio (LR) testing, direct
single-break estimation, joint multiple-break estimation, joint sup-LR
testing, and structural-break type classification.

The package is designed for panel data with time observations in rows and
cross-sectional units in columns. Its model classes return result objects
that provide direct access to estimates and test statistics, detailed
summaries, and diagnostic plots.

Key features
------------

* **Single-break analysis:** LR testing and direct QML breakpoint estimation.
* **Multiple-break analysis:** joint selection of the number and locations
  of breaks using an information criterion.
* **Joint inference:** sup-LR testing against an alternative with a
  prespecified number of breaks.
* **Break-type classification:** classification into singular and
  rotational changes.
* **Simulation tools:** four data generators for singular, rotational, and
  mixed loading changes.
* **Result objects:** concise printing, detailed summaries, attribute-based
  extraction, and plots based on stored estimation results.

Getting started
---------------

Install the package and follow the :ref:`tutorial-quickstart` to run a
complete analysis.

.. code-block:: console

   python -m pip install fmbqml

Documentation
-------------

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   tutorials

.. toctree::
   :maxdepth: 6
   :caption: API reference

   api

The documentation version is |release|.

Software design
---------------

The package separates the user-facing model classes from the numerical
routines used for factor estimation, breakpoint optimization, statistical
inference, and break-type classification. The main user-facing classes are
``SingleBreakQML`` and ``MultiBreakQML``. Their analysis methods return
``SingleBreakResults`` and ``MultiBreakResults`` objects, respectively.

Package organization
~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   fmbqml/
   ├── single_break/       # Single-break estimation, testing, and results
   ├── multiple_break/     # Joint estimation, testing, optimization, and results
   ├── datasets/           # Public simulation functions
   ├── factor_tools/       # Factor-number selection and factor estimation
   ├── statistical_tools/  # HAC estimation and critical-value simulation
   ├── break_tools/       # Structural-break type classification
   └── _utils/             # Internal helpers: validation, partitions, criteria, plotting

Model and result objects
~~~~~~~~~~~~~~~~~~~~~~~~

A model object stores the input panel and its current configuration. It
coordinates the requested estimation or testing procedure. A result object
stores an independent snapshot of a completed analysis and provides
attribute-based access, summary reporting, and diagnostic visualization.
Updating a model or replacing its data does not modify result objects that
were returned previously.

Numerical implementation
~~~~~~~~~~~~~~~~~~~~~~~~

The computational modules implement the factor-estimation, QML, LR-testing,
and classification procedures. Numerical safeguards are used in covariance
matrix calculations and HAC covariance estimation. The package's public
model classes are the recommended interface for routine user analyses;
lower-level modules are implementation components for specialized use.
Functions listed in the :doc:`API reference <api>` form the public low-level
interface. ``eig_sort()``, ``joint_estimation()``, and
``optimize_additive_partition()`` are internal routines.

Input validation and support
----------------------------

Panel data
~~~~~~~~~~

Both model classes accept a two-dimensional NumPy array or pandas DataFrame
with shape ``(T, N)``. Rows must represent time observations and columns
must represent cross-sectional units. Input values must be real, numeric and
finite. Complex values, missing values and positive or negative infinity are
not supported. NumPy masked arrays containing masked values are rejected;
an array with no masked entries is accepted if its values meet the other
input requirements.
The panel must contain at least one series that varies over time.
Both dimensions must be at least 2, and ``max_factors`` must be a positive
integer no greater than ``min(T, N) - 1``.
The models convert validated input to floating point for calculations;
``get_data()`` returns a copy of the original NumPy array or DataFrame.
The models do not automatically demean or standardize the full input panel.
Breakpoint classification standardizes individual segments internally.

Breakpoint positions
~~~~~~~~~~~~~~~~~~~~

Breakpoint positions use one-based observation indexing. A breakpoint
``k`` separates observations ``1, ..., k`` from ``k + 1, ..., T``. When a
pandas DataFrame is supplied, its row index is preserved and can be used to
associate integer breakpoint positions with date labels.

Model configuration
~~~~~~~~~~~~~~~~~~~

The constructors and public model methods validate the panel data and
user-supplied options. Use ``get_params()`` to inspect the current
configuration, ``set_params()`` to update supported settings, and
``set_data()`` to replace the panel. A successful update clears derived
model caches. Previously returned result objects remain independent
snapshots.

The supported factor-number criteria are ``IC1``, ``IC2``, ``IC3``,
``PC1``, ``PC2``, ``PC3``, ``AIC3``, and ``BIC3``; integer codes 0 through
7 are also accepted.

Simulation inputs
~~~~~~~~~~~~~~~~~

Simulation functions validate dimensions, break fractions, factor
persistence, scales, and regime lengths. For multiple breaks, break
fractions must be strictly increasing and each regime must satisfy the
minimum sample-length requirement. Rotational transformations must be
finite and nonsingular.

Lower-level functions in package submodules are implementation building
blocks rather than an alternative model-level interface. Direct callers
should satisfy the mathematical and structural requirements of the
individual routines.

References
----------

The following publications provide the methodological background for
high-dimensional factor models and structural-break estimation.

* Bai, J. (2003). Inferential Theory for Factor Models of Large Dimensions.
  *Econometrica*, 71(1), 135--171.
  https://doi.org/10.1111/1468-0262.00392

* Bai, J., Duan, J., & Han, X. (2024). The likelihood ratio test for
  structural changes in factor models. *Journal of Econometrics*, 238(2),
  105631. https://doi.org/10.1016/j.jeconom.2023.105631

* Duan, J., Bai, J., & Han, X. (2023). Quasi-maximum likelihood estimation
  of break point in high-dimensional factor models. *Journal of
  Econometrics*, 233(1), 209--236.
  https://doi.org/10.1016/j.jeconom.2021.12.011

* Duan, J., Bai, J., & Han, X. (2026). Taxonomy and Estimation of Multiple
  Breakpoints in High-Dimensional Factor Models. *Journal of the American
  Statistical Association*.
  https://doi.org/10.1080/01621459.2026.2719782

Please cite the relevant methodological papers when using the corresponding
procedures in academic work. See the project README and article for the
recommended package citation.
