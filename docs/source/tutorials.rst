Tutorials
=========

.. _tutorial-quickstart:

Quickstart
----------

Generate a panel, estimate a single breakpoint, and inspect the result:

.. code-block:: python

   from fmbqml import SingleBreakQML
   from fmbqml.datasets import sim_singular_shift

   X, true_breakpoints = sim_singular_shift(
       n_samples=120, n_features=30, n_factors=2,
       tau=0.5, shift_std=2.0, random_state=2024,
   )
   model = SingleBreakQML(X)
   result = model.estimate_breakpoint(classify=False)

   print(result)
   print(result.summary())

For your own data, pass a NumPy array or pandas DataFrame with time
observations in rows and cross-sectional units in columns.

Breakpoint labels in result displays
------------------------------------

For NumPy inputs and DataFrames whose index equals the default sequence
``0, 1, ..., T-1``, result displays omit observation labels. Date, string,
and non-default integer indices are displayed when breakpoint labels are
available. This rule applies to single- and multiple-break results, both
for ``print(result)`` and ``result.summary()``.

Use ``result.summary(include_labels=False)`` to hide labels in the detailed
summary. The corresponding result attributes, such as ``break_label`` or
``break_labels`` and their candidate counterparts, remain available even
when their labels are omitted from the display.

For multiple breakpoints, missing or blank labels are displayed as ``N/A``
placeholders when other labels are available, preserving their correspondence
with the breakpoint positions. Result attributes preserve nonmissing labels;
missing index values are represented by ``None``.

Advanced usage
--------------

Explore the sections below for :ref:`single-break analysis <tutorial-single>`,
:ref:`multiple-break analysis <tutorial-multiple>`,
:ref:`data generation <tutorial-data>`, and the
:ref:`FRED-MD empirical example <tutorial-fred>`. The :doc:`api`
describes the available parameters and methods.

.. _tutorial-single:

Single-break analysis
~~~~~~~~~~~~~~~~~~~~~

``SingleBreakQML`` provides two complementary procedures:

* ``lr_test()`` tests the null hypothesis of no structural break against a
  single-break alternative.
* ``estimate_breakpoint()`` estimates a breakpoint directly under the
  assumption that one break is present; it does not perform an LR test.

Generate data and initialize the model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following example generates a panel with a singular loading change at
one-third of the sample.

.. code-block:: python

   from fmbqml import SingleBreakQML
   from fmbqml.datasets import sim_singular_shift

   X, true_breakpoints = sim_singular_shift(
       n_samples=300,
       n_features=100,
       n_factors=3,
       tau=1 / 3,
       rho=0.5,
       random_state=2024,
   )
   true_breakpoint = true_breakpoints[0]

   model = SingleBreakQML(
       X,
       trim_ratio=0.30,
       max_factors=10,
       factor_criterion="IC2",
   )

The input matrix has ``T`` rows and ``N`` columns. Breakpoint positions are
one-based: a breakpoint ``k`` separates observations ``1, ..., k`` from
observations ``k + 1, ..., T``.

Likelihood-ratio testing
^^^^^^^^^^^^^^^^^^^^^^^^

Run the LR test as follows:

.. code-block:: python

   result = model.lr_test(
       alpha=0.01,
       classify=True,
       n_sim=5000,
       random_state=12345,
       n_jobs=1,
   )

   print(result)
   print(result.summary())

The null hypothesis is

.. math::

   H_0: \text{no structural break},

against the alternative of one structural break. Critical values are
approximated by Monte Carlo simulation. ``n_sim`` controls the number of
replications, while ``random_state`` makes the simulation reproducible.
For both single-break and joint tests, critical values are selected from the
sorted simulated statistics using the one-based rank ``ceil(level * n_sim)``,
with levels 0.90, 0.95, and 0.99 for the 10%, 5%, and 1% significance levels.
``n_jobs=-1`` uses all available CPU cores; set it to a positive integer to
limit parallel workers.

Candidate and accepted breakpoints
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The result object distinguishes the location selected under H1 from a break
accepted by the test:

* ``result.candidate_breakpoint`` is the location maximizing the LR profile,
  regardless of the test decision.
* ``result.breakpoint`` is populated only when the null hypothesis is
  rejected; otherwise it is ``None``.
* ``result.break_type`` contains the classification for the accepted
  breakpoint when classification is available.

The candidate should not be described as an accepted break when the test
does not reject the null. The detailed summary reports the candidate under
H1 even in that case.

Extract statistics and plot the profile
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Result objects expose the principal quantities as attributes. The stored
LR profile can be plotted without rerunning the test.

.. code-block:: python

   statistic = result.test_statistic
   critical_value = result.critical_value
   rejected = result.reject_null

   fig, ax = result.plot_lr_profile(
       true_break=true_breakpoint,
       show=True,
   )

The plotting method returns the Matplotlib figure and axes. Set ``show=False``
to suppress display while retaining the returned objects; ``save_path`` can
be used to save the figure. The marked candidate location is the LR-profile maximizer under H1.
Whether it is reported as an accepted breakpoint depends on the LR-test
decision.

The standalone ``examples/single_break.py`` script displays its figures.

Direct QML breakpoint estimation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If the analysis assumes that one break exists and the goal is to estimate its
location rather than test for its presence, call ``estimate_breakpoint()``:

.. code-block:: python

   qml_result = model.estimate_breakpoint(classify=True)
   print(qml_result.summary())

   estimated_breakpoint = qml_result.breakpoint
   estimated_type = qml_result.break_type
   fig, ax = qml_result.plot_qml_profile(
       true_break=true_breakpoint,
       show=True,
   )

The QML estimate and the LR test answer different questions. The direct QML
procedure estimates a location under a one-break specification; the LR test
assesses evidence against the no-break null.

No-break control
^^^^^^^^^^^^^^^^

A no-break control can be generated by setting ``tau=None``. Reusing the
same integer seed in the shift-based generator pairs the factors, initial
loadings, and idiosyncratic errors for the one-break and no-break panels.

.. code-block:: python

   X_null, _ = sim_singular_shift(
       n_samples=300,
       n_features=100,
       n_factors=3,
       tau=None,
       rho=0.5,
       random_state=2024,
   )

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
       n_jobs=1,
   )
   print(null_result.summary())

Failure to reject the no-break null means that the test does not provide
sufficient evidence of a structural break at the selected significance
level. It does not prove that no structural change exists.

.. _tutorial-multiple:

Multiple-break analysis
~~~~~~~~~~~~~~~~~~~~~~~

``MultiBreakQML`` provides joint QML estimation of the number and locations
of breaks, as well as joint sup-LR testing for a prespecified number of
breaks. These procedures have different inferential roles and should not be
confused.

Generate data and initialize the model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The example below generates a panel with three singular breaks.

.. code-block:: python

   import numpy as np

   from fmbqml import MultiBreakQML
   from fmbqml.datasets import sim_singular_indep

   rng = np.random.RandomState(42)
   X, true_breakpoints = sim_singular_indep(
       n_samples=600,
       n_features=100,
       n_factors=3,
       tau=[0.25, 0.50, 0.75],
       rho=0.7,
       random_state=rng,
   )

   model = MultiBreakQML(
       X,
       max_break=5,
       max_factors=15,
       factor_criterion="IC1",
       trim_ratio=0.10,
   )

Joint QML estimation
^^^^^^^^^^^^^^^^^^^^

Call ``estimate_breaks_jointly()`` to select the number and locations of
breaks using the information criterion.

.. code-block:: python

   estimate = model.estimate_breaks_jointly(
       min_break=0,
       classify=True,
   )

   print(estimate)
   print(estimate.summary())

   print(estimate.n_breaks)
   print(estimate.breakpoints)
   print(estimate.break_types)

For example, when one breakpoint is selected at position 60, the compact
output includes:

.. code-block:: text

   Number of breaks: 1
   Estimated breakpoints: 60

The detailed summary uses the same field names and displays breakpoint
positions as comma-separated values. When no break is selected, both displays
show ``none`` for the estimated breakpoints. The ``breakpoints`` attribute
remains a list.

The default ``min_break=0`` allows the no-break specification to be selected.
Set ``min_break`` to a positive integer only when the application requires a
minimum number of breaks. The result's ``ic_path`` attribute provides the
information-criterion values used for model comparison.

.. code-block:: python

   ic_table = estimate.ic_path
   print(ic_table)

   # Display IC and loss values as a fixed-point table.
   print(estimate.format_ic_path_table())

   fig, ax = estimate.plot_ic_path(show=True)

``format_ic_path_table()`` also displays as a table when evaluated directly
in an interactive session. It formats ``IC`` and ``loss`` to four decimal
places and left-aligns each column. Long breakpoint lists wrap onto continuation
lines aligned with the breakpoint column. The public ``ic_path`` is an independent
copy that retains the stored numerical values and missing values without rounding.

The plot is based on the stored estimation path and does not rerun the
optimization. The standalone ``examples/multiple_break.py`` script displays
this figure. Pass ``save_path`` to ``plot_ic_path()`` if you want to save it.

Joint sup-LR testing
^^^^^^^^^^^^^^^^^^^^

Use ``joint_sup_lr_test()`` when the number of breaks under the alternative
is specified in advance.

.. code-block:: python

   test = model.joint_sup_lr_test(
       n_breaks=3,
       alpha=0.05,
       n_sim=2000,
       random_state=12345,
       classify=True,
       n_jobs=1,
   )

   print(test)
   print(test.summary())

   candidate_breakpoints = test.candidate_breakpoints
   accepted_breakpoints = test.breakpoints

   if test.reject_null:
       print("Accepted breakpoints:", accepted_breakpoints)
   else:
       print("The no-break null was not rejected.")
       print("Candidate breakpoints under H1:", candidate_breakpoints)

For a joint sup-LR test, ``candidate_breakpoints`` contains the locations
selected under the alternative hypothesis (H1). ``breakpoints`` contains
the accepted locations only when the no-break null is rejected; otherwise,
it is empty. The detailed summary retains the candidate locations even when
the null is not rejected.

Choosing the trimming ratio
^^^^^^^^^^^^^^^^^^^^^^^^^^^

``trim_ratio`` determines the minimum admissible regime length through
``ceil(T * trim_ratio)``. Products within four floating-point ULPs of a
positive integer are treated as that integer to account for rounding. The
same rule applies to trimming the simulation grid. In observed-data estimation and testing, each
regime must also contain at least as many observations as estimated factors.
Thus the effective minimum length is the larger of these two values. If the
requested maximum number of breaks is too large, joint QML estimation limits
its search and issues a warning; an infeasible required minimum or a
prespecified LR-test break count raises ``ValueError``.

The two procedures answer different questions: joint QML estimation selects
a model using an information criterion, whereas the joint sup-LR test
compares the no-break null with an alternative containing exactly
``n_breaks`` breaks.

.. _tutorial-data:

Simulated data generation
~~~~~~~~~~~~~~~~~~~~~~~~~

The ``fmbqml.datasets`` module provides four functions for generating panel
data with singular, rotational, or mixed loading changes.

Common arguments and defaults
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The generators share the following defaults:

+------------------+----------------+
| Argument         | Default        |
+==================+================+
| ``n_samples``    | ``300``        |
+------------------+----------------+
| ``n_features``   | ``100``        |
+------------------+----------------+
| ``n_factors``    | ``3``          |
+------------------+----------------+
| ``rho``          | ``0.5``        |
+------------------+----------------+
| ``random_state`` | ``None``       |
+------------------+----------------+

The main arguments are:

* ``n_samples`` and ``n_features``: numbers of time observations (:math:`T`)
  and cross-sectional units (:math:`N`), respectively.
* ``n_factors``: number of common factors.
* ``tau``: one or more increasing break fractions in :math:`(0,1)`. A fraction
  :math:`\tau` corresponds to the integer breakpoint
  :math:`\lfloor T\tau \rfloor`.
* ``rho``: autoregressive coefficient of the common factors, strictly between
  -1 and 1.
* ``shift_std``: standard deviation of loading perturbations in the shift
  mechanism.
* ``rotation_matrix``: optional finite, nonsingular transformation applied
  at rotational breaks; it need not be orthogonal.
* ``noise_std``: nonnegative standard deviation of the idiosyncratic errors.
  If omitted, its default depends on the generator and, for ``sim_mixed``,
  on ``method``.
* ``random_state``: integer seed, NumPy ``Generator``, ``RandomState``, or
  ``None``. A supplied generator is advanced in place.

Break fractions must be strictly increasing, and each regime must contain at
least two observations. Breakpoint positions use one-based observation
indexing: a breakpoint :math:`k` separates observations
:math:`1,\ldots,k` from :math:`k+1,\ldots,T`. The number of factors cannot
exceed the number of features; when breaks are requested,
``n_features`` must be strictly greater than ``n_factors``.

For the singular and rotational generators, ``tau=None`` or an empty
collection produces a no-break panel. ``sim_mixed`` requires at least two
breaks and both break types.

Singular loading changes: shift mechanism
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``sim_singular_shift()`` generates singular breaks by perturbing the loading
matrix from the preceding regime. The perturbation scale is controlled by
``shift_std`` (default ``1.0``). If ``noise_std`` is omitted, the
idiosyncratic-error standard deviation is :math:`\sqrt{r}`, where
:math:`r` is ``n_factors``.

.. code-block:: python

   from fmbqml.datasets import sim_singular_shift

   X, breakpoints = sim_singular_shift(
       n_samples=300,
       n_features=100,
       n_factors=3,
       tau=0.5,
       rho=0.5,
       shift_std=1.0,
       random_state=42,
   )

Singular loading changes: independent mechanism
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``sim_singular_indep()`` draws loading matrices independently across regimes.
Its loading entries have variance :math:`1/r`, and its factor innovations
have unit variance. If ``noise_std`` is omitted, the idiosyncratic-error
standard deviation is ``1``.

.. code-block:: python

   import numpy as np

   from fmbqml.datasets import sim_singular_indep

   rng = np.random.RandomState(42)
   X, breakpoints = sim_singular_indep(
       n_samples=600,
       n_features=100,
       n_factors=3,
       tau=[0.25, 0.50, 0.75],
       rho=0.7,
       random_state=rng,
   )

Rotational loading changes
^^^^^^^^^^^^^^^^^^^^^^^^^^

``sim_rotational()`` changes the loading matrix through a nonsingular
transformation, preserving its column space. A supplied ``rotation_matrix``
is reused at each rotational breakpoint; otherwise, a new nonsingular
transformation is generated at each break. An identity matrix is rejected
when a break is requested. If ``noise_std`` is omitted, the
idiosyncratic-error standard deviation is :math:`\sqrt{r}`.

.. code-block:: python

   from fmbqml.datasets import sim_rotational

   X, breakpoints = sim_rotational(
       n_samples=600,
       n_features=100,
       n_factors=3,
       tau=0.5,
       rho=0.5,
       noise_std=1.0,
       random_state=2025,
   )

Mixed loading changes
^^^^^^^^^^^^^^^^^^^^^

``sim_mixed()`` combines singular and rotational loading changes.
``break_types`` must be a list or tuple specifying the type of each break
in the same order and length as ``tau``; it must contain both ``"singular"``
and ``"rotational"``. The ``method``
argument selects the singular mechanism: ``"shift"`` perturbs the preceding
loading matrix, whereas ``"independent"`` draws new regime loadings
independently. The default idiosyncratic-error standard deviation is
:math:`\sqrt{r}` for ``method="shift"`` and ``1`` for
``method="independent"``.

.. code-block:: python

   from fmbqml.datasets import sim_mixed

   X, breakpoints = sim_mixed(
       n_samples=1200,
       n_features=100,
       n_factors=3,
       tau=[1 / 3, 2 / 3],
       break_types=["singular", "rotational"],
       method="shift",
       rho=0.7,
       shift_std=1.0,
       noise_std=1.0,
       random_state=2026,
   )

Data-generating processes
^^^^^^^^^^^^^^^^^^^^^^^^^

All four generators follow the factor-model structure

.. math::

   X_t = \Lambda_j F_t + e_t, \qquad t \in \mathcal{T}_j,

where :math:`\Lambda_j` is the loading matrix in regime
:math:`\mathcal{T}_j`. The generators differ in how they construct
regime-specific loading matrices:

* **Singular Shift:** the loading matrix is perturbed by independent
  Gaussian noise with standard deviation ``shift_std``.
* **Singular Independent:** loading matrices are drawn independently across
  regimes, with entry variance :math:`1/r`.
* **Rotational:** the preceding loading matrix is multiplied by the transpose
  of a nonsingular transformation. A supplied matrix is reused; otherwise,
  one is generated internally at each break.
* **Mixed:** each break uses the mechanism specified by ``break_types``.
  Singular breaks follow the selected ``method``; rotational breaks use the
  transformation described above.

The factor and idiosyncratic-error distributions follow the selected DGP.
The Shift and Rotational designs use stationary unit-variance Gaussian
AR(1) factors and default error standard deviation :math:`\sqrt{r}`.
The Independent design uses unit-variance factor innovations and default
error standard deviation ``1``. The Mixed design follows its ``method``.
The ``noise_std`` argument overrides the default error scale; setting it to
zero removes idiosyncratic noise. For further parameter details, see the
individual function signatures in the :doc:`api`.

Return values
^^^^^^^^^^^^^

Each generator returns ``(X, breakpoints)``:

* ``X``: a NumPy array with shape ``(n_samples, n_features)``, with time
  observations in rows and cross-sectional units in columns.
* ``breakpoints``: a list of true breakpoint positions, excluding the sample
  endpoint and using one-based observation indexing.

The number of breaks is ``len(breakpoints)``.

.. _tutorial-fred:

FRED-MD empirical example
~~~~~~~~~~~~~~~~~~~~~~~~~

The repository includes a multiple-break application using the December 2025
vintage of the FRED-MD monthly database. Its scripts are in
``examples/fred_md/``. They are not included in the installed package or
source distribution, so use a repository checkout to run this example.

Data and preprocessing
^^^^^^^^^^^^^^^^^^^^^^

The example uses the fixed `December 2025 CSV vintage
<https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/2025-12-md.csv>`_
published by the Federal Reserve Bank of St. Louis. The data file is not
included in the repository; it can be obtained in two ways, which give
identical results:

* **Download from the official URL** (default). The CSV is downloaded into
  memory. Internet access is required; an unsuccessful download raises an
  error.
* **Use a manually downloaded CSV.** Download the file from the link above
  and save it as ``examples/fred_md/data/FRED-MD_2025_12.csv``. No internet
  access is then needed.

To switch, keep one line active and comment out the other in
``examples/fred_md/run_fred_md_example.py``:

.. code-block:: python

   qml_panel = download_and_preprocess(source="url").copy()      # Option 1: download from the official URL
   # qml_panel = download_and_preprocess(source="local").copy()  # Option 2: use examples/fred_md/data/FRED-MD_2025_12.csv

When ``examples/fred_md/download_data.py`` is run on its own, the source is set
by the ``DATA_SOURCE`` lines near the top of that file. The data and
preprocessed panel are kept in memory.

The preprocessing workflow applies the transformation codes from the CSV,
removes the first two observations, treats outliers, fills missing values with
an EM factor model, and standardizes each series. It returns a pandas
DataFrame indexed by observation dates.

Run the complete example
^^^^^^^^^^^^^^^^^^^^^^^^

After installing ``fmbqml``, run the following command from the project root:

.. code-block:: console

   python examples/fred_md/run_fred_md_example.py

The script estimates a baseline multiple-break model, runs sensitivity
analyses for maximum break counts 4 through 7, and prints the information
criterion paths, sensitivity table, and breakpoint-classification table to
the console. No result CSV files are saved. The estimation and preprocessing
may take some time.

Run only the download and preprocessing step with:

.. code-block:: console

   python examples/fred_md/download_data.py

Fit the baseline model interactively
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

From a Python session started in the project root, the download function can
also supply the panel directly:

.. code-block:: python

   from examples.fred_md.download_data import download_and_preprocess
   from fmbqml import MultiBreakQML

   panel = download_and_preprocess()  # or download_and_preprocess(source="local")
   panel.index = panel.index.strftime("%Y-%m")

   model = MultiBreakQML(
       panel,
       max_break=5,
       max_factors=8,
       factor_criterion="IC2",
       trim_ratio=20 / len(panel),
   )
   result = model.estimate_breaks_jointly(min_break=0, classify=True)
   print(result.summary())
   print(result.format_ic_path_table())

The string index lets the result report the month corresponding to each
estimated breakpoint. The complete example also generates the sensitivity
and classification tables described above.
