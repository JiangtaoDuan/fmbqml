API reference
=============

The public API consists of model classes, result classes, simulation
functions, and documented low-level functions. Objects that are not listed
on this page, including the ``fmbqml._utils`` package and names that begin
with an underscore, are internal and may change without notice.

Design
------

``fmbqml`` follows a model/result design similar to ``statsmodels``. A model
object (``SingleBreakQML`` or ``MultiBreakQML``) holds a validated panel and
its configuration. Each analysis method returns a new result object
(``SingleBreakResults`` or ``MultiBreakResults``), which is an immutable
snapshot: later calls on the model never change it. Configuration is read
with ``get_params()`` and changed with ``set_params()``; changing the
configuration or the data clears all cached quantities. Model and result
objects can be saved with the standard :mod:`pickle` module.

Model classes
-------------

SingleBreakQML
~~~~~~~~~~~~~~

.. autoclass:: fmbqml.SingleBreakQML
   :class-doc-from: both
   :members: lr_test, estimate_breakpoint, classify_break, get_data, get_factor_estimates, get_params, set_data, set_params, factors, factor_loadings, X
   :inherited-members:
   :member-order: alphabetical

Basic usage
^^^^^^^^^^^

The following example illustrates single-break LR testing and access to the
result object. ``X`` denotes a user-provided panel with shape ``(T, N)``.

.. code-block:: python

   from fmbqml import SingleBreakQML

   model = SingleBreakQML(X)
   result = model.lr_test()

   print(result)
   print(result.summary())

   if result.reject_null:
       print("Accepted breakpoint:", result.breakpoint)
   else:
       print("Candidate breakpoint under H1:", result.candidate_breakpoint)

MultiBreakQML
~~~~~~~~~~~~~

.. autoclass:: fmbqml.MultiBreakQML
   :class-doc-from: both
   :members: estimate_breaks_jointly, joint_sup_lr_test, classify_joint_breaks, get_data, get_factor_estimates, get_params, set_data, set_params, factors, factor_loadings, X
   :inherited-members:
   :member-order: alphabetical

Factor normalization
^^^^^^^^^^^^^^^^^^^^

``factors`` and the ``F_hat`` returned by ``get_factor_estimates()`` use
the principal-component scaling of ``estimate_panel_factors()``. For
``T < N``, the factors satisfy :math:`F^\mathsf{T}F/T = I` up to numerical
precision. For ``T >= N``, the loadings are normalized instead, and the
factor second-moment matrix is not generally the identity. In contrast,
``SingleBreakQML`` returns factor-normalized estimates.

``joint_sup_lr_test()`` normalizes the estimated factors internally before
computing the test. ``estimate_breaks_jointly()`` constructs its own
normalized factors from the panel; they are separate from the model's cached
``factors``. These procedures do not change the factors returned by the
property or ``get_factor_estimates()``.

Basic usage
^^^^^^^^^^^

The following example illustrates joint QML estimation and joint sup-LR
testing for a prespecified number of breaks. ``X`` denotes a user-provided
panel with shape ``(T, N)``.

.. code-block:: python

   from fmbqml import MultiBreakQML

   model = MultiBreakQML(X, max_break=5)

   estimate = model.estimate_breaks_jointly()
   print(estimate.summary())

   test = model.joint_sup_lr_test(n_breaks=2)
   print(test.summary())

   if test.reject_null:
       print("Accepted breakpoints:", test.breakpoints)
   else:
       print("Candidate breakpoints under H1:", test.candidate_breakpoints)

Result classes
--------------

Analysis methods return independent result snapshots. Use their attributes to
inspect results, ``summary()`` for a detailed report, and plotting methods to
visualize stored results.

The object returned by ``summary()`` can be rendered explicitly as plain
text, HTML, or LaTeX:

.. code-block:: python

   report = result.summary()
   text = report.as_text()
   html = report.as_html()
   latex = report.as_latex()

``print(report)`` uses the plain-text representation. Notebook frontends can
also use the report's HTML or LaTeX rich-display representations. Rendering
depends on the frontend; in particular, some frontends do not support the
LaTeX table environments produced by ``as_latex()``.

SingleBreakResults
~~~~~~~~~~~~~~~~~~

``SingleBreakResults`` stores the output of single-break LR testing or direct
QML breakpoint estimation. Its main attributes are grouped below for easier
reference:

* **Test information:** ``test_type``, ``test_statistic``, ``critical_value``,
  ``reject_null``, and ``significance_level``.
* **Breakpoint information:** ``breakpoint``, ``candidate_breakpoint``,
  ``break_type``, ``search_range``, ``candidate_breaks``, ``break_label``, and
  ``candidate_break_label``.
* **Factor information:** ``estimated_factors``, ``factor_criterion``, and
  ``max_factors``.
* **Classification information:** ``break_types``, ``regime_boundaries``,
  ``regime_factors``, ``n_regimes``, and ``classification_criteria``.
* **Diagnostic information:** ``lr_profile`` and ``qml_profile``.
* **Sample and computation information:** ``T``, ``N``, ``trim_ratio``,
  ``runtime_seconds``, ``random_state``, ``monte_carlo_replications``, and
  ``grid_size``.

``test_type`` is ``lr_test`` for an LR test and ``estimate_breakpoint`` for
direct QML breakpoint estimation.

Use ``to_frame()`` for a data frame with one row per reported breakpoint and
``to_dict()`` for the documented result fields as a dictionary
(``to_dict(include_diagnostics=True)`` includes stored non-private diagnostic
fields). The documented fields have the same values in both modes. Its compact
display marks the start of internal diagnostics, and the original classification
records are available under ``classification_records``. These internal details
are intended for debugging and reproducibility checks.
In terminal and notebook displays, ``to_frame()`` hides the index and, when no
meaningful labels are available, the label column. The data frame retains its
index and label values. For classified breaks, ``factors_before`` and
``factors_after`` give the estimated factor counts in the adjacent regimes;
``factors_combined`` gives the count for those regimes considered together.
The default dictionary omits missing fields and labels hidden in result displays. Use
``summary()`` for a detailed
report. ``plot_lr_profile()`` and
``plot_qml_profile()`` visualize the corresponding stored profiles.

.. autoclass:: fmbqml.SingleBreakResults
   :members:
   :inherited-members:
   :member-order: alphabetical

MultiBreakResults
~~~~~~~~~~~~~~~~~

``MultiBreakResults`` stores the output of joint QML estimation or joint
sup-LR testing. Its main attributes are grouped below for easier reference:

* **Test information:** ``test_type``, ``test_statistic``, ``critical_value``,
  ``reject_null``, and ``significance_level``.
* **Breakpoint information:** ``breakpoints``, ``candidate_breakpoints``,
  ``break_labels``, ``candidate_break_labels``, and ``n_breaks``.
* **Classification information:** ``break_types``, ``regime_boundaries``,
  ``regime_factors``, ``n_regimes``, and ``classification_criteria``.
* **Model-selection information:** ``ic_path``, ``max_break``, ``min_break``,
  and ``min_segment_length``.
* **Factor information:** ``estimated_factors``, ``factor_criterion``, and
  ``max_factors``.
* **Sample and computation information:** ``T``, ``N``, ``trim_ratio``,
  ``runtime_seconds``, ``random_state``, ``monte_carlo_replications``, and
  ``grid_size``.

``test_type`` is ``joint_sup_lr`` for a joint LR test and ``mqml_joint`` for
joint QML estimation.

Use ``to_frame()`` for a data frame with one row per reported breakpoint and
``to_dict()`` for the documented result fields as a dictionary
(``to_dict(include_diagnostics=True)`` includes stored non-private diagnostic
fields). The documented fields have the same values in both modes. Its compact
display marks the start of internal diagnostics, and the original classification
records are available under ``classification_records``. These internal details
are intended for debugging and reproducibility checks.
In terminal and notebook displays, ``to_frame()`` hides the index and, when no
meaningful labels are available, the label column. The data frame retains its
index and label values. For classified breaks, ``factors_before`` and
``factors_after`` give the estimated factor counts in the adjacent regimes;
``factors_combined`` gives the count for those regimes considered together.
The default dictionary omits missing fields and labels hidden in result displays. Use
``summary()`` for a detailed
report. ``format_ic_path_table()`` provides
a formatted text representation of the information-criterion path, while
``plot_ic_path()`` visualizes the stored path without rerunning the estimation.

.. autoclass:: fmbqml.MultiBreakResults
   :members:
   :inherited-members:
   :member-order: alphabetical

Simulation functions
--------------------

The generators return ``(X, breakpoints)``. The breakpoint list excludes the
sample endpoint; its length is the number of breaks.

.. autofunction:: fmbqml.datasets.sim_singular_shift

.. autofunction:: fmbqml.datasets.sim_singular_indep

.. autofunction:: fmbqml.datasets.sim_rotational

.. autofunction:: fmbqml.datasets.sim_mixed

Low-level functions
-------------------

These functions operate directly on panels or estimated factors. They are
the building blocks of the model classes and are useful for simulation
studies and custom procedures.

Factor estimation
~~~~~~~~~~~~~~~~~

.. autofunction:: fmbqml.factor_tools.bai_ng_factor_count

.. autofunction:: fmbqml.factor_tools.estimate_panel_factors

.. autofunction:: fmbqml.factor_tools.estimate_panel_factor_norm

.. autofunction:: fmbqml.factor_tools.normalize_factor_criterion

.. autofunction:: fmbqml.factor_tools.get_criterion_name

Single-break building blocks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: fmbqml.single_break.calculate_break_range

.. autofunction:: fmbqml.single_break.compute_single_break_qml_profile

Multiple-break building blocks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: fmbqml.multiple_break.compute_min_segment_length

.. autofunction:: fmbqml.multiple_break.build_qml_cost_matrix

.. autofunction:: fmbqml.multiple_break.find_min_qml

Critical values and long-run covariance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: fmbqml.statistical_tools
   :members:
   :member-order: alphabetical

Break classification
~~~~~~~~~~~~~~~~~~~~

.. autofunction:: fmbqml.break_tools.classify_breakpoint_result
