API reference
============= 

The public API consists of model classes, result classes, and simulation
functions. Select a section below to inspect signatures, parameters,
attributes, and methods.

Model classes
-------------

SingleBreakQML
~~~~~~~~~~~~~~

.. autoclass:: fmbqml.SingleBreakQML
   :class-doc-from: both
   :members: lr_test, estimate_breakpoint, classify_break, get_data, get_factor_estimates, get_parameters, set_data, set_parameters, factors_, factor_loadings_, X
   :member-order: alphabetical
   :show-inheritance:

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
   :members: estimate_breaks_jointly, joint_sup_lr_test, classify_joint_breaks, get_data, get_factor_estimates, get_parameters, set_data, set_parameters, factors_, factor_loadings_, X
   :member-order: alphabetical
   :show-inheritance:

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
* **Diagnostic information:** ``lr_profile``, ``qml_profile``, and
  ``classification_criteria``.
* **Sample and computation information:** ``T``, ``N``, ``trim_ratio``,
  ``runtime_seconds``, ``random_state``, ``monte_carlo_replications``, and
  ``grid_size``.

Use ``summary()`` for a detailed report. ``plot_lr_profile()`` and
``plot_qml_profile()`` visualize the corresponding stored profiles.

.. autoclass:: fmbqml.single_break.results.SingleBreakResults
   :members:
   :member-order: alphabetical

MultiBreakResults
~~~~~~~~~~~~~~~~~

``MultiBreakResults`` stores the output of joint QML estimation or joint
sup-LR testing. Its main attributes are grouped below for easier reference:

* **Test information:** ``test_type``, ``test_statistic``, ``critical_value``,
  ``reject_null``, and ``significance_level``.
* **Breakpoint information:** ``breakpoints``, ``candidate_breakpoints``,
  ``break_labels``, ``candidate_break_labels``, ``break_types``, and
  ``n_breaks``.
* **Model-selection information:** ``ic_path``, ``max_break``, ``min_break``,
  and ``min_segment_length``.
* **Factor information:** ``estimated_factors``, ``factor_criterion``, and
  ``max_factors``.
* **Sample and computation information:** ``T``, ``N``, ``trim_ratio``,
  ``runtime_seconds``, ``random_state``, ``monte_carlo_replications``, and
  ``grid_size``.

Use ``summary()`` for a detailed report. ``format_ic_path_table()`` provides
a formatted text representation of the information-criterion path, while
``plot_ic_path()`` visualizes the stored path without rerunning the estimation.

.. autoclass:: fmbqml.multiple_break.results.MultiBreakResults
   :members:
   :member-order: alphabetical

Simulation functions
--------------------

The generators return ``(X, breakpoints)``. The breakpoint list excludes the
sample endpoint; its length is the number of breaks.

.. autofunction:: fmbqml.datasets.sim_singular_shift

.. autofunction:: fmbqml.datasets.sim_singular_indep

.. autofunction:: fmbqml.datasets.sim_rotational

.. autofunction:: fmbqml.datasets.sim_mixed
