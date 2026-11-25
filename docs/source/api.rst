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

MultiBreakQML
~~~~~~~~~~~~~

.. autoclass:: fmbqml.MultiBreakQML
   :class-doc-from: both
   :members: estimate_breaks_jointly, joint_sup_lr_test, classify_joint_breaks, get_data, get_factor_estimates, get_parameters, set_data, set_parameters, factors_, factor_loadings_, X
   :member-order: alphabetical
   :show-inheritance:

Result classes
--------------

Analysis methods return independent result snapshots. Use their attributes to
inspect results, ``summary()`` for a detailed report, and plotting methods to
visualize stored results.

SingleBreakResults
~~~~~~~~~~~~~~~~~~

Use ``break_type`` for the classification and ``lr_profile`` or
``qml_profile`` for the corresponding profile table. The statistic and
objective values are available in the ``lr_statistic`` and
``qml_objective`` columns, respectively.

.. autoclass:: fmbqml.single_break.results.SingleBreakResults
   :members:
   :member-order: alphabetical

MultiBreakResults
~~~~~~~~~~~~~~~~~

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
