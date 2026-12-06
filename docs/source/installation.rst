Installation
============

Python
------

``fmbqml`` requires Python 3.10 or later. Install it using pip, preferably
in a virtual environment:

.. code-block:: console

   python -m pip install fmbqml

The PyPI release may differ from the version documented here. To install the
version in a local source checkout, follow the instructions below.

Install from source
-------------------

To install from a local copy of the repository, run this command in the
project directory:

.. code-block:: console

   python -m pip install .

The source distribution excludes the repository's ``examples`` and ``docs``
directories. Obtain a repository checkout to run the standalone examples or
build the documentation locally.

For development, install the source in editable mode with the test, lint,
packaging, and documentation tools:

.. code-block:: console

   python -m pip install -e ".[dev]"

Check the installation
----------------------

Print the installed version to confirm that the package can be imported:

.. code-block:: console

   python -c "import fmbqml; print(fmbqml.__version__)"
