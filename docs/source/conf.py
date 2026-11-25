"""Sphinx configuration for the fmbqml documentation."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import fmbqml  # noqa: E402

project = "fmbqml"
author = "Liting Chen, Jiangtao Duan, and Xu Han"
year = "2026"
copyright = f"{year}, {author}"
release = fmbqml.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]

autosummary_generate = True
autodoc_class_signature = "mixed"
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}

napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True

if (
    os.environ.get("READTHEDOCS") == "True"
    or os.environ.get("FMBQML_DOCS_INTERSPHINX") == "1"
):
    intersphinx_mapping = {
        "python": ("https://docs.python.org/3", None),
        "numpy": ("https://numpy.org/doc/stable/", None),
        "pandas": ("https://pandas.pydata.org/docs/", None),
        "matplotlib": ("https://matplotlib.org/stable/", None),
    }
else:
    intersphinx_mapping = {}

html_theme = "furo"
html_title = f"{project} {release} documentation"
html_static_path = []
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


def _expand_api_navigation(app, pagename, templatename, context, doctree):
    """Include API sections and members in Furo's expandable navigation."""
    from furo.navigation import get_navigation_tree

    if "toctree" in context:
        tree = context["toctree"](
            collapse=False, titles_only=False, maxdepth=6, includehidden=True
        )
        context["furo_navigation_tree"] = get_navigation_tree(tree)


def setup(app):
    app.connect("html-page-context", _expand_api_navigation, priority=600)
