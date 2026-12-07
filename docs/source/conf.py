import inspect
import os
import sys
import pathlib
import optistep as opti

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'OptiStepLib'
copyright = '2025, G. Aaron Rios'
author = 'G. Aaron Rios'
release = '0.1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

# Make the repo root importable (e.g. `from examples...`) both here and in the
# Jupyter kernels that jupyter-execute spawns, which inherit PYTHONPATH.
_repo_root = str(pathlib.Path(__file__).resolve().parents[2])
sys.path.insert(0, _repo_root)
os.environ["PYTHONPATH"] = os.pathsep.join(
    p for p in [_repo_root, os.environ.get("PYTHONPATH", "")] if p
)

# Custom extensions
sys.path.insert(0, os.path.abspath('_ext'))

def setup(app):
    app.add_css_file('custom.css')

# Add any Sphinx extension module names here, as strings.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.extlinks",
    "sphinxarg.ext",
    "sphinx_design",
    "jupyter_sphinx",
    "sphinxcontrib.bibtex",
    "sphinx_copybutton",
    "coverage_report",  # Custom coverage script in _ext/
]

bibtex_bibfiles = ["help_and_reference/references.bib"]
bibtex_default_style = "unsrt"
bibtex_reference_style = "label"

templates_path = ['_templates']
exclude_patterns = []



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_book_theme"
html_logo = "_static/OptiStepLib-removebg.png"
html_theme_options = {
    "logo": {"text": release},
    "content_footer_items": ["last-updated"],
    "navigation_depth": 4,
    "repository_url": "https://github.com/aaronriostx/optisteplib",
    "repository_branch": "dev",
    "path_to_docs": "docs/source/",
    "use_source_button": True,
    "collapse_navigation" : True,
    "launch_buttons": {},
    "home_page_in_toc": True,
    "use_repository_button": True,
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]