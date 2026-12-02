# Copyright 2026 Quantinuum
"""Configuration file for the Sphinx documentation builder."""

# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import sys
from datetime import datetime

# Alias needed here to prevent naming clash with something else sphinx is doing.
from importlib.metadata import version as check_version

from docutils import nodes
from sphinx import addnodes
from sphinx_autodoc_typehints import resolve_type_guarded_imports

# Checking the version used in the Python environment means that pyproject.toml
#  serves as the single source of truth for the version of zixy.


project = f"zixy-py v{check_version('zixy')}"
copyright = f"{datetime.now().year}, Quantinuum"
author = "Quantinuum"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_nb",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx.ext.intersphinx",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
]

suppress_warnings = [
    "sphinx_autodoc_typehints.guarded_import",  # suppress warnings about typecheck-time imports
]

templates_path = ["_templates"]

napoleon_google_docstring = True
napoleon_use_param = False  # don't show parameter types in description (they're in the signature)
napoleon_use_rtype = False  # don't show return types in description (they're in the signature)

typehints_use_signature = True  # show parameter types in signature
typehints_use_signature_return = True  # show return type in signature
typehints_document_rtype = False
typehints_fully_qualified = True

autosummary_generate = True
autosummary_ignore_module_all = False  # Respect __all__ if specified

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "source_repository": "https://github.com/quantinuum/zixy",
    "source_branch": "main",
    "source_directory": "zixy-py/docs/",
}

# --- MyST-NB config ---
# https://myst-nb.readthedocs.io/en/latest/configuration.html
nb_execution_mode = "off"
# --------------------------


exclude_patterns = [
    "_build",
    "build/**",
    "**.ipynb_checkpoints",
    "**.pyc",
    "**.py",
    ".venv",
    ".env",
    "README.md",
    "**/README.md",
    ".jupyter_cache",
    "jupyter_execute",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "sympy": ("https://docs.sympy.org/latest/", None),
}


def resolve_factory_returns(doctree):
    """Show the concrete return type configured by each container family."""
    factories = {
        "new_string": "string_type",
        "new_term": "term_type",
        "to_strings": "strings_type",
        "to_terms": "terms_type",
    }
    for signature in doctree.findall(addnodes.desc_signature):
        member = signature.get("fullname", "").rsplit(".", 1)[-1]
        if member not in factories:
            continue
        module = sys.modules.get(signature.get("module"))
        cls = getattr(module, signature.get("class", ""), None)
        result = getattr(cls, factories[member], None)
        if not isinstance(result, type):
            continue
        for annotation in signature.findall(addnodes.desc_returns):
            ref = addnodes.pending_xref(
                refdomain="py",
                reftype="class",
                reftarget=f"{result.__module__}.{result.__qualname__}",
            )
            ref += nodes.Text(result.__name__)
            annotation[:] = [ref]


def resolve_imported_types(app, doctree):
    """Resolve short type references using the documenting module's imports."""
    resolve_factory_returns(doctree)
    for node in doctree.findall(addnodes.pending_xref):
        target = node.get("reftarget", "")
        if node.get("refdomain") != "py" or "." in target:
            continue
        module = sys.modules.get(node.get("py:module"))
        # Inherited signatures use the globals of the module defining the method.
        signature = node.parent
        while signature is not None and not isinstance(signature, addnodes.desc_signature):
            signature = signature.parent
        cls = getattr(module, signature.get("class", ""), None) if signature is not None else None
        if isinstance(cls, type):
            member = signature.get("fullname", "").rsplit(".", 1)[-1]
            for base in cls.__mro__:
                if member in vars(base):
                    module = sys.modules[base.__module__]
                    break
        obj = getattr(module, target, None)
        # A concrete family specialises the container types in inherited signatures.
        if isinstance(cls, type) and isinstance(obj, type):
            family = sys.modules.get(cls.__module__.rpartition(".")[0])
            concrete = getattr(family, target, None)
            if isinstance(concrete, type) and issubclass(concrete, obj):
                obj = concrete
        if (
            isinstance(obj, type)
            and obj.__module__.startswith("zixy.")
            and obj.__module__ != getattr(module, "__name__", None)
        ):
            node["reftarget"] = f"{obj.__module__}.{obj.__qualname__}"


def resolve_signature_imports(app, obj, bound_method):
    """Make guarded annotation imports available before autodoc formats the signature."""
    if (getattr(obj, "__module__", None) or "").startswith("zixy."):
        resolve_type_guarded_imports(app.config.autodoc_mock_imports, obj)


def setup(app):
    """Resolve imported types before Sphinx searches for cross-reference targets."""
    app.connect("autodoc-before-process-signature", resolve_signature_imports)
    app.connect("doctree-read", resolve_imported_types)
