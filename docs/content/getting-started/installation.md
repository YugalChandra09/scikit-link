---
title: Install scikit-link
description: Install scikit-link from PyPI, choose the table format you use, and check the installation.
pageClass: steps-page
---

# Install scikit-link {#installation}

**scikit-link needs Python 3.12 or later, and the tutorials also need
pandas. Install it from PyPI with pip.**

## Install for the tutorials {#install}

Run this command in the Python environment you will use for the examples.

```bash
python -m pip install "scikit-link[pandas]"
```

If you prefer to try the package in a browser, the
[0.1.0 quickstart notebook in Colab](https://colab.research.google.com/github/rodrigo-arenas/scikit-link/blob/c2bfafbf4c192bbdb47773c40e4cc690678f05b0/examples/quickstart.ipynb)
includes its own setup.

### Other table formats {#optional-dependencies}

For Polars or PyArrow, replace `[pandas]` in the command with `[polars]` or
`[pyarrow]`. If you pass dictionaries of NumPy columns, you can omit the
extra. NumPy, SciPy and scikit-learn install with the package. On supported platforms pip also installs Numba.

## Check the installation

In a Python session or notebook using the same environment, import the package
as `sklink` and display the installed versions.

```python
import sklink

sklink.show_versions()
```

The [stable documentation](https://scikit-link.rodrigo-arenas.com/stable/) follows the latest published release. The [development documentation](https://scikit-link.rodrigo-arenas.com/dev/) follows `main`. After 0.1.0, the development version of `show_versions()` also reports CPU count and thread settings for OpenMP, BLAS and Numba. Include that output when comparing training times between machines.

Continue with the [shop quickstart](./quickstart). If the import fails in a
notebook, check that its kernel uses the environment where you ran pip.

## Faster trees, forests and boosting {#numba}

On supported platforms, [Numba](https://numba.pydata.org/) compiles the inner loops of relational trees, forests and
gradient boosting. The models and predictions are exactly the same as with
the NumPy loops. The first fit in a new environment compiles the loops once
and caches them on disk. Each worker process loads Numba once, which takes
about a second and 100 MB. For a small forest fitted with `n_jobs`, that cost
can outweigh the speedup; `sklink.set_config(tree_kernels="numpy")` skips
Numba.

The dependency markers omit Numba on Intel macOS and on Python 3.16 and
later. Free-threaded Python builds use the NumPy loops even if Numba is
installed. See [fit faster](../cookbook/performance) for how to compare
runtime and memory on your own data.
