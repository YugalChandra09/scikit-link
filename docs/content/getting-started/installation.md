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
[quickstart notebook in Colab](https://colab.research.google.com/github/rodrigo-arenas/scikit-link/blob/main/examples/quickstart.ipynb)
includes its own setup.

### Other table formats {#optional-dependencies}

For Polars or PyArrow, replace `[pandas]` in the command with `[polars]` or
`[pyarrow]`. If you pass dictionaries of NumPy columns, you can omit the
extra. NumPy, SciPy and scikit-learn install with the package.

## Check the installation

In a Python session or notebook using the same environment, import the package
as `sklink` and display the installed versions.

```python
import sklink

sklink.show_versions()
```

Continue with the [shop quickstart](./quickstart). If the import fails in a
notebook, check that its kernel uses the environment where you ran pip.

## Faster trees, forests and boosting {#numba}

Optional. Skip this until fitting trees feels slow.

Add the `[numba]` extra, for example `[pandas,numba]`, to compile the inner
loops of relational trees, forests and gradient boosting with [Numba](https://numba.pydata.org/).
The models and predictions are exactly the same as without it. The first fit
in a new environment compiles the loops once and caches them on disk. Each
worker process loads Numba once, which takes about a second and 100 MB. For a
small forest fitted with `n_jobs`, that cost can outweigh the speedup;
`sklink.set_config(tree_kernels="numpy")` skips Numba. Free-threaded Python builds and
Intel Macs, where Numba has no wheels, use the NumPy loops. See
[fit faster](../cookbook/performance) for the other ways to save time.
