---
title: Install scikit-link
description: Install the development version of scikit-link, choose the table format you use, and check the installation.
pageClass: steps-page
---

# Install scikit-link {#installation}

**The quickstart needs Python 3.12 or later and pandas. Install the development
version from GitHub with Git available on your machine.**

## Install for the tutorials {#development-version}

Run this command in the Python environment you will use for the examples.

```bash
python -m pip install "scikit-link[pandas] @ git+https://github.com/rodrigo-arenas/scikit-link"
```

If you prefer to try the package in a browser, the
[quickstart notebook in Colab](https://colab.research.google.com/github/rodrigo-arenas/scikit-link/blob/main/examples/quickstart.ipynb)
includes its own setup.

### Other table formats {#optional-dependencies}

For Polars or PyArrow, replace `[pandas]` in the command with `[polars]` or
`[pyarrow]`. If you pass dictionaries of NumPy columns, you can omit the
extra. NumPy, SciPy, scikit-learn, narwhals and DuckDB install with the package.

## Check the installation

In a Python session or notebook using the same environment, import the package
as `sklink` and display the installed versions.

```python
import sklink

sklink.show_versions()
```

Continue with the [shop quickstart](./quickstart). If the import fails in a
notebook, check that its kernel uses the environment where you ran pip.
