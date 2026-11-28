---
title: "Installation: pip and optional dependencies"
description: Install scikit-link with pip, add pandas, Polars or PyArrow support, and check the installed versions.
pageClass: steps-page
---

# Installation

scikit-link requires Python 3.12 or later. It installs NumPy, SciPy,
scikit-learn, narwhals and DuckDB as dependencies.

## Development version

There is no release on PyPI yet. Install the development version from the
repository:

```bash
pip install "scikit-link @ git+https://github.com/rodrigo-arenas/scikit-link"
```

## Optional dependencies

pandas, Polars and PyArrow are optional. Install the one that holds your tables:

```bash
pip install "scikit-link[pandas] @ git+https://github.com/rodrigo-arenas/scikit-link"
```

The available extras are `pandas`, `polars` and `pyarrow`. The examples in
this documentation use pandas.

## Check the installation

```python
import sklink

sklink.show_versions()
```

The report lists the versions of Python, scikit-link and its dependencies.
Include it when you open a bug report.

Next: train your first models in the [quickstart](./quickstart).
