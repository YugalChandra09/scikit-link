<h1 align="center">
  <picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/content/public/brand/atlas-latente.svg" width="36%" align="middle" alt=""></picture>
  <picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/content/public/brand/scikit-link-wordmark.svg" width="45%" align="middle" alt="scikit-link"></picture>
</h1>

<p align="center">
  <a href="https://pypi.org/project/scikit-link/"><img src="https://img.shields.io/pypi/v/scikit-link?color=e8704e" alt="PyPI version"></a>
  <a href="https://pypi.org/project/scikit-link/"><img src="https://img.shields.io/pypi/pyversions/scikit-link" alt="Python versions"></a>
  <a href="https://github.com/rodrigo-arenas/scikit-link/actions/workflows/ci.yml"><img src="https://github.com/rodrigo-arenas/scikit-link/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://scikit-link.rodrigo-arenas.com/stable/"><img src="https://img.shields.io/badge/docs-stable-2f6f5e" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/pypi/l/scikit-link" alt="License: MIT"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
</p>

**Machine learning on multiple related tables, with the scikit-learn API.**

Use scikit-link when each prediction depends on many related rows in other
tables: a customer and their orders, a patient and their visits, a machine
and its sensor readings, an account and its transactions. Put one entity key
per row in `X`, and pass the tables, their keys and their relationships in a
`Database`. The estimators follow those keys to learn from the related rows of
each entity, inside ordinary scikit-learn pipelines and cross-validation.

[Website](https://scikit-link.rodrigo-arenas.com/) ·
[What is relational machine learning?](https://scikit-link.rodrigo-arenas.com/relational-machine-learning) ·
[Comparison with Featuretools, getML and skrub](https://scikit-link.rodrigo-arenas.com/compare/) ·
[Benchmarks](https://scikit-link.rodrigo-arenas.com/benchmarks) ·
[Documentation](https://scikit-link.rodrigo-arenas.com/stable/) ·
[Roadmap](https://scikit-link.rodrigo-arenas.com/roadmap)

## What you can do

| Task | How it works |
|---|---|
| Turn related rows into features for any estimator | `RelationalFeaturizer` aggregates the related rows of each entity into columns, such as the number of visits or the mean transaction amount, one row per sample, for any scikit-learn model. |
| Classify or regress directly on related tables | Relational decision trees, random forests and gradient boosting learn which related rows to aggregate while they fit. A split can ask whether an entity has any related row above a learned threshold within a learned category. |
| Cluster entities or find anomalies, without labels | `RelationalKMeans` and `RelationalClusteringTree` group entities by their related rows; `RelationalIsolationForest` ranks the entities whose related rows look unlike anyone else's. |
| Prepare the tables with scikit-learn | `TransformedTablesEstimator` fits scikit-learn transformers, such as a text embedding or a scaler, on the related rows that the training samples reach, and the model learns from the transformed tables. |
| Predict at a point in time without leakage | Give each sample a cutoff date so only earlier rows are used, and validate on later periods with `TemporalCutoffSplit`. Every fold learns its categories and thresholds from its training samples only. |
| Explain a prediction | `sklink.inspection` traces the decision path of one sample, groups feature importances by table or column, and exports fitted rules as text or JSON. |
| Plot the schema and the model | `sklink.plotting` draws the tables and keys, a fitted tree, importances and the path of one prediction, as in the gallery below. |
| Use the tables you already have | A `Database` takes pandas, Polars or PyArrow tables, dictionaries of NumPy columns, or Parquet file paths, read one column at a time to keep memory low on large tables. Composite keys, several levels of relationships and dated rows are supported. |
| Add your own aggregations | Register a custom primitive, such as the spread between the largest and smallest value, and request it by name. |
| Save and deploy a model | `sklink.detach` drops the tables before pickling, and `sklink.rebind` attaches fresh tables to score new entities. |
| Fit faster | Install the `numba` extra to compile the tree loops, and set `n_jobs` to grow forest trees in parallel, with the same fitted model. |

The examples below use a small shop, with customers, orders, order items and
products, because it is easy to follow; the same code applies to any tables
linked by keys.

## Plot gallery

These four `sklink.plotting` displays use the customers and orders from
`sklink.datasets.load_shop()`. The target marks customers who placed at least
three orders. Select a figure for the full-size view or see how to create it
in the [plotting reference](https://scikit-link.rodrigo-arenas.com/stable/api/sklink.plotting).

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/schema.png"><picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/schema.png" width="100%" alt="The customer primary key links 24 customers to 56 orders."></picture></a><br>
      <strong>Database schema</strong>
    </td>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/tree.png"><picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/tree.png" width="100%" alt="The selected customer follows the branch for more than 2.5 orders."></picture></a><br>
      <strong>Decision tree</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/importance.png"><picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/importance.png" width="100%" alt="A flow diagram breaks down forest importance by table, column and aggregation."></picture></a><br>
      <strong>Feature importance</strong>
    </td>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/explanation.png"><picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/explanation.png" width="100%" alt="Order count occurs on 10 of the 16 decision paths for this customer."></picture></a><br>
      <strong>One prediction</strong>
    </td>
  </tr>
</table>

## Example

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rodrigo-arenas/scikit-link/blob/main/examples/quickstart.ipynb)

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklink.datasets import make_relational_classification
from sklink.feature_extraction import RelationalFeaturizer
from sklink.inspection import export_text
from sklink.tree import RelationalDecisionTreeClassifier

# A Database of customers, orders, order items and products, and X with one
# row per customer. Build your own with sklink.Database(tables=...,
# primary_keys=..., relationships=[("orders.customer_id", "customers.customer_id")]).
db, X, y = make_relational_classification(1000, signal="conditional", random_state=0)

# 1. Relational features for any scikit-learn estimator.
pipe = make_pipeline(
    RelationalFeaturizer(db, entity="customers", key="customer_id"),
    HistGradientBoostingClassifier(),
)
print(f"accuracy {cross_val_score(pipe, X, y, cv=5).mean():.3f}")

# 2. A decision tree that learns conditions across tables.
tree = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", max_depth=2
)
print(export_text(tree.fit(X, y)))
```

<!-- output -->
```text
accuracy 0.960
|--- exists(orders[amount > 100.06 & type == 'express']) <= 0.500
|   |--- class: 0
|--- exists(orders[amount > 100.06 & type == 'express']) >  0.500
|   |--- class: 1
```

## How it compares

| | scikit-link | Featuretools | getML community | skrub |
|---|---|---|---|---|
| scikit-learn estimator API | Yes | Partial | No | Yes |
| Learns conditions inside aggregations | Yes | No | No | No |
| Native trees, forests and gradient boosting on related tables | Yes | No | No | No |
| Install on Windows and macOS without Docker | Yes | Yes | No | Yes |

skrub and scikit-link are meant to work together. The
[comparison page](https://scikit-link.rodrigo-arenas.com/compare/) explains when
to use each one.

## Installation

scikit-link requires Python 3.12 or later. Install it from PyPI:

```bash
pip install "scikit-link[pandas]"
```

The extra installs pandas, which the examples use; `[polars]`, `[pyarrow]` and
`[numba]` are the other extras.

The distribution is called `scikit-link` and the import is `sklink`:

```python
import sklink

sklink.show_versions()
```

## Get involved

- Discuss your table schema or a migration from Featuretools in
  [GitHub Discussions](https://github.com/rodrigo-arenas/scikit-link/discussions).
- Bugs and ideas go to
  [Issues](https://github.com/rodrigo-arenas/scikit-link/issues).
- [CONTRIBUTING.md](CONTRIBUTING.md) covers the development setup, the checks
  and the testing policy. Security reports follow [SECURITY.md](SECURITY.md).

## Citing

If scikit-link helps your research, please cite it. GitHub's "Cite this
repository" button reads [CITATION.cff](CITATION.cff); in BibTeX:

```bibtex
@software{arenas_scikit_link,
  author  = {Arenas, Rodrigo},
  title   = {scikit-link: Machine learning on multiple related tables, with the scikit-learn API},
  year    = {2026},
  url     = {https://github.com/rodrigo-arenas/scikit-link},
  license = {MIT}
}
```

## License

[MIT](LICENSE)
