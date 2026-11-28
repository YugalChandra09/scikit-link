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

For a customer-level prediction, put one customer ID per row in `X`.
Pass the customers, orders, order items and products tables in a `Database`
with their keys and relationships. The estimator follows those keys to compute
features for each customer.

[Website](https://scikit-link.rodrigo-arenas.com/) ·
[What is relational machine learning?](https://scikit-link.rodrigo-arenas.com/relational-machine-learning) ·
[Comparison with Featuretools, getML and skrub](https://scikit-link.rodrigo-arenas.com/compare/) ·
[Benchmarks](https://scikit-link.rodrigo-arenas.com/benchmarks) ·
[Documentation](https://scikit-link.rodrigo-arenas.com/stable/) ·
[Roadmap](https://scikit-link.rodrigo-arenas.com/roadmap)

## What you can do

| Task | How it works |
|---|---|
| Add order history to a scikit-learn pipeline | `RelationalFeaturizer` turns related rows into features such as order count and mean purchase amount, one row per customer. |
| Fit a classifier or regressor on related tables | Relational trees, random forests and gradient boosting learn which rows to count. A split can ask whether a customer placed any express order over a learned amount. |
| Group customers or find unusual ones, without labels | `RelationalKMeans` and `RelationalClusteringTree` cluster customers by their related rows; `RelationalIsolationForest` ranks the customers whose orders look unlike anyone else's. |
| Validate on held-out customers or later dates | Each fold learns its categories and thresholds from records linked to training customers. For dated records, set a cutoff per sample and use `TemporalCutoffSplit` to test on later dates. |
| Explain a prediction | `sklink.inspection` traces a customer's decision path, groups feature importances by table or column, and exports fitted rules as text or JSON. |
| Plot the schema and the model | `sklink.plotting` draws the tables and keys, a fitted tree, importances and the path of one prediction, as in the gallery below. |
| Use the tables you already have | A `Database` takes pandas, Polars or PyArrow tables, or dictionaries of NumPy columns, with composite keys and dated rows. |
| Add your own aggregations | Register a custom primitive, such as the spread between the largest and smallest order, and request it by name. |
| Save and deploy a model | `sklink.detach` drops the tables before pickling, and `sklink.rebind` attaches fresh tables to score new customers. |
| Fit faster | Install the `numba` extra to compile the tree loops, and set `n_jobs` to grow forest trees in parallel, with the same fitted model. |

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
