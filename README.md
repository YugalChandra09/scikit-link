<h1 align="center">
  <picture><source srcset="docs/content/public/brand/atlas-latente.svg"><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/content/public/brand/atlas-latente.svg" width="36%" align="middle" alt=""></picture>
  <picture><source srcset="docs/content/public/brand/scikit-link-wordmark.svg"><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/content/public/brand/scikit-link-wordmark.svg" width="45%" align="middle" alt="scikit-link"></picture>
</h1>

**Machine learning on multiple related tables, with the scikit-learn API.**

For a customer-level prediction, put one customer ID per row in `X`.
Pass the customers, orders, order items and products tables in a `Database`
with their keys and relationships. The estimator follows those keys to compute
features for each customer.

[Website](https://scikit-link.rodrigo-arenas.com/) ·
[What is relational machine learning?](https://scikit-link.rodrigo-arenas.com/relational-machine-learning) ·
[Comparison with Featuretools, getML and skrub](https://scikit-link.rodrigo-arenas.com/compare/) ·
[Benchmarks](https://scikit-link.rodrigo-arenas.com/benchmarks) ·
[Documentation](https://scikit-link.rodrigo-arenas.com/dev/) ·
[Roadmap](https://scikit-link.rodrigo-arenas.com/roadmap)

## What you can do

| Task | How it works |
|---|---|
| Add order history to a scikit-learn pipeline | `RelationalFeaturizer` turns related rows into features such as order count and mean purchase amount, one row per customer. |
| Fit a classifier or regressor on related tables | Relational trees, random forests and gradient boosting learn which rows to count. A split can ask whether a customer placed any express order over a learned amount. |
| Group customers or find unusual ones, without labels | `RelationalKMeans` and `RelationalClusteringTree` cluster customers by their related rows; `RelationalIsolationForest` ranks the customers whose orders look unlike anyone else's. |
| Validate on held-out customers or later dates | Each fold learns its categories and thresholds from records linked to training customers. For dated records, set a cutoff per sample and use `TemporalCutoffSplit` to test on later dates. |
| Explain a prediction | `sklink.inspection` traces a customer's decision path, groups feature importances by table or column, and exports fitted rules as text or JSON. |

## Plot gallery

These four `sklink.plotting` displays use the customers and orders from
`sklink.datasets.load_shop()`. The target marks customers who placed at least
three orders. Select a figure for the full-size view or see how to create it
in the [plotting reference](https://scikit-link.rodrigo-arenas.com/dev/api/sklink.plotting).

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/schema.png"><picture><source srcset="docs/assets/readme/schema.png"><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/schema.png" width="100%" alt="The customer primary key links 24 customers to 56 orders."></picture></a><br>
      <strong>Database schema</strong>
    </td>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/tree.png"><picture><source srcset="docs/assets/readme/tree.png"><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/tree.png" width="100%" alt="The selected customer follows the branch for more than 2.5 orders."></picture></a><br>
      <strong>Decision tree</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/importance.png"><picture><source srcset="docs/assets/readme/importance.png"><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/importance.png" width="100%" alt="A flow diagram breaks down forest importance by table, column and aggregation."></picture></a><br>
      <strong>Feature importance</strong>
    </td>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/explanation.png"><picture><source srcset="docs/assets/readme/explanation.png"><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/explanation.png" width="100%" alt="Order count occurs on 10 of the 16 decision paths for this customer."></picture></a><br>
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
    RelationalFeaturizer(db, entity="customers", key="customer_id", conditional=True),
    HistGradientBoostingClassifier(),
)
print(f"accuracy {cross_val_score(pipe, X, y, cv=5).mean():.3f}")

# 2. A decision tree that learns conditions across tables.
tree = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", max_depth=2, max_conditions=2
)
print(export_text(tree.fit(X, y)))
```

<!-- output -->
```text
accuracy 0.961
|--- exists(orders[amount > 100.06 & type == 'express']) <= 0.500
|   |--- class: 0
|--- exists(orders[amount > 100.06 & type == 'express']) >  0.500
|   |--- class: 1
```

## How it compares

| | scikit-link (in development) | Featuretools | getML community | skrub |
|---|---|---|---|---|
| scikit-learn estimator API | Yes | Partial | No | Yes |
| Learns conditions inside aggregations | Yes | No | No | No |
| Native decision tree and forest on related tables | Yes | No | No | No |
| Install on Windows and macOS without Docker | Yes | Yes | No | Yes |

skrub and scikit-link are meant to work together. The
[comparison page](https://scikit-link.rodrigo-arenas.com/compare/) explains when
to use each one.

## Installation

scikit-link requires Python 3.12 or later. Until the first release, install the
development version from the repository:

```bash
pip install "scikit-link[pandas] @ git+https://github.com/rodrigo-arenas/scikit-link"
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

If scikit-link helps your research, please cite it with the metadata in
[CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE)
