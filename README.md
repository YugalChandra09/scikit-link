# scikit-link

<picture>
  <source srcset="docs/content/public/brand/atlas-latente.svg">
  <img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/content/public/brand/atlas-latente.svg" width="400" alt="Atlas latente: a sample traced through related tables into a learned neighborhood.">
</picture>

**Machine learning on multiple related tables, with the scikit-learn API.**

Fit a model on customers *and* their orders, products and payments without
writing the joins and aggregations by hand. scikit-link searches aggregations
across the relationships between your tables (counts, means, shares, with
conditions), gives every feature and rule a readable name, and keeps
cross-validation free of leakage between folds.

[Website](https://scikit-link.rodrigo-arenas.com/) ·
[What is relational machine learning?](https://scikit-link.rodrigo-arenas.com/relational-machine-learning) ·
[Comparison with Featuretools, getML and skrub](https://scikit-link.rodrigo-arenas.com/compare/) ·
[Benchmarks](https://scikit-link.rodrigo-arenas.com/benchmarks) ·
[Documentation](https://scikit-link.rodrigo-arenas.com/dev/) ·
[Roadmap](https://scikit-link.rodrigo-arenas.com/roadmap)

> [!NOTE]
> scikit-link is in early development and has no release yet. The example below
> runs on the development version, and its output was produced by running it. The API can still change before the first release; watch the
> repository for releases.

## The problem

Most business data lives in several tables linked by keys. A customer is one row
in `customers` and many rows in `orders`. scikit-learn expects one row per
sample, so today you write the `groupby` and `merge` code yourself, guess which
aggregations matter, and hope none of them leaked information from the test
set.

scikit-link does that step for you, inside a normal scikit-learn workflow.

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
# primary_keys=..., relationships=[("orders.customer_id", "customers.id")]).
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
accuracy 0.962
|--- exists(orders[amount > 100.06 & type == 'express']) <= 0.500
|   |--- class: 0
|--- exists(orders[amount > 100.06 & type == 'express']) >  0.500
|   |--- class: 1
```

## Why scikit-link

| You need | scikit-link |
|---|---|
| Use the tables you already have | `X` has one row per sample; the related tables live in a `Database`. No denormalizing. |
| The scikit-learn tools you know | Designed for `Pipeline`, `GridSearchCV`, `cross_validate`, `BaggingClassifier`, `CalibratedClassifierCV` and `permutation_importance`, without wrappers. |
| A score you can trust | During `fit`, aggregations are learned only from rows reachable from the training samples. Dates are optional; when you declare a cutoff, nothing after it is used. |
| A model you can explain | Every feature and every split has a readable name, like `count(orders[type == 'express'])`. |
| Run it anywhere | CPU only, pure Python wheel, NumPy under the hood. No GPU, PyTorch, Docker or server. |

## How it compares

| | scikit-link (in development) | Featuretools | getML community | skrub |
|---|---|---|---|---|
| scikit-learn estimator API | Yes | Partial | No | Yes |
| Learns conditions inside aggregations | Yes | No | Paid editions | No |
| Native decision tree and forest on related tables | Yes | No | Paid editions | No |
| Install on Windows and macOS without Docker | Yes | Yes | No | Yes |

skrub and scikit-link are meant to work together. The
[comparison page](https://scikit-link.rodrigo-arenas.com/compare/) explains when
to use each one.

## Roadmap

- **First release**: `Database`, `RelationalFeaturizer`, relational decision tree and
  random forest (classification and regression), leakage-safe cross-validation,
  readable export of features and rules, synthetic datasets.
- **Next**: relational gradient boosting, loaders for RelBench tasks, public
  benchmarks.

Details: [roadmap](https://scikit-link.rodrigo-arenas.com/roadmap).

## Installation

scikit-link requires Python 3.12 or later. Until the first release, install the
development version from the repository:

```bash
pip install "scikit-link @ git+https://github.com/rodrigo-arenas/scikit-link"
```

The distribution is called `scikit-link` and the import is `sklink`:

```python
import sklink

sklink.show_versions()
```

## Get involved

- Do you work with multi-table data, or did you use Featuretools? Tell us about
  your use case in
  [Discussions](https://github.com/rodrigo-arenas/scikit-link/discussions).
  It shapes what the first release covers.
- Bugs and ideas go to
  [Issues](https://github.com/rodrigo-arenas/scikit-link/issues).
- [CONTRIBUTING.md](CONTRIBUTING.md) covers the development setup, the checks
  and the testing policy. Security reports follow [SECURITY.md](SECURITY.md).

## Citing

If scikit-link helps your research, please cite it with the metadata in
[CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE)
