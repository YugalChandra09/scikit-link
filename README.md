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
[Roadmap](https://scikit-link.rodrigo-arenas.com/roadmap)

> [!NOTE]
> scikit-link is in early development and has no release yet. The examples
> below show the planned API for version 0.1. To follow progress, watch the
> repository for releases.

## The problem

Most business data lives in several tables linked by keys. A customer is one row
in `customers` and many rows in `orders`. scikit-learn expects one row per
sample, so today you write the `groupby` and `merge` code yourself, guess which
aggregations matter, and hope none of them leaked information from the test
set.

scikit-link does that step for you, inside a normal scikit-learn workflow.

## Planned API

> [!IMPORTANT]
> Not implemented yet. This is the design for version 0.1 and it can still
> change.

```python
import sklink
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklink.feature_extraction import RelationalFeaturizer
from sklink.tree import RelationalDecisionTreeClassifier

db = sklink.Database(
    tables={"customers": customers, "orders": orders, "products": products},
    primary_keys={"customers": "id", "orders": "id", "products": "id"},
    relationships=[
        ("orders.customer_id", "customers.id"),
        ("orders.product_id", "products.id"),
    ],
)
X = customers[["id"]]  # one row per sample
y = labels["is_premium"]

# 1. Relational features for any scikit-learn estimator.
pipe = make_pipeline(
    RelationalFeaturizer(
        database=db, entity="customers", key="id", max_relationship_depth=2
    ),
    HistGradientBoostingClassifier(),
)
cross_val_score(pipe, X, y, cv=5)
# Features such as mean(orders.amount), count(orders[type == 'express']),
# mode(orders.products.category)

# 2. A decision tree that learns rules across tables.
tree = RelationalDecisionTreeClassifier(
    database=db, entity="customers", key="id", max_depth=3
)
tree.fit(X, y)
```

A fitted relational tree reads like this:

```text
|--- count(orders[type == 'express' & amount > 137.5]) <= 2.5
|   |--- class: 0
|--- count(orders[type == 'express' & amount > 137.5]) >  2.5
|   |--- class: 1
```

## Why scikit-link

| You need | scikit-link |
|---|---|
| Use the tables you already have | `X` has one row per sample; the related tables live in a `Database`. No denormalizing. |
| The scikit-learn tools you know | Designed for `Pipeline`, `GridSearchCV`, `cross_validate`, `BaggingClassifier`, `CalibratedClassifierCV` and `permutation_importance`, without wrappers. |
| A score you can trust | During `fit`, aggregations are learned only from rows reachable from the training samples. Dates are optional; when you declare a cutoff, nothing after it is used. |
| A model you can explain | Every feature and every split has a readable name, like `count(orders[type == 'express'])`. |
| Run it anywhere | CPU only, pure Python wheel, DuckDB under the hood. No GPU, PyTorch, Docker or server. |

## How it compares

| | scikit-link (planned) | Featuretools | getML community | skrub |
|---|---|---|---|---|
| scikit-learn estimator API | Yes | Partial | No | Yes |
| Learns conditions inside aggregations | Yes | No | Paid editions | No |
| Native decision tree and forest on related tables | Yes | No | Paid editions | No |
| Install on Windows and macOS without Docker | Yes | Yes | No | Yes |
| Latest release (checked 2026-11-27) | Not released | 1.31.0, May 2024 | 1.5.1, May 2025 | 0.12.0, Nov 2026 |

skrub and scikit-link are meant to work together. The
[comparison page](https://scikit-link.rodrigo-arenas.com/compare/) explains when
to use each one.

## Roadmap

- **0.1**: `Database`, `RelationalFeaturizer`, relational decision tree and
  random forest (classification and regression), leakage-safe cross-validation,
  readable export of features and rules, synthetic datasets.
- **0.2**: relational gradient boosting, loaders for RelBench tasks, public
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
  It shapes what 0.1 covers.
- Bugs and ideas go to
  [Issues](https://github.com/rodrigo-arenas/scikit-link/issues).
- [CONTRIBUTING.md](CONTRIBUTING.md) covers the development setup, the checks
  and the testing policy. Security reports follow [SECURITY.md](SECURITY.md).

## Citing

If scikit-link helps your research, please cite it with the metadata in
[CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE)
