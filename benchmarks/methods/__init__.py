"""Registry of benchmark methods, by family.

Method names combine a feature set and a learner, as in ``manual_lightgbm``:

==========================  ================  ==============================
Feature set                 Family            Features
==========================  ================  ==============================
``entity_only``             ``flatten+gbdt``  entity table only (lower control)
``manual``                  ``flatten+gbdt``  hand-written aggregations of a
                                              public top solution
``dfs``                     ``dfs+gbdt``      Featuretools DFS, depth 2
``sklink_featurizer``       ``sklink``        ``RelationalFeaturizer``
==========================  ================  ==============================

Learners are ``lightgbm``, ``xgboost``, ``catboost`` and ``hgb``
(scikit-learn's ``HistGradientBoosting*``). ``<feature set>_gbdt`` stands for
every installed learner among LightGBM, XGBoost and CatBoost, or ``hgb`` when
none is installed. ``sklink_forest`` and ``sklink_tree`` are the relational
models of scikit-link, which read the database directly.
"""

from __future__ import annotations

import fnmatch
import importlib.util
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from benchmarks.methods._features import (
    DFSFeatures,
    EntityOnlyFeatures,
    SklinkFeatures,
    TabularEncoder,
    sample_features,
)
from benchmarks.methods._learners import LEARNERS, Dist, Learner

if TYPE_CHECKING:
    from benchmarks.datasets import TaskData
    from benchmarks.datasets._base import FeatureBuilder

__all__ = [
    "LEARNERS",
    "METHODS",
    "Learner",
    "Method",
    "TabularEncoder",
    "default_learners",
    "resolve_methods",
    "sample_features",
]

_SKLINK_REFERENCE = "scikit-link (this repository)"
_DFS_REFERENCE = (
    "Kanter, J. M. and Veeramachaneni, K. (2015). Deep Feature Synthesis: "
    "towards automating data science endeavors. IEEE DSAA. Featuretools "
    "default primitives plus where primitives over interesting values."
)


def _pandas_major() -> int:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return int(version("pandas").split(".")[0])
    except PackageNotFoundError:
        return 0


@dataclass(frozen=True)
class Method:
    """A benchmark method.

    Parameters
    ----------
    name, label : str
        Identifier and display name.
    family : str
        Family of :data:`benchmarks.schema.FAMILIES`.
    kind : {"gbdt", "model"}
        A feature builder followed by a tuned GBDT, or a relational model.
    reference : str or None
        Where the method comes from; ``manual`` uses the dataset's reference.
    features : str or None
        Feature set of a ``gbdt`` method.
    learner : Learner or None
        Learner of a ``gbdt`` method.
    model : str or None
        ``"forest"`` or ``"tree"`` for a ``model`` method.
    params : dict
        Default parameters of the feature builder, or of the model: the first
        configuration of its search.
    space : dict of str to Dist
        Search space of a ``model`` method, searched with the same budget as
        the learners of ``gbdt`` methods.
    requires : tuple of str
        Modules that must be importable.
    """

    name: str
    label: str
    family: str
    kind: Literal["gbdt", "model"]
    reference: str | None
    features: str | None = None
    learner: Learner | None = None
    model: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    space: dict[str, Dist] = field(default_factory=dict)
    requires: tuple[str, ...] = ()

    def unavailable(self, data: TaskData | None = None) -> str | None:
        """Why the method cannot run (missing module, no recipe), or None."""
        missing = [m for m in self.requires if importlib.util.find_spec(m) is None]
        if self.learner is not None and not self.learner.available():
            missing.append(self.learner.module or "")
        if missing:
            return f"needs {', '.join(sorted(set(missing)))} (not installed)"
        if self.features == "dfs" and _pandas_major() >= 3:
            return (
                "featuretools needs pandas<3 (woodwork loses its state under "
                "pandas 3); run DFS as shown in benchmarks/README.md"
            )
        if data is not None and self.features == "manual" and data.manual is None:
            return "this dataset has no hand-written recipe"
        return None

    def builder(self, data: TaskData, params: dict[str, Any]) -> FeatureBuilder:
        """Feature builder of a ``gbdt`` method."""
        if self.features == "manual":
            assert data.manual is not None
            if params:
                raise ValueError(f"{self.name} takes no feature parameters.")
            return data.manual(data)
        factory = _FEATURE_SETS[self.features or ""].factory
        assert factory is not None
        return factory(data, **params)


@dataclass(frozen=True)
class _FeatureSet:
    family: str
    label: str
    reference: str | None
    requires: tuple[str, ...]
    #: ``factory(data, **params)``; None for the dataset's hand-written recipe.
    factory: Callable[..., FeatureBuilder] | None


#: Feature sets; each one is combined with every learner. Adding a feature set
#: is one entry here plus its builder class.
_FEATURE_SETS = {
    "entity_only": _FeatureSet(
        "flatten+gbdt", "Entity table only", None, (), EntityOnlyFeatures
    ),
    "manual": _FeatureSet("flatten+gbdt", "Manual aggregations", None, (), None),
    "dfs": _FeatureSet(
        "dfs+gbdt", "Featuretools DFS", _DFS_REFERENCE, ("featuretools",), DFSFeatures
    ),
    "sklink_featurizer": _FeatureSet(
        "sklink",
        "sklink RelationalFeaturizer",
        _SKLINK_REFERENCE,
        (),
        SklinkFeatures,
    ),
}

METHODS: dict[str, Method] = {}
for _features, _set in _FEATURE_SETS.items():
    for _learner in LEARNERS.values():
        _name = f"{_features}_{_learner.name}"
        METHODS[_name] = Method(
            name=_name,
            label=f"{_set.label} + {_learner.label}",
            family=_set.family,
            kind="gbdt",
            reference=_set.reference,
            features=_features,
            learner=_learner,
            requires=_set.requires,
        )
METHODS["sklink_forest"] = Method(
    name="sklink_forest",
    label="sklink relational random forest",
    family="sklink",
    kind="model",
    reference=_SKLINK_REFERENCE,
    model="forest",
    params={
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_leaf": 1,
        "max_features": 0.5,
        "max_conditions": 2,
        "max_relationship_depth": 2,
    },
    space={
        "n_estimators": ("int", 50, 400, True),
        "max_depth": ("int", 4, 30, False),
        "min_samples_leaf": ("int", 1, 50, True),
        "max_features": ("float", 0.1, 1.0, False),
        "max_conditions": ("int", 0, 2, False),
        "max_relationship_depth": ("int", 1, 3, False),
    },
)
METHODS["sklink_gb"] = Method(
    name="sklink_gb",
    label="sklink relational gradient boosting",
    family="sklink",
    kind="model",
    reference=_SKLINK_REFERENCE,
    model="gb",
    params={
        "n_estimators": 300,
        "learning_rate": 0.1,
        "max_depth": 3,
        "min_samples_leaf": 20,
        "subsample": 0.8,
        "max_features": 0.5,
        "max_conditions": 2,
        "max_relationship_depth": 2,
        "l2_regularization": 1e-8,
        "n_iter_no_change": 20,
    },
    space={
        "n_estimators": ("int", 100, 1000, True),
        "learning_rate": ("float", 0.02, 0.3, True),
        "max_depth": ("int", 2, 8, False),
        "min_samples_leaf": ("int", 1, 100, True),
        "subsample": ("float", 0.5, 1.0, False),
        "max_features": ("float", 0.1, 1.0, False),
        "l2_regularization": ("float", 1e-8, 10.0, True),
        "max_conditions": ("int", 0, 2, False),
        "max_relationship_depth": ("int", 1, 3, False),
    },
)
METHODS["sklink_tree"] = Method(
    name="sklink_tree",
    label="sklink relational decision tree",
    family="sklink",
    kind="model",
    reference=_SKLINK_REFERENCE,
    model="tree",
    params={
        "max_depth": 10,
        "min_samples_leaf": 20,
        "max_features": 1.0,
        "max_conditions": 2,
        "max_relationship_depth": 2,
    },
    space={
        "max_depth": ("int", 2, 20, False),
        "min_samples_leaf": ("int", 1, 200, True),
        "max_features": ("float", 0.2, 1.0, False),
        "max_conditions": ("int", 0, 2, False),
        "max_relationship_depth": ("int", 1, 3, False),
    },
)


def default_learners() -> list[str]:
    """Installed learners among LightGBM, XGBoost and CatBoost, else ``hgb``."""
    names = [n for n in ("lightgbm", "xgboost", "catboost") if LEARNERS[n].available()]
    return names or ["hgb"]


def resolve_methods(patterns: Sequence[str] | None) -> list[str]:
    """Expand method names, ``<feature set>_gbdt`` aliases and glob patterns.

    Parameters
    ----------
    patterns : sequence of str or None
        ``None`` selects every feature set with :func:`default_learners`, plus
        the relational models.

    Returns
    -------
    names : list of str
        Method names in registry order, without duplicates.
    """
    if patterns is None:
        patterns = [f"{f}_gbdt" for f in _FEATURE_SETS] + [
            "sklink_forest",
            "sklink_gb",
            "sklink_tree",
        ]
    selected: set[str] = set()
    for pattern in patterns:
        if pattern.endswith("_gbdt") and pattern[: -len("_gbdt")] in _FEATURE_SETS:
            base = pattern[: -len("_gbdt")]
            selected.update(f"{base}_{learner}" for learner in default_learners())
            continue
        matches = fnmatch.filter(METHODS, pattern)
        if not matches:
            raise ValueError(
                f"Unknown method {pattern!r}. Run `python -m benchmarks.run --list`."
            )
        selected.update(matches)
    return [name for name in METHODS if name in selected]
