"""Random forests of relational decision trees.

The forest evaluates and bins every candidate expression once for the whole
training population (``TrainingData``) and grows each tree on bootstrap
weights over that shared, read-only data. Bootstrapping is over rows of ``X``,
never over rows of related tables: a tree sees every visible related row of
the samples it draws.
"""

import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
from joblib import effective_n_jobs
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils import check_random_state
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import check_is_fitted

from sklink._base import RelationalMixin
from sklink._compat import CallbackSupportMixin, with_callbacks
from sklink._config import config_context, get_config
from sklink.database import Database
from sklink.exceptions import _warn
from sklink.expressions import Expression
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)
from sklink.tree._builder import (
    GrowParams,
    RelationalTree,
    SplitCandidates,
    grow_trees,
)
from sklink.tree._classes import (
    BaseRelationalTree,
    _check_target,
    _is_int,
    _is_real,
    begin_fit_task,
    end_fit_task,
    evaluate_expressions,
    expression_chunks,
    predict_in_chunks,
    ranking_target,
    regression_stats,
)
from sklink.tree._data import TrainingData, rank_categories
from sklink.utils.validation import ValidatedX

__all__ = ["RelationalRandomForestClassifier", "RelationalRandomForestRegressor"]

_MAX_INT = np.iinfo(np.int32).max
_TREE_PARAMS = (
    "database",
    "entity",
    "key",
    "time",
    "criterion",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "min_weight_fraction_leaf",
    "max_features",
    "max_leaf_nodes",
    "min_impurity_decrease",
    "max_relationship_depth",
    "max_lookup_depth",
    "primitives",
    "max_conditions",
    "condition_penalty",
    "max_search_samples",
    "max_bins",
    "max_condition_bins",
    "max_categories",
    "record_candidates",
    "allow_reverse_paths",
    "handle_unknown_entity",
)


class BaseRelationalForest(CallbackSupportMixin, RelationalMixin, BaseEstimator):  # type: ignore[misc]
    """Shared logic of the relational forests; not part of the public API."""

    _tree_class: type[BaseRelationalTree] = RelationalDecisionTreeRegressor
    _classification = False

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        n_estimators: int = 100,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | str | None = 1.0,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        max_samples: int | float | None = None,
        oob_score: bool | Callable[..., float] = False,
        max_relationship_depth: int = 2,
        max_lookup_depth: int = 1,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 2,
        condition_penalty: float = 0.0,
        max_search_samples: int | None = None,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        record_candidates: int = 0,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        self.database = database
        self.entity = entity
        self.key = key
        self.time = time
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.oob_score = oob_score
        self.max_relationship_depth = max_relationship_depth
        self.max_lookup_depth = max_lookup_depth
        self.primitives = primitives
        self.max_conditions = max_conditions
        self.condition_penalty = condition_penalty
        self.max_search_samples = max_search_samples
        self.max_bins = max_bins
        self.max_condition_bins = max_condition_bins
        self.max_categories = max_categories
        self.record_candidates = record_candidates
        self.allow_reverse_paths = allow_reverse_paths
        self.handle_unknown_entity = handle_unknown_entity
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Models pickled before ``max_lookup_depth`` existed learned no lookups.
        state.setdefault("max_lookup_depth", 0)
        # Models pickled before ``condition_penalty`` existed learned without it.
        state.setdefault("condition_penalty", 0.0)
        # Models pickled before ``max_search_samples`` searched on all samples.
        state.setdefault("max_search_samples", None)
        super().__setstate__(state)

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        tags.input_tags.allow_nan = True
        tags.input_tags.sparse = False
        tags.target_tags.multi_output = False
        return tags

    # ------------------------------------------------------------ params
    def _check_forest_params(
        self, n_samples: int, draw_weight: np.ndarray | None
    ) -> int:
        """Validate forest parameters; return the bootstrap sample size.

        As in scikit-learn 1.9, a float ``max_samples`` is a fraction of the
        number of rows, or of the total weight when rows are weighted.
        """
        if not _is_int(self.n_estimators) or self.n_estimators < 1:
            raise ValueError(
                f"n_estimators must be an integer >= 1, got {self.n_estimators!r}."
            )
        if self.oob_score and not self.bootstrap:
            raise ValueError("Out of bag estimation only available if bootstrap=True")
        max_samples: Any = self.max_samples
        if max_samples is None:
            return n_samples
        if not self.bootstrap:
            raise ValueError(
                "`max_sample` cannot be set if `bootstrap=False`. Either switch to "
                "`bootstrap=True` or set `max_sample=None`."
            )
        if _is_int(max_samples):
            if not int(max_samples) >= 1:
                raise ValueError(f"max_samples must be >= 1, got {max_samples!r}.")
            # Drawn with replacement, so it may exceed n_samples (as scikit-learn).
            return int(max_samples)
        if not (_is_real(max_samples) and float(max_samples) > 0.0):
            raise ValueError(
                "max_samples must be None, an int >= 1 or a float > 0, got "
                f"{max_samples!r}."
            )
        total = n_samples if draw_weight is None else float(draw_weight.sum())
        n_bootstrap = max(int(float(max_samples) * total), 1)
        if n_bootstrap < max(10, n_samples ** (1 / 3)):
            _warn(
                f"max_samples={max_samples!r} gives only {n_bootstrap} bootstrap "
                "samples. Pass max_samples as an integer instead.",
                UserWarning,
            )
        return n_bootstrap

    def _template(self, random_state: Any = None) -> BaseRelationalTree:
        params = {name: getattr(self, name) for name in _TREE_PARAMS}
        return self._tree_class(**params, random_state=random_state)

    # --------------------------------------------------------------- fit
    def _fit_forest(
        self,
        X: Any,
        y: Any,
        sample_weight: Any,
        make_stats: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray | None, float]],
        class_weight: Any = None,
    ) -> Self:
        template = self._template()
        validated, database = template._validate_fit_X(X)
        n = validated.n_samples
        weight = template._check_sample_weight(sample_weight, n)
        y_checked = self._check_y(y, n)
        # As scikit-learn 1.9: the sample and class weights decide how often a
        # row is drawn, and each tree weighs its rows by their draw counts only.
        # Unweighted rows are drawn uniformly. Without bootstrap, every tree
        # gets the weights themselves.
        draw_weight = None if sample_weight is None else weight
        bootstrap_subsample = class_weight == "balanced_subsample" and self.bootstrap
        if class_weight is not None and not bootstrap_subsample:
            preset = (
                "balanced" if class_weight == "balanced_subsample" else class_weight
            )
            expanded = compute_sample_weight(preset, y_checked)
            draw_weight = expanded if draw_weight is None else draw_weight * expanded
        n_bootstrap = self._check_forest_params(n, draw_weight)
        context = begin_fit_task(
            self, X, y, sample_weight, max_subtasks=int(self.n_estimators)
        )
        # Rows that can never weigh anything are left out of what is learned.
        # Bins are learned once, from the fit-level sample weights (not from
        # any bootstrap sample), and shared by every tree.
        rows = np.arange(n) if draw_weight is None else np.flatnonzero(draw_weight > 0)
        # Categories of high-cardinality columns are ranked by the target on
        # the samples of each tree (in _grow_group), so that its out-of-bag
        # samples see nothing learned from their own targets.
        target = ranking_target(y_checked[rows], getattr(self, "classes_", None))
        data = template._training_data(
            validated, database, rows, weight[rows], target=target
        )
        self._copy_validation_state(template)
        # Criterion channels of every sample at unit weight, shared by all trees.
        unit_stats, labels, offset = make_stats(y_checked[rows])
        rng = check_random_state(self.random_state)
        seeds = rng.randint(_MAX_INT, size=self.n_estimators)
        # The rows drawn for each tree are a function of its seed: they are
        # drawn again when asked for (see estimators_samples_), so neither
        # the fit nor the fitted forest holds one index per row and tree.
        draws = _Draws(
            seeds,
            n,
            n_bootstrap,
            draw_weight if self.bootstrap else None,
            bool(self.bootstrap),
        )
        # Joblib may request later groups from its dispatch thread. Resolve
        # growth parameters with the resource configuration of the fit caller.
        config = get_config()

        def group_jobs(
            group_seeds: np.ndarray,
        ) -> list[tuple[int, np.ndarray, np.ndarray, GrowParams]]:
            jobs = []
            with config_context(**config):
                for seed in group_seeds:
                    indices = draws.of(int(seed))
                    counts = np.bincount(indices, minlength=n).astype(np.float64)
                    if not draws.bootstrap:
                        tree_weight = np.ones(n) if draw_weight is None else draw_weight
                        # In units of the mean weight per distinct sample, as the
                        # tree's; draw counts need none.
                        sizes = weight / data.weight_unit
                    elif bootstrap_subsample:
                        tree_weight = counts * compute_sample_weight(
                            "balanced", y_checked, indices=indices
                        )
                        sizes = counts
                    else:
                        tree_weight = sizes = counts
                    tree_weight, sizes = tree_weight[rows], sizes[rows]
                    params = template._grow_params(
                        n, tree_weight, unit_stats.shape[1], data.n_groups
                    )
                    jobs.append((int(seed), tree_weight, sizes, params))
            return jobs

        # Trees are grown in worker processes by default: the growth loop runs
        # many small NumPy operations that hold the GIL, so threads do not
        # scale. Workers receive only the training data (large arrays are
        # memory-mapped by joblib), never the database, so sklink's resource
        # configuration (engine, cache, chunks) has nothing to act on there.
        # Each task grows a small group of trees side by side, which scores
        # their nodes in batches (see grow_trees) and sends the training data
        # once per group. Trees come back in order, so that callbacks see each
        # one end here, in the main process, whatever the number of workers.
        size = _group_size(len(seeds), self.n_jobs, len(rows), unit_stats.shape[1])
        # partial: scikit-learn's delayed copies the function's __annotate__
        # onto its wrapper, and Python 3.14.0 to 3.14.4 cannot pickle that by
        # reference, which breaks process backends such as "multiprocessing".
        tasks = (
            delayed(partial(_grow_group))(
                data, unit_stats, labels, group_jobs(seeds[lo : lo + size]), target
            )
            for lo in range(0, len(seeds), size)
        )
        try:
            parallel = Parallel(
                n_jobs=self.n_jobs, verbose=self.verbose, return_as="generator"
            )
        except ValueError:
            # A backend chosen with joblib.parallel_backend, such as
            # "multiprocessing", may not return results as a generator: grow
            # every tree first, then hand them to the callbacks. Only the
            # constructor is guarded: errors of the call itself (n_jobs=0, a
            # failing tree) are raised once, without growing the trees again.
            parallel = Parallel(n_jobs=self.n_jobs, verbose=self.verbose)
        groups = iter(parallel(tasks))
        grown = (tree for group in groups for tree in group)
        trees = []
        try:
            for seed, (structure, expressions) in zip(seeds, grown, strict=True):
                task = context.subcontext(task_name="tree")
                task.call_on_fit_task_begin(estimator=self)
                tree = self._template(int(seed))
                _copy_state(self, tree)
                structure.value += offset
                if structure.candidates is not None:
                    _share_vocabularies(structure.candidates, data)
                tree.tree_ = structure
                tree.expressions_ = tuple(expressions)
                tree._set_fitted_state(validated, database, data)
                trees.append(tree)
                if task.call_on_fit_task_end(estimator=self):
                    # A callback asks to stop: keep the trees grown so far.
                    break
        finally:
            # Cancels the trees still being grown after a stop or an error,
            # which is what is meant: joblib's warning about it is not shown.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", ".*adjusting the input task iterator", UserWarning
                )
                if hasattr(groups, "close"):
                    groups.close()
        self.estimators_ = trees
        self._draws = replace(draws, seeds=seeds[: len(trees)].copy())
        self._finish_fit(validated, database, data)
        if self.oob_score:
            self._compute_oob(validated, database, y_checked)
        end_fit_task(self, context, X, y, sample_weight)
        return self

    @property
    def estimators_samples_(self) -> list[np.ndarray]:
        """Rows of ``X`` drawn for each tree, with repetitions, in draw order.

        Drawn again from the seed of each tree at every access, as in
        scikit-learn, so that a fitted or saved forest does not hold one
        index per training row and tree.
        """
        draws: _Draws | None = self.__dict__.get("_draws")
        if draws is None:
            raise AttributeError(
                f"This {type(self).__name__} instance is not fitted yet: it has "
                "no estimators_samples_."
            )
        return [draws.of(int(seed)) for seed in draws.seeds]

    def _copy_validation_state(self, template: BaseRelationalTree) -> None:
        self.n_features_in_ = template.n_features_in_
        if hasattr(template, "feature_names_in_"):
            self.feature_names_in_ = template.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self._sample_kinds = template._sample_kinds
        self._sample_categories = template._sample_categories

    def _check_y(self, y: Any, n: int) -> np.ndarray:
        return _check_target(y, n, numeric=True)

    def _finish_fit(
        self, validated: ValidatedX, database: Database | None, data: TrainingData
    ) -> None:
        names: dict[str, int] = {}
        expressions: list[Expression] = []
        categories: dict[str, np.ndarray] = {}
        for tree in self.estimators_:
            for expression in tree.expressions_:
                if expression.name not in names:
                    names[expression.name] = len(expressions)
                    expressions.append(expression)
            categories.update(tree.categories_)
        self.expressions_ = tuple(expressions)
        self.categories_ = categories
        self._columns = [
            np.asarray([names[e.name] for e in tree.expressions_], dtype=np.int64)
            for tree in self.estimators_
        ]
        self.visibility_ = self.estimators_[0].visibility_
        self.schema_ = (
            self._schema_used(database, expressions) if database is not None else None
        )
        self.n_outputs_ = 1
        grown = [t for t in self.estimators_ if t.tree_.node_count > 1]
        if grown:
            importances = np.mean([t.feature_importances_ for t in grown], axis=0)
            total = importances.sum()
            self.feature_importances_ = (
                importances / total if total > 0 else importances
            )
        else:
            self.feature_importances_ = np.zeros(self.n_features_in_)
        totals: dict[str, float] = {}
        for tree in grown:
            for name, value in tree.expression_importances_.items():
                totals[name] = totals.get(name, 0.0) + value
        scale = sum(totals.values())
        self.expression_importances_ = {
            name: (value / scale if scale > 0 else 0.0)
            for name, value in sorted(totals.items(), key=lambda t: -t[1])
        }

    # ----------------------------------------------------------- predict
    def _values(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        validated, database = self._validate_X(X, reset=False)
        return self._values_validated(validated, database)

    def _values_validated(
        self, validated: ValidatedX, database: Database | None
    ) -> np.ndarray:
        return evaluate_expressions(
            self, validated, database, self.expressions_, self.categories_
        )

    def _chunked(
        self, X: Any, compute: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """``compute(values)`` on chunks of the rows of ``X``, concatenated."""
        check_is_fitted(self, "estimators_")
        return predict_in_chunks(self, X, compute)

    def _tree_outputs(self, values: np.ndarray) -> Iterator[np.ndarray]:
        """Yield an independent array of leaf values per tree, in fitted order."""
        for tree, columns in zip(self.estimators_, self._columns, strict=True):
            leaves = tree.tree_.apply(values[:, columns])
            yield tree.tree_.value[leaves, 0, :]

    def apply(self, X: Any) -> npt.NDArray[np.int64]:
        """Leaf index of every sample in every tree.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        X_leaves : ndarray of shape (n_samples, n_estimators)
            Leaf of each sample in each tree.
        """

        def leaves(values: np.ndarray) -> np.ndarray:
            return np.column_stack(
                [
                    t.tree_.apply(values[:, c])
                    for t, c in zip(self.estimators_, self._columns, strict=True)
                ]
            )

        return self._chunked(X, leaves)

    def _mean_output(self, values: np.ndarray) -> np.ndarray:
        # Summed tree by tree, as np.mean does for more than one row: np.mean
        # sums the outputs of a single row pairwise, which rounds differently,
        # and would make a chunk of one row predict differently from the
        # same row in a larger chunk.
        outputs = self._tree_outputs(values)
        total = next(outputs).astype(np.float64, copy=False)
        for out in outputs:
            total += out
        total /= len(self.estimators_)
        return total

    def _compute_oob(
        self,
        validated: ValidatedX,
        database: Database | None,
        y: np.ndarray,
    ) -> None:
        n = validated.n_samples
        total: np.ndarray | None = None
        n_pred = np.zeros(n)
        oob_masks = []
        for seed in self._draws.seeds:
            oob = np.ones(n, dtype=bool)
            oob[self._draws.of(int(seed))] = False
            oob_masks.append(oob)
        for rows in expression_chunks(n, len(self.expressions_)):
            values = self._values_validated(validated.take(rows), database)
            for tree, columns, oob_all in zip(
                self.estimators_, self._columns, oob_masks, strict=True
            ):
                oob = oob_all[rows]
                if not oob.any():
                    continue
                leaves = tree.tree_.apply(values[oob][:, columns])
                out = tree.tree_.value[leaves, 0, :]
                if total is None:
                    total = np.zeros((n, out.shape[1]))
                total[rows][oob] += out
                n_pred[rows][oob] += 1
        if total is None or np.any(n_pred == 0):
            _warn(
                "Some inputs do not have OOB scores. This probably means too few "
                "trees were used to compute any reliable OOB estimates.",
                UserWarning,
            )
        if total is None:
            total = np.zeros((n, self._n_values()))
        decision = total / np.maximum(n_pred, 1)[:, None]
        self._set_oob(y, decision)

    def _n_values(self) -> int:
        return 1

    def _set_oob(self, y: np.ndarray, decision: np.ndarray) -> None:
        prediction = decision[:, 0]
        self.oob_prediction_ = prediction
        scorer = self.oob_score if callable(self.oob_score) else r2_score
        self.oob_score_ = float(scorer(y, prediction))


@dataclass(frozen=True)
class _Draws:
    """How the rows of each tree of a forest were drawn, from its seed.

    ``weight`` is the weight each row is drawn with, or ``None`` when rows
    are drawn uniformly; without ``bootstrap`` every tree gets every row.
    """

    seeds: np.ndarray
    n_samples: int
    n_bootstrap: int
    weight: np.ndarray | None
    bootstrap: bool

    def of(self, seed: int) -> npt.NDArray[np.int64]:
        """Rows of ``X`` drawn for the tree of ``seed``, in draw order."""
        n = self.n_samples
        if not self.bootstrap:
            return np.arange(n, dtype=np.int64)
        state = np.random.RandomState(seed)
        if self.weight is None:
            return state.randint(0, n, self.n_bootstrap).astype(np.int64)
        p = self.weight / self.weight.sum()
        return state.choice(n, self.n_bootstrap, replace=True, p=p).astype(np.int64)


# Trees grown side by side in one task. More trees score more nodes per
# batch, with diminishing returns beyond a few dozen; fewer keep the trees
# grown in vain small when a callback stops the fit, and the memory of the
# trees in progress.
_MAX_GROUP = 16
# Each tree in progress holds a few arrays over the training rows (its
# statistics, weights and the samples of its pending nodes): about this many
# 8-byte values per row, plus one per criterion channel. A group holds at
# most ``_GROUP_BYTES`` of them, so that large data grow fewer trees at once
# in each worker instead of multiplying its memory by ``_MAX_GROUP``.
_TREE_VALUES_PER_ROW = 16
_GROUP_BYTES = 512 << 20


def _group_size(n_trees: int, n_jobs: int | None, n_rows: int, n_channels: int) -> int:
    """Trees per task, at most ``_MAX_GROUP`` and within ``_GROUP_BYTES``.

    The number of tasks is a multiple of the number of workers, so that the
    workers finish at about the same time. The workers are those joblib will
    use: ``n_jobs=None`` follows ``joblib.parallel_config``, and negative
    values count the CPUs available to the process. Only the speed and the
    memory of the fit depend on the group size, never the trees.
    """
    # n_jobs=0 is an error that the joblib call itself reports.
    workers = 1 if n_jobs == 0 else max(1, effective_n_jobs(n_jobs))
    per_tree = 8 * max(1, n_rows) * (_TREE_VALUES_PER_ROW + n_channels)
    largest = max(1, min(_MAX_GROUP, _GROUP_BYTES // per_tree))
    rounds = -(-n_trees // (workers * largest))
    return max(1, -(-n_trees // (workers * rounds)))


def _grow_group(
    data: TrainingData,
    unit_stats: np.ndarray,
    labels: np.ndarray | None,
    jobs: list[tuple[int, np.ndarray, np.ndarray, GrowParams]],
    target: np.ndarray | None,
) -> list[tuple[RelationalTree, list[Expression]]]:
    """Grow the tree structures of some trees of a forest (runs in a worker).

    With a ``target``, each tree ranks the categories of high-cardinality
    columns on its own samples, weighted by their draws (see
    :func:`~sklink.tree._data.rank_categories`).
    """
    tree_data: TrainingData | list[TrainingData] = (
        data
        if target is None
        else [rank_categories(data, target, sizes) for _, _, sizes, _ in jobs]
    )
    return grow_trees(
        tree_data,
        [
            (unit_stats * weight[:, None], labels, params, seed, sizes)
            for seed, weight, sizes, params in jobs
        ],
    )


def _share_vocabularies(candidates: SplitCandidates, data: TrainingData) -> None:
    """Point the category labels of a worker's tree at the main process's.

    A pickle of the forest then stores them once, not once per tree.
    """
    vocabularies = {f.expression.name: f.vocabulary for f in data.base}
    candidates.vocabularies = tuple(
        None if v is None else vocabularies[name]
        for name, v in zip(candidates.names, candidates.vocabularies, strict=True)
    )


def _copy_state(forest: BaseRelationalForest, tree: BaseRelationalTree) -> None:
    """Give a forest tree the validation state and the classes of the forest."""
    tree.n_features_in_ = forest.n_features_in_
    if hasattr(forest, "feature_names_in_"):
        tree.feature_names_in_ = forest.feature_names_in_
    tree._sample_kinds = forest._sample_kinds
    tree._sample_categories = forest._sample_categories
    for attribute in ("classes_", "n_classes_"):
        if hasattr(forest, attribute):
            setattr(tree, attribute, getattr(forest, attribute))


class RelationalRandomForestClassifier(ClassifierMixin, BaseRelationalForest):  # type: ignore[misc]
    """Random forest of relational decision tree classifiers.

    Each tree is a :class:`~sklink.tree.RelationalDecisionTreeClassifier`
    grown on a bootstrap sample of the rows of ``X``; the forest averages
    their class probabilities. Candidate expressions are evaluated and binned
    once for the whole forest and shared by all trees. With ``database=None``
    it is a standard random forest on the columns of ``X``.

    Parameters
    ----------
    database : Database, default=None
        Related tables. ``None`` gives a standard forest on ``X``.
    entity : str, default=None
        Table whose rows are the samples; required with a database.
    key : str, int or sequence, default=None
        Column(s) of ``X`` holding the entity key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample; ``None`` is static.
    n_estimators : int, default=100
        Number of trees.
    criterion : {"gini", "entropy", "log_loss"}, default="gini"
        Impurity measure.
    max_depth : int, default=None
        Maximum depth of each tree.
    min_samples_split : int or float, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int or float, default=1
        Minimum number of samples in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight in each leaf.
    max_features : int, float, {"sqrt", "log2"} or None, default="sqrt"
        Number of candidate groups tried at each node (see the tree).
    max_leaf_nodes : int, default=None
        Grow each tree best-first with at most this many leaves.
    min_impurity_decrease : float, default=0.0
        A node is split only if the weighted impurity decrease reaches this.
    bootstrap : bool, default=True
        Draw a bootstrap sample of the rows of ``X`` for each tree. Rows are
        drawn with probability proportional to ``sample_weight`` (times the
        class weights), and each tree weighs its rows by how often they were
        drawn, as in scikit-learn 1.9 whatever version is installed. With
        ``False`` every tree sees every row with its weight.
    max_samples : int or float, default=None
        Size of each bootstrap sample: all rows when ``None``, that many draws
        for an int (it may exceed the number of rows), and that fraction of the
        number of rows, or of the total ``sample_weight`` when it is given,
        for a float.
    oob_score : bool or callable, default=False
        Score the forest on the rows each tree did not draw. A callable is
        called as ``score(y_true, y_pred)``.
    class_weight : dict, "balanced", "balanced_subsample" or None, default=None
        Weights of the classes; ``"balanced_subsample"`` recomputes them for
        each bootstrap sample.
    max_relationship_depth : int, default=2
        Maximum number of relationship hops of a path.
    max_lookup_depth : int, default=1
        Maximum number of lookups (many-to-one steps after the last table of a path)
        from the rows a path aggregates to the columns its conditions read, such as
        ``proportion(orders.order_items[products.category == 'toys'])``. These
        lookups start where ``max_relationship_depth`` stops and do not count as
        hops of it. The columns of the looked-up tables are also aggregated without
        conditions, such as ``mean(orders.order_items.products.price)``. ``0`` keeps
        conditions and aggregates on the last table of the path. A numeric column of
        a looked-up table gets ``max(2, max_condition_bins // 4)`` candidate cuts.
    primitives : "default" or sequence of str, default="default"
        Primitives of the unconditioned aggregates.
    max_conditions : int, default=2
        Conditions learned inside an aggregate: 0, 1 or 2. With 2, the second
        condition is searched for the best few first ones, such as
        ``count(orders[amount > 100.0 & type == 'express'])``; 1 fits about
        twice as fast.
    condition_penalty : float, default=0.0
        Gain each learned condition must pay before it is chosen: this value
        times the gain one condition makes by chance at the node (the node
        impurity for the Gini index and the squared error, a constant for the
        entropy, times the mean sample weight per row) and the log of the number
        of conditions its path offers. The best of many conditions gains by
        chance alone, so this Bonferroni-style correction keeps conditions that
        only fit noise out of small nodes; a question whose conditions do not
        pay for themselves is not asked. Improvements and importances stay the
        impurity decrease itself. Higher values prefer aggregates without
        conditions on small or noisy data; ``0`` disables it.
    max_search_samples : int or None, default=None
        Samples on which a node searches its aggregates with learned
        conditions. A node with more samples searches them on this many, drawn
        at random once per tree, with the leaf limits scaled to that share,
        then scores the best few on all its samples, so that the condition
        search costs the same at any size of the data. With
        ``record_candidates``, such a node records only those few among the
        questions with learned conditions. ``None`` searches on all samples.
    max_bins : int, default=255
        Thresholds per base feature.
    max_condition_bins : int, default=32
        Candidate cuts per numeric condition column before refinement; a
        quarter of it, at least 2, for a column of a looked-up table (see
        ``max_lookup_depth``).
    max_categories : int, default=32
        Most frequent categories tried in ``==`` conditions. In regression
        and binary classification, a column with more categories also gets
        conditions on sets of categories ranked by the mean target, as in
        :class:`~sklink.tree.RelationalDecisionTreeClassifier`. Each tree
        ranks them on its own bootstrap sample, so that its out-of-bag
        samples take no part in the ranking.
    record_candidates : int, default=0
        Number of best questions each tree keeps for each split node, in
        ``tree_.candidates`` of its estimator (see the tree). ``0`` keeps none.
    allow_reverse_paths : bool, default=False
        Allow paths that read rows of other entities through shared tables.
    handle_unknown_entity : {"error", "empty"}, default="error"
        What to do with keys that are not in the entity table.
    n_jobs : int, default=None
        Number of trees grown in parallel, in worker processes unless another
        joblib backend is configured. Each task grows a group of up to 16
        trees side by side, which scores their nodes in batches. Results do
        not depend on it.
    random_state : int, RandomState or None, default=None
        Controls bootstrapping, the sampling of ``max_features`` and the
        samples drawn for ``max_search_samples``.
    verbose : int, default=0
        Verbosity of the parallel loop.

    Attributes
    ----------
    estimators_ : list of RelationalDecisionTreeClassifier
        Fitted trees: ``n_estimators`` of them, unless a callback stopped
        the fit (see Notes).
    estimators_samples_ : list of ndarray
        Indices of the rows of ``X`` drawn for each tree, with repetitions and
        in draw order, as in scikit-learn. Drawn again from the seed of each
        tree at every access, so the forest does not store them.
    classes_ : ndarray of shape (n_classes,)
        Class labels.
    n_classes_ : int
        Number of classes.
    expressions_ : tuple of Expression
        Distinct questions used by all trees.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Mean impurity-based importance per column of ``X``.
    expression_importances_ : dict
        Importance per canonical expression name, averaged over the trees and
        normalized to sum to one, in decreasing order.
    oob_score_ : float
        Out-of-bag accuracy (or the given score); only with ``oob_score``.
    oob_decision_function_ : ndarray of shape (n_samples, n_classes)
        Out-of-bag class probabilities; only with ``oob_score``.
    schema_ : Schema or None
        Part of the database schema the model reads.
    visibility_ : Visibility
        Visibility rules used during fit.
    n_features_in_ : int
        Number of columns of ``X``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Column names of ``X`` when it has them.

    See Also
    --------
    sklink.ensemble.RelationalRandomForestRegressor : The same forest for a
        numeric target.
    sklink.tree.RelationalDecisionTreeClassifier : The tree grown on each
        bootstrap sample.
    sklink.ensemble.RelationalGradientBoostingClassifier : Shallow trees fitted
        in sequence, each to the errors of the previous ones.

    Notes
    -----
    With scikit-learn 1.9 or later the forest supports scikit-learn's
    experimental callbacks: set them with ``set_callbacks``, for example
    :class:`sklearn.callback.ProgressBar`. The ``"fit"`` task has
    ``n_estimators`` subtasks named ``"tree"``, one per tree in the order of
    ``estimators_``: subtask ``i`` is ``estimators_[i]``. They begin and end in
    the main process as each tree comes back from the workers, whatever
    ``n_jobs``. The workers get no callback, so the trees report no node
    subtasks. As scikit-learn specifies, a true return of ``on_fit_task_end``
    asks to stop the iterations: for a tree, no further tree is grown (those
    already running are cancelled, and the trees of the stopping tree's group
    are discarded) and the forest is fitted with the trees reported so far,
    which are those of the full forest. ``estimators_`` and
    ``estimators_samples_`` then have fewer than ``n_estimators`` entries,
    which the parameter keeps. The ``"fit"`` task gets ``X``, ``y`` and, when
    given, ``metadata={"sample_weight": ...}``, and its end the fitted forest.
    Callbacks that never ask to stop change nothing that is learned. With
    scikit-learn 1.8 there is no ``set_callbacks``.

    Examples
    --------
    >>> from sklink.datasets import make_relational_classification
    >>> from sklink.ensemble import RelationalRandomForestClassifier
    >>> db, X, y = make_relational_classification(
    ...     300, signal="conditional", output="numpy", random_state=0
    ... )
    >>> forest = RelationalRandomForestClassifier(
    ...     db, entity="customers", key=0, n_estimators=10,
    ...     max_conditions=2, random_state=0,
    ... ).fit(X, y)
    >>> forest.predict_proba(X).shape
    (300, 2)
    """

    _tree_class = RelationalDecisionTreeClassifier
    _classification = True

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        n_estimators: int = 100,
        criterion: Literal["gini", "entropy", "log_loss"] = "gini",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = "sqrt",
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        max_samples: int | float | None = None,
        oob_score: bool | Callable[..., float] = False,
        class_weight: dict[Any, float]
        | Literal["balanced", "balanced_subsample"]
        | None = None,
        max_relationship_depth: int = 2,
        max_lookup_depth: int = 1,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 2,
        condition_penalty: float = 0.0,
        max_search_samples: int | None = None,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        record_candidates: int = 0,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            database,
            entity=entity,
            key=key,
            time=time,
            n_estimators=n_estimators,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            bootstrap=bootstrap,
            max_samples=max_samples,
            oob_score=oob_score,
            max_relationship_depth=max_relationship_depth,
            max_lookup_depth=max_lookup_depth,
            primitives=primitives,
            max_conditions=max_conditions,
            condition_penalty=condition_penalty,
            max_search_samples=max_search_samples,
            max_bins=max_bins,
            max_condition_bins=max_condition_bins,
            max_categories=max_categories,
            record_candidates=record_candidates,
            allow_reverse_paths=allow_reverse_paths,
            handle_unknown_entity=handle_unknown_entity,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )
        self.class_weight = class_weight

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = True
        return tags

    def _check_y(self, y: Any, n: int) -> np.ndarray:
        out = _check_target(y, n)
        check_classification_targets(out)
        self.classes_ = np.unique(out)
        self.n_classes_ = len(self.classes_)
        return out

    @with_callbacks
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Self:
        """Grow the trees.

        With scikit-learn 1.9 or later, callbacks set with ``set_callbacks``
        follow the fit: see :class:`RelationalRandomForestClassifier`.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : array-like of shape (n_samples,)
            Class labels.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights. With ``bootstrap=True`` they set how often each
            row is drawn; integer weights then match repeating rows in
            distribution, not tree by tree. The bins and condition cuts shared
            by all trees are learned once from these weights, not from any
            bootstrap sample, and a row of weight zero is ignored as if it were
            not in ``X``.

        Returns
        -------
        self : RelationalRandomForestClassifier
            Fitted estimator.
        """
        if self.class_weight not in (None, "balanced", "balanced_subsample") and not (
            isinstance(self.class_weight, dict)
        ):
            raise ValueError(
                "class_weight must be None, a dict, 'balanced' or "
                f"'balanced_subsample', got {self.class_weight!r}."
            )

        def make_stats(
            y_checked: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray | None, float]:
            n = len(y_checked)
            # Class codes are not kept: a fitted forest holds no training labels.
            codes = np.searchsorted(self.classes_, y_checked).astype(np.int64)
            stats = np.zeros((n, self.n_classes_))
            stats[np.arange(n), codes] = 1.0
            return stats, codes, 0.0

        return self._fit_forest(X, y, sample_weight, make_stats, self.class_weight)

    def _n_values(self) -> int:
        return int(self.n_classes_)

    def _set_oob(self, y: np.ndarray, decision: np.ndarray) -> None:
        self.oob_decision_function_ = decision
        prediction = self.classes_[np.argmax(decision, axis=1)]
        scorer = self.oob_score if callable(self.oob_score) else accuracy_score
        self.oob_score_ = float(scorer(y, prediction))

    def predict_proba(self, X: Any) -> np.ndarray:
        """Mean class probabilities of the trees.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Columns in the order of ``classes_``.
        """
        return self._chunked(X, self._mean_output)

    def predict_log_proba(self, X: Any) -> np.ndarray:
        """Logarithm of :meth:`predict_proba`.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        log_proba : ndarray of shape (n_samples, n_classes)
            Columns in the order of ``classes_``.
        """
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    def predict(self, X: Any) -> np.ndarray:
        """Class with the highest mean probability.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted labels.
        """
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class RelationalRandomForestRegressor(RegressorMixin, BaseRelationalForest):  # type: ignore[misc]
    """Random forest of relational decision tree regressors.

    Same parameters as :class:`RelationalRandomForestClassifier` without
    ``class_weight``; ``criterion`` is ``"squared_error"`` and ``max_features``
    defaults to ``1.0``, as in scikit-learn.

    Parameters
    ----------
    database : Database, default=None
        Related tables. ``None`` gives a standard forest on ``X``.
    entity : str, default=None
        Table whose rows are the samples; required with a database.
    key : str, int or sequence, default=None
        Column(s) of ``X`` holding the entity key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample; ``None`` is static.
    n_estimators : int, default=100
        Number of trees.
    criterion : {"squared_error"}, default="squared_error"
        Impurity measure.
    max_depth : int, default=None
        Maximum depth of each tree.
    min_samples_split : int or float, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int or float, default=1
        Minimum number of samples in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight in each leaf.
    max_features : int, float, {"sqrt", "log2"} or None, default=1.0
        Number of candidate groups tried at each node.
    max_leaf_nodes : int, default=None
        Grow each tree best-first with at most this many leaves.
    min_impurity_decrease : float, default=0.0
        A node is split only if the weighted impurity decrease reaches this.
    bootstrap : bool, default=True
        Draw a bootstrap sample of the rows of ``X`` for each tree. Rows are
        drawn with probability proportional to ``sample_weight`` (times the
        class weights), and each tree weighs its rows by how often they were
        drawn, as in scikit-learn 1.9 whatever version is installed. With
        ``False`` every tree sees every row with its weight.
    max_samples : int or float, default=None
        Size of each bootstrap sample: all rows when ``None``, that many draws
        for an int (it may exceed the number of rows), and that fraction of the
        number of rows, or of the total ``sample_weight`` when it is given,
        for a float.
    oob_score : bool or callable, default=False
        Score the forest (R², or the given score) on the rows each tree did
        not draw.
    max_relationship_depth : int, default=2
        Maximum number of relationship hops of a path.
    max_lookup_depth : int, default=1
        Maximum number of lookups (many-to-one steps after the last table of a path)
        from the rows a path aggregates to the columns its conditions read, such as
        ``proportion(orders.order_items[products.category == 'toys'])``. These
        lookups start where ``max_relationship_depth`` stops and do not count as
        hops of it. The columns of the looked-up tables are also aggregated without
        conditions, such as ``mean(orders.order_items.products.price)``. ``0`` keeps
        conditions and aggregates on the last table of the path. A numeric column of
        a looked-up table gets ``max(2, max_condition_bins // 4)`` candidate cuts.
    primitives : "default" or sequence of str, default="default"
        Primitives of the unconditioned aggregates.
    max_conditions : int, default=2
        Conditions learned inside an aggregate: 0, 1 or 2. With 2, the second
        condition is searched for the best few first ones, such as
        ``count(orders[amount > 100.0 & type == 'express'])``; 1 fits about
        twice as fast.
    condition_penalty : float, default=0.0
        Gain each learned condition must pay before it is chosen: this value
        times the gain one condition makes by chance at the node (the node
        impurity for the Gini index and the squared error, a constant for the
        entropy, times the mean sample weight per row) and the log of the number
        of conditions its path offers. The best of many conditions gains by
        chance alone, so this Bonferroni-style correction keeps conditions that
        only fit noise out of small nodes; a question whose conditions do not
        pay for themselves is not asked. Improvements and importances stay the
        impurity decrease itself. Higher values prefer aggregates without
        conditions on small or noisy data; ``0`` disables it.
    max_search_samples : int or None, default=None
        Samples on which a node searches its aggregates with learned
        conditions. A node with more samples searches them on this many, drawn
        at random once per tree, with the leaf limits scaled to that share,
        then scores the best few on all its samples, so that the condition
        search costs the same at any size of the data. With
        ``record_candidates``, such a node records only those few among the
        questions with learned conditions. ``None`` searches on all samples.
    max_bins : int, default=255
        Thresholds per base feature.
    max_condition_bins : int, default=32
        Candidate cuts per numeric condition column before refinement; a
        quarter of it, at least 2, for a column of a looked-up table (see
        ``max_lookup_depth``).
    max_categories : int, default=32
        Most frequent categories tried in ``==`` conditions. In regression
        and binary classification, a column with more categories also gets
        conditions on sets of categories ranked by the mean target, as in
        :class:`~sklink.tree.RelationalDecisionTreeClassifier`. Each tree
        ranks them on its own bootstrap sample, so that its out-of-bag
        samples take no part in the ranking.
    record_candidates : int, default=0
        Number of best questions each tree keeps for each split node, in
        ``tree_.candidates`` of its estimator (see the tree). ``0`` keeps none.
    allow_reverse_paths : bool, default=False
        Allow paths that read rows of other entities through shared tables.
    handle_unknown_entity : {"error", "empty"}, default="error"
        What to do with keys that are not in the entity table.
    n_jobs : int, default=None
        Number of trees grown in parallel, in worker processes unless another
        joblib backend is configured. Each task grows a group of up to 16
        trees side by side, which scores their nodes in batches. Results do
        not depend on it.
    random_state : int, RandomState or None, default=None
        Controls bootstrapping, the sampling of ``max_features`` and the
        samples drawn for ``max_search_samples``.
    verbose : int, default=0
        Verbosity of the parallel loop.

    Attributes
    ----------
    estimators_ : list of RelationalDecisionTreeRegressor
        Fitted trees: ``n_estimators`` of them, unless a callback stopped
        the fit (see Notes).
    estimators_samples_ : list of ndarray
        Indices of the rows of ``X`` drawn for each tree, with repetitions and
        in draw order, as in scikit-learn. Drawn again from the seed of each
        tree at every access, so the forest does not store them.
    expressions_ : tuple of Expression
        Distinct questions used by all trees.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Mean impurity-based importance per column of ``X``.
    expression_importances_ : dict
        Importance per canonical expression name, averaged over the trees and
        normalized to sum to one, in decreasing order.
    oob_score_ : float
        Out-of-bag R² (or the given score); only with ``oob_score``.
    oob_prediction_ : ndarray of shape (n_samples,)
        Out-of-bag predictions; only with ``oob_score``.
    schema_ : Schema or None
        Part of the database schema the model reads.
    visibility_ : Visibility
        Visibility rules used during fit.
    n_features_in_ : int
        Number of columns of ``X``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Column names of ``X`` when it has them.

    See Also
    --------
    sklink.ensemble.RelationalRandomForestClassifier : The same forest for
        class labels.
    sklink.tree.RelationalDecisionTreeRegressor : The tree grown on each
        bootstrap sample.
    sklink.ensemble.RelationalGradientBoostingRegressor : Shallow trees fitted
        in sequence, each to the errors of the previous ones.

    Notes
    -----
    With scikit-learn 1.9 or later, ``set_callbacks`` follows the fit tree by
    tree, as described for :class:`RelationalRandomForestClassifier`.

    Examples
    --------
    >>> from sklink.datasets import make_relational_regression
    >>> from sklink.ensemble import RelationalRandomForestRegressor
    >>> db, X, y = make_relational_regression(300, output="numpy", random_state=0)
    >>> forest = RelationalRandomForestRegressor(
    ...     db, entity="customers", key=0, n_estimators=10, random_state=0
    ... ).fit(X, y)
    >>> forest.predict(X).shape
    (300,)
    """

    _tree_class = RelationalDecisionTreeRegressor
    _classification = False

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        n_estimators: int = 100,
        criterion: Literal["squared_error"] = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = 1.0,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        max_samples: int | float | None = None,
        oob_score: bool | Callable[..., float] = False,
        max_relationship_depth: int = 2,
        max_lookup_depth: int = 1,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 2,
        condition_penalty: float = 0.0,
        max_search_samples: int | None = None,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        record_candidates: int = 0,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            database,
            entity=entity,
            key=key,
            time=time,
            n_estimators=n_estimators,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            bootstrap=bootstrap,
            max_samples=max_samples,
            oob_score=oob_score,
            max_relationship_depth=max_relationship_depth,
            max_lookup_depth=max_lookup_depth,
            primitives=primitives,
            max_conditions=max_conditions,
            condition_penalty=condition_penalty,
            max_search_samples=max_search_samples,
            max_bins=max_bins,
            max_condition_bins=max_condition_bins,
            max_categories=max_categories,
            record_candidates=record_candidates,
            allow_reverse_paths=allow_reverse_paths,
            handle_unknown_entity=handle_unknown_entity,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )

    @with_callbacks
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Self:
        """Grow the trees.

        With scikit-learn 1.9 or later, callbacks set with ``set_callbacks``
        follow the fit: see :class:`RelationalRandomForestClassifier`.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : array-like of shape (n_samples,)
            Target values.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights. With ``bootstrap=True`` they set how often each
            row is drawn; integer weights then match repeating rows in
            distribution, not tree by tree. The bins and condition cuts shared
            by all trees are learned once from these weights, not from any
            bootstrap sample, and a row of weight zero is ignored as if it were
            not in ``X``.

        Returns
        -------
        self : RelationalRandomForestRegressor
            Fitted estimator.
        """

        def make_stats(
            y_checked: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray | None, float]:
            stats, offset = regression_stats(y_checked, np.ones(len(y_checked)))
            return stats, None, offset

        return self._fit_forest(X, y, sample_weight, make_stats)

    def predict(self, X: Any) -> np.ndarray:
        """Mean prediction of the trees.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted values.
        """
        return self._chunked(X, lambda values: self._mean_output(values)[:, 0])
