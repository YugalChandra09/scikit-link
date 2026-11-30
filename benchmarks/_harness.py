"""Splits, scoring and the evaluation of one method on one task."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks._measure import MemoryMeter, memory_tool
from benchmarks._tuning import _plain, search, tool_name
from benchmarks.datasets._base import table_shape
from benchmarks.methods import Method, TabularEncoder, default_learners, sample_features
from benchmarks.schema import METRICS, environment

if TYPE_CHECKING:
    import pandas as pd

    from benchmarks.datasets import TaskData, TaskSpec

__all__ = [
    "RunConfig",
    "Split",
    "build_document",
    "make_splits",
    "predictions_dir",
    "run_method",
    "score",
    "splits_digest",
    "write_predictions",
]


@dataclass(frozen=True)
class RunConfig:
    """Settings shared by every method of a run.

    Parameters
    ----------
    seeds : int
        Repetitions; seeds ``0 .. seeds - 1``.
    n_splits : int
        Folds of k-fold or temporal splits (ignored for official splits).
    n_trials : int
        Configurations evaluated by each hyperparameter search (0: defaults).
    budget_seconds : float or None
        Time budget of each search.
    n_jobs : int or None
        Threads of every learner and model.
    inner_fraction : float
        Share of the training rows held out for tuning and early stopping.
    overrides : dict
        ``{method: {"features": {...}, "learner": {...}}}`` from ``--set``.
    predictions : Path or None
        Folder for the test predictions of official splits, written in the
        RelBench leaderboard format (see :func:`write_predictions`).
    refit : {"train", "train+val"}
        Rows of the final fit on official splits. ``"train+val"`` refits the
        configuration and boosting rounds found on val on train and val
        together, so the model sees every row up to the test period; test
        stays out of every fit either way.
    """

    seeds: int = 5
    n_splits: int = 5
    n_trials: int = 30
    budget_seconds: float | None = None
    n_jobs: int | None = -1
    inner_fraction: float = 0.2
    overrides: Mapping[str, Mapping[str, dict[str, Any]]] = field(default_factory=dict)
    predictions: Path | None = None
    refit: str = "train"


@dataclass(frozen=True)
class Split:
    """Row positions of one outer split and of its inner validation split."""

    seed: int
    fold: int
    fit: np.ndarray
    test: np.ndarray
    inner_train: np.ndarray
    inner_valid: np.ndarray


# -------------------------------------------------------------------- splits
def _holdout(
    rows: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    *,
    fraction: float,
    seed: int,
    stratify: bool,
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        inner, valid = next(splitter.split(rows, groups=groups[rows]))
        return rows[inner], rows[valid]
    train, valid = train_test_split(
        rows,
        test_size=fraction,
        random_state=seed,
        stratify=y[rows] if stratify else None,
    )
    return np.sort(train), np.sort(valid)


def _temporal_holdout(
    rows: np.ndarray,
    cutoffs: np.ndarray,
    keys: np.ndarray,
    fraction: float,
    seed: int,
    horizon: np.timedelta64,
) -> tuple[np.ndarray, np.ndarray]:
    """Latest cutoffs of the training rows as validation, else a grouped holdout.

    As in the outer split, an inner training row is kept only when its label
    period (``cutoff + horizon``) ends by the first validation cutoff.
    """
    distinct = np.unique(cutoffs[rows])
    if distinct.size < 2:
        return _holdout(
            rows, cutoffs, keys, fraction=fraction, seed=seed, stratify=False
        )
    n_valid = max(1, round(fraction * distinct.size))
    first_valid = distinct[-n_valid]
    later = cutoffs[rows] >= first_valid
    early = ~later & (cutoffs[rows] + horizon <= first_valid)
    if not early.any():
        raise ValueError(
            "No inner training rows remain: every training cutoff is within the "
            "label horizon of the inner validation cutoffs. Use fewer splits."
        )
    return rows[early], rows[later]


def make_splits(spec: TaskSpec, data: TaskData, config: RunConfig) -> list[Split]:
    """Outer splits of every seed, each with its inner validation split.

    Parameters
    ----------
    spec : TaskSpec
        Gives the protocol (``kfold``, ``temporal`` or ``official``).
    data : TaskData
        The task.
    config : RunConfig
        Seeds, folds and inner fraction.

    Returns
    -------
    splits : list of Split
        Seed-major.
    """
    import pandas as pd
    from sklearn.model_selection import (
        GroupKFold,
        KFold,
        StratifiedGroupKFold,
        StratifiedKFold,
    )

    from sklink.model_selection import TemporalCutoffSplit

    X, y = data.X, data.y
    keys = X[data.key].to_numpy()
    grouped = len(np.unique(keys)) < len(keys)
    groups = keys if grouped else None
    binary = spec.task_type == "binary"
    fraction = config.inner_fraction
    splits: list[Split] = []
    for seed in range(config.seeds):
        if spec.split == "official":
            if data.official is None:
                raise ValueError(f"{spec.dataset} declares no official split.")
            train, valid, test = data.official
            fit = train if config.refit == "train" else np.concatenate([train, valid])
            splits.append(Split(seed, 0, fit, test, train, valid))
            continue
        if spec.split == "temporal":
            if data.time is None:
                raise ValueError(f"{spec.dataset} has no cutoff column.")
            outer = TemporalCutoffSplit(
                time=data.time,
                n_splits=config.n_splits,
                label_horizon=spec.label_horizon,
            )
            pairs = outer.split(X)
            cutoffs = X[data.time].to_numpy(dtype="datetime64[ns]")
            horizon = np.timedelta64(pd.Timedelta(spec.label_horizon or 0))
        else:
            if binary:
                cv: Any = (
                    StratifiedGroupKFold(
                        config.n_splits, shuffle=True, random_state=seed
                    )
                    if grouped
                    else StratifiedKFold(
                        config.n_splits, shuffle=True, random_state=seed
                    )
                )
            else:
                cv = (
                    GroupKFold(config.n_splits, shuffle=True, random_state=seed)
                    if grouped
                    else KFold(config.n_splits, shuffle=True, random_state=seed)
                )
            pairs = cv.split(X, y, groups)
        for fold, (fit, test) in enumerate(pairs):
            if spec.split == "temporal":
                inner, valid = _temporal_holdout(
                    fit, cutoffs, keys, fraction, seed, horizon
                )
            else:
                inner, valid = _holdout(
                    fit, y, groups, fraction=fraction, seed=seed, stratify=binary
                )
            splits.append(Split(seed, fold, fit, test, inner, valid))
    return splits


def splits_digest(splits: list[Split], y: np.ndarray) -> str:
    """Fingerprint of the rows and labels of every split.

    Stored in the ``params`` of every run entry, so that entries computed in
    separate runs (for example DFS in its own environment) can be checked to
    share the same folds and labels.

    Parameters
    ----------
    splits : list of Split
        From :func:`make_splits`.
    y : ndarray
        Labels of the task.

    Returns
    -------
    digest : str
        A SHA-256 hex digest.
    """
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(y, dtype=np.float64).tobytes())
    for split in splits:
        digest.update(f"|{split.seed}:{split.fold}".encode())
        for rows in (split.fit, split.test, split.inner_train, split.inner_valid):
            digest.update(b"|")
            digest.update(np.ascontiguousarray(rows, dtype=np.int64).tobytes())
    return digest.hexdigest()


# ------------------------------------------------------------------- scoring
def score(metric: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Score predictions (positive-class probabilities or values).

    Parameters
    ----------
    metric : str
        A name of :data:`benchmarks.schema.METRICS`.
    y_true, y_pred : ndarray
        Labels and predictions.

    Returns
    -------
    score : float
    """
    from sklearn import metrics

    if metric == "roc_auc":
        return float(metrics.roc_auc_score(y_true, y_pred))
    if metric == "average_precision":
        return float(metrics.average_precision_score(y_true, y_pred))
    if metric == "accuracy":
        return float(metrics.accuracy_score(y_true, y_pred >= 0.5))
    if metric == "rmse":
        return float(metrics.root_mean_squared_error(y_true, y_pred))
    if metric == "mae":
        return float(metrics.mean_absolute_error(y_true, y_pred))
    if metric == "r2":
        return float(metrics.r2_score(y_true, y_pred))
    raise ValueError(f"Unknown metric {metric!r}.")


# ---------------------------------------------------------------- one method
_BLOCK_ROWS = 20_000


def _join(parts: list[Any]) -> Any:
    """One column from its blocks, keeping a categorical dtype categorical."""
    import pandas as pd

    # Arrays, not Series: the frame is indexed by the samples, not 0..n-1.
    if isinstance(parts[0], np.ndarray):
        return np.concatenate(parts) if len(parts) > 1 else parts[0]
    if len(parts) == 1:
        return parts[0].array
    if isinstance(parts[0].dtype, pd.CategoricalDtype):
        return pd.api.types.union_categoricals(parts)
    return pd.concat(parts, ignore_index=True).array


def _flat(data: TaskData, builder: Any, rows: np.ndarray) -> pd.DataFrame:
    import pandas as pd

    X = data.X.iloc[rows]
    # Features are computed for a block of samples at a time, each sample on
    # its own, so the values do not depend on the blocks. Each block's numbers
    # become float32 at once, as TabularEncoder would make them anyway: wide
    # tables (thousands of columns on Home Credit) never exist in float64 for
    # every sample at once.
    columns: dict[str, list[Any]] = {}
    for start in range(0, len(X), _BLOCK_ROWS):
        features = builder.transform(X.iloc[start : start + _BLOCK_ROWS])
        for column in features.columns:
            series = features[column]
            columns.setdefault(column, []).append(
                series.to_numpy(dtype=np.float32)
                if series.dtype == np.float64
                else series.reset_index(drop=True)
            )
        del features
    # Each column's blocks are freed as soon as it is joined, and the frame
    # keeps the joined arrays without copying them into one block.
    wide = pd.DataFrame(
        {column: _join(columns.pop(column)) for column in list(columns)},
        index=X.index,
        copy=False,
    )
    flat = pd.concat([sample_features(data, X), wide], axis=1)
    duplicated = flat.columns[flat.columns.duplicated()].tolist()
    if duplicated:
        raise ValueError(f"Feature names {duplicated} appear twice in the flat table.")
    return flat


@dataclass
class _Outcome:
    score: float
    fit_seconds: float
    predict_seconds: float
    peak_mb: float | None
    n_features: int
    tuned: dict[str, Any] | None
    search_seconds: float = 0.0
    predictions: np.ndarray | None = None


def _search(
    method: Method,
    spec: TaskSpec,
    data: TaskData,
    split: Split,
    config: RunConfig,
    feature_params: dict[str, Any],
    fixed: dict[str, Any],
) -> dict[str, Any]:
    """Tune the learner on the inner split; return its effective parameters."""
    learner = method.learner
    assert learner is not None
    y = data.y
    inner = method.builder(data, feature_params).fit(
        data.X.iloc[split.inner_train], y[split.inner_train]
    )
    train = _flat(data, inner, split.inner_train)
    encoder = TabularEncoder().fit(train)
    X_train = encoder.transform(train)
    del train
    X_valid = encoder.transform(_flat(data, inner, split.inner_valid))
    y_train, y_valid = y[split.inner_train], y[split.inner_valid]

    def objective(params: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        model, effective = learner.fit(
            {**params, **fixed},
            task_type=spec.task_type,
            seed=split.seed,
            n_jobs=config.n_jobs,
            categorical=encoder.categorical_,
            X=X_train,
            y=y_train,
            X_val=X_valid,
            y_val=y_valid,
        )
        pred = learner.predict(model, X_valid, spec.task_type)
        return score(spec.metric, y_valid, pred), effective

    return search(
        objective,
        {k: v for k, v in learner.space.items() if k not in fixed},
        {**learner.defaults, **fixed},
        n_trials=config.n_trials,
        budget_seconds=config.budget_seconds,
        seed=split.seed,
        maximize=METRICS[spec.metric],
    )


def _gbdt_split(
    method: Method,
    spec: TaskSpec,
    data: TaskData,
    split: Split,
    config: RunConfig,
    feature_params: dict[str, Any],
    fixed: dict[str, Any],
) -> _Outcome:
    from sklink.engine import clear_cache

    learner = method.learner
    assert learner is not None
    y = data.y
    started = time.perf_counter()
    best = _search(method, spec, data, split, config, feature_params, fixed)
    searched = time.perf_counter() - started
    # The search evaluated sklink expressions too; the timed pipeline starts cold.
    clear_cache()

    with MemoryMeter() as meter:
        start = time.perf_counter()
        builder = method.builder(data, feature_params).fit(
            data.X.iloc[split.fit], y[split.fit]
        )
        flat = _flat(data, builder, split.fit)
        encoder = TabularEncoder().fit(flat)
        encoded = encoder.transform(flat)
        del flat
        model, _ = learner.fit(
            best,
            task_type=spec.task_type,
            seed=split.seed,
            n_jobs=config.n_jobs,
            categorical=encoder.categorical_,
            X=encoded,
            y=y[split.fit],
        )
        fitted = time.perf_counter()
        test = encoder.transform(_flat(data, builder, split.test))
        pred = learner.predict(model, test, spec.task_type)
        done = time.perf_counter()
    return _Outcome(
        score=score(spec.metric, y[split.test], pred),
        fit_seconds=fitted - start,
        predict_seconds=done - fitted,
        peak_mb=meter.peak_mb,
        n_features=encoded.shape[1],
        tuned=best,
        search_seconds=searched,
        predictions=np.asarray(pred, dtype=float),
    )


def _relational_model(
    method: Method,
    spec: TaskSpec,
    data: TaskData,
    seed: int,
    n_jobs: int | None,
    params: dict[str, Any],
) -> Any:
    from sklink.ensemble import (
        RelationalGradientBoostingClassifier,
        RelationalGradientBoostingRegressor,
        RelationalRandomForestClassifier,
        RelationalRandomForestRegressor,
    )
    from sklink.tree import (
        RelationalDecisionTreeClassifier,
        RelationalDecisionTreeRegressor,
    )

    classes = {
        ("forest", "binary"): RelationalRandomForestClassifier,
        ("forest", "regression"): RelationalRandomForestRegressor,
        ("tree", "binary"): RelationalDecisionTreeClassifier,
        ("tree", "regression"): RelationalDecisionTreeRegressor,
        ("gb", "binary"): RelationalGradientBoostingClassifier,
        ("gb", "regression"): RelationalGradientBoostingRegressor,
    }
    cls = classes[method.model or "", spec.task_type]
    if method.model == "forest":
        params = {"n_jobs": n_jobs, **params}
    return cls(
        data.get_database(),
        entity=data.entity,
        key=data.key,
        time=data.time,
        random_state=seed,
        **params,
    )


def _model_predict(estimator: Any, X: pd.DataFrame, task_type: str) -> np.ndarray:
    if task_type == "binary":
        return np.asarray(estimator.predict_proba(X))[:, 1]
    return np.asarray(estimator.predict(X), dtype=float)


def _model_split(
    method: Method,
    spec: TaskSpec,
    data: TaskData,
    split: Split,
    config: RunConfig,
    fixed: dict[str, Any],
) -> _Outcome:
    """Tune a relational model on the inner split like a GBDT, then refit it."""
    from sklink.engine import clear_cache

    X, y = data.X, data.y

    def objective(params: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        model = _relational_model(
            method, spec, data, split.seed, config.n_jobs, params
        ).fit(X.iloc[split.inner_train], y[split.inner_train])
        pred = _model_predict(model, X.iloc[split.inner_valid], spec.task_type)
        return score(spec.metric, y[split.inner_valid], pred), params

    started = time.perf_counter()
    if config.n_trials == 0:
        # The defaults, as search() would return them: a relational model
        # learns nothing from a trial (no rounds to early-stop), so its one
        # fit on the inner split would only cost time.
        best = _plain({**method.params, **fixed})
    else:
        best = search(
            objective,
            {k: v for k, v in method.space.items() if k not in fixed},
            {**method.params, **fixed},
            n_trials=config.n_trials,
            budget_seconds=config.budget_seconds,
            seed=split.seed,
            maximize=METRICS[spec.metric],
        )
    searched = time.perf_counter() - started
    clear_cache()
    estimator = _relational_model(method, spec, data, split.seed, config.n_jobs, best)
    with MemoryMeter() as meter:
        start = time.perf_counter()
        estimator.fit(X.iloc[split.fit], y[split.fit])
        fitted = time.perf_counter()
        pred = _model_predict(estimator, X.iloc[split.test], spec.task_type)
        done = time.perf_counter()
    return _Outcome(
        score=score(spec.metric, y[split.test], pred),
        fit_seconds=fitted - start,
        predict_seconds=done - fitted,
        peak_mb=meter.peak_mb,
        n_features=len(estimator.expressions_),
        tuned=best,
        search_seconds=searched,
        predictions=np.asarray(pred, dtype=float),
    )


def predictions_dir(root: Path, method: str, seed: int) -> Path:
    """Folder of one method and seed: a RelBench submission directory."""
    return Path(root) / method / f"seed{seed}"


def write_predictions(
    root: Path,
    method: str,
    spec: TaskSpec,
    data: TaskData,
    split: Split,
    pred: np.ndarray,
) -> Path:
    """Write test predictions as a RelBench leaderboard prediction table.

    The file is ``<root>/<method>/seed<seed>/<dataset>__<task>.csv`` with the
    entity, time and target columns of the official test table, in its row
    order, which is what ``python -m relbench.submit <folder>`` scores and
    packages. Binary tasks hold positive-class probabilities.

    Returns
    -------
    path : Path
        The file written.
    """
    import pandas as pd

    if data.prediction_columns is None:
        raise ValueError(f"{spec.dataset} has no official prediction table format.")
    entity, time_col, target = data.prediction_columns
    rows = data.X.iloc[split.test]
    table = pd.DataFrame(
        {
            entity: rows[data.key].to_numpy(),
            time_col: rows[data.time].to_numpy() if data.time else None,
            target: np.asarray(pred, dtype=float),
        }
    )
    folder = predictions_dir(root, method, split.seed)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{spec.dataset}__{spec.task}.csv"
    # Written aside and renamed: an interrupted write leaves no partial table
    # that the resume of benchmarks.leaderboard would take for a finished one.
    partial = path.with_name(f".{path.name}.partial")
    table.to_csv(partial, index=False)
    partial.replace(path)
    return path


def run_method(
    method: Method,
    spec: TaskSpec,
    data: TaskData,
    splits: list[Split],
    config: RunConfig,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Evaluate one method on every split and return its results entry.

    Parameters
    ----------
    method : Method
        The method.
    spec : TaskSpec
        The task.
    data : TaskData
        Its data.
    splits : list of Split
        From :func:`make_splits`.
    config : RunConfig
        Shared settings.
    log : callable, default=print
        Progress messages.

    Returns
    -------
    entry : dict
        One element of ``results`` in the results format.
    """
    from sklink.engine import clear_cache

    override = config.overrides.get(method.name, {})
    if method.kind == "gbdt":
        params = {**method.params, **override.get("features", {})}
        fixed = dict(override.get("learner", {}))
    else:
        if override.get("learner"):
            raise ValueError(
                f"{method.name} has no learner; set its parameters as "
                f"{method.name}.PARAM=VALUE."
            )
        # A model parameter set on the command line is fixed: out of the search.
        params = {}
        fixed = dict(override.get("features", {}))
    outcomes = []
    for split in splits:
        # Values cached by sklink in earlier splits would make its times look
        # better than a cold pipeline; every split starts empty.
        clear_cache()
        if method.kind == "gbdt":
            outcome = _gbdt_split(method, spec, data, split, config, params, fixed)
        else:
            outcome = _model_split(method, spec, data, split, config, fixed)
        outcomes.append(outcome)
        log(
            f"  {method.name} seed={split.seed} split={split.fold}: "
            f"{spec.metric}={outcome.score:.4f}, fit {outcome.fit_seconds:.1f}s, "
            f"search {outcome.search_seconds:.1f}s"
        )
    if (
        config.predictions is not None
        and spec.split == "official"
        and data.prediction_columns is not None
    ):
        for split, outcome in zip(splits, outcomes, strict=True):
            assert outcome.predictions is not None
            path = write_predictions(
                config.predictions, method.name, spec, data, split, outcome.predictions
            )
            log(f"  wrote {path}")
    digest = splits_digest(splits, data.y)
    scores = [round(o.score, 6) for o in outcomes]
    memory = [o.peak_mb for o in outcomes if o.peak_mb is not None]
    common = {
        "tuned": [o.tuned for o in outcomes],
        "search_seconds": round(
            float(np.mean([o.search_seconds for o in outcomes])), 3
        ),
        "n_jobs": config.n_jobs,
        "splits_digest": digest,
    }
    if method.kind == "gbdt":
        assert method.learner is not None
        described: dict[str, Any] = {
            "features": method.features,
            "feature_params": params,
            "learner": method.learner.name,
            "fixed_learner_params": fixed,
            **common,
        }
    else:
        described = {"model": method.model, "fixed_params": fixed, **common}
    tuning = {
        "tool": tool_name(config.n_trials),
        "n_trials": config.n_trials,
        "budget_seconds": config.budget_seconds,
    }
    reference = data.manual_reference if method.features == "manual" else None
    return {
        "method": method.name,
        "label": method.label,
        "family": method.family,
        "source": "run",
        "reference": reference or method.reference,
        "params": described,
        "score_mean": round(float(np.mean(scores)), 6),
        "score_std": round(float(np.std(scores)), 6),
        "scores": scores,
        "fit_seconds": round(float(np.mean([o.fit_seconds for o in outcomes])), 3),
        "predict_seconds": round(
            float(np.mean([o.predict_seconds for o in outcomes])), 3
        ),
        "peak_memory_mb": round(max(memory), 1) if memory else None,
        "n_features": int(np.median([o.n_features for o in outcomes])),
        "tuning": tuning,
    }


# ------------------------------------------------------------------ document
def protocol_notes(spec: TaskSpec, data: TaskData, config: RunConfig) -> list[str]:
    """Describe how this run was done, for ``protocol.notes``."""
    tool = tool_name(config.n_trials) or "no search (defaults)"
    memory = memory_tool()
    measured = (
        f"peak_memory_mb: {memory} peak over fit and predict above the start of "
        "the split (a lower bound), the maximum over splits."
        if memory is not None
        else "peak_memory_mb: not measured (psutil is not installed)."
    )
    budget = (
        "" if config.budget_seconds is None else f", budget {config.budget_seconds}s"
    )
    notes = [
        "Rule 2: every learned statistic (category vocabularies, DFS interesting "
        "values, sklink catalogs and thresholds, GBDT encoders) is fitted on the "
        "training rows of each split only.",
        f"GBDT tuning: {tool}, {config.n_trials} trials per split{budget}, first "
        "trial = defaults. The search is nested in each outer split on an inner "
        f"validation split ({config.inner_fraction:.0%} of the training rows, or "
        "the official validation table), which also early-stops boosting; the "
        "best configuration is refitted on the whole training split with the "
        "number of rounds found.",
        "sklink_forest, sklink_gb and sklink_tree get the same search (same "
        "trials, budget and inner validation split, defaults first) over their "
        "own space, then are refitted on the whole training split.",
        f"Times are means per split of the whole pipeline (features + model), "
        f"n_jobs={config.n_jobs}; fit_seconds excludes the search. {measured}",
        "Every method uses the same splits; params.splits_digest fingerprints "
        "their rows and labels.",
    ]
    if spec.split == "official":
        notes.append(
            "Refit regime: the final model is fitted on the official train table "
            "only, as in RelBench's own baselines."
            if config.refit == "train"
            else "Refit regime: train + val. The configuration and boosting rounds "
            "are chosen on val as above, then the final model (features, encoders "
            "and learner) is refitted on train and val together with those rounds, "
            "so it sees every row up to the test period; test stays out of every "
            "fit and choice."
        )
    if spec.split == "temporal":
        horizon = spec.label_horizon or "0 (labels known at the cutoff)"
        notes.append(
            "Temporal protocol: TemporalCutoffSplit (expanding window) with "
            f"label_horizon={horizon}; every training cutoff plus the horizon ends "
            "by the first test cutoff, and the inner validation split is the "
            "latest training cutoffs under the same rule. Rows are visible when "
            "their time is strictly before the sample's cutoff, for every method."
        )
    if default_learners() == ["hgb"]:
        notes.append(
            "LightGBM, XGBoost and CatBoost were not installed: the GBDT is "
            "scikit-learn's HistGradientBoosting."
        )
    return notes + list(data.notes)


def build_document(
    spec: TaskSpec,
    data: TaskData,
    config: RunConfig,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble a results document for this run.

    Parameters
    ----------
    spec : TaskSpec
        The task.
    data : TaskData
        Its data.
    config : RunConfig
        Settings of the run.
    results : list of dict
        Entries from :func:`run_method`.

    Returns
    -------
    document : dict
    """
    keys = data.X[data.key]
    return {
        "format_version": 1,
        "dataset": {
            "name": spec.dataset,
            "display_name": spec.display_name,
            "task": spec.task,
            "source": spec.source,
            "url": spec.url,
            "license": spec.license,
            "n_entities": int(keys.nunique()),
            "n_samples": len(data.X),
            "tables": [
                dict(
                    zip(
                        ("name", "rows", "columns"),
                        (name, *table_shape(data.tables, name)),
                        strict=True,
                    )
                )
                for name in data.tables
            ],
        },
        "metric": {"name": spec.metric, "higher_is_better": METRICS[spec.metric]},
        "protocol": {
            "split": spec.split,
            "n_splits": 1 if spec.split == "official" else config.n_splits,
            "seeds": config.seeds,
            "notes": protocol_notes(spec, data, config),
        },
        "environment": environment(),
        "results": results,
    }
