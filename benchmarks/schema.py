"""Results format of the benchmarks (``format_version`` 1).

One JSON document per (dataset, task), written to
``benchmarks/results/<dataset>__<task>.json``. The documentation site reads
these files, so the format is validated before every write and by the tests.

Document layout::

    format_version: 1
    dataset:     name, display_name, task, source, url, license,
                 n_entities, n_samples, tables: [{name, rows, columns}]
    metric:      name, higher_is_better
    protocol:    split ("official" | "kfold" | "temporal"), n_splits, seeds,
                 notes: [str]
    environment: sklink_version, python, platform, cpu, date
    results:     [{method, label, family, source, reference, params,
                   score_mean, score_std, scores, fit_seconds,
                   predict_seconds, peak_memory_mb, n_features,
                   tuning: {tool, n_trials, budget_seconds} | null}]

``seeds`` is the number of repetitions: seeds ``0 .. seeds - 1`` are used.
``scores`` holds one score per (seed, split), seed-major. ``score_std`` is the
population standard deviation of ``scores``. Times are means per split, in
seconds, of the whole pipeline (features and model); ``fit_seconds`` excludes
hyperparameter search, whose budget is recorded in ``tuning``.
"""

import datetime as dt
import json
import math
import os
import platform
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "FAMILIES",
    "FORMAT_VERSION",
    "METRICS",
    "SOURCES",
    "SPLITS",
    "ProtocolMismatchError",
    "environment",
    "merge_results",
    "read_results",
    "results_path",
    "validate",
    "write_results",
]

FORMAT_VERSION = 1
#: Metric name -> whether a higher value is better.
METRICS: dict[str, bool] = {
    "roc_auc": True,
    "average_precision": True,
    "accuracy": True,
    "r2": True,
    "rmse": False,
    "mae": False,
}
FAMILIES = (
    "sklink",
    "flatten+gbdt",
    "dfs+gbdt",
    "automl",
    "gnn",
    "literature",
    "baseline",
)
SOURCES = ("run", "reported")
SPLITS = ("official", "kfold", "temporal")

_DATASET_KEYS = {
    "name": str,
    "display_name": str,
    "task": str,
    "source": str,
    "url": str,
    "license": str,
    "n_entities": int,
    "n_samples": int,
    "tables": list,
}
_ENVIRONMENT_KEYS = ("sklink_version", "python", "platform", "cpu", "date")
_RESULT_KEYS = (
    "method",
    "label",
    "family",
    "source",
    "reference",
    "params",
    "score_mean",
    "score_std",
    "scores",
    "fit_seconds",
    "predict_seconds",
    "peak_memory_mb",
    "n_features",
    "tuning",
)
_TOP_KEYS = ("format_version", "dataset", "metric", "protocol", "environment")


class ProtocolMismatchError(ValueError):
    """New results were obtained under another protocol than the stored ones."""


def results_path(directory: str | os.PathLike[str], dataset: str, task: str) -> Path:
    """Return the path of the results file of a (dataset, task).

    Parameters
    ----------
    directory : str or path-like
        Results folder.
    dataset, task : str
        Dataset and task names.

    Returns
    -------
    path : Path
        ``<directory>/<dataset>__<task>.json``.
    """
    return Path(directory) / f"{dataset}__{task}.json"


def _cpu_name() -> str:
    name = platform.processor()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    return f"{name or platform.machine()} ({os.cpu_count()} logical cores)"


def environment() -> dict[str, str]:
    """Describe the machine and versions of the current run.

    Returns
    -------
    environment : dict
        ``sklink_version``, ``python``, ``platform``, ``cpu`` and ``date``
        (UTC, ISO 8601).
    """
    import sklink

    return {
        "sklink_version": sklink.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "date": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
    }


# ------------------------------------------------------------------ validation
def _is_number(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_optional_number(
    problems: list[str], where: str, value: Any, *, minimum: float = 0.0
) -> None:
    if value is not None and not (_is_number(value) and value >= minimum):
        problems.append(f"{where} must be null or a finite number >= {minimum}.")


def _check_mapping(
    problems: list[str], where: str, value: Any, keys: Sequence[str]
) -> bool:
    if not isinstance(value, Mapping):
        problems.append(f"{where} must be an object.")
        return False
    missing = [k for k in keys if k not in value]
    extra = sorted(set(value) - set(keys))
    if missing:
        problems.append(f"{where} misses {missing}.")
    if extra:
        problems.append(f"{where} has unknown keys {extra}.")
    return not missing


def _validate_dataset(problems: list[str], dataset: Any) -> None:
    if not _check_mapping(problems, "dataset", dataset, list(_DATASET_KEYS)):
        return
    for key, kind in _DATASET_KEYS.items():
        value = dataset[key]
        ok = _is_int(value) and value >= 0 if kind is int else isinstance(value, kind)
        if not ok:
            problems.append(f"dataset.{key} must be a {kind.__name__}.")
    if not isinstance(dataset["tables"], list):
        return
    for i, table in enumerate(dataset["tables"]):
        where = f"dataset.tables[{i}]"
        if not _check_mapping(problems, where, table, ["name", "rows", "columns"]):
            continue
        if not isinstance(table["name"], str):
            problems.append(f"{where}.name must be a string.")
        for key in ("rows", "columns"):
            if not (_is_int(table[key]) and table[key] >= 0):
                problems.append(f"{where}.{key} must be an integer >= 0.")


def _validate_result(problems: list[str], i: int, result: Any) -> None:
    where = f"results[{i}]"
    if not _check_mapping(problems, where, result, _RESULT_KEYS):
        return
    for key in ("method", "label"):
        if not (isinstance(result[key], str) and result[key]):
            problems.append(f"{where}.{key} must be a non-empty string.")
    if result["family"] not in FAMILIES:
        problems.append(f"{where}.family must be one of {list(FAMILIES)}.")
    if result["source"] not in SOURCES:
        problems.append(f"{where}.source must be one of {list(SOURCES)}.")
    reference = result["reference"]
    if reference is not None and not isinstance(reference, str):
        problems.append(f"{where}.reference must be null or a string.")
    if result["source"] == "reported" and not reference:
        problems.append(f"{where} is reported and needs a reference.")
    if not isinstance(result["params"], Mapping):
        problems.append(f"{where}.params must be an object.")
    if not _is_number(result["score_mean"]):
        problems.append(f"{where}.score_mean must be a finite number.")
    _check_optional_number(problems, f"{where}.score_std", result["score_std"])
    scores = result["scores"]
    if not (isinstance(scores, list) and all(_is_number(s) for s in scores)):
        problems.append(f"{where}.scores must be a list of finite numbers.")
    elif result["source"] == "run" and not scores:
        problems.append(f"{where} is a run and needs its scores.")
    for key in ("fit_seconds", "predict_seconds", "peak_memory_mb"):
        _check_optional_number(problems, f"{where}.{key}", result[key])
    n_features = result["n_features"]
    if n_features is not None and not (_is_int(n_features) and n_features >= 0):
        problems.append(f"{where}.n_features must be null or an integer >= 0.")
    tuning = result["tuning"]
    keys = ["tool", "n_trials", "budget_seconds"]
    if tuning is not None and _check_mapping(problems, f"{where}.tuning", tuning, keys):
        if tuning["tool"] is not None and not isinstance(tuning["tool"], str):
            problems.append(f"{where}.tuning.tool must be null or a string.")
        if not (_is_int(tuning["n_trials"]) and tuning["n_trials"] >= 0):
            problems.append(f"{where}.tuning.n_trials must be an integer >= 0.")
        _check_optional_number(
            problems, f"{where}.tuning.budget_seconds", tuning["budget_seconds"]
        )


def validate(document: Any) -> None:
    """Check that a document follows the results format.

    Parameters
    ----------
    document : dict
        Parsed results document.

    Raises
    ------
    ValueError
        Listing every problem found.
    """
    problems: list[str] = []
    if not _check_mapping(problems, "document", document, [*_TOP_KEYS, "results"]):
        raise ValueError("Invalid results document:\n- " + "\n- ".join(problems))
    if document["format_version"] != FORMAT_VERSION:
        problems.append(f"format_version must be {FORMAT_VERSION}.")
    _validate_dataset(problems, document["dataset"])
    metric = document["metric"]
    if _check_mapping(problems, "metric", metric, ["name", "higher_is_better"]):
        if metric["name"] not in METRICS:
            problems.append(f"metric.name must be one of {sorted(METRICS)}.")
        elif metric["higher_is_better"] is not METRICS[metric["name"]]:
            problems.append(
                f"metric.higher_is_better must be {METRICS[metric['name']]} "
                f"for {metric['name']}."
            )
    protocol = document["protocol"]
    keys = ["split", "n_splits", "seeds", "notes"]
    if _check_mapping(problems, "protocol", protocol, keys):
        if protocol["split"] not in SPLITS:
            problems.append(f"protocol.split must be one of {list(SPLITS)}.")
        for key in ("n_splits", "seeds"):
            if not (_is_int(protocol[key]) and protocol[key] >= 1):
                problems.append(f"protocol.{key} must be an integer >= 1.")
        notes = protocol["notes"]
        if not (isinstance(notes, list) and all(isinstance(n, str) for n in notes)):
            problems.append("protocol.notes must be a list of strings.")
    env = document["environment"]
    if _check_mapping(problems, "environment", env, _ENVIRONMENT_KEYS):
        for key in _ENVIRONMENT_KEYS:
            if not isinstance(env[key], str):
                problems.append(f"environment.{key} must be a string.")
    results = document["results"]
    if not isinstance(results, list):
        problems.append("results must be a list.")
    else:
        for i, result in enumerate(results):
            _validate_result(problems, i, result)
        methods = [str(r.get("method")) for r in results if isinstance(r, Mapping)]
        duplicated = sorted({m for m in methods if methods.count(m) > 1})
        if duplicated:
            problems.append(f"results repeat the methods {duplicated}.")
    if problems:
        raise ValueError("Invalid results document:\n- " + "\n- ".join(problems))


# ------------------------------------------------------------------- reading
def read_results(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and validate a results file.

    Parameters
    ----------
    path : str or path-like
        A ``<dataset>__<task>.json`` file.

    Returns
    -------
    document : dict
    """
    with open(path, encoding="utf-8") as handle:
        document: dict[str, Any] = json.load(handle)
    validate(document)
    return document


def _comparable(protocol: Mapping[str, Any]) -> tuple[Any, ...]:
    return (protocol["split"], protocol["n_splits"], protocol["seeds"])


def merge_results(
    existing: Mapping[str, Any] | None,
    new: Mapping[str, Any],
    *,
    replace_protocol: bool = False,
) -> dict[str, Any]:
    """Merge the results of a new run into a stored document.

    Entries of ``new`` replace the stored entries with the same ``method``;
    every other stored entry, including reported results from the literature,
    is kept.

    Parameters
    ----------
    existing : dict or None
        Stored document, or ``None`` when there is none yet.
    new : dict
        Document of the new run.
    replace_protocol : bool, default=False
        When the protocol (split, number of splits or seeds) or the metric
        differs, drop the stored ``"run"`` entries instead of raising. Reported
        entries are always kept.

    Returns
    -------
    document : dict
        The merged document, with the dataset, metric, protocol and
        environment of ``new``.

    Raises
    ------
    ProtocolMismatchError
        When the protocol or metric differ and ``replace_protocol`` is false.
    """
    merged = {key: new[key] for key in _TOP_KEYS}
    if existing is None:
        merged["results"] = list(new["results"])
        return merged
    kept = list(existing["results"])
    same = (
        _comparable(existing["protocol"]) == _comparable(new["protocol"])
        and existing["metric"]["name"] == new["metric"]["name"]
    )
    if not same:
        if not replace_protocol:
            raise ProtocolMismatchError(
                "The stored results use split={!r}, n_splits={}, seeds={} and "
                "metric {!r}; the new run uses split={!r}, n_splits={}, seeds={} "
                "and metric {!r}. Use the same settings, another output folder, "
                "or replace the stored runs.".format(
                    *_comparable(existing["protocol"]),
                    existing["metric"]["name"],
                    *_comparable(new["protocol"]),
                    new["metric"]["name"],
                )
            )
        kept = [r for r in kept if r["source"] == "reported"]
    fresh = {r["method"]: r for r in new["results"]}
    results = [fresh.pop(r["method"], r) for r in kept]
    results.extend(fresh.values())
    merged["results"] = results
    return merged


def write_results(path: str | os.PathLike[str], document: Mapping[str, Any]) -> Path:
    """Validate and write a results document.

    Keys are sorted and non-finite numbers are rejected, so that files diff
    cleanly and parse in any JSON reader. The file is replaced atomically.

    Parameters
    ----------
    path : str or path-like
        Destination file.
    document : dict
        Results document.

    Returns
    -------
    path : Path
    """
    validate(document)
    text = json.dumps(
        document, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, target)
    return target
