"""Registry of benchmark datasets and tasks.

Each task is a :class:`TaskSpec` whose ``load`` returns a :class:`TaskData`:
the :class:`sklink.Database`, the population ``X``, the label ``y``, the
entity/key/time names, the split protocol and the hand-written flattening
recipe for the baselines. Data is read from a local cache and never
redistributed; see ``benchmarks/README.md`` for how to obtain each dataset.

Adding a dataset is adding one module to this package that defines a list
``TASKS`` of :class:`TaskSpec`; every public module is registered, in
alphabetical order, with the synthetic tasks first.
"""

from __future__ import annotations

import importlib
import pkgutil

from benchmarks.datasets._base import (
    DatasetUnavailableError,
    FeatureBuilder,
    LoadOptions,
    TaskData,
    TaskSpec,
)

__all__ = [
    "DATASETS",
    "DatasetUnavailableError",
    "FeatureBuilder",
    "LoadOptions",
    "TaskData",
    "TaskSpec",
    "get_task",
]

#: dataset name -> task name -> spec. The first task is the default.
DATASETS: dict[str, dict[str, TaskSpec]] = {}
_MODULES = sorted(
    (m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_")),
    key=lambda name: (name != "synthetic", name),
)
for _module in _MODULES:
    for _spec in importlib.import_module(f"{__name__}.{_module}").TASKS:
        if _spec.task in DATASETS.get(_spec.dataset, {}):
            raise ValueError(f"Task {_spec.dataset}/{_spec.task} is defined twice.")
        DATASETS.setdefault(_spec.dataset, {})[_spec.task] = _spec


def get_task(dataset: str, task: str | None = None) -> TaskSpec:
    """Return the spec of a (dataset, task).

    Parameters
    ----------
    dataset : str
        Dataset name, as listed by ``python -m benchmarks.run --list``.
    task : str or None
        Task name; ``None`` picks the dataset's first task.

    Returns
    -------
    spec : TaskSpec
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; known: {sorted(DATASETS)}.")
    tasks = DATASETS[dataset]
    if task is None:
        return next(iter(tasks.values()))
    if task not in tasks:
        raise ValueError(
            f"Unknown task {task!r} of {dataset!r}; known: {sorted(tasks)}."
        )
    return tasks[task]
