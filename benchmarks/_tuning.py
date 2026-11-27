"""Hyperparameter search with the same budget for every learner.

Optuna's TPE sampler is used when Optuna is installed; otherwise a seeded
random search over the same space. The first configuration evaluated is always
the learner's defaults, so ``n_trials=0`` means "defaults, no search".
"""

from __future__ import annotations

import importlib.util
import math
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from benchmarks.methods._learners import Dist

__all__ = ["search", "tool_name"]

Objective = Callable[[dict[str, Any]], tuple[float, dict[str, Any]]]


def tool_name(n_trials: int) -> str | None:
    """Name of the search tool that :func:`search` will use."""
    if n_trials == 0:
        return None
    if importlib.util.find_spec("optuna") is not None:
        return "optuna-tpe"
    return "random-search"


def _plain(params: Mapping[str, Any]) -> dict[str, Any]:
    """Python scalars only, so that parameters serialize to JSON."""
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in params.items()}


def _draw(rng: np.random.Generator, dist: Dist) -> float | int:
    kind, low, high, log = dist
    if log:
        value = math.exp(rng.uniform(math.log(low), math.log(high)))
    else:
        value = rng.uniform(low, high)
    if kind == "int":
        return int(min(high, max(low, round(value))))
    return float(value)


def search(
    objective: Objective,
    space: Mapping[str, Dist],
    defaults: Mapping[str, Any],
    *,
    n_trials: int,
    budget_seconds: float | None,
    seed: int,
    maximize: bool,
) -> dict[str, Any]:
    """Return the effective parameters of the best configuration.

    Parameters
    ----------
    objective : callable
        ``objective(params) -> (score, effective_params)`` where the effective
        parameters include what the fit found itself, such as the number of
        boosting rounds.
    space : mapping of str to Dist
        Search space.
    defaults : mapping
        First configuration.
    n_trials : int
        Number of configurations, including the defaults. ``0`` evaluates the
        defaults only.
    budget_seconds : float or None
        Stop starting new configurations after this time.
    seed : int
        Seed of the sampler.
    maximize : bool
        Direction of the score.

    Returns
    -------
    params : dict
    """
    if n_trials == 0:
        return _plain(objective(dict(defaults))[1])
    if importlib.util.find_spec("optuna") is not None:
        return _optuna(
            objective, space, defaults, n_trials, budget_seconds, seed, maximize
        )
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    best: tuple[float, dict[str, Any]] | None = None
    for trial in range(n_trials):
        if budget_seconds is not None and time.perf_counter() - start > budget_seconds:
            break
        # As with Optuna, a drawn configuration keeps the defaults of the
        # parameters outside the space (such as fixed ones).
        params = dict(defaults)
        if trial > 0:
            params.update({name: _draw(rng, dist) for name, dist in space.items()})
        score, effective = objective(params)
        signed = score if maximize else -score
        if best is None or signed > best[0]:
            best = (signed, effective)
    assert best is not None
    return _plain(best[1])


def _optuna(
    objective: Objective,
    space: Mapping[str, Dist],
    defaults: Mapping[str, Any],
    n_trials: int,
    budget_seconds: float | None,
    seed: int,
    maximize: bool,
) -> dict[str, Any]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize" if maximize else "minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.enqueue_trial({k: v for k, v in defaults.items() if k in space})

    def run(trial: Any) -> float:
        params = dict(defaults)
        for name, (kind, low, high, log) in space.items():
            if kind == "int":
                params[name] = trial.suggest_int(name, int(low), int(high), log=log)
            else:
                params[name] = trial.suggest_float(name, low, high, log=log)
        score, effective = objective(params)
        trial.set_user_attr("effective", _plain(effective))
        return score

    study.optimize(run, n_trials=n_trials, timeout=budget_seconds)
    return dict(study.best_trial.user_attrs["effective"])
