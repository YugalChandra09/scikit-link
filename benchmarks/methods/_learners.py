"""Gradient-boosted tree learners and their search spaces.

LightGBM, XGBoost and CatBoost are optional imports. scikit-learn's
``HistGradientBoosting*`` is always available and is the fallback when none of
them is installed. Every learner is tuned with the same budget (protocol rule
3) and uses early stopping on the inner validation split to choose the number
of boosting rounds; the final model is refitted on the whole training split
with that number of rounds.
"""

from __future__ import annotations

import importlib.util
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["LEARNERS", "Dist", "Learner"]

#: (kind, low, high, log) with kind "float" or "int".
Dist = tuple[str, float, float, bool]

_ROUNDS = 5000
_PATIENCE = 100


def _categorical_as_strings(X: pd.DataFrame) -> pd.DataFrame:
    """CatBoost needs categorical values as strings without missing values."""
    import pandas as pd

    out = X.copy()
    for column in X.columns:
        if isinstance(X[column].dtype, pd.CategoricalDtype):
            out[column] = X[column].astype("string").fillna("__nan__").astype(str)
    return out


@dataclass(frozen=True)
class Learner:
    """One GBDT library behind a common interface.

    Parameters
    ----------
    name : str
        Short name used in method names (``manual_<name>``).
    label : str
        Display name.
    module : str or None
        Module that must be importable, or None.
    defaults : dict
        First configuration evaluated by every search.
    space : dict of str to Dist
        Search space.
    """

    name: str
    label: str
    module: str | None
    defaults: dict[str, Any]
    space: dict[str, Dist]

    def available(self) -> bool:
        """Whether the library is installed."""
        return self.module is None or importlib.util.find_spec(self.module) is not None

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        params: dict[str, Any],
        *,
        task_type: str,
        seed: int,
        n_jobs: int | None,
        categorical: list[str],
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Fit a model.

        With a validation set, boosting stops early and the returned
        parameters record the number of rounds found; without it, the number of
        rounds in ``params`` is used.

        Parameters
        ----------
        params : dict
            Hyperparameters; ``n_estimators`` sets the number of rounds.
        task_type : {"binary", "regression"}
            Learning task.
        seed : int
            Random seed.
        n_jobs : int or None
            Threads.
        categorical : list of str
            Categorical columns of ``X``.
        X, y : DataFrame and ndarray
            Training data.
        X_val, y_val : DataFrame and ndarray, optional
            Validation data for early stopping.

        Returns
        -------
        model : object
        params : dict
            ``params`` with the number of rounds used.
        """
        fit = getattr(self, f"_fit_{self.name}")
        model, rounds = fit(
            dict(params), task_type, seed, n_jobs, categorical, X, y, X_val, y_val
        )
        return model, {**params, "n_estimators": int(rounds)}

    def predict(self, model: Any, X: pd.DataFrame, task_type: str) -> np.ndarray:
        """Probability of the positive class, or the predicted value."""
        if self.name == "catboost":
            X = _categorical_as_strings(X)
        if task_type == "binary":
            return np.asarray(model.predict_proba(X))[:, 1]
        return np.asarray(model.predict(X), dtype=float)

    # ----------------------------------------------------------- libraries
    @staticmethod
    def _fit_hgb(
        params: dict[str, Any],
        task_type: str,
        seed: int,
        n_jobs: int | None,
        categorical: list[str],
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None,
        y_val: np.ndarray | None,
    ) -> tuple[Any, int]:
        from sklearn.ensemble import (
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )
        from threadpoolctl import threadpool_limits

        cls = (
            HistGradientBoostingClassifier
            if task_type == "binary"
            else HistGradientBoostingRegressor
        )
        rounds = params.pop("n_estimators", _ROUNDS)
        stop = X_val is not None
        model = cls(
            max_iter=rounds,
            early_stopping=stop,
            n_iter_no_change=_PATIENCE // 2,
            categorical_features="from_dtype",
            random_state=seed,
            **params,
        )
        limit = None if n_jobs is None or n_jobs < 1 else n_jobs
        with threadpool_limits(limits=limit, user_api="openmp"):
            if stop:
                model.fit(X, y, X_val=X_val, y_val=y_val)
            else:
                model.fit(X, y)
        return model, model.n_iter_

    @staticmethod
    def _fit_lightgbm(
        params: dict[str, Any],
        task_type: str,
        seed: int,
        n_jobs: int | None,
        categorical: list[str],
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None,
        y_val: np.ndarray | None,
    ) -> tuple[Any, int]:
        import lightgbm

        cls = (
            lightgbm.LGBMClassifier if task_type == "binary" else lightgbm.LGBMRegressor
        )
        rounds = params.pop("n_estimators", _ROUNDS)
        model = cls(
            n_estimators=rounds,
            subsample_freq=1,
            random_state=seed,
            n_jobs=n_jobs if n_jobs is not None else -1,
            verbose=-1,
            **params,
        )
        if X_val is None:
            model.fit(X, y)
            return model, rounds
        stop: list[Callable[..., Any]] = [
            lightgbm.early_stopping(_PATIENCE, verbose=False)
        ]
        if "eval_X" in inspect.signature(model.fit).parameters:
            model.fit(X, y, eval_X=(X_val,), eval_y=(y_val,), callbacks=stop)
        else:
            model.fit(X, y, eval_set=[(X_val, y_val)], callbacks=stop)
        return model, max(1, model.best_iteration_ or rounds)

    @staticmethod
    def _fit_xgboost(
        params: dict[str, Any],
        task_type: str,
        seed: int,
        n_jobs: int | None,
        categorical: list[str],
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None,
        y_val: np.ndarray | None,
    ) -> tuple[Any, int]:
        import xgboost

        cls = xgboost.XGBClassifier if task_type == "binary" else xgboost.XGBRegressor
        rounds = params.pop("n_estimators", _ROUNDS)
        model = cls(
            n_estimators=rounds,
            tree_method="hist",
            enable_categorical=True,
            early_stopping_rounds=None if X_val is None else _PATIENCE,
            random_state=seed,
            n_jobs=n_jobs,
            **params,
        )
        if X_val is None:
            model.fit(X, y, verbose=False)
            return model, rounds
        model.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
        return model, model.best_iteration + 1

    @staticmethod
    def _fit_catboost(
        params: dict[str, Any],
        task_type: str,
        seed: int,
        n_jobs: int | None,
        categorical: list[str],
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None,
        y_val: np.ndarray | None,
    ) -> tuple[Any, int]:
        import catboost

        cls = (
            catboost.CatBoostClassifier
            if task_type == "binary"
            else catboost.CatBoostRegressor
        )
        rounds = params.pop("n_estimators", _ROUNDS)
        model = cls(
            iterations=rounds,
            random_seed=seed,
            thread_count=n_jobs if n_jobs is not None else -1,
            cat_features=categorical,
            verbose=0,
            allow_writing_files=False,
            **params,
        )
        X = _categorical_as_strings(X)
        if X_val is None:
            model.fit(X, y)
            return model, rounds
        model.fit(
            X,
            y,
            eval_set=(_categorical_as_strings(X_val), y_val),
            early_stopping_rounds=_PATIENCE,
        )
        return model, model.get_best_iteration() + 1


LEARNERS: dict[str, Learner] = {
    "lightgbm": Learner(
        name="lightgbm",
        label="LightGBM",
        module="lightgbm",
        defaults={
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_alpha": 1e-8,
            "reg_lambda": 1e-8,
        },
        space={
            "learning_rate": ("float", 0.01, 0.2, True),
            "num_leaves": ("int", 8, 256, True),
            "min_child_samples": ("int", 5, 300, True),
            "subsample": ("float", 0.5, 1.0, False),
            "colsample_bytree": ("float", 0.2, 1.0, False),
            "reg_alpha": ("float", 1e-8, 10.0, True),
            "reg_lambda": ("float", 1e-8, 10.0, True),
        },
    ),
    "xgboost": Learner(
        name="xgboost",
        label="XGBoost",
        module="xgboost",
        defaults={
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_weight": 1.0,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_alpha": 1e-8,
            "reg_lambda": 1.0,
        },
        space={
            "learning_rate": ("float", 0.01, 0.2, True),
            "max_depth": ("int", 3, 10, False),
            "min_child_weight": ("float", 1.0, 100.0, True),
            "subsample": ("float", 0.5, 1.0, False),
            "colsample_bytree": ("float", 0.2, 1.0, False),
            "reg_alpha": ("float", 1e-8, 10.0, True),
            "reg_lambda": ("float", 1e-3, 10.0, True),
        },
    ),
    "catboost": Learner(
        name="catboost",
        label="CatBoost",
        module="catboost",
        defaults={
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "random_strength": 1.0,
            "bagging_temperature": 1.0,
        },
        space={
            "learning_rate": ("float", 0.01, 0.2, True),
            "depth": ("int", 4, 10, False),
            "l2_leaf_reg": ("float", 1.0, 30.0, True),
            "random_strength": ("float", 1e-3, 10.0, True),
            "bagging_temperature": ("float", 0.0, 1.0, False),
        },
    ),
    "hgb": Learner(
        name="hgb",
        label="scikit-learn HistGradientBoosting",
        module=None,
        defaults={
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 1e-8,
            "max_features": 1.0,
        },
        space={
            "learning_rate": ("float", 0.01, 0.2, True),
            "max_leaf_nodes": ("int", 8, 256, True),
            "min_samples_leaf": ("int", 5, 300, True),
            "l2_regularization": ("float", 1e-8, 10.0, True),
            "max_features": ("float", 0.2, 1.0, False),
        },
    ),
}
