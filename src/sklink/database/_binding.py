"""Remove a database from a fitted model before saving it, and bind a new one."""

import copy
from typing import Any, TypeVar

from sklink.database._database import Database
from sklink.database._schema import Schema
from sklink.exceptions import DetachedDatabaseError, SchemaError

__all__ = ["DetachedDatabase", "detach", "rebind"]

T = TypeVar("T")


class DetachedDatabase:
    """Placeholder left by :func:`detach`: keeps the schema, holds no data.

    Any attempt to evaluate a model bound to it raises
    :class:`~sklink.exceptions.DetachedDatabaseError`.
    """

    def __init__(self, schema: Schema, fingerprint: str) -> None:
        self.schema = schema
        self.fingerprint = fingerprint

    @property
    def table_names(self) -> tuple[str, ...]:
        """Names of the tables of the original database."""
        return self.schema.table_names

    def __sklearn_clone__(self) -> "DetachedDatabase":
        return self

    def __copy__(self) -> "DetachedDatabase":
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "DetachedDatabase":
        return self

    def __getattr__(self, name: str) -> Any:
        # Only what a Database offers is "detached"; anything else (including
        # the get_params probe of scikit-learn) is a plain missing attribute.
        if name.startswith("_") or not hasattr(Database, name):
            raise AttributeError(name)
        raise DetachedDatabaseError(
            "This model was detached from its database. Call "
            "sklink.rebind(model, database) before using it."
        )

    def __repr__(self) -> str:
        return f"DetachedDatabase(tables={list(self.schema.table_names)})"


_Handle = Database | DetachedDatabase


def _collect(obj: Any, found: dict[int, _Handle], seen: set[int]) -> None:
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, Database | DetachedDatabase):
        found[id(obj)] = obj
        return
    if isinstance(obj, dict):
        for value in obj.values():
            _collect(value, found, seen)
    elif isinstance(obj, list | tuple | set | frozenset):
        for value in obj:
            _collect(value, found, seen)
    elif hasattr(obj, "__dict__") and hasattr(obj, "get_params"):
        for value in vars(obj).values():
            _collect(value, found, seen)


def _schemas_used(obj: Any, out: list[Schema], seen: set[int]) -> None:
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, Database | DetachedDatabase):
        # A detached placeholder raises on any attribute access, hasattr included.
        return
    if isinstance(obj, dict):
        for value in obj.values():
            _schemas_used(value, out, seen)
    elif isinstance(obj, list | tuple):
        for value in obj:
            _schemas_used(value, out, seen)
    elif hasattr(obj, "__dict__") and hasattr(obj, "get_params"):
        schema = vars(obj).get("schema_")
        if isinstance(schema, Schema):
            out.append(schema)
            if getattr(obj, "_sklink_owns_schema", False):
                # Its schema_ already covers the estimators it holds, which
                # read a database derived from the one to bind.
                return
        for value in vars(obj).values():
            _schemas_used(value, out, seen)


def detach[T](estimator: T) -> T:
    """Return a copy of a model in which every database keeps only its schema.

    Use it before pickling a fitted model so that the file contains no table
    data, then call :func:`rebind` after loading. The original object is not
    modified.

    Parameters
    ----------
    estimator : estimator, pipeline or meta-estimator
        Any object, fitted or not, that references a :class:`Database`.

    Returns
    -------
    detached : same type as ``estimator``
        A copy whose databases are replaced by schema-only placeholders.

    See Also
    --------
    sklink.rebind : Bind a database to the model again after loading it.

    Examples
    --------
    >>> import pickle
    >>> import sklink
    >>> from sklink.datasets import load_shop
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> tree = RelationalDecisionTreeClassifier(
    ...     shop.database, entity="customers", key=0, max_depth=1
    ... ).fit(shop.X, shop.y)
    >>> saved = pickle.dumps(sklink.detach(tree))
    >>> loaded = pickle.loads(saved)
    >>> loaded.database
    DetachedDatabase(tables=['customers', 'orders', 'order_items', 'products'])
    >>> loaded = sklink.rebind(loaded, shop.database)
    >>> loaded.predict(shop.X[:5])
    array([1, 1, 1, 1, 0])
    """
    found: dict[int, _Handle] = {}
    _collect(estimator, found, set())
    memo: dict[int, Any] = {
        key: handle
        if isinstance(handle, DetachedDatabase)
        else DetachedDatabase(handle.schema, handle.fingerprint)
        for key, handle in found.items()
    }
    return copy.deepcopy(estimator, memo)


def rebind[T](estimator: T, database: Database) -> T:
    """Return a copy of a model that uses ``database`` instead of its current one.

    The fitted state is kept. The new database must contain every table,
    column and relationship that the fitted model uses; extra ones are allowed.

    Parameters
    ----------
    estimator : estimator, pipeline or meta-estimator
        A model that references a :class:`Database` or a detached placeholder.
    database : Database
        The database to use from now on.

    Returns
    -------
    rebound : same type as ``estimator``

    Raises
    ------
    SchemaError
        If ``database`` lacks something the fitted model uses.

    See Also
    --------
    sklink.detach : Remove the databases of a model before saving it.

    Examples
    --------
    >>> import pickle
    >>> import sklink
    >>> from sklink.datasets import load_shop
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> tree = RelationalDecisionTreeClassifier(
    ...     shop.database, entity="customers", key=0, max_depth=1
    ... ).fit(shop.X, shop.y)
    >>> saved = pickle.dumps(sklink.detach(tree))
    >>> loaded = pickle.loads(saved)
    >>> loaded.database
    DetachedDatabase(tables=['customers', 'orders', 'order_items', 'products'])
    >>> loaded = sklink.rebind(loaded, shop.database)
    >>> loaded.predict(shop.X[:5])
    array([1, 1, 1, 1, 0])
    """
    if not isinstance(database, Database):
        raise TypeError(
            f"database must be a sklink.Database, got {type(database).__name__}."
        )
    used: list[Schema] = []
    _schemas_used(estimator, used, set())
    missing: list[str] = []
    for schema in used:
        for item in schema.missing_from(database.schema):
            if item not in missing:
                missing.append(item)
    if missing:
        raise SchemaError(
            "The new database lacks what the fitted model uses: "
            + "; ".join(missing)
            + "."
        )
    found: dict[int, _Handle] = {}
    _collect(estimator, found, set())
    memo: dict[int, Any] = dict.fromkeys(found, database)
    return copy.deepcopy(estimator, memo)
