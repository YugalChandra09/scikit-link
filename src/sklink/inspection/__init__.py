"""Read what a relational model learned, in terms of tables and columns.

Every output names expressions by their canonical name, such as
``count(orders[type == 'express'])``, never by an opaque feature index.

- :func:`export_text` prints the rules of a tree, as
  :func:`sklearn.tree.export_text` does.
- :func:`export_dict` and :func:`export_json` describe a tree, a forest or a
  boosting model completely enough to reimplement ``predict`` elsewhere.
- :func:`explain` gives the decision path of individual samples.
- :func:`aggregate_importances` groups importances by table, column,
  relationship or primitive.
- :func:`describe_expressions` lists what a model reads from the database.

The impurity-based importances that trees and forests compute favour
expressions with many possible cuts. :func:`sklearn.inspection.permutation_importance`
works with every relational estimator over the columns of ``X`` and is the
recommended check. :func:`sklearn.tree.plot_tree` and
:func:`sklearn.tree.export_graphviz` need scikit-learn's own tree structure and
do not support relational trees; use :func:`export_text` instead.
"""

from sklink.inspection._explain import explain
from sklink.inspection._export import export_dict, export_json, export_text
from sklink.inspection._importances import aggregate_importances, describe_expressions

__all__ = [
    "aggregate_importances",
    "describe_expressions",
    "explain",
    "export_dict",
    "export_json",
    "export_text",
]
