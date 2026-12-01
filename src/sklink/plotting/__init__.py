"""Figures that show what a relational model reads, learns and predicts.

Each figure is a display object, created with ``from_estimator`` (or
``from_database``) or from the dictionaries of :mod:`sklink.inspection`:

- :class:`SchemaDisplay`: the tables, keys and relationships given to a model,
  the entity and the target, and the columns the model reads.
- :class:`TreeDisplay`: a relational decision tree, with the detail of every
  node and, optionally, the path of one sample.
- :class:`LeafSupportDisplay`: the shares of training rows and supplied rows
  that reach each leaf of a fitted tree.
- :class:`ExplanationDisplay`: why one sample got its prediction, question by
  question for a tree and expression by expression for a forest.
- :class:`FeatureCoverageDisplay`: which expressions of a fitted featurizer
  produce missing values for a population.
- :class:`ImportanceDisplay`: how the importance of a tree or forest flows from
  tables to columns to primitives.
- :class:`ForestDisplay`: how a forest fitted: its score as trees are added,
  the size of its trees and where they ask each expression.
- :class:`SearchDisplay`: the questions a tree scored at one node, the chosen
  one first.
- :class:`CutoffSplitDisplay`: which cutoff dates train and which test in each
  split of a temporal cross-validation.
- :class:`LiveFit`: a callback that draws the progress of ``fit`` while it
  runs, and the fitted model when it ends.

In Jupyter, VS Code, Colab and marimo a display shows as interactive HTML,
with inline CSS and JavaScript and nothing loaded from the network. The figure
is static SVG drawn in Python, so it stays complete where JavaScript does not
run. Terminals show a text summary. Every display also offers ``show()``,
``save()`` (HTML, SVG or JSON) and ``to_dict()``.

The figures use the colors of the scikit-link visual identity and follow the
light or dark theme of the notebook.
"""

from sklink.plotting._coverage import FeatureCoverageDisplay
from sklink.plotting._cutoff import CutoffSplitDisplay
from sklink.plotting._explanation import ExplanationDisplay
from sklink.plotting._forest import ForestDisplay
from sklink.plotting._importance import ImportanceDisplay
from sklink.plotting._leaf_support import LeafSupportDisplay
from sklink.plotting._live import LiveFit
from sklink.plotting._schema import SchemaDisplay
from sklink.plotting._search import SearchDisplay
from sklink.plotting._tree import TreeDisplay

__all__ = [
    "CutoffSplitDisplay",
    "ExplanationDisplay",
    "FeatureCoverageDisplay",
    "ForestDisplay",
    "ImportanceDisplay",
    "LeafSupportDisplay",
    "LiveFit",
    "SchemaDisplay",
    "SearchDisplay",
    "TreeDisplay",
]
