"""Find out where the code runs, without importing anything that is not loaded."""

import sys
from typing import Literal

__all__ = ["notebook_kind"]


def notebook_kind() -> Literal["jupyter", "marimo"] | None:
    """Return the notebook that runs this process, or ``None`` outside one.

    Jupyter covers every front end with an IPython kernel: JupyterLab,
    Notebook, VS Code, Colab and Kaggle. IPython in a terminal is not a
    notebook, because it shows only text.
    """
    marimo = sys.modules.get("marimo")
    if marimo is not None:
        running = getattr(marimo, "running_in_notebook", None)
        if callable(running) and running():
            return "marimo"
    ipython = sys.modules.get("IPython")
    if ipython is not None:
        shell = ipython.get_ipython()
        if shell is not None and any(
            cls.__name__ == "ZMQInteractiveShell" for cls in type(shell).__mro__
        ):
            return "jupyter"
    return None
