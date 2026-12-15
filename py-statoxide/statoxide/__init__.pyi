"""Type stubs for `statoxide` (thin Python surface over native Rust `statoxide._core`)."""

from typing import Any

from . import bayes as bayes
from . import bayes_dsl as bayes_dsl
from . import causal as causal
from . import dist as dist
from . import formula as formula
from . import infer as infer
from . import learners as learners
from . import linalg as linalg
from . import multivar as multivar
from . import optim as optim
from . import panel as panel
from . import reg as reg
from . import special as special
from . import stats as stats
from . import survival as survival
from . import tsa as tsa

__version__: str

class StatOxideError(RuntimeError):
    """Base exception raised by StatOxide native kernels."""

def version() -> str: ...
def ingest_table_summary(data: Any) -> dict[str, Any]: ...

__all__ = [
    "StatOxideError",
    "bayes",
    "bayes_dsl",
    "causal",
    "dist",
    "formula",
    "infer",
    "ingest_table_summary",
    "learners",
    "linalg",
    "multivar",
    "optim",
    "panel",
    "reg",
    "special",
    "stats",
    "survival",
    "tsa",
    "version",
]
