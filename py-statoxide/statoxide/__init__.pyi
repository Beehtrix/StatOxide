"""Type stubs for `statoxide` (thin Python surface over native Rust `statoxide._core`)."""

from typing import Any

from . import dist as dist
from . import formula as formula
from . import linalg as linalg
from . import optim as optim
from . import special as special

__version__: str

class StatOxideError(RuntimeError):
    """Base exception raised by StatOxide native kernels."""

def version() -> str: ...
def ingest_table_summary(data: Any) -> dict[str, Any]: ...

__all__ = [
    "StatOxideError",
    "dist",
    "formula",
    "ingest_table_summary",
    "linalg",
    "optim",
    "special",
    "version",
]
