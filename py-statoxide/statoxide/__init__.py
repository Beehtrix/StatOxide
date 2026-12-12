"""statoxide: thin Python surface over the native Rust `statoxide._core` extension."""

from __future__ import annotations

import sys as _sys

from ._core import (
    StatOxideError,
    dist,
    formula,
    ingest_table_summary,
    linalg,
    optim,
    panel,
    reg,
    special,
    stats,
    tsa,
    version,
)
from ._core import __version__ as __version__

for _sub_name, _sub_mod in (
    ("special", special),
    ("dist", dist),
    ("linalg", linalg),
    ("formula", formula),
    ("optim", optim),
    ("stats", stats),
    ("reg", reg),
    ("panel", panel),
    ("tsa", tsa),
):
    _sys.modules.setdefault(f"{__name__}.{_sub_name}", _sub_mod)

__all__ = [
    "StatOxideError",
    "dist",
    "formula",
    "ingest_table_summary",
    "linalg",
    "optim",
    "panel",
    "reg",
    "special",
    "stats",
    "tsa",
    "version",
]
