"""statoxide: thin Python surface over the native Rust `statoxide._core` extension."""

from __future__ import annotations

from ._core import StatOxideError, version
from ._core import __version__ as __version__

__all__ = [
    "StatOxideError",
    "version",
]
