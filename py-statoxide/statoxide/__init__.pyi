"""Type stubs for `statoxide` (thin Python surface over native Rust `statoxide._core`)."""

__version__: str

class StatOxideError(RuntimeError):
    """Base exception raised by StatOxide native kernels."""

def version() -> str: ...

__all__ = [
    "StatOxideError",
    "version",
]
