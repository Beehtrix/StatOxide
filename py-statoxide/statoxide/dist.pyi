"""Type stubs for `statoxide.dist` (backed by native Rust `so-dist`)."""

from typing import Any

def eval_continuous(
    name: str,
    params: dict[str, Any],
    x: Any,
    probs: Any | None = None,
) -> dict[str, Any]: ...
def eval_discrete(
    name: str,
    params: dict[str, Any],
    k: Any,
    probs: Any | None = None,
) -> dict[str, Any]: ...
def eval_multivariate(
    name: str,
    params: dict[str, Any],
    x: Any,
) -> dict[str, Any]: ...

__all__ = [
    "eval_continuous",
    "eval_discrete",
    "eval_multivariate",
]
