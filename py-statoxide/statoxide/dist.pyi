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
def sample_continuous(
    name: str,
    params: dict[str, Any],
    n_samples: int,
    seed: int = 42,
) -> Any: ...
def sample_discrete(
    name: str,
    params: dict[str, Any],
    n_samples: int,
    seed: int = 42,
) -> Any: ...
def sample_multivariate(
    name: str,
    params: dict[str, Any],
    n_samples: int,
    seed: int = 42,
) -> Any: ...
def bijector_forward(
    kind: str,
    z: Any,
    low: float | None = None,
    high: float | None = None,
    dim: int | None = None,
) -> dict[str, Any]: ...
def bijector_inverse(
    kind: str,
    x: Any,
    low: float | None = None,
    high: float | None = None,
    dim: int | None = None,
) -> Any: ...
def lkj_log_normalizer(dim: int, eta: float) -> float: ...

__all__ = [
    "bijector_forward",
    "bijector_inverse",
    "eval_continuous",
    "eval_discrete",
    "eval_multivariate",
    "lkj_log_normalizer",
    "sample_continuous",
    "sample_discrete",
    "sample_multivariate",
]
