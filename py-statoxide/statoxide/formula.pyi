"""Type stubs for `statoxide.formula` (backed by native Rust `so-formula`)."""

from typing import Any

def materialize_formula(
    formula: str,
    data: Any,
    missing: str = "omit",
) -> tuple[Any | None, Any, list[str], dict[str, Any], list[int]]: ...
def bspline_basis(
    x: Any,
    df: int,
    degree: int = 3,
    include_intercept: bool = False,
) -> Any: ...
def natural_spline_basis(
    x: Any,
    df: int,
    include_intercept: bool = False,
) -> Any: ...
def poly_basis(
    x: Any,
    degree: int,
    raw: bool = False,
) -> Any: ...

__all__ = [
    "bspline_basis",
    "materialize_formula",
    "natural_spline_basis",
    "poly_basis",
]
