"""Type stubs for `statoxide.optim` (backed by native Rust `so-optim`)."""

from typing import Any

def solve_lp(
    c: Any,
    a: Any,
    b: Any,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> dict[str, Any]: ...
def solve_quantile_lp(
    x: Any,
    y: Any,
    tau: float,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> dict[str, Any]: ...
def solve_qp(
    h: Any,
    c: Any,
    a_eq: Any | None = None,
    b_eq: Any | None = None,
    g_ineq: Any | None = None,
    h_ineq: Any | None = None,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> dict[str, Any]: ...
def solve_elastic_net_cd(
    x: Any,
    y: Any,
    lam: float,
    alpha: float = 1.0,
    standardize: bool = False,
    fit_intercept: bool = True,
    non_negative: bool = False,
    weights: Any | None = None,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> dict[str, Any]: ...

__all__ = [
    "solve_elastic_net_cd",
    "solve_lp",
    "solve_qp",
    "solve_quantile_lp",
]
