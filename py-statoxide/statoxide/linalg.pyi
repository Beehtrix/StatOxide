"""Type stubs for `statoxide.linalg` (backed by native Rust `so-linalg`)."""

from typing import Any

def col_piv_qr_ls(x: Any, y: Any, tol: float | None = None) -> dict[str, Any]: ...
def svd_pinv(x: Any, tol: float | None = None) -> Any: ...
def cholesky_logdet(a: Any) -> float: ...
def sym_eig(a: Any) -> tuple[Any, Any]: ...
def solve_discrete_lyapunov(a: Any, q: Any) -> Any: ...
def solve_banded_spd(lower_bands: Any, b: Any) -> Any: ...
def hdfe_demean(
    cols: Any,
    fe_groups: Any,
    weights: Any | None = None,
    drop_singletons: bool = True,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> dict[str, Any]: ...

__all__ = [
    "cholesky_logdet",
    "col_piv_qr_ls",
    "hdfe_demean",
    "solve_banded_spd",
    "solve_discrete_lyapunov",
    "svd_pinv",
    "sym_eig",
]
