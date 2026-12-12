"""Type stubs for `statoxide.reg` (backed by native Rust `so-reg`)."""

from typing import Any

# Linear models & covariance
def fit_ols(
    x: Any,
    y: Any,
    vcov_kind: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    n_boot: int = 500,
    seed: int = 42,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...
def fit_ols_formula(
    formula: str,
    data: Any,
    vcov_kind: str = "homoskedastic",
    missing: str = "omit",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
) -> dict[str, Any]: ...
def fit_wls(
    x: Any,
    y: Any,
    weights: Any,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...
def fit_gls(
    x: Any,
    y: Any,
    sigma: Any,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...
def fit_glsar(
    x: Any,
    y: Any,
    rho_order: int = 1,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> dict[str, Any]: ...
def compute_cr2_vcov(
    x: Any,
    resid: Any,
    clusters: Any,
    weights: Any | None = None,
) -> dict[str, Any]: ...
def wild_cluster_bootstrap(
    x: Any,
    y: Any,
    clusters: Any,
    coef_idx: int,
    null_val: float = 0.0,
    n_boot: int = 999,
    seed: int = 42,
    weight: str = "rademacher",
    small_sample_correction: bool = True,
) -> dict[str, Any]: ...

# Diagnostics
def breusch_pagan_test(x: Any, resid: Any) -> dict[str, Any]: ...
def white_test(x: Any, resid: Any) -> dict[str, Any]: ...
def durbin_watson(resid: Any) -> float: ...
def breusch_godfrey_test(x: Any, resid: Any, nlags: int = 1) -> dict[str, Any]: ...
def ramsey_reset_test(x: Any, y: Any, max_power: int = 3) -> dict[str, Any]: ...

# GLM & GEE
def fit_glm(
    x: Any,
    y: Any,
    family: str = "gaussian",
    link: str | None = None,
    vcov_kind: str = "homoskedastic",
    scale_method: str = "auto",
    offset: Any | None = None,
    prior_weights: Any | None = None,
    nb_alpha: float = 1.0,
    tweedie_power: float = 1.5,
    col_names: list[str] | None = None,
    compute_ame: bool = True,
) -> dict[str, Any]: ...
def fit_glm_formula(
    formula: str,
    data: Any,
    family: str = "gaussian",
    link: str | None = None,
    vcov_kind: str = "homoskedastic",
    scale_method: str = "auto",
    missing: str = "omit",
    nb_alpha: float = 1.0,
    tweedie_power: float = 1.5,
    compute_ame: bool = True,
) -> dict[str, Any]: ...
def fit_gee(
    x: Any,
    y: Any,
    groups: Any,
    family: str = "gaussian",
    link: str | None = None,
    corr_kind: str = "exchangeable",
    max_iter: int = 100,
    tol: float = 1e-8,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...

# Discrete choice, count & selection
def fit_logit(
    x: Any,
    y: Any,
    ridge: float = 0.0,
    col_names: list[str] | None = None,
    compute_ame: bool = True,
) -> dict[str, Any]: ...
def fit_probit(
    x: Any,
    y: Any,
    ridge: float = 0.0,
    col_names: list[str] | None = None,
    compute_ame: bool = True,
) -> dict[str, Any]: ...
def fit_mnlogit(
    x: Any,
    y_classes: Any,
    n_classes: int | None = None,
    ridge: float = 0.0,
) -> dict[str, Any]: ...
def fit_ordered(
    x: Any,
    y_levels: Any,
    link: str = "logit",
    ridge: float = 0.0,
) -> dict[str, Any]: ...
def fit_negbin(x: Any, y: Any, ridge: float = 0.0) -> dict[str, Any]: ...
def fit_zip(
    x_count: Any,
    y: Any,
    x_inflate: Any | None = None,
    ridge: float = 0.0,
) -> dict[str, Any]: ...
def fit_zinb(
    x_count: Any,
    y: Any,
    x_inflate: Any | None = None,
    ridge: float = 0.0,
) -> dict[str, Any]: ...
def fit_tobit(
    x: Any,
    y: Any,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    ridge: float = 0.0,
) -> dict[str, Any]: ...
def fit_heckman(
    x_outcome: Any,
    z_select: Any,
    y_outcome: Any,
    selected: Any,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...

# Robust & quantile
def fit_rlm(
    x: Any,
    y: Any,
    norm: str = "huber",
    cov_type: str = "h1",
    scale_estimator: str = "mad",
    update_scale: bool = True,
    tuning: float | None = None,
    max_iter: int = 100,
    tol: float = 1e-8,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...
def fit_mm(
    x: Any,
    y: Any,
    seed: int = 42,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...
def theil_sen_1d(x: Any, y: Any, alpha: float = 0.05) -> dict[str, Any]: ...
def fit_quantreg(
    x: Any,
    y: Any,
    tau: float = 0.5,
    se_method: str = "powell",
    n_boot: int = 200,
    seed: int = 42,
    tol: float = 1e-10,
    max_iter: int = 200,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...

# Mixed effects
def fit_lmm(
    x: Any,
    y: Any,
    z: Any,
    groups: Any,
    reml: bool = True,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...
def fit_glmm(
    x: Any,
    y: Any,
    groups: Any,
    family: str = "binomial",
    n_agq: int = 1,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...

# Penalized & nonparametric
def fit_ridge_cv(
    x: Any,
    y: Any,
    lambdas: Any | None = None,
    criterion: str = "gcv",
    fit_intercept: bool = True,
) -> dict[str, Any]: ...
def fit_elastic_net_cv(
    x: Any,
    y: Any,
    lambdas: Any | None = None,
    alpha: float = 1.0,
    n_folds: int = 5,
    seed: int = 42,
    fit_intercept: bool = True,
    non_negative: bool = False,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> dict[str, Any]: ...
def fit_debiased_lasso(
    x: Any,
    y: Any,
    fit_intercept: bool = True,
    lambda_init: float | None = None,
    lambda_nodewise: float | None = None,
    n_folds: int = 5,
    seed: int = 42,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...
def lowess(
    x: Any,
    y: Any,
    frac: float = 0.6666666666666666,
    iters: int = 3,
    degree: int = 1,
) -> dict[str, Any]: ...
def fit_smoothing_spline(
    x: Any,
    y: Any,
    lam: float | None = None,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_gam(
    x_smooths: Any,
    y: Any,
    family: str = "gaussian",
    link: str | None = None,
    n_basis: int = 10,
    degree: int = 3,
    lambdas: Any | None = None,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> dict[str, Any]: ...

__all__ = [
    "breusch_godfrey_test",
    "breusch_pagan_test",
    "compute_cr2_vcov",
    "durbin_watson",
    "fit_debiased_lasso",
    "fit_elastic_net_cv",
    "fit_gam",
    "fit_gee",
    "fit_glm",
    "fit_glm_formula",
    "fit_glmm",
    "fit_gls",
    "fit_glsar",
    "fit_heckman",
    "fit_lmm",
    "fit_logit",
    "fit_mm",
    "fit_mnlogit",
    "fit_negbin",
    "fit_ols",
    "fit_ols_formula",
    "fit_ordered",
    "fit_probit",
    "fit_quantreg",
    "fit_ridge_cv",
    "fit_rlm",
    "fit_smoothing_spline",
    "fit_tobit",
    "fit_wls",
    "fit_zinb",
    "fit_zip",
    "lowess",
    "ramsey_reset_test",
    "theil_sen_1d",
    "white_test",
    "wild_cluster_bootstrap",
]
