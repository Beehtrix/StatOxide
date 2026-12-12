"""Type stubs for `statoxide.stats` (backed by native Rust `so-stats`)."""

from typing import Any

# Descriptive & robust
def describe(x: Any) -> dict[str, Any]: ...
def quantile(x: Any, q: Any, method: str = "r7") -> Any: ...
def skewness(x: Any, bias: bool = True) -> float: ...
def kurtosis(x: Any, fisher: bool = True, bias: bool = True) -> float: ...
def qn_scale(x: Any) -> float: ...
def sn_scale(x: Any) -> float: ...
def huber_location(
    x: Any,
    c: float = 1.345,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float: ...

# Correlations
def pearson_r(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def spearman_r(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def kendall_tau(
    x: Any,
    y: Any,
    variant: str = "b",
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def distance_correlation(x: Any, y: Any) -> float: ...
def distance_correlation_u(x: Any, y: Any) -> float: ...
def hsic(
    x: Any,
    y: Any,
    sigma_x: float | None = None,
    sigma_y: float | None = None,
) -> float: ...

# Parametric tests, normality, GOF & ANOVA
def t_test_1samp(
    x: Any,
    popmean: float = 0.0,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def t_test_ind(
    x: Any,
    y: Any,
    equal_var: bool = True,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def t_test_rel(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def levene_test(
    groups: Any,
    center: str = "median",
    proportiontocut: float = 0.05,
) -> dict[str, Any]: ...
def bartlett_test(groups: Any) -> dict[str, Any]: ...
def shapiro_wilk(x: Any) -> dict[str, Any]: ...
def jarque_bera(x: Any) -> dict[str, Any]: ...
def dagostino_pearson(x: Any) -> dict[str, Any]: ...
def anderson_darling_normal(x: Any) -> dict[str, Any]: ...
def ks_1samp_normal(
    x: Any,
    mu: float = 0.0,
    sigma: float = 1.0,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def ks_2samp(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def cramer_von_mises_2samp(x: Any, y: Any) -> dict[str, Any]: ...
def anova_oneway(groups: Any) -> dict[str, Any]: ...
def welch_anova(groups: Any) -> dict[str, Any]: ...
def tukey_hsd(groups: Any, alpha: float = 0.05) -> list[dict[str, Any]]: ...
def games_howell(groups: Any, alpha: float = 0.05) -> list[dict[str, Any]]: ...

# Nonparametric & contingency
def mann_whitney_u(
    x: Any,
    y: Any,
    alternative: str = "two-sided",
    continuity: bool = True,
) -> dict[str, Any]: ...
def wilcoxon_signed_rank(
    x: Any,
    y: Any | None = None,
    alternative: str = "two-sided",
    zero_method: str = "wilcox",
    continuity: bool = False,
) -> dict[str, Any]: ...
def kruskal_wallis(groups: Any) -> dict[str, Any]: ...
def friedman_test(blocks: Any) -> dict[str, Any]: ...
def brunner_munzel(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def chi2_gof(
    observed: Any,
    expected: Any | None = None,
    ddof: int = 0,
) -> dict[str, Any]: ...
def chi2_contingency(table: Any, correction: bool = True) -> dict[str, Any]: ...
def fisher_exact_2x2(table: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def mcnemar_test(
    table: Any,
    exact: bool = True,
    continuity: bool = True,
) -> dict[str, Any]: ...
def binomial_test(
    k: int,
    n: int,
    p0: float = 0.5,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...

# Multiple testing
def adjust_pvalues(
    pvalues: Any,
    alpha: float = 0.05,
    method: str = "bh",
    lam: float = 0.5,
) -> dict[str, Any]: ...
def romano_wolf_stepdown(t_obs: Any, t_boot: Any) -> Any: ...

# KDE
def kde1d_eval(
    data: Any,
    grid: Any | None = None,
    kernel: str = "gaussian",
    bw: str | float | None = None,
    method: str = "exact",
    grid_min: float | None = None,
    grid_max: float | None = None,
    n_grid: int = 512,
) -> dict[str, Any]: ...

# Resampling
def bootstrap_mean_ci(
    data: Any,
    n_boot: int = 2000,
    confidence_level: float = 0.95,
    method: str = "bca",
    seed: int = 42,
) -> dict[str, Any]: ...
def permutation_test_two_sample(
    x: Any,
    y: Any,
    kind: str = "two_sample",
    alternative: str = "two-sided",
    n_perm: int = 1000,
    seed: int = 42,
) -> dict[str, Any]: ...

# Experiments & conformal prediction
def power_two_sample_mean(
    n_per_group: int,
    delta: float,
    sigma: float,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> float: ...
def sample_size_two_sample_mean(
    delta: float,
    sigma: float,
    alpha: float = 0.05,
    power: float = 0.8,
    alternative: str = "two-sided",
) -> int: ...
def cuped_ab_test(
    y_ctrl: Any,
    x_ctrl: Any,
    y_trt: Any,
    x_trt: Any,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def cupac_lin_ab_test(
    y: Any,
    treat: Any,
    covariates: Any,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def msprt_normal(
    diff_mean: float,
    diff_var: float,
    n: int,
    tau_sq: float,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def group_sequential_bounds(
    info_fracs: Any,
    alpha: float = 0.05,
    spending: str = "obrien_fleming",
) -> list[dict[str, Any]]: ...
def split_conformal_regression(
    cal_y: Any,
    cal_pred: Any,
    test_pred: Any,
    alpha: float = 0.1,
) -> dict[str, Any]: ...
def cqr_intervals(
    cal_y: Any,
    cal_q_lo: Any,
    cal_q_hi: Any,
    test_q_lo: Any,
    test_q_hi: Any,
    alpha: float = 0.1,
) -> dict[str, Any]: ...

__all__ = [
    "adjust_pvalues",
    "anderson_darling_normal",
    "anova_oneway",
    "bartlett_test",
    "binomial_test",
    "bootstrap_mean_ci",
    "brunner_munzel",
    "chi2_contingency",
    "chi2_gof",
    "cqr_intervals",
    "cramer_von_mises_2samp",
    "cupac_lin_ab_test",
    "cuped_ab_test",
    "dagostino_pearson",
    "describe",
    "distance_correlation",
    "distance_correlation_u",
    "fisher_exact_2x2",
    "friedman_test",
    "games_howell",
    "group_sequential_bounds",
    "hsic",
    "huber_location",
    "jarque_bera",
    "kde1d_eval",
    "kendall_tau",
    "kruskal_wallis",
    "ks_1samp_normal",
    "ks_2samp",
    "kurtosis",
    "levene_test",
    "mann_whitney_u",
    "mcnemar_test",
    "msprt_normal",
    "pearson_r",
    "permutation_test_two_sample",
    "power_two_sample_mean",
    "qn_scale",
    "quantile",
    "romano_wolf_stepdown",
    "sample_size_two_sample_mean",
    "shapiro_wilk",
    "skewness",
    "sn_scale",
    "spearman_r",
    "split_conformal_regression",
    "t_test_1samp",
    "t_test_ind",
    "t_test_rel",
    "tukey_hsd",
    "welch_anova",
    "wilcoxon_signed_rank",
]
