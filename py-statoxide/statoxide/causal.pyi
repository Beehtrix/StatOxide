"""Type stubs for `statoxide.causal` (backed by native Rust `so-causal`)."""

from collections.abc import Callable
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

LearnerSpecLike: TypeAlias = str | dict[str, Any] | Any | None
RefuterEstimator: TypeAlias = Callable[
    [npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
    float,
]

class CausalGraph:
    """Acyclic Directed Mixed Graph (ADMG) for Structural Causal Model identification."""

    def __init__(
        self,
        directed: list[tuple[str, str]] | None = None,
        bidirected: list[tuple[str, str]] | None = None,
    ) -> None: ...
    @staticmethod
    def from_edges(
        directed: list[tuple[str, str]],
        bidirected: list[tuple[str, str]] | None = None,
    ) -> CausalGraph: ...
    @staticmethod
    def from_dot(dot_str: str) -> CausalGraph: ...
    def add_node(self, name: str) -> None: ...
    def add_directed(self, from_node: str, to_node: str) -> None: ...
    def add_bidirected(self, u: str, v: str) -> None: ...
    @property
    def nodes(self) -> list[str]: ...
    def __len__(self) -> int: ...
    def parents(self, node: str) -> list[str]: ...
    def children(self, node: str) -> list[str]: ...
    def bidirected_neighbors(self, node: str) -> list[str]: ...
    def ancestors(self, targets: str | list[str]) -> list[str]: ...
    def descendants(self, targets: str | list[str]) -> list[str]: ...
    def topological_order(self) -> list[str]: ...
    def c_components(self) -> list[list[str]]: ...
    def c_component_of(self, node: str) -> list[str]: ...
    def induced_subgraph(self, nodes: str | list[str]) -> CausalGraph: ...
    def remove_nodes(self, nodes: str | list[str]) -> CausalGraph: ...
    def mutilate_incoming(self, nodes: str | list[str]) -> CausalGraph: ...
    def mutilate_outgoing(self, nodes: str | list[str]) -> CausalGraph: ...
    def d_separated(
        self,
        x: str | list[str],
        y: str | list[str],
        z: str | list[str] | None = None,
    ) -> bool: ...
    def markov_blanket(self, node: str) -> list[str]: ...
    def is_valid_backdoor_set(
        self,
        treatment: str,
        outcome: str,
        z: str | list[str],
    ) -> bool: ...
    def backdoor_sets(self, treatment: str, outcome: str) -> list[list[str]]: ...
    def frontdoor_sets(self, treatment: str, outcome: str) -> list[list[str]]: ...
    def instrumental_variables(
        self,
        treatment: str,
        outcome: str,
        conditioning: str | list[str] | None = None,
    ) -> list[str]: ...
    def identify(self, treatment: str, outcome: str) -> dict[str, Any]: ...
    def identify_joint(
        self,
        y: str | list[str],
        x: str | list[str],
    ) -> dict[str, Any]: ...

class LinearDml:
    """Fitted parametric linear CATE DoubleML model."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def effect_inference(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    def ate_inference(self, alpha: float = 0.05) -> dict[str, Any]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def se(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...
    @property
    def ate(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def y_tilde(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_tilde(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class SparseLinearDml:
    """Fitted high-dimensional Debiased Lasso CATE DoubleML model."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def effect_inference(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    def ate_inference(self, alpha: float = 0.05) -> dict[str, Any]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def lasso_coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def se(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...
    @property
    def ate(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

class NonParamDml:
    """Fitted Nonparametric DoubleML CATE model (weighted Robinson R-loss)."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def ate(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_used(self) -> int: ...
    @property
    def y_tilde(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_tilde(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class CausalForestDml:
    """Fitted Causal Forest DML model with BLB pointwise CATE inference."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def effect_inference(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    @property
    def ate(self) -> float: ...
    @property
    def variable_importances(self) -> npt.NDArray[np.float64]: ...
    @property
    def y_tilde(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_tilde(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class DrLearner:
    """Fitted Kennedy (2023) Doubly Robust CATE Learner."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def effect_inference(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    @property
    def ate(self) -> float: ...
    @property
    def ate_se(self) -> float: ...
    @property
    def dr_scores(self) -> npt.NDArray[np.float64]: ...
    @property
    def propensity_scores(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class CateModel:
    """Fitted meta-learner CATE estimator (`S`, `T`, `X`, or `R`-Learner)."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def ate(self) -> float: ...
    @property
    def kind(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...

class PolicyTree:
    """Fitted globally optimal shallow Doubly-Robust Policy Tree."""

    def predict(self, x_new: Any) -> npt.NDArray[np.int64]: ...
    def evaluate(
        self,
        x: Any,
        rewards: Any,
        alpha: float = 0.05,
    ) -> dict[str, Any]: ...
    @property
    def in_sample_value(self) -> float: ...
    @property
    def always_treat_value(self) -> float: ...
    @property
    def depth(self) -> int: ...
    @property
    def max_depth(self) -> int: ...
    @property
    def min_leaf_size(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

# Refutation & sensitivity analysis
def e_value(
    estimate: float,
    ci_bound: float | None = None,
    scale: str = "rr",
    rare_outcome: bool = False,
) -> dict[str, Any]: ...
def cinelli_hazlett_sensitivity(
    estimate: float,
    se: float,
    df: float,
    r2_yz_dx: float | None = None,
    r2_dz_x: float | None = None,
    q: float = 1.0,
    alpha: float = 0.05,
    r2_dz: float | None = None,
) -> dict[str, Any]: ...
def benchmark_confounder(
    estimate: float,
    se: float,
    df: float,
    r2_dxj: float | None = None,
    r2_yxj_d: float | None = None,
    kd: float = 1.0,
    ky: float = 1.0,
    q: float = 1.0,
    alpha: float = 0.05,
    t_benchmark: float | None = None,
) -> dict[str, Any]: ...
def placebo_treatment_refuter(
    y: Any,
    d: Any,
    x: Any,
    estimator: RefuterEstimator,
    n_sims: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def random_common_cause_refuter(
    y: Any,
    d: Any,
    x: Any,
    estimator: RefuterEstimator,
    n_sims: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def data_subset_refuter(
    y: Any,
    d: Any,
    x: Any,
    estimator: RefuterEstimator,
    subset_fraction: float = 0.8,
    n_sims: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def bootstrap_refuter(
    y: Any,
    d: Any,
    x: Any,
    estimator: RefuterEstimator,
    n_sims: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def dummy_outcome_refuter(
    y: Any,
    d: Any,
    x: Any,
    estimator: RefuterEstimator,
    n_sims: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...

# Classical observational causal
def covariate_balance_smd(
    x: Any,
    d: Any,
    weights: Any | None = None,
) -> dict[str, Any]: ...
def crump_overlap_mask(
    propensity: Any,
    alpha: float | None = None,
) -> dict[str, Any]: ...
def fit_matching(
    y: Any,
    d: Any,
    x: Any,
    k: int = 1,
    metric: str = "mahalanobis",
    estimand: str = "ate",
    bias_adjust: bool = True,
    caliper: float | None = None,
    propensity_scores: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_ipw(
    y: Any,
    d: Any,
    x: Any,
    estimand: str = "ate",
    stabilized: bool = True,
    trim: float = 0.01,
    ml_m: LearnerSpecLike = None,
    seed: int = 42,
    n_folds: int = 5,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_aipw(
    y: Any,
    d: Any,
    x: Any,
    estimand: str = "ate",
    n_folds: int = 5,
    trim: float = 0.01,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_tmle(
    y: Any,
    d: Any,
    x: Any,
    estimand: str = "ate",
    n_folds: int = 5,
    trim: float = 0.01,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    seed: int = 42,
    max_iter: int = 100,
    tol: float = 1e-10,
    alpha: float = 0.05,
) -> dict[str, Any]: ...

# DoubleML
def fit_dml_plr(
    y: Any,
    d: Any,
    x: Any,
    ml_l: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    score: str = "partialling_out",
    n_folds: int = 5,
    n_rep: int = 1,
    clusters: Any | None = None,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_pliv(
    y: Any,
    d: Any,
    z: Any,
    x: Any,
    ml_l: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    ml_r: LearnerSpecLike = None,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_irm(
    y: Any,
    d: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    score: str = "ate",
    trim: float = 0.01,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_iivm(
    y: Any,
    d: Any,
    z: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    ml_r: LearnerSpecLike = None,
    trim: float = 0.01,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_did(
    y_pre: Any,
    y_post: Any,
    d: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    in_sample_normalization: bool = True,
    trim: float = 0.01,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_did_cs(
    y: Any,
    d: Any,
    t: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    trim: float = 0.01,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_ssm(
    y: Any,
    d: Any,
    s: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_pi: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    trim: float = 0.01,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def multiplier_bootstrap(
    estimates: Any,
    psi: Any,
    psi_a: Any,
    n_boot: int = 500,
    method: str = "normal",
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def dml_sensitivity_bounds(
    dml_result_or_elements: dict[str, Any],
    cf_y: float = 0.03,
    cf_d: float = 0.03,
    rho: float = 1.0,
    alpha: float = 0.05,
    null_hypothesis: float = 0.0,
    index: int = 0,
    clusters: Any | None = None,
) -> dict[str, Any]: ...
def fit_dml_apo(
    y: Any,
    d: Any,
    x: Any,
    treatment_level: int,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    trim: float = 0.01,
    normalize_ipw: bool = False,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_apo_all(
    y: Any,
    d: Any,
    x: Any,
    treatment_levels: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    trim: float = 0.01,
    normalize_ipw: bool = False,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def dml_apo_contrast(
    apo_1: dict[str, Any],
    apo_0: dict[str, Any],
    alpha: float = 0.05,
    clusters: Any | None = None,
) -> dict[str, Any]: ...

# EconML CATE, heterogeneity diagnostics & PolicyTree
def fit_linear_dml(
    y: Any,
    d: Any,
    x: Any,
    w: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    n_folds: int = 5,
    discrete_treatment: bool = False,
    seed: int = 42,
    fit_intercept: bool = True,
    vcov: str = "hc3",
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> LinearDml: ...
def fit_sparse_linear_dml(
    y: Any,
    d: Any,
    x: Any,
    w: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    n_folds: int = 5,
    discrete_treatment: bool = False,
    seed: int = 42,
    fit_intercept: bool = True,
    lambda_init: float | None = None,
    lambda_nodewise: float | None = None,
    alpha: float = 0.05,
) -> SparseLinearDml: ...
def fit_nonparam_dml(
    y: Any,
    d: Any,
    x: Any,
    w: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    ml_final: LearnerSpecLike = None,
    n_folds: int = 5,
    discrete_treatment: bool = False,
    min_t_tilde_tol: float = 1e-4,
    seed: int = 42,
) -> NonParamDml: ...
def fit_causal_forest_dml(
    y: Any,
    d: Any,
    x: Any,
    w: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    n_trees: int = 100,
    n_folds: int = 5,
    discrete_treatment: bool = False,
    seed: int = 42,
    sample_fraction: float = 0.5,
    honesty: bool = True,
    honesty_fraction: float = 0.5,
    min_node_size: int = 5,
    max_depth: int = 12,
    mtry: int | None = None,
    alpha_imbalance: float = 0.05,
    num_groups: int = 50,
) -> CausalForestDml: ...
def fit_dr_learner(
    y: Any,
    d: Any,
    x: Any,
    w: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    final_model: LearnerSpecLike = None,
    n_folds: int = 5,
    seed: int = 42,
    trim: float = 0.01,
    alpha: float = 0.05,
    fit_intercept: bool = True,
    vcov: str = "hc3",
    n_trees: int = 100,
) -> DrLearner: ...
def fit_s_learner(
    y: Any,
    d: Any,
    x: Any,
    ml_overall: LearnerSpecLike = None,
    seed: int = 42,
) -> CateModel: ...
def fit_t_learner(
    y: Any,
    d: Any,
    x: Any,
    ml_0: LearnerSpecLike = None,
    ml_1: LearnerSpecLike = None,
    seed: int = 42,
) -> CateModel: ...
def fit_x_learner(
    y: Any,
    d: Any,
    x: Any,
    ml_0: LearnerSpecLike = None,
    ml_1: LearnerSpecLike = None,
    cate_0: LearnerSpecLike = None,
    cate_1: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    seed: int = 42,
) -> CateModel: ...
def fit_r_learner(
    y: Any,
    d: Any,
    x: Any,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    ml_tau: LearnerSpecLike = None,
    n_folds: int = 5,
    discrete_treatment: bool = False,
    seed: int = 42,
) -> CateModel: ...
def blp_test(
    y_tilde: Any,
    t_tilde: Any,
    cate_hat: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def gates_test(
    dr_scores: Any,
    cate_hat: Any,
    n_groups: int = 5,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def uplift_qini_autoc(
    dr_scores: Any,
    cate_hat: Any,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_policy_tree(
    x: Any,
    rewards: Any,
    depth: int = 2,
    min_leaf_size: int = 5,
    max_thresholds: int | None = None,
) -> PolicyTree: ...

__all__ = [
    "CateModel",
    "CausalForestDml",
    "CausalGraph",
    "DrLearner",
    "LinearDml",
    "NonParamDml",
    "PolicyTree",
    "SparseLinearDml",
    "benchmark_confounder",
    "blp_test",
    "bootstrap_refuter",
    "cinelli_hazlett_sensitivity",
    "covariate_balance_smd",
    "crump_overlap_mask",
    "data_subset_refuter",
    "dml_apo_contrast",
    "dml_sensitivity_bounds",
    "dummy_outcome_refuter",
    "e_value",
    "fit_aipw",
    "fit_causal_forest_dml",
    "fit_dml_apo",
    "fit_dml_apo_all",
    "fit_dml_did",
    "fit_dml_did_cs",
    "fit_dml_iivm",
    "fit_dml_irm",
    "fit_dml_pliv",
    "fit_dml_plr",
    "fit_dml_ssm",
    "fit_dr_learner",
    "fit_ipw",
    "fit_linear_dml",
    "fit_matching",
    "fit_nonparam_dml",
    "fit_policy_tree",
    "fit_r_learner",
    "fit_s_learner",
    "fit_sparse_linear_dml",
    "fit_t_learner",
    "fit_tmle",
    "fit_x_learner",
    "gates_test",
    "multiplier_bootstrap",
    "placebo_treatment_refuter",
    "random_common_cause_refuter",
    "uplift_qini_autoc",
]
