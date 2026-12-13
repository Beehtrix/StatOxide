"""Wave 4 mature-ecosystem live oracle parity test suite for `so-learners` and `so-causal`.

Cross-validates StatOxide live against:
  - `scikit-learn` (`DecisionTreeRegressor`, `DecisionTreeClassifier`,
                    `RandomForestRegressor`, `HistGradientBoostingRegressor`,
                    `HistGradientBoostingClassifier`, `Ridge`, `LogisticRegression`)
  - `lightgbm` (`LGBMRegressor`, `LGBMClassifier`)
  - `dowhy` (`CausalModel.identify_effect`, `refute_estimate`)
  - `doubleml` (`DoubleMLPLR`, `DoubleMLPLIV`, `DoubleMLIRM`, `DoubleMLIIVM`,
                `DoubleMLDID`, `DoubleMLPLR.bootstrap` / Romano-Wolf stepdown)
  - `econml` (`LinearDML`, `CausalForestDML`, `DRLearner`, `SLearner`, `TLearner`, `XLearner`)
  - Exact analytical formulas for VanderWeele-Ding E-value, Cinelli-Hazlett sensitivity,
    SMD covariate balance, Crump overlap trimming, Mahalanobis matching, IPW (HT & Hajek),
    AIPW/TMLE efficient influence functions, and globally optimal depth-2 PolicyTree.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator

import doubleml as dml
import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from dowhy import CausalModel
from econml.dml import CausalForestDML, LinearDML
from econml.dr import DRLearner
from econml.metalearners import SLearner, TLearner, XLearner
from econml.sklearn_extensions.linear_model import StatsModelsLinearRegression
from scipy import stats
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import statoxide as so

pytestmark = pytest.mark.oracle


@pytest.fixture
def _dowhy_nx_compat(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Bridge NetworkX >= 3.5 removal of `nx.algorithms.d_separated` for DoWhy 0.12."""
    if not hasattr(nx.algorithms, "d_separated"):
        monkeypatch.setattr(nx.algorithms, "d_separated", nx.is_d_separator, raising=False)
    yield


# ============================================================================
# 1. Pure-Rust ML Learners vs scikit-learn & LightGBM + GRF Suite
# ============================================================================


def test_decision_tree_regressor_and_classifier_vs_sklearn() -> None:
    rng = np.random.default_rng(42)
    n, p = 1800, 6
    X = rng.normal(size=(n, p))
    y_reg = (
        2.0 * np.sin(X[:, 0])
        + 1.5 * X[:, 1]
        - 1.2 * X[:, 2]
        + 0.8 * X[:, 0] * X[:, 1]
        + rng.normal(0.0, 0.3, size=n)
    )
    X_tr, X_te = X[:1300], X[1300:]
    y_tr, y_te = y_reg[:1300], y_reg[1300:]

    t_so = so.learners.fit_decision_tree_regressor(
        X_tr, y_tr, max_depth=6, min_samples_leaf=5, seed=42
    )
    t_sk = DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42).fit(X_tr, y_tr)
    p_so = t_so.predict(X_te)
    p_sk = t_sk.predict(X_te)

    assert np.allclose(p_so, p_sk, atol=1e-12)
    assert abs(r2_score(y_te, p_so) - r2_score(y_te, p_sk)) < 1e-12
    assert t_so.n_leaves == t_sk.get_n_leaves()

    # Binary classification (Gini & Entropy)
    logits = 1.5 * X[:, 0] - 1.2 * X[:, 1] + 0.9 * X[:, 2]
    y_cls = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(float)
    yc_tr, yc_te = y_cls[:1300], y_cls[1300:]

    # Exact probability match on shallow Gini & Entropy trees (no tie ambiguity)
    tc_so_g2 = so.learners.fit_decision_tree_classifier(
        X_tr, yc_tr, criterion="gini", max_depth=2, min_samples_leaf=10, seed=42
    )
    tc_sk_g2 = DecisionTreeClassifier(
        criterion="gini", max_depth=2, min_samples_leaf=10, random_state=42
    ).fit(X_tr, yc_tr)
    assert np.allclose(tc_so_g2.predict_proba(X_te), tc_sk_g2.predict_proba(X_te)[:, 1], atol=1e-12)

    tc_so_e3 = so.learners.fit_decision_tree_classifier(
        X_tr, yc_tr, criterion="entropy", max_depth=3, min_samples_leaf=10, seed=42
    )
    tc_sk_e3 = DecisionTreeClassifier(
        criterion="entropy", max_depth=3, min_samples_leaf=10, random_state=42
    ).fit(X_tr, yc_tr)
    assert np.allclose(tc_so_e3.predict_proba(X_te), tc_sk_e3.predict_proba(X_te)[:, 1], atol=1e-12)

    # Deeper classification tree accuracy parity
    tc_so_g5 = so.learners.fit_decision_tree_classifier(
        X_tr, yc_tr, criterion="gini", max_depth=5, min_samples_leaf=10, seed=42
    )
    tc_sk_g5 = DecisionTreeClassifier(
        criterion="gini", max_depth=5, min_samples_leaf=10, random_state=42
    ).fit(X_tr, yc_tr)
    acc_so = accuracy_score(yc_te, tc_so_g5.predict(X_te))
    acc_sk = accuracy_score(yc_te, tc_sk_g5.predict(X_te))
    assert abs(acc_so - acc_sk) < 0.02
    assert acc_so > 0.70


def test_random_forest_and_hist_gbdt_vs_sklearn_and_lightgbm() -> None:
    rng = np.random.default_rng(1042)
    n, p = 2000, 6
    X = rng.normal(size=(n, p))
    y_reg = (
        2.0 * np.sin(X[:, 0])
        + 1.5 * X[:, 1]
        - 1.2 * X[:, 2]
        + 0.8 * X[:, 0] * X[:, 1]
        + rng.normal(0.0, 0.3, size=n)
    )
    X_tr, X_te = X[:1500], X[1500:]
    y_tr, y_te = y_reg[:1500], y_reg[1500:]

    # Random Forest regressor vs sklearn
    rf_so = so.learners.fit_random_forest_regressor(
        X_tr, y_tr, n_trees=100, honesty=False, sample_fraction=0.8, min_samples_leaf=5, seed=42
    )
    rf_sk = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=4
    ).fit(X_tr, y_tr)
    rf_pred_so = rf_so.predict(X_te)
    rf_pred_sk = rf_sk.predict(X_te)
    assert r2_score(y_te, rf_pred_so) > 0.88
    assert abs(r2_score(y_te, rf_pred_so) - r2_score(y_te, rf_pred_sk)) < 0.05
    assert np.corrcoef(rf_pred_so, rf_pred_sk)[0, 1] > 0.98

    # Forest kernel weight identity: sum_i alpha_i(x) * y_i == f_hat(x)
    w_mat = rf_so.forest_weights(X_te[:20])
    assert np.allclose(w_mat.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(w_mat @ y_tr, rf_pred_so[:20], atol=1e-11)

    # HistGBDT Regressor vs sklearn HistGradientBoostingRegressor & LightGBM
    g_so = so.learners.fit_hist_gbdt_regressor(
        X_tr,
        y_tr,
        n_estimators=100,
        learning_rate=0.08,
        max_leaves=31,
        min_samples_leaf=15,
        seed=42,
    )
    g_sk = HistGradientBoostingRegressor(
        max_iter=100, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=15, random_state=42
    ).fit(X_tr, y_tr)
    g_lgb = lgb.LGBMRegressor(
        n_estimators=100,
        learning_rate=0.08,
        num_leaves=31,
        min_child_samples=15,
        random_state=42,
        verbose=-1,
        n_jobs=4,
    ).fit(X_tr, y_tr)

    p_g_so = g_so.predict(X_te)
    p_g_sk = g_sk.predict(X_te)
    p_g_lgb = g_lgb.predict(X_te)
    rmse_so = float(np.sqrt(np.mean((y_te - p_g_so) ** 2)))
    rmse_sk = float(np.sqrt(np.mean((y_te - p_g_sk) ** 2)))
    rmse_lgb = float(np.sqrt(np.mean((y_te - p_g_lgb) ** 2)))
    assert abs(rmse_so - rmse_sk) < 0.06
    assert abs(rmse_so - rmse_lgb) < 0.06
    assert np.corrcoef(p_g_so, p_g_sk)[0, 1] > 0.985
    assert np.corrcoef(p_g_so, p_g_lgb)[0, 1] > 0.985

    # Strict monotonicity constraints: monotone_cst=[1, 0, -1]
    Xm = rng.normal(size=(1200, 3))
    ym = 2.0 * Xm[:, 0] + np.sin(Xm[:, 1]) - 1.8 * Xm[:, 2] + rng.normal(0.0, 0.5, size=1200)
    gm = so.learners.fit_hist_gbdt_regressor(
        Xm, ym, n_estimators=60, learning_rate=0.1, monotone_cst=[1, 0, -1], seed=42
    )
    grid = np.linspace(-2.5, 2.5, 60)
    for x1_val in (-1.0, 0.0, 1.0):
        X_inc = np.column_stack([grid, np.full_like(grid, x1_val), np.zeros_like(grid)])
        X_dec = np.column_stack([np.zeros_like(grid), np.full_like(grid, x1_val), grid])
        assert np.all(np.diff(gm.predict(X_inc)) >= -1e-12)
        assert np.all(np.diff(gm.predict(X_dec)) <= 1e-12)

    # HistGBDT Classifier vs sklearn & LightGBM
    logits = 1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.8 * X[:, 2] + 0.5 * X[:, 0] * X[:, 1]
    y_cls = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(float)
    yc_tr, yc_te = y_cls[:1500], y_cls[1500:]

    gc_so = so.learners.fit_hist_gbdt_classifier(
        X_tr,
        yc_tr,
        n_estimators=80,
        learning_rate=0.08,
        max_leaves=31,
        min_samples_leaf=15,
        seed=42,
    )
    gc_sk = HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=15, random_state=42
    ).fit(X_tr, yc_tr)
    gc_lgb = lgb.LGBMClassifier(
        n_estimators=80,
        learning_rate=0.08,
        num_leaves=31,
        min_child_samples=15,
        random_state=42,
        verbose=-1,
        n_jobs=4,
    ).fit(X_tr, yc_tr)

    auc_so = roc_auc_score(yc_te, gc_so.predict_proba(X_te))
    auc_sk = roc_auc_score(yc_te, gc_sk.predict_proba(X_te)[:, 1])
    auc_lgb = roc_auc_score(yc_te, gc_lgb.predict_proba(X_te)[:, 1])
    assert auc_so > 0.80
    assert abs(auc_so - auc_sk) < 0.03
    assert abs(auc_so - auc_lgb) < 0.03


def test_grf_regression_quantile_causal_and_iv_forests() -> None:
    rng = np.random.default_rng(2042)
    n, p = 1200, 4
    X = rng.uniform(-1.0, 1.0, size=(n, p))
    X_te = rng.uniform(-0.85, 0.85, size=(120, p))

    # 1. GRF Regression Forest & Quantile Forest
    f_true = 2.0 * X[:, 0] + np.cos(np.pi * X[:, 1])
    f_true_te = 2.0 * X_te[:, 0] + np.cos(np.pi * X_te[:, 1])
    y_reg = f_true + rng.normal(0.0, 0.5, size=n)

    grf_reg = so.learners.fit_grf_regression_forest(X, y_reg, n_trees=200, seed=42)
    reg_out = grf_reg.predict(X_te, alpha=0.05)
    assert np.corrcoef(reg_out["predictions"], f_true_te)[0, 1] > 0.94
    assert np.all(reg_out["std_errors"] > 0.0)
    reg_cov = float(
        np.mean((reg_out["ci_lower"] <= f_true_te) & (f_true_te <= reg_out["ci_upper"]))
    )
    assert reg_cov >= 0.75

    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    grf_q = so.learners.fit_grf_quantile_forest(X, y_reg, quantiles=qs, n_trees=200, seed=42)
    q_preds = grf_q.predict(X_te)
    assert q_preds.shape == (120, len(qs))
    # Quantile predictions must be strictly non-decreasing across quantile levels
    assert np.all(np.diff(q_preds, axis=1) >= -1e-12)
    # Median tracks true conditional mean under symmetric Gaussian noise
    assert np.corrcoef(q_preds[:, 2], f_true_te)[0, 1] > 0.92
    # Empirical coverage of [q10, q90] on fresh test outcomes should be near 80%
    y_te_draw = f_true_te + rng.normal(0.0, 0.5, size=120)
    q_cov = float(np.mean((q_preds[:, 0] <= y_te_draw) & (y_te_draw <= q_preds[:, 4])))
    assert 0.65 <= q_cov <= 0.95

    # 2. GRF Causal Forest (heterogeneous CATE + calibrated BLB CIs)
    w_prob = 1.0 / (1.0 + np.exp(-0.5 * X[:, 0]))
    w_bin = (rng.uniform(size=n) < w_prob).astype(float)
    tau_true = 1.5 + 1.2 * X[:, 0]
    tau_te = 1.5 + 1.2 * X_te[:, 0]
    y_cf = 1.0 + 0.8 * X[:, 1] + tau_true * w_bin + rng.normal(0.0, 0.5, size=n)

    grf_cf = so.learners.fit_grf_causal_forest(X, y_cf, w_bin, n_trees=200, seed=42)
    cf_out = grf_cf.predict(X_te, alpha=0.05)
    assert abs(grf_cf.global_ate - 1.5) < 0.15
    assert np.corrcoef(cf_out["predictions"], tau_te)[0, 1] > 0.92
    assert float(np.sqrt(np.mean((cf_out["predictions"] - tau_te) ** 2))) < 0.30
    cf_cov = float(np.mean((cf_out["ci_lower"] <= tau_te) & (tau_te <= cf_out["ci_upper"])))
    assert cf_cov >= 0.78
    # Heterogeneity driver X[:, 0] must be the top split importance feature
    assert int(np.argmax(grf_cf.variable_importances)) == 0

    # 3. GRF Instrumental Variable Forest (heterogeneous LATE under confounding)
    z_iv = rng.binomial(1, 0.5, size=n).astype(float)
    u_conf = rng.normal(0.0, 0.5, size=n)
    w_iv = ((0.7 * z_iv + 0.5 * u_conf + rng.normal(0.0, 0.3, size=n)) > 0.3).astype(float)
    late_true = 2.0 + 1.0 * X[:, 0]
    late_te = 2.0 + 1.0 * X_te[:, 0]
    y_iv = 1.0 + X[:, 1] + late_true * w_iv + u_conf + rng.normal(0.0, 0.3, size=n)

    grf_iv = so.learners.fit_grf_iv_forest(X, y_iv, w_iv, z_iv, n_trees=200, seed=42)
    iv_out = grf_iv.predict(X_te, alpha=0.05)
    assert abs(grf_iv.global_late - 2.0) < 0.20
    assert np.corrcoef(iv_out["predictions"], late_te)[0, 1] > 0.88
    iv_cov = float(np.mean((iv_out["ci_lower"] <= late_te) & (late_te <= iv_out["ci_upper"])))
    assert iv_cov >= 0.75


# ============================================================================
# 2. DoWhy Graphical Identification, Refuters & Analytical Sensitivity
# ============================================================================


@pytest.mark.usefixtures("_dowhy_nx_compat")
def test_causal_graph_identification_vs_dowhy() -> None:
    df_base = pd.DataFrame(np.zeros((20, 4)), columns=["Z", "D", "Y", "M"])

    # 1. Classic confounder: Z -> D, Z -> Y, D -> Y
    g_conf = so.causal.CausalGraph.from_edges([("Z", "D"), ("Z", "Y"), ("D", "Y")])
    id_so_conf = g_conf.identify("D", "Y")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        id_dw_conf = CausalModel(
            data=df_base[["Z", "D", "Y"]],
            treatment="D",
            outcome="Y",
            graph="digraph { Z -> D; Z -> Y; D -> Y; }",
        ).identify_effect()
    assert id_so_conf["identified"] is True
    assert id_so_conf["method"] == "backdoor"
    assert id_so_conf["backdoor_sets"] == [["Z"]]
    assert set(id_so_conf["adjustment_set"]) == set(id_dw_conf.get_backdoor_variables())

    # 2. Frontdoor: smoking -> tar -> cancer with unobserved confounder smoking <-> cancer
    df_fd = pd.DataFrame(np.zeros((20, 3)), columns=["smoking", "tar", "cancer"])
    g_fd = so.causal.CausalGraph.from_edges(
        [("smoking", "tar"), ("tar", "cancer")],
        bidirected=[("smoking", "cancer")],
    )
    id_so_fd = g_fd.identify("smoking", "cancer")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        id_dw_fd = CausalModel(
            data=df_fd,
            treatment="smoking",
            outcome="cancer",
            graph="digraph { smoking -> tar; tar -> cancer; U -> smoking; U -> cancer; }",
        ).identify_effect()
    assert id_so_fd["identified"] is True
    assert id_so_fd["method"] == "frontdoor"
    assert id_so_fd["backdoor_sets"] == []
    assert id_so_fd["frontdoor_sets"] == [["tar"]]
    assert id_dw_fd.get_backdoor_variables() == []
    assert set(id_dw_fd.get_frontdoor_variables()) == {"tar"}

    # 3. M-bias: U1 -> D, U1 -> M, U2 -> Y, U2 -> M, D -> Y (empty set valid; M invalid!)
    g_mb = so.causal.CausalGraph.from_edges([("D", "Y")], bidirected=[("D", "M"), ("M", "Y")])
    id_so_mb = g_mb.identify("D", "Y")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        id_dw_mb = CausalModel(
            data=df_base[["D", "M", "Y"]],
            treatment="D",
            outcome="Y",
            graph="digraph { U1 -> D; U1 -> M; U2 -> Y; U2 -> M; D -> Y; }",
        ).identify_effect()
    assert id_so_mb["identified"] is True
    assert id_so_mb["backdoor_sets"] == [[]]
    assert g_mb.is_valid_backdoor_set("D", "Y", []) is True
    assert g_mb.is_valid_backdoor_set("D", "Y", ["M"]) is False
    assert id_dw_mb.get_backdoor_variables() == []

    # 4. IV DAG: Z -> D -> Y with D <-> Y
    g_iv = so.causal.CausalGraph.from_edges([("Z", "D"), ("D", "Y")], bidirected=[("D", "Y")])
    id_so_iv = g_iv.identify("D", "Y")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        id_dw_iv = CausalModel(
            data=df_base[["Z", "D", "Y"]],
            treatment="D",
            outcome="Y",
            graph="digraph { Z -> D; D -> Y; U -> D; U -> Y; }",
        ).identify_effect()
    assert id_so_iv["identified"] is False
    assert id_so_iv["iv_candidates"] == ["Z"]
    assert g_iv.instrumental_variables("D", "Y") == ["Z"]
    assert set(id_dw_iv.get_instrumental_variables()) == {"Z"}

    # 5. Shpitser-Pearl non-identifiable bow-arc hedge: D -> Y, D <-> Y
    g_bow = so.causal.CausalGraph.from_edges([("D", "Y")], bidirected=[("D", "Y")])
    id_so_bow = g_bow.identify("D", "Y")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        id_dw_bow = CausalModel(
            data=df_base[["D", "Y"]],
            treatment="D",
            outcome="Y",
            graph="digraph { D -> Y; U -> D; U -> Y; }",
        ).identify_effect()
    assert id_so_bow["identified"] is False
    assert set(id_so_bow["hedge_f"]) == {"D", "Y"}
    assert set(id_so_bow["hedge_f_prime"]) == {"Y"}
    assert all(v is None for v in id_dw_bow.estimands.values())

    # 6. Napkin graph: identifiable ONLY via general Shpitser-Pearl ID (no backdoor/frontdoor)
    g_napkin = so.causal.CausalGraph.from_edges(
        [("W", "Z"), ("Z", "D"), ("D", "Y")],
        bidirected=[("W", "D"), ("W", "Y")],
    )
    id_napkin = g_napkin.identify("D", "Y")
    assert id_napkin["identified"] is True
    assert id_napkin["method"] == "general_id"
    assert id_napkin["backdoor_sets"] == []
    assert id_napkin["frontdoor_sets"] == []


@pytest.mark.usefixtures("_dowhy_nx_compat")
def test_refuters_and_sensitivity_vs_dowhy_and_exact_formulas() -> None:
    rng = np.random.default_rng(3042)
    n = 800
    X = rng.normal(size=(n, 2))
    D = (0.5 * X[:, 0] + rng.normal(size=n) > 0.0).astype(float)
    Y = 2.5 * D + 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0.0, 0.5, size=n)

    def ols_ate(y_a: np.ndarray, d_a: np.ndarray, x_a: np.ndarray) -> float:
        design = np.column_stack([np.ones(len(y_a)), d_a, x_a])
        return float(np.linalg.lstsq(design, y_a, rcond=None)[0][1])

    p_ref = so.causal.placebo_treatment_refuter(Y, D, X, ols_ate, n_sims=30, seed=42)
    r_ref = so.causal.random_common_cause_refuter(Y, D, X, ols_ate, n_sims=30, seed=42)
    s_ref = so.causal.data_subset_refuter(Y, D, X, ols_ate, subset_fraction=0.8, n_sims=30, seed=42)

    df = pd.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "d": D, "y": Y})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cm = CausalModel(data=df, treatment="d", outcome="y", common_causes=["x0", "x1"])
        ident = cm.identify_effect()
        dw_est = cm.estimate_effect(ident, method_name="backdoor.linear_regression")
        dw_pl = cm.refute_estimate(
            ident,
            dw_est,
            method_name="placebo_treatment_refuter",
            placebo_type="permute",
            num_simulations=20,
            random_seed=42,
        )
        dw_rc = cm.refute_estimate(
            ident, dw_est, method_name="random_common_cause", num_simulations=20, random_seed=42
        )
        dw_ds = cm.refute_estimate(
            ident,
            dw_est,
            method_name="data_subset_refuter",
            subset_fraction=0.8,
            num_simulations=20,
            random_seed=42,
        )

    assert abs(p_ref["original_estimate"] - float(dw_est.value)) < 1e-10
    assert p_ref["passed"] is True
    assert abs(p_ref["refuted_estimate"]) < 0.15
    assert abs(float(dw_pl.new_effect)) < 0.15

    assert r_ref["passed"] is True
    assert abs(r_ref["refuted_estimate"] - r_ref["original_estimate"]) < 0.02
    assert abs(float(dw_rc.new_effect) - float(dw_est.value)) < 0.02

    assert s_ref["passed"] is True
    assert abs(s_ref["refuted_estimate"] - s_ref["original_estimate"]) < 0.05
    assert abs(float(dw_ds.new_effect) - float(dw_est.value)) < 0.05

    # Exact VanderWeele & Ding (2017) E-value parity across all scales
    def _e_val(rr: float) -> float:
        r = rr if rr >= 1.0 else 1.0 / rr
        return float(r + np.sqrt(r * (r - 1.0)))

    ev_rr = so.causal.e_value(3.9, ci_bound=1.8, scale="rr")
    assert abs(ev_rr["e_value_point"] - _e_val(3.9)) < 1e-12
    assert abs(ev_rr["e_value_ci"] - _e_val(1.8)) < 1e-12

    # Protective RR (< 1) and CI crossing null (= 1.0)
    ev_prot = so.causal.e_value(0.5, ci_bound=1.2, scale="rr")
    assert abs(ev_prot["e_value_point"] - _e_val(0.5)) < 1e-12
    assert ev_prot["e_value_ci"] == pytest.approx(1.0, abs=1e-12)

    # Odds ratio (common sqrt(OR) vs rare) & SMD (exp(0.91 * |d|))
    ev_or_common = so.causal.e_value(4.0, scale="or", rare_outcome=False)
    assert abs(ev_or_common["e_value_point"] - _e_val(np.sqrt(4.0))) < 1e-12
    ev_or_rare = so.causal.e_value(4.0, scale="or", rare_outcome=True)
    assert abs(ev_or_rare["e_value_point"] - _e_val(4.0)) < 1e-12
    ev_smd = so.causal.e_value(0.5, scale="smd")
    assert abs(ev_smd["e_value_point"] - _e_val(float(np.exp(0.91 * 0.5)))) < 1e-12

    # Exact Cinelli & Hazlett (2020, JRSS-B) Darfur sensitivity analysis parity
    est, se, df_val = 0.0975, 0.0232, 783.0
    r2_dz, r2_yz = 0.05, 0.08
    ch = so.causal.cinelli_hazlett_sensitivity(
        est, se, df_val, r2_yz_dx=r2_yz, r2_dz_x=r2_dz, q=1.0, alpha=0.05
    )
    t_val = est / se
    r2_yd_ref = t_val**2 / (t_val**2 + df_val)
    fq = abs(t_val) / np.sqrt(df_val)
    rv_q_ref = 0.5 * (np.sqrt(fq**4 + 4.0 * fq**2) - fq**2)
    t_crit = float(stats.t.ppf(0.975, df_val - 1.0))
    fqa = max(0.0, fq - t_crit / np.sqrt(df_val - 1.0))
    rv_qa_ref = 0.5 * (np.sqrt(fqa**4 + 4.0 * fqa**2) - fqa**2)
    bf = np.sqrt((r2_yz * r2_dz) / (1.0 - r2_dz))
    bias_ref = se * np.sqrt(df_val) * bf
    adj_est_ref = est - np.sign(est) * bias_ref
    adj_se_ref = se * np.sqrt((1.0 - r2_yz) / (1.0 - r2_dz) * (df_val / (df_val - 1.0)))

    assert abs(ch["partial_r2_yd_x"] - r2_yd_ref) < 1e-12
    assert abs(ch["rv_q"] - rv_q_ref) < 1e-12
    assert abs(ch["rv_qa"] - rv_qa_ref) < 1e-12
    assert abs(ch["bias_magnitude"] - bias_ref) < 1e-12
    assert abs(ch["adjusted_estimate"] - adj_est_ref) < 1e-12
    assert abs(ch["adjusted_se"] - adj_se_ref) < 1e-12


# ============================================================================
# 3. DoubleML 0.11.5 Live Parity
# ============================================================================


def test_dml_plr_vs_doubleml_rust_and_python_bridge() -> None:
    rng = np.random.default_rng(4042)
    n, p = 2000, 10
    X = rng.normal(size=(n, p))
    g_x = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2]
    m_x = 0.6 * X[:, 0] + 0.4 * X[:, 1]
    D = m_x + rng.normal(0.0, 1.0, size=n)
    Y = 2.0 * D + g_x + rng.normal(0.0, 0.8, size=n)

    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
    df["d"] = D
    df["y"] = Y
    dml_data = dml.DoubleMLData(df, y_col="y", d_cols="d")
    mod_dml = dml.DoubleMLPLR(
        dml_data, ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), n_folds=5, score="partialling out"
    )
    np.random.seed(42)
    mod_dml.fit()

    so_rust = so.causal.fit_dml_plr(
        Y,
        D,
        X,
        ml_l={"kind": "ridge", "alpha": 1.0},
        ml_m={"kind": "ridge", "alpha": 1.0},
        n_folds=5,
        seed=42,
    )
    so_py = so.causal.fit_dml_plr(
        Y, D, X, ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), n_folds=5, seed=42
    )

    # Pure-Rust Ridge and sklearn Ridge via Python callback bridge match to machine precision!
    assert abs(so_rust["coef"][0] - so_py["coef"][0]) < 1e-12
    assert abs(so_rust["se"][0] - so_py["se"][0]) < 1e-12

    # Tight live parity vs DoubleMLPLR
    assert abs(so_py["coef"][0] - mod_dml.coef[0]) < 0.02
    assert abs(so_py["se"][0] - mod_dml.se[0]) < 0.002
    assert abs(so_rust["coef"][0] - 2.0) < 0.08

    # Nonlinear confounding DGP with pure-Rust GBDT vs DoubleMLPLR(LGBMRegressor)
    g_nl = 1.5 * np.sin(X[:, 0]) + X[:, 1] ** 2 - 0.8 * X[:, 2]
    m_nl = 0.7 * np.tanh(X[:, 0]) + 0.5 * (X[:, 1] > 0.0).astype(float)
    D_nl = m_nl + rng.normal(0.0, 1.0, size=n)
    Y_nl = 2.0 * D_nl + g_nl + rng.normal(0.0, 0.7, size=n)
    df_nl = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
    df_nl["d"] = D_nl
    df_nl["y"] = Y_nl
    mod_lgb = dml.DoubleMLPLR(
        dml.DoubleMLData(df_nl, y_col="y", d_cols="d"),
        ml_l=lgb.LGBMRegressor(n_estimators=50, max_depth=4, random_state=42, verbose=-1, n_jobs=4),
        ml_m=lgb.LGBMRegressor(n_estimators=50, max_depth=4, random_state=42, verbose=-1, n_jobs=4),
        n_folds=5,
    )
    np.random.seed(42)
    mod_lgb.fit()
    so_gbdt = so.causal.fit_dml_plr(
        Y_nl,
        D_nl,
        X,
        ml_l={"kind": "gbdt", "n_estimators": 50, "max_depth": 4},
        ml_m={"kind": "gbdt", "n_estimators": 50, "max_depth": 4},
        n_folds=5,
        seed=42,
    )
    assert abs(so_gbdt["coef"][0] - 2.0) < 0.10
    assert abs(so_gbdt["coef"][0] - mod_lgb.coef[0]) < 0.06
    assert abs(so_gbdt["se"][0] - mod_lgb.se[0]) < 0.006


def test_dml_pliv_vs_doubleml() -> None:
    rng = np.random.default_rng(4142)
    n, p = 2000, 8
    X = rng.normal(size=(n, p))
    g_x = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2]
    Z = 0.5 * X[:, 0] + rng.normal(0.0, 1.0, size=n)
    u = rng.normal(0.0, 0.7, size=n)
    D = 0.9 * Z + 0.4 * X[:, 1] + 0.6 * u + rng.normal(0.0, 0.5, size=n)
    Y = 1.8 * D + g_x + u + rng.normal(0.0, 0.5, size=n)

    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
    df["y"], df["d"], df["z"] = Y, D, Z
    mod_dml = dml.DoubleMLPLIV(
        dml.DoubleMLData(df, y_col="y", d_cols="d", z_cols="z"),
        ml_l=Ridge(alpha=1.0),
        ml_m=Ridge(alpha=1.0),
        ml_r=Ridge(alpha=1.0),
        n_folds=5,
    )
    np.random.seed(42)
    mod_dml.fit()

    so_py = so.causal.fit_dml_pliv(
        Y,
        D,
        Z,
        X,
        ml_l=Ridge(alpha=1.0),
        ml_m=Ridge(alpha=1.0),
        ml_r=Ridge(alpha=1.0),
        n_folds=5,
        seed=42,
    )
    so_rust = so.causal.fit_dml_pliv(
        Y,
        D,
        Z,
        X,
        ml_l={"kind": "ridge", "alpha": 1.0},
        ml_m={"kind": "ridge", "alpha": 1.0},
        ml_r={"kind": "ridge", "alpha": 1.0},
        n_folds=5,
        seed=42,
    )
    assert abs(so_rust["coef"][0] - so_py["coef"][0]) < 1e-12
    assert abs(so_py["coef"][0] - mod_dml.coef[0]) < 0.02
    assert abs(so_py["se"][0] - mod_dml.se[0]) < 0.003
    assert abs(so_py["coef"][0] - 1.8) < 0.08


def test_dml_irm_ate_and_atte_vs_doubleml() -> None:
    rng = np.random.default_rng(4242)
    n, p = 2000, 8
    X = rng.normal(size=(n, p))
    ps = 1.0 / (1.0 + np.exp(-(0.6 * X[:, 0] - 0.5 * X[:, 1])))
    D = (rng.uniform(size=n) < ps).astype(float)
    # Positive selection on X[:, 0] implies ATTE > ATE
    Y = (2.0 + 1.0 * X[:, 0]) * D + 1.2 * X[:, 0] - 0.7 * X[:, 1] + rng.normal(0.0, 0.8, size=n)

    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
    df["y"], df["d"] = Y, D
    dml_data = dml.DoubleMLData(df, y_col="y", d_cols="d")

    estimates_so: dict[str, float] = {}
    for sc_dml, sc_so in (("ATE", "ate"), ("ATTE", "atte")):
        mod_dml = dml.DoubleMLIRM(
            dml_data,
            ml_g=Ridge(alpha=1.0),
            ml_m=LogisticRegression(C=1.0),
            n_folds=5,
            score=sc_dml,
        )
        np.random.seed(42)
        mod_dml.fit()
        so_res = so.causal.fit_dml_irm(
            Y,
            D,
            X,
            ml_g=Ridge(alpha=1.0),
            ml_m=LogisticRegression(C=1.0),
            score=sc_so,
            n_folds=5,
            seed=42,
        )
        estimates_so[sc_so] = float(so_res["coef"][0])
        assert abs(so_res["coef"][0] - mod_dml.coef[0]) < 0.025
        assert abs(so_res["se"][0] - mod_dml.se[0]) < 0.003

        so_rust = so.causal.fit_dml_irm(
            Y, D, X, ml_g="ridge", ml_m="logit", score=sc_so, n_folds=5, seed=42
        )
        assert abs(so_rust["coef"][0] - mod_dml.coef[0]) < 0.035
        assert abs(so_rust["se"][0] - mod_dml.se[0]) < 0.004

    assert estimates_so["atte"] > estimates_so["ate"] + 0.15


def test_dml_iivm_late_vs_doubleml() -> None:
    rng = np.random.default_rng(4342)
    n, p = 2000, 8
    X = rng.normal(size=(n, p))
    pz = 1.0 / (1.0 + np.exp(-0.4 * X[:, 0]))
    Z = (rng.uniform(size=n) < pz).astype(float)
    u = rng.normal(0.0, 0.5, size=n)
    D = ((0.8 * Z + 0.3 * X[:, 1] + 0.5 * u + rng.normal(0.0, 0.4, size=n)) > 0.4).astype(float)
    Y = 2.2 * D + 0.8 * X[:, 0] - 0.5 * X[:, 1] + u + rng.normal(0.0, 0.5, size=n)

    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
    df["y"], df["d"], df["z"] = Y, D, Z
    mod_dml = dml.DoubleMLIIVM(
        dml.DoubleMLData(df, y_col="y", d_cols="d", z_cols="z"),
        ml_g=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0),
        ml_r=LogisticRegression(C=1.0),
        n_folds=5,
    )
    np.random.seed(42)
    mod_dml.fit()

    so_res = so.causal.fit_dml_iivm(
        Y,
        D,
        Z,
        X,
        ml_g=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0),
        ml_r=LogisticRegression(C=1.0),
        n_folds=5,
        seed=42,
    )
    assert abs(so_res["coef"][0] - mod_dml.coef[0]) < 0.03
    assert abs(so_res["se"][0] - mod_dml.se[0]) < 0.004
    assert abs(so_res["coef"][0] - 2.2) < 0.18


def test_dml_did_panel_vs_doubleml() -> None:
    rng = np.random.default_rng(4442)
    n, p = 2000, 6
    X = rng.normal(size=(n, p))
    ps = 1.0 / (1.0 + np.exp(-(0.5 * X[:, 0] - 0.4 * X[:, 1])))
    D = (rng.uniform(size=n) < ps).astype(float)
    Y_pre = 1.0 + 0.8 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(0.0, 0.5, size=n)
    Y_post = Y_pre + 0.5 + 0.6 * X[:, 0] + 1.75 * D + rng.normal(0.0, 0.5, size=n)

    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
    df["y"] = Y_post - Y_pre
    df["d"] = D
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        did_data = dml.DoubleMLDIDData(df, y_col="y", d_cols="d")
        mod_dml = dml.DoubleMLDID(
            did_data,
            ml_g=Ridge(alpha=1.0),
            ml_m=LogisticRegression(C=1.0),
            n_folds=5,
            score="observational",
            in_sample_normalization=True,
        )
        np.random.seed(42)
        mod_dml.fit()

    so_res = so.causal.fit_dml_did(
        Y_pre,
        Y_post,
        D,
        X,
        ml_g=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0),
        in_sample_normalization=True,
        n_folds=5,
        seed=42,
    )
    assert abs(so_res["coef"][0] - mod_dml.coef[0]) < 0.02
    assert abs(so_res["se"][0] - mod_dml.se[0]) < 0.003
    assert abs(so_res["coef"][0] - 1.75) < 0.10


def test_multiplier_bootstrap_and_romano_wolf_vs_doubleml() -> None:
    rng = np.random.default_rng(4542)
    n, p = 2000, 8
    X = rng.normal(size=(n, p))
    d1 = 0.5 * X[:, 0] + rng.normal(0.0, 1.0, size=n)
    d2 = 0.4 * X[:, 1] - 0.3 * X[:, 2] + rng.normal(0.0, 1.0, size=n)
    d3 = -0.3 * X[:, 0] + rng.normal(0.0, 1.0, size=n)
    # True treatment effects: d1=2.0 (active), d2=0.0 (null), d3=-1.5 (active)
    Y = 2.0 * d1 + 0.0 * d2 - 1.5 * d3 + 1.0 * X[:, 0] - 0.6 * X[:, 1] + rng.normal(0.0, 0.8, n)

    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
    df["d1"], df["d2"], df["d3"], df["y"] = d1, d2, d3, Y
    mod_dml = dml.DoubleMLPLR(
        dml.DoubleMLData(df, y_col="y", d_cols=["d1", "d2", "d3"]),
        ml_l=Ridge(alpha=1.0),
        ml_m=Ridge(alpha=1.0),
        n_folds=5,
    )
    np.random.seed(42)
    mod_dml.fit()
    mod_dml.bootstrap(method="normal", n_rep_boot=3000)
    ci_joint_dml = mod_dml.confint(joint=True, level=0.95).to_numpy()
    rw_dml = mod_dml.p_adjust(method="romano-wolf")["pval"].to_numpy()

    # 1. Exact shared-score parity (eliminates K-fold RNG shift to test multiplier bootstrap directly)
    psi_dml = mod_dml.psi[:, 0, :].T
    psi_a_dml = mod_dml.psi_elements["psi_a"][:, 0, :].T
    boot_shared = so.causal.multiplier_bootstrap(
        mod_dml.coef, psi_dml, psi_a_dml, n_boot=3000, method="normal", alpha=0.05, seed=42
    )
    assert np.allclose(boot_shared["std_errors"], mod_dml.se, atol=1e-14)
    assert np.allclose(boot_shared["t_stats"], mod_dml.t_stat, atol=1e-11)
    ci_shared_so = np.array([[c["lower"], c["upper"]] for c in boot_shared["joint_conf_int"]])
    assert np.allclose(ci_shared_so, ci_joint_dml, atol=0.005)
    assert np.allclose(boot_shared["romano_wolf_p_values"], rw_dml, atol=0.025)

    # 2. End-to-end StatOxide multi-treatment PLR + multiplier_bootstrap parity
    D_mat = np.column_stack([d1, d2, d3])
    so_plr = so.causal.fit_dml_plr(
        Y, D_mat, X, ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), n_folds=5, seed=42
    )
    boot_so = so.causal.multiplier_bootstrap(
        so_plr["coef"], so_plr["psi"], so_plr["psi_a"], n_boot=3000, method="normal", alpha=0.05
    )

    assert np.allclose(so_plr["coef"], mod_dml.coef, atol=0.02)
    assert np.allclose(so_plr["se"], mod_dml.se, atol=0.002)
    # Simultaneous critical value for 3 treatments strictly exceeds z_{0.975} = 1.96
    assert boot_so["critical_value"] > 2.15
    ci_joint_so = np.array([[c["lower"], c["upper"]] for c in boot_so["joint_conf_int"]])
    assert np.allclose(ci_joint_so, ci_joint_dml, atol=0.02)

    # Romano-Wolf stepdown p-values agree on active vs null hypotheses
    rw_so = boot_so["romano_wolf_p_values"]
    assert rw_so[0] < 0.01 and rw_dml[0] < 0.01
    assert rw_so[2] < 0.01 and rw_dml[2] < 0.01
    assert rw_so[1] > 0.20 and rw_dml[1] > 0.20


# ============================================================================
# 4. EconML 0.17.1 Live Parity + Heterogeneity Diagnostics + PolicyTree
# ============================================================================


def test_linear_dml_vs_econml() -> None:
    rng = np.random.default_rng(5042)
    n, p = 2000, 6
    X_all = rng.normal(size=(n, p))
    X_het = X_all[:, :3]
    W_ctrl = X_all[:, 3:]
    D = 0.5 * X_all[:, 0] - 0.3 * X_all[:, 3] + rng.normal(0.0, 1.0, size=n)
    tau_true = 1.5 + 0.8 * X_het[:, 0] - 0.6 * X_het[:, 1] + 0.4 * X_het[:, 2]
    Y = (
        tau_true * D
        + 1.0 * X_all[:, 0]
        + 0.7 * X_all[:, 3]
        - 0.5 * X_all[:, 4]
        + rng.normal(0.0, 0.8, size=n)
    )
    X_te = rng.normal(size=(100, 3))

    em = LinearDML(model_y=Ridge(alpha=1.0), model_t=Ridge(alpha=1.0), cv=5, random_state=42)
    em.fit(Y, D, X=X_het, W=W_ctrl)

    so_m = so.causal.fit_linear_dml(
        Y,
        D,
        X_het,
        w=W_ctrl,
        ml_y=Ridge(alpha=1.0),
        ml_t=Ridge(alpha=1.0),
        n_folds=5,
        vcov="hc1",
        seed=42,
    )

    assert abs(so_m.intercept - float(em.intercept_)) < 0.02
    assert np.allclose(so_m.coef, em.coef_, atol=0.02)
    em_se_all = np.concatenate(
        [[float(em.intercept__inference().stderr)], em.coef__inference().stderr]
    )
    assert np.allclose(so_m.se, em_se_all, atol=0.004)
    eff_em = em.effect(X_te)
    eff_so = so_m.effect(X_te)
    assert np.max(np.abs(eff_so - eff_em)) < 0.05
    assert np.corrcoef(eff_so, eff_em)[0, 1] > 0.999


def test_causal_forest_dml_vs_econml() -> None:
    rng = np.random.default_rng(5142)
    n, p = 1500, 5
    X = rng.uniform(-1.0, 1.0, size=(n, p))
    D = 0.4 * X[:, 0] + rng.normal(0.0, 1.0, size=n)
    tau_nl = 2.0 * np.sin(np.pi * X[:, 0]) + 1.2 * (X[:, 1] > 0.0).astype(float)
    Y = tau_nl * D + X[:, 2] - 0.5 * X[:, 3] + rng.normal(0.0, 0.5, size=n)

    X_te = rng.uniform(-0.9, 0.9, size=(200, p))
    tau_te = 2.0 * np.sin(np.pi * X_te[:, 0]) + 1.2 * (X_te[:, 1] > 0.0).astype(float)

    em_cf = CausalForestDML(
        model_y=Ridge(alpha=1.0),
        model_t=Ridge(alpha=1.0),
        n_estimators=100,
        cv=3,
        random_state=42,
        n_jobs=4,
    )
    em_cf.fit(Y, D, X=X)

    so_cf = so.causal.fit_causal_forest_dml(
        Y, D, X, ml_y=Ridge(alpha=1.0), ml_t=Ridge(alpha=1.0), n_trees=100, n_folds=3, seed=42
    )
    p_em = em_cf.effect(X_te)
    p_so = so_cf.effect(X_te)

    assert np.corrcoef(p_so, tau_te)[0, 1] > 0.95
    assert np.corrcoef(p_em, tau_te)[0, 1] > 0.95
    assert np.corrcoef(p_so, p_em)[0, 1] > 0.96
    assert float(np.sqrt(np.mean((p_so - tau_te) ** 2))) < 0.30

    inf = so_cf.effect_inference(X_te[:40], alpha=0.05)
    assert np.all(inf["std_errors"] > 0.0)
    assert np.all(inf["ci_lower"] < inf["ci_upper"])


def test_dr_learner_and_metalearners_vs_econml() -> None:
    rng = np.random.default_rng(5242)
    n, p = 1800, 6
    X = rng.normal(size=(n, p))
    ps = 1.0 / (1.0 + np.exp(-(0.5 * X[:, 0] - 0.4 * X[:, 1])))
    D = (rng.uniform(size=n) < ps).astype(float)
    tau = 1.5 + 0.9 * X[:, 0] - 0.6 * X[:, 1]
    Y = tau * D + 1.0 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * X[:, 2] + rng.normal(0.0, 0.6, size=n)

    X_te = rng.normal(size=(150, p))
    tau_te = 1.5 + 0.9 * X_te[:, 0] - 0.6 * X_te[:, 1]

    # 1. DRLearner vs econml.dr.DRLearner
    em_dr = DRLearner(
        model_propensity=LogisticRegression(C=1.0),
        model_regression=Ridge(alpha=1.0),
        model_final=StatsModelsLinearRegression(),
        cv=5,
        random_state=42,
    )
    em_dr.fit(Y, D, X=X)
    so_dr = so.causal.fit_dr_learner(
        Y,
        D,
        X,
        ml_y=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0),
        final_model="linear",
        n_folds=5,
        seed=42,
    )
    eff_dr_em = em_dr.effect(X_te)
    eff_dr_so = so_dr.effect(X_te)
    assert abs(so_dr.ate - float(em_dr.ate(X))) < 0.05
    assert np.corrcoef(eff_dr_so, eff_dr_em)[0, 1] > 0.99
    assert float(np.sqrt(np.mean((eff_dr_so - tau_te) ** 2))) < 0.15

    # 2. S-Learner exact parity with shared LightGBM base learner
    lgb_kwargs = {
        "n_estimators": 60,
        "max_depth": 4,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": 4,
    }
    em_s = SLearner(overall_model=lgb.LGBMRegressor(**lgb_kwargs)).fit(Y, D, X=X)
    so_s = so.causal.fit_s_learner(Y, D, X, ml_overall=lgb.LGBMRegressor(**lgb_kwargs))
    assert np.allclose(so_s.effect(X_te), em_s.effect(X_te), atol=1e-12)

    # 3. T-Learner exact parity with Ridge
    em_t = TLearner(models=Ridge(alpha=1.0)).fit(Y, D, X=X)
    so_t = so.causal.fit_t_learner(Y, D, X, ml_0=Ridge(alpha=1.0), ml_1=Ridge(alpha=1.0))
    assert np.allclose(so_t.effect(X_te), em_t.effect(X_te), atol=1e-12)

    # 4. X-Learner exact parity with Ridge + LogisticRegression
    em_x = XLearner(
        models=Ridge(alpha=1.0),
        cate_models=Ridge(alpha=1.0),
        propensity_model=LogisticRegression(C=1.0),
    ).fit(Y, D, X=X)
    so_x = so.causal.fit_x_learner(
        Y,
        D,
        X,
        ml_0=Ridge(alpha=1.0),
        ml_1=Ridge(alpha=1.0),
        cate_0=Ridge(alpha=1.0),
        cate_1=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0),
    )
    assert np.allclose(so_x.effect(X_te), em_x.effect(X_te), atol=1e-12)


def test_heterogeneity_diagnostics_and_policy_tree() -> None:
    rng = np.random.default_rng(5342)
    n, p = 1800, 5
    X = rng.normal(size=(n, p))
    ps = 1.0 / (1.0 + np.exp(-(0.5 * X[:, 0] - 0.3 * X[:, 1])))
    D = (rng.uniform(size=n) < ps).astype(float)
    tau = 1.5 + 1.0 * X[:, 0] - 0.7 * X[:, 1]
    Y = tau * D + 0.8 * X[:, 0] - 0.4 * X[:, 2] + rng.normal(0.0, 0.5, size=n)

    dr = so.causal.fit_dr_learner(
        Y, D, X, ml_y="ridge", ml_m="logit", final_model="linear", n_folds=5, seed=42
    )
    cate_hat = dr.effect(X)
    dr_scores = dr.dr_scores

    # 1. BLP calibration & heterogeneity test (both 2-arg DR-score & 3-arg Robinson forms)
    blp = so.causal.blp_test(dr_scores, cate_hat)
    assert abs(blp["ate_coef"] - dr.ate) < 0.05
    assert abs(blp["het_coef"] - 1.0) < 0.10
    assert blp["het_p_value"] < 1e-10

    ldml_blp = so.causal.fit_linear_dml(
        Y, D, X, ml_y="ridge", ml_t="logit", discrete_treatment=True, n_folds=5, seed=42
    )
    blp_rob = so.causal.blp_test(ldml_blp.y_tilde, ldml_blp.t_tilde, ldml_blp.effect(X))
    assert abs(blp_rob["het_coef"] - 1.0) < 0.15
    assert blp_rob["het_p_value"] < 1e-10

    # Homogeneous treatment effect null: BLP must NOT reject H0: het_coef == 0
    y_hom = 1.5 * D + 0.8 * X[:, 0] + rng.normal(0.0, 0.6, size=n)
    dr_hom = so.causal.fit_dr_learner(
        y_hom, D, X, ml_y="ridge", ml_m="logit", final_model="linear", n_folds=5, seed=42
    )
    # Use a fixed out-of-sample arbitrary score to test null calibration cleanly
    blp_null = so.causal.blp_test(dr_hom.dr_scores, X[:, 0])
    assert blp_null["het_p_value"] > 0.05

    # 2. GATES sorted quintile group ATEs
    gates = so.causal.gates_test(dr_scores, cate_hat, n_groups=5)
    assert np.all(np.diff(gates["group_ates"]) > 0.0)
    assert gates["top_minus_bottom"] > 2.5
    assert gates["top_minus_bottom_p_value"] < 1e-10
    assert gates["omnibus_p_value"] < 1e-10

    # 3. Uplift / Qini / AUTOC
    upl = so.causal.uplift_qini_autoc(dr_scores, cate_hat)
    assert upl["autoc"] > 0.5
    assert upl["autoc_p_value"] < 1e-10
    assert upl["qini_auc"] > 0.1
    assert upl["uplift_auc"] > 0.5

    # 4. Globally optimal depth-2 PolicyTree on XOR quadrant rewards vs naive & greedy baselines
    n_pol = 800
    Xp = rng.uniform(-1.0, 1.0, size=(n_pol, 2))
    gamma_xor = np.where((Xp[:, 0] * Xp[:, 1]) > 0.0, 2.0, -2.0) + rng.normal(0.0, 0.3, n_pol)

    pt_d2 = so.causal.fit_policy_tree(Xp, gamma_xor, depth=2, min_leaf_size=10)
    pt_d1 = so.causal.fit_policy_tree(Xp, gamma_xor, depth=1, min_leaf_size=10)
    ev = pt_d2.evaluate(Xp, gamma_xor)

    # Greedy depth-2 baseline (maximizes immediate depth-1 gain at each node without lookahead)
    def _greedy_depth2_value(x_arr: np.ndarray, g_arr: np.ndarray) -> float:
        def _best_split(idx: np.ndarray) -> tuple[int | None, float | None]:
            best_v, best_f, best_t = -1e18, None, None
            for j in range(x_arr.shape[1]):
                for t in np.unique(np.quantile(x_arr[idx, j], np.linspace(0.1, 0.9, 17))):
                    left = idx[x_arr[idx, j] <= t]
                    right = idx[x_arr[idx, j] > t]
                    if len(left) < 10 or len(right) < 10:
                        continue
                    val = max(0.0, float(g_arr[left].sum())) + max(0.0, float(g_arr[right].sum()))
                    if val > best_v:
                        best_v, best_f, best_t = val, j, float(t)
            return best_f, best_t

        root = np.arange(len(g_arr))
        f0, t0 = _best_split(root)
        assert f0 is not None and t0 is not None
        l0 = root[x_arr[root, f0] <= t0]
        r0 = root[x_arr[root, f0] > t0]
        total = 0.0
        for sub in (l0, r0):
            f1, t1 = _best_split(sub)
            if f1 is None or t1 is None:
                total += max(0.0, float(g_arr[sub].sum()))
            else:
                ll = sub[x_arr[sub, f1] <= t1]
                rr = sub[x_arr[sub, f1] > t1]
                total += max(0.0, float(g_arr[ll].sum())) + max(0.0, float(g_arr[rr].sum()))
        return total / len(g_arr)

    greedy_val = _greedy_depth2_value(Xp, gamma_xor)
    # Oracle policy value on symmetric XOR(+-2) is ~1.0; depth-2 exact tree recovers > 0.90
    assert ev["policy_value"] > 0.90
    assert ev["policy_value"] > ev["always_treat_value"] + 0.70
    assert ev["policy_value"] > ev["never_treat_value"] + 0.70
    assert ev["policy_value"] > pt_d1.in_sample_value + 0.70
    assert ev["policy_value"] > greedy_val + 0.25
    assert ev["gain_over_always_treat_p_value"] < 1e-10
    assert ev["gain_over_never_treat_p_value"] < 1e-10


# ============================================================================
# 5. Classical Observational Causal vs Analytical Formulas
# ============================================================================


def test_classical_observational_causal_and_analytical_parity() -> None:
    rng = np.random.default_rng(6042)
    n, p = 1500, 4
    X = rng.normal(size=(n, p))
    ps_true = 1.0 / (1.0 + np.exp(-(0.6 * X[:, 0] - 0.4 * X[:, 1])))
    D = (rng.uniform(size=n) < ps_true).astype(float)
    tau = 2.0 + 0.8 * X[:, 0]
    Y = tau * D + 1.2 * X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(0.0, 0.5, size=n)
    true_ate = float(np.mean(tau))
    true_att = float(np.mean(tau[D == 1.0]))

    # 1. Exact unweighted SMD & variance ratio analytical parity
    bal_unw = so.causal.covariate_balance_smd(X, D)
    t_mask = D == 1.0
    c_mask = D == 0.0
    m1, m0 = X[t_mask].mean(axis=0), X[c_mask].mean(axis=0)
    v1, v0 = X[t_mask].var(axis=0, ddof=1), X[c_mask].var(axis=0, ddof=1)
    smd_ref = (m1 - m0) / np.sqrt(0.5 * (v1 + v0))
    assert np.allclose(bal_unw["smd"], smd_ref, atol=1e-13)
    assert np.allclose(bal_unw["variance_ratio"], v1 / v0, atol=1e-13)
    assert bal_unw["max_abs_smd"] > 0.35

    # 2. Crump (2009) fixed-cutoff & variance-optimal overlap mask
    ps_ext = np.concatenate([[0.02, 0.04, 0.96, 0.99], rng.uniform(0.2, 0.8, size=100)])
    cr_fix = so.causal.crump_overlap_mask(ps_ext, alpha=0.1)
    expected_mask = (ps_ext >= 0.1) & (ps_ext <= 0.9)
    assert np.array_equal(cr_fix["mask"], expected_mask)
    assert cr_fix["n_kept"] == 100 and cr_fix["n_trimmed"] == 4
    cr_opt = so.causal.crump_overlap_mask(ps_ext)
    assert 0.04 < cr_opt["alpha"] < 0.20
    assert cr_opt["n_trimmed"] >= 4

    # 3. Exact 1-NN Mahalanobis matching (unadjusted) analytical parity
    n_m = 120
    Xm, Dm, Ym = X[:n_m], D[:n_m], Y[:n_m]
    m_1nn = so.causal.fit_matching(
        Ym, Dm, Xm, k=1, metric="mahalanobis", estimand="ate", bias_adjust=False
    )
    s_inv = np.linalg.inv(np.cov(Xm, rowvar=False, ddof=1))
    idx1 = np.where(Dm == 1.0)[0]
    idx0 = np.where(Dm == 0.0)[0]
    diffs_1nn = []
    for i in range(n_m):
        opp = idx0 if Dm[i] == 1.0 else idx1
        delta = Xm[opp] - Xm[i]
        d2 = np.einsum("ij,jk,ik->i", delta, s_inv, delta)
        j_star = opp[int(np.argmin(d2))]
        diffs_1nn.append(Ym[i] - Ym[j_star] if Dm[i] == 1.0 else Ym[j_star] - Ym[i])
    assert abs(m_1nn["estimate"] - float(np.mean(diffs_1nn))) < 1e-13

    # 4. IPW exact Horvitz-Thompson & Stabilized Hajek formula parity + balance reduction
    ipw_ht = so.causal.fit_ipw(Y, D, X, estimand="ate", stabilized=False, ml_m="logit", seed=42)
    e_ht = ipw_ht["propensity_scores"]
    ht_ref = float(np.mean(D * Y / e_ht - (1.0 - D) * Y / (1.0 - e_ht)))
    assert abs(ipw_ht["estimate"] - ht_ref) < 1e-13

    ipw_hj = so.causal.fit_ipw(Y, D, X, estimand="ate", stabilized=True, ml_m="logit", seed=42)
    e_hj = ipw_hj["propensity_scores"]
    w1, w0 = D / e_hj, (1.0 - D) / (1.0 - e_hj)
    hj_ref = float(np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0))
    assert abs(ipw_hj["estimate"] - hj_ref) < 1e-13

    w_bal = np.where(D == 1.0, 1.0 / e_hj, 1.0 / (1.0 - e_hj))
    bal_ipw = so.causal.covariate_balance_smd(X, D, weights=w_bal)
    assert bal_ipw["max_abs_smd"] < 0.10

    # 5. Full ATE & ATT recovery across Matching, IPW, AIPW, and TMLE + EIF identities
    for est_kind, target in (("ate", true_ate), ("att", true_att)):
        res_m = so.causal.fit_matching(
            Y, D, X, k=4, metric="mahalanobis", estimand=est_kind, bias_adjust=True
        )
        res_ipw = so.causal.fit_ipw(
            Y, D, X, estimand=est_kind, stabilized=True, ml_m="logit", seed=42
        )
        res_aipw = so.causal.fit_aipw(
            Y, D, X, estimand=est_kind, ml_g="ridge", ml_m="logit", seed=42
        )
        res_tmle = so.causal.fit_tmle(
            Y, D, X, estimand=est_kind, ml_g="ridge", ml_m="logit", seed=42
        )

        assert abs(res_m["estimate"] - target) < 0.10
        assert abs(res_ipw["estimate"] - target) < 0.18
        assert abs(res_aipw["estimate"] - target) < 0.08
        assert abs(res_tmle["estimate"] - target) < 0.08
        assert res_tmle["converged"] is True

        # Exact EIF mean-zero score & sample SE identities
        assert abs(float(np.mean(res_aipw["influence_function"]))) < 1e-13
        assert abs(float(np.mean(res_tmle["influence_function"]))) < 1e-13
        assert (
            abs(res_aipw["se"] - float(np.std(res_aipw["influence_function"], ddof=1) / np.sqrt(n)))
            < 1e-14
        )
        assert (
            abs(res_tmle["se"] - float(np.std(res_tmle["influence_function"], ddof=1) / np.sqrt(n)))
            < 1e-14
        )
        # Semiparametric efficiency: AIPW & TMLE SE strictly beats IPW SE
        assert res_aipw["se"] < res_ipw["se"]
        assert res_tmle["se"] < res_ipw["se"]
