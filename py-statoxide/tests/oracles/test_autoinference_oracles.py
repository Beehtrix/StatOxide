"""Independent mature-ecosystem oracle parity test suite for `so-infer` (AutoInference).

Cross-validates StatOxide's composable first-order inference (`statoxide.infer`) live against:
  - Live R (`stats::lm`, `sandwich::vcovHC(type="HC0")`,
    `sandwich::vcovCL(type="HC0", cadjust=FALSE, fix=FALSE)`,
    `sandwich::estfun`, `sandwich::bread`, `lmtest::coeftest` with normal reference)
  - Live `statsmodels` (`OLS.fit(cov_type="HC0")`, `cov_type="cluster"` with
    `use_correction=False`, and `WLS` central case-weight numerical derivatives)
  - `scipy.stats.norm` and exact `fractions.Fraction` arithmetic

All cluster references explicitly disable finite-sample adjustments (`cadjust=FALSE`,
`fix=FALSE`, `use_correction=False`) and use the two-sided normal reference law to match
`so-infer`'s documented raw HC0 and uncorrected one-way CR0 contract.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import statsmodels.api as sm
from scipy import stats as sp_stats

import statoxide as so

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None


def _r_has_package(pkg: str) -> bool:
    if not HAS_RSCRIPT:
        return False
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-e", f'cat(requireNamespace("{pkg}", quietly=TRUE))'],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "TRUE"


HAS_R_SANDWICH = _r_has_package("sandwich")
HAS_R_LMTEST = _r_has_package("lmtest")

requires_r_sandwich = pytest.mark.skipif(
    not (HAS_RSCRIPT and HAS_R_SANDWICH and HAS_R_LMTEST),
    reason="Rscript with sandwich and lmtest packages required",
)


def _run_r_json(r_body: str) -> dict[str, Any]:
    """Run an R script that builds a named list `result` and prints it as JSON."""
    wrapper = f"""
options(digits = 17, scipen = 999)
fmt_num <- function(x) {{
  if (is.na(x) || is.nan(x)) return("null")
  if (is.infinite(x)) return(if (x > 0) '"Inf"' else '"-Inf"')
  sprintf("%.17g", x)
}}
to_json_val <- function(x) {{
  if (is.null(x)) return("null")
  if (is.logical(x) && length(x) == 1L) return(if (x) "true" else "false")
  if (is.character(x) && length(x) == 1L) {{
    esc <- gsub("\\\\\\\\", "\\\\\\\\\\\\\\\\", x)
    esc <- gsub('"', '\\\\"', esc)
    return(paste0('"', esc, '"'))
  }}
  if (is.matrix(x)) {{
    rows <- apply(x, 1, function(r) paste0("[", paste(vapply(as.numeric(r), fmt_num, character(1)), collapse = ","), "]"))
    return(paste0("[", paste(rows, collapse = ","), "]"))
  }}
  if (is.numeric(x) && length(x) == 1L) return(fmt_num(x))
  if (is.numeric(x)) {{
    return(paste0("[", paste(vapply(as.numeric(x), fmt_num, character(1)), collapse = ","), "]"))
  }}
  if (is.list(x)) {{
    nms <- names(x)
    if (!is.null(nms) && all(nzchar(nms))) {{
      parts <- vapply(seq_along(x), function(i) {{
        paste0('"', nms[i], '":', to_json_val(x[[i]]))
      }}, character(1))
      return(paste0("{{", paste(parts, collapse = ","), "}}"))
    }}
    parts <- vapply(x, to_json_val, character(1))
    return(paste0("[", paste(parts, collapse = ","), "]"))
  }}
  stop("unsupported type in JSON encoder")
}}
{r_body}
cat(to_json_val(result), "\\n")
"""
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-e", wrapper],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _eight_row_dict() -> dict[str, np.ndarray]:
    t = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    y7 = np.array([4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0])
    late = np.array([2.0, 4.0, 6.0, 5.0, 4.0, 9.0, 4.0, 6.0])
    return {
        "id": np.array([41, 9, 70, 18, 23, 88, 4, 55], dtype=np.int64),
        "site": np.array([8, 8, 2, 2, 7, 7, 3, 3], dtype=np.int64),
        "t": t,
        "y7": y7,
        "late": late,
        "y30": y7 + late,
        "control": t == 0.0,
        "treated": t == 1.0,
    }


def _infer_var(est: so.infer.Estimate, vcov: str) -> float:
    res = est.infer(vcov)
    assert res.status == "ok"
    assert res.std_error is not None
    return res.std_error**2


def _cov_polar(a: so.infer.Estimate, b: so.infer.Estimate, vcov: str) -> float:
    return 0.5 * (_infer_var(a + b, vcov) - _infer_var(a, vcov) - _infer_var(b, vcov))


@requires_r_sandwich
def test_oracle_eight_row_shared_sample_vs_r_sandwich_and_statsmodels() -> None:
    """Eight-row shared-sample fixture vs live R (lm + sandwich + lmtest) and statsmodels."""
    df = _eight_row_dict()
    s = so.infer.sample(df, unit="id", cluster="site")
    a = s.ols("y7 ~ t", term="t")
    b = s.ols("y30 ~ t", term="t")
    m = s.mean("late", where="control")
    m_trt = s.mean("late", where="treated")
    delta = b - a
    lift = delta / m
    direct_late = s.ols("late ~ t", term="t")

    r_ref = _run_r_json(r"""
library(sandwich)
library(lmtest)

t <- c(0, 1, 0, 1, 0, 1, 0, 1)
y7 <- c(4, 5, 8, 9, 6, 10, 10, 12)
late <- c(2, 4, 6, 5, 4, 9, 4, 6)
df <- data.frame(
  id = c(41L, 9L, 70L, 18L, 23L, 88L, 4L, 55L),
  site = c(8L, 8L, 2L, 2L, 7L, 7L, 3L, 3L),
  t = t, y7 = y7, late = late, y30 = y7 + late,
  control = (t == 0), treated = (t == 1)
)

fit_a <- lm(y7 ~ t, data = df)
fit_b <- lm(y30 ~ t, data = df)
fit_late <- lm(late ~ t, data = df)
fit_m <- lm(late ~ 1, data = df[df$control, ])
fit_m_trt <- lm(late ~ 1, data = df[df$treated, ])

# Exact signed influence vectors directly from sandwich::estfun and sandwich::bread
infl_col <- function(fit, col_idx, idx_all, n_root) {
  psi <- (estfun(fit) %*% bread(fit))[, col_idx] / nobs(fit)
  out <- numeric(n_root)
  out[idx_all] <- psi
  out
}

psi_a <- infl_col(fit_a, 2L, seq_len(8L), 8L)
psi_b <- infl_col(fit_b, 2L, seq_len(8L), 8L)
psi_m <- infl_col(fit_m, 1L, which(df$control), 8L)
psi_m_trt <- infl_col(fit_m_trt, 1L, which(df$treated), 8L)
Psi <- cbind(psi_a, psi_b, psi_m)

V_hc0 <- crossprod(Psi)
G_sum <- rowsum(Psi, group = df$site, reorder = FALSE)
V_cr0 <- crossprod(G_sum)

a_hat <- unname(coef(fit_a)["t"])
b_hat <- unname(coef(fit_b)["t"])
m_hat <- unname(coef(fit_m)[1L])
lift_hat <- (b_hat - a_hat) / m_hat
grad_lift <- c(-1 / m_hat, 1 / m_hat, -(b_hat - a_hat) / (m_hat^2))
lift_var_hc0 <- as.numeric(t(grad_lift) %*% V_hc0 %*% grad_lift)
lift_var_cr0 <- as.numeric(t(grad_lift) %*% V_cr0 %*% grad_lift)

# Verify single-model sandwich::vcovHC / vcovCL + lmtest::coeftest (normal df=Inf)
vc_a_hc0 <- vcovHC(fit_a, type = "HC0")
vc_a_cr0 <- vcovCL(fit_a, cluster = df$site, type = "HC0", cadjust = FALSE, fix = FALSE)
ct_a_cr0 <- coeftest(fit_a, vcov. = vc_a_cr0, df = Inf)
vc_late_hc0 <- vcovHC(fit_late, type = "HC0")
vc_late_cr0 <- vcovCL(fit_late, cluster = df$site, type = "HC0", cadjust = FALSE, fix = FALSE)

# Disjoint subgroup covariance (control vs treated sharing clusters)
disjoint_hc0 <- sum(psi_m * psi_m_trt)
disjoint_cr0 <- sum(rowsum(psi_m, df$site, reorder = FALSE) * rowsum(psi_m_trt, df$site, reorder = FALSE))

result <- list(
  r_version = paste(R.version$major, R.version$minor, sep = "."),
  sandwich_version = as.character(packageVersion("sandwich")),
  lmtest_version = as.character(packageVersion("lmtest")),
  a = a_hat, b = b_hat, m = m_hat, lift = lift_hat,
  V_hc0 = V_hc0, V_cr0 = V_cr0,
  lift_var_hc0 = lift_var_hc0, lift_var_cr0 = lift_var_cr0,
  a_vcov_hc0 = unname(vc_a_hc0["t", "t"]),
  a_vcov_cr0 = unname(vc_a_cr0["t", "t"]),
  a_z_cr0 = unname(ct_a_cr0["t", "z value"]),
  a_p_cr0 = unname(ct_a_cr0["t", "Pr(>|z|)"]),
  late_vcov_hc0 = unname(vc_late_hc0["t", "t"]),
  late_vcov_cr0 = unname(vc_late_cr0["t", "t"]),
  disjoint_hc0 = disjoint_hc0,
  disjoint_cr0 = disjoint_cr0
)
""")

    # Statsmodels independent single-model checks (raw HC0 & uncorrected one-way CR0)
    X_sm = sm.add_constant(df["t"])
    sm_a_hc0 = sm.OLS(df["y7"], X_sm).fit(cov_type="HC0")
    sm_a_cr0 = sm.OLS(df["y7"], X_sm).fit(
        cov_type="cluster", cov_kwds={"groups": df["site"], "use_correction": False}
    )
    sm_b_hc0 = sm.OLS(df["y30"], X_sm).fit(cov_type="HC0")
    sm_late_hc0 = sm.OLS(df["late"], X_sm).fit(cov_type="HC0")
    sm_late_cr0 = sm.OLS(df["late"], X_sm).fit(
        cov_type="cluster", cov_kwds={"groups": df["site"], "use_correction": False}
    )

    assert abs(a.value - r_ref["a"]) < 1e-12
    assert abs(b.value - r_ref["b"]) < 1e-12
    assert abs(m.value - r_ref["m"]) < 1e-12
    assert abs(lift.value - r_ref["lift"]) < 1e-12
    assert abs(a.value - float(sm_a_hc0.params[1])) < 1e-12
    assert abs(b.value - float(sm_b_hc0.params[1])) < 1e-12

    # Full 3x3 joint HC0 & CR0 covariance matrices vs live R sandwich
    leaves = [a, b, m]
    for vcov_name, r_mat in (("hc0", r_ref["V_hc0"]), ("cr0", r_ref["V_cr0"])):
        for i in range(3):
            for j in range(3):
                got = (
                    _infer_var(leaves[i], vcov_name)
                    if i == j
                    else _cov_polar(leaves[i], leaves[j], vcov_name)
                )
                assert abs(got - r_mat[i][j]) < 1e-12, f"{vcov_name}[{i},{j}]: {got} vs {r_mat[i][j]}"

    # Single-model HC0 / CR0 / z / p vs R sandwich + lmtest + statsmodels
    inf_a_hc0 = a.infer("hc0")
    inf_a_cr0 = a.infer("cr0")
    assert inf_a_hc0.std_error is not None and inf_a_cr0.std_error is not None
    assert abs(inf_a_hc0.std_error**2 - r_ref["a_vcov_hc0"]) < 1e-12
    assert abs(inf_a_hc0.std_error**2 - float(sm_a_hc0.cov_params()[1, 1])) < 1e-12
    assert abs(inf_a_cr0.std_error**2 - r_ref["a_vcov_cr0"]) < 1e-12
    assert abs(inf_a_cr0.std_error**2 - float(sm_a_cr0.cov_params()[1, 1])) < 1e-12
    assert inf_a_cr0.statistic is not None and abs(inf_a_cr0.statistic - r_ref["a_z_cr0"]) < 1e-12
    assert inf_a_cr0.p_value is not None and abs(inf_a_cr0.p_value - r_ref["a_p_cr0"]) < 1e-12

    # Direct contrast `b - a` matches direct fit `late ~ t` in StatOxide, R, and statsmodels
    for vcov_name, r_v, sm_v in (
        ("hc0", r_ref["late_vcov_hc0"], float(sm_late_hc0.cov_params()[1, 1])),
        ("cr0", r_ref["late_vcov_cr0"], float(sm_late_cr0.cov_params()[1, 1])),
    ):
        assert abs(_infer_var(delta, vcov_name) - r_v) < 1e-12
        assert abs(_infer_var(delta, vcov_name) - sm_v) < 1e-12
        assert abs(_infer_var(direct_late, vcov_name) - r_v) < 1e-12

    # Nonlinear lift = (b - a) / m: SE, z, p, CI against live R sandwich + scipy.stats.norm
    z_crit = float(sp_stats.norm.isf(0.025))
    for vcov_name, ref_var in (("hc0", r_ref["lift_var_hc0"]), ("cr0", r_ref["lift_var_cr0"])):
        inf = lift.infer(vcov_name, alpha=0.05, null=0.0)
        assert inf.status == "ok"
        assert inf.std_error is not None and inf.conf_int is not None
        assert inf.statistic is not None and inf.p_value is not None
        ref_se = math.sqrt(ref_var)
        ref_z = r_ref["lift"] / ref_se
        ref_p = float(2.0 * sp_stats.norm.sf(abs(ref_z)))
        assert abs(inf.std_error - ref_se) < 1e-12
        assert abs(inf.statistic - ref_z) < 1e-12
        assert abs(inf.p_value - ref_p) < 1e-12
        assert abs(inf.conf_int.lower - (r_ref["lift"] - z_crit * ref_se)) < 1e-12
        assert abs(inf.conf_int.upper - (r_ref["lift"] + z_crit * ref_se)) < 1e-12

    # Disjoint subgroups sharing clusters: HC0 cov = 0, CR0 cov = 1/8
    assert abs(_cov_polar(m, m_trt, "hc0") - r_ref["disjoint_hc0"]) < 1e-12
    assert abs(_cov_polar(m, m_trt, "cr0") - r_ref["disjoint_cr0"]) < 1e-12


@requires_r_sandwich
def test_oracle_shuffled_partial_overlap_different_design_vs_r_sandwich_and_statsmodels() -> None:
    """Shuffled partial-overlap different-design contrast vs live R stacked sandwich & statsmodels."""
    df = _eight_row_dict()
    s = so.infer.sample(df, unit="id", cluster="site")

    u = s.select(df["id"][:6]).ols("y7 ~ t", term="t")

    perm7 = [7, 2, 0, 5, 6, 3, 4]
    keep = [True, True, False, True, True, True, True]
    s_b = s.select(df["id"][perm7]).filter(keep)
    v = s_b.ols("y30 ~ t + y7", term="t")
    diff = v - u

    r_ref = _run_r_json(r"""
library(sandwich)

t <- c(0, 1, 0, 1, 0, 1, 0, 1)
y7 <- c(4, 5, 8, 9, 6, 10, 10, 12)
late <- c(2, 4, 6, 5, 4, 9, 4, 6)
df <- data.frame(
  id = c(41L, 9L, 70L, 18L, 23L, 88L, 4L, 55L),
  site = c(8L, 8L, 2L, 2L, 7L, 7L, 3L, 3L),
  t = t, y7 = y7, y30 = y7 + late
)

df_a <- df[1:6, ]
perm7 <- c(8L, 3L, 1L, 6L, 7L, 4L, 5L)
keep <- c(TRUE, TRUE, FALSE, TRUE, TRUE, TRUE, TRUE)
df_b <- df[perm7[keep], ]

fit_u <- lm(y7 ~ t, data = df_a)
fit_v <- lm(y30 ~ t + y7, data = df_b)

psi_u_sub <- (estfun(fit_u) %*% bread(fit_u))[, "t"] / nobs(fit_u)
psi_v_sub <- (estfun(fit_v) %*% bread(fit_v))[, "t"] / nobs(fit_v)

# Align by explicit unit IDs onto the 8-row root sample
psi_u <- numeric(8L)
psi_v <- numeric(8L)
psi_u[match(df_a$id, df$id)] <- psi_u_sub
psi_v[match(df_b$id, df$id)] <- psi_v_sub
psi_diff <- psi_v - psi_u

cr0_var <- function(psi) sum(rowsum(psi, df$site, reorder = FALSE)^2)

result <- list(
  u = unname(coef(fit_u)["t"]),
  v = unname(coef(fit_v)["t"]),
  diff = unname(coef(fit_v)["t"] - coef(fit_u)["t"]),
  u_hc0 = unname(vcovHC(fit_u, type = "HC0")["t", "t"]),
  u_cr0 = unname(vcovCL(fit_u, cluster = df_a$site, type = "HC0", cadjust = FALSE, fix = FALSE)["t", "t"]),
  v_hc0 = unname(vcovHC(fit_v, type = "HC0")["t", "t"]),
  v_cr0 = unname(vcovCL(fit_v, cluster = df_b$site, type = "HC0", cadjust = FALSE, fix = FALSE)["t", "t"]),
  diff_hc0 = sum(psi_diff^2),
  diff_cr0 = cr0_var(psi_diff)
)
""")

    # Independent statsmodels single-model check on subset B
    kept_idx = [i for i, k in zip(perm7, keep, strict=True) if k]
    X_b = np.column_stack([np.ones(len(kept_idx)), df["t"][kept_idx], df["y7"][kept_idx]])
    sm_v_hc0 = sm.OLS(df["y30"][kept_idx], X_b).fit(cov_type="HC0")
    sm_v_cr0 = sm.OLS(df["y30"][kept_idx], X_b).fit(
        cov_type="cluster", cov_kwds={"groups": df["site"][kept_idx], "use_correction": False}
    )

    assert abs(u.value - r_ref["u"]) < 1e-12
    assert abs(v.value - r_ref["v"]) < 1e-12
    assert abs(v.value - float(sm_v_hc0.params[1])) < 1e-12
    assert abs(diff.value - r_ref["diff"]) < 1e-12

    assert abs(_infer_var(u, "hc0") - r_ref["u_hc0"]) < 1e-12
    assert abs(_infer_var(u, "cr0") - r_ref["u_cr0"]) < 1e-12
    assert abs(_infer_var(v, "hc0") - r_ref["v_hc0"]) < 1e-12
    assert abs(_infer_var(v, "hc0") - float(sm_v_hc0.cov_params()[1, 1])) < 1e-12
    assert abs(_infer_var(v, "cr0") - r_ref["v_cr0"]) < 1e-12
    assert abs(_infer_var(v, "cr0") - float(sm_v_cr0.cov_params()[1, 1])) < 1e-12
    assert abs(_infer_var(diff, "hc0") - r_ref["diff_hc0"]) < 1e-12
    assert abs(_infer_var(diff, "cr0") - r_ref["diff_cr0"]) < 1e-12


def test_oracle_statsmodels_wls_case_weight_derivatives_and_sign_flip_negative() -> None:
    """Central case-weight perturbations (eps=1e-5) via statsmodels.WLS + sign-flip negative."""
    df = _eight_row_dict()
    s = so.infer.sample(df, unit="id", cluster="site")
    eps = 1e-5

    def eval_eight_row(w: np.ndarray) -> dict[str, float]:
        X = sm.add_constant(df["t"])
        a_val = float(sm.WLS(df["y7"], X, weights=w).fit().params[1])
        b_val = float(sm.WLS(df["y30"], X, weights=w).fit().params[1])
        ctrl = df["control"]
        m_val = float(np.sum(w[ctrl] * df["late"][ctrl]) / np.sum(w[ctrl]))
        return {
            "a": a_val,
            "b": b_val,
            "m": m_val,
            "delta": b_val - a_val,
            "lift": (b_val - a_val) / m_val,
        }

    keys = ("a", "b", "m", "delta", "lift")
    fd = {k: np.zeros(8) for k in keys}
    for i in range(8):
        wp = np.ones(8)
        wm = np.ones(8)
        wp[i] += eps
        wm[i] -= eps
        rp = eval_eight_row(wp)
        rm = eval_eight_row(wm)
        for k in keys:
            fd[k][i] = (rp[k] - rm[k]) / (2.0 * eps)

    a = s.ols("y7 ~ t", term="t")
    b = s.ols("y30 ~ t", term="t")
    m = s.mean("late", where="control")
    ests = {"a": a, "b": b, "m": m, "delta": b - a, "lift": (b - a) / m}

    site = df["site"]
    uniq_sites = np.unique(site)
    for k in keys:
        hc0_fd = float(np.sum(fd[k] ** 2))
        cr0_fd = float(sum(float(np.sum(fd[k][site == g])) ** 2 for g in uniq_sites))
        assert abs(_infer_var(ests[k], "hc0") - hc0_fd) < 1e-7
        assert abs(_infer_var(ests[k], "cr0") - cr0_fd) < 1e-7

    # Shuffled partial-overlap different-design WLS perturbation
    perm7 = [7, 2, 0, 5, 6, 3, 4]
    keep = [True, True, False, True, True, True, True]
    kept_b = [i for i, k_flag in zip(perm7, keep, strict=True) if k_flag]
    kept_a = list(range(6))

    def eval_overlap(w: np.ndarray) -> float:
        Xa = sm.add_constant(df["t"][kept_a])
        Xb = np.column_stack([np.ones(len(kept_b)), df["t"][kept_b], df["y7"][kept_b]])
        u_val = float(sm.WLS(df["y7"][kept_a], Xa, weights=w[kept_a]).fit().params[1])
        v_val = float(sm.WLS(df["y30"][kept_b], Xb, weights=w[kept_b]).fit().params[1])
        return v_val - u_val

    fd_ov = np.zeros(8)
    for i in range(8):
        wp = np.ones(8)
        wm = np.ones(8)
        wp[i] += eps
        wm[i] -= eps
        fd_ov[i] = (eval_overlap(wp) - eval_overlap(wm)) / (2.0 * eps)

    u = s.select(df["id"][:6]).ols("y7 ~ t", term="t")
    v = s.select(df["id"][perm7]).filter(keep).ols("y30 ~ t + y7", term="t")
    diff = v - u
    assert abs(_infer_var(diff, "hc0") - float(np.sum(fd_ov**2))) < 1e-7
    assert (
        abs(_infer_var(diff, "cr0") - float(sum(float(np.sum(fd_ov[site == g])) ** 2 for g in uniq_sites)))
        < 1e-7
    )

    # Negative check: deliberately flipping the sign of `a`'s contributions MUST fail joint contrast!
    bad_a = s.from_contributions(a.value, -fd["a"], label="flipped_a")
    bad_delta_hc0 = _infer_var(b - bad_a, "hc0")
    true_delta_hc0 = float(np.sum(fd["delta"] ** 2))
    assert abs(bad_delta_hc0 - true_delta_hc0) > 1.0


@requires_r_sandwich
def test_oracle_ten_thousand_row_demo_vs_statsmodels_and_r_sandwich() -> None:
    """10,000-row NumPy 2.5.5 demo vs tabulated reference, statsmodels, and live R sandwich."""
    rng = np.random.default_rng(42)
    n = 10_000
    t = rng.permutation(np.repeat([0.0, 1.0], n // 2))
    y7 = rng.lognormal(3, 0.8, n) + t
    y30 = y7 + rng.lognormal(2, 0.6, n) + 0.5 * t
    late = y30 - y7
    control = t == 0.0

    df = {
        "id": np.arange(n, dtype=np.int64),
        "t": t,
        "y7": y7,
        "y30": y30,
        "late": late,
        "control": control,
    }
    s = so.infer.sample(df, unit="id")
    a = s.ols("y7 ~ t", term="t")
    b = s.ols("y30 ~ t", term="t")
    m = s.mean("late", where="control")
    delta = b - a
    lift = delta / m

    inf_a = a.infer("hc0")
    inf_b = b.infer("hc0")
    inf_delta = delta.infer("hc0")
    inf_m = m.infer("hc0")
    inf_lift = lift.infer("hc0")
    assert (
        inf_a.std_error is not None
        and inf_b.std_error is not None
        and inf_delta.std_error is not None
        and inf_lift.std_error is not None
    )

    # 1. Exact frozen reference numbers from autoinference-plan.md (NumPy 2.5.5)
    assert abs(a.value - 0.82184611391254) < 1e-10
    assert abs(b.value - 1.44514416855496) < 1e-10
    assert abs(delta.value - 0.62329805464242) < 1e-10
    assert abs(inf_delta.std_error - 0.11843328239848) < 1e-10
    naive_indep_se = math.hypot(inf_a.std_error, inf_b.std_error)
    assert abs(naive_indep_se - 0.76051940547895) < 1e-10
    assert abs(inf_m.estimate - 8.99817853185798) < 1e-10
    assert abs(inf_lift.estimate - 0.06926935850802) < 1e-10
    assert abs(inf_lift.std_error - 0.01361312252075) < 1e-10

    # 2. Independent statsmodels cross-check (direct fit of `late` on two group indicators)
    X_ind = np.column_stack([(t == 0.0).astype(float), (t == 1.0).astype(float)])
    sm_late = sm.OLS(late, X_ind).fit(cov_type="HC0")
    mu0, mu1 = float(sm_late.params[0]), float(sm_late.params[1])
    V_late = sm_late.cov_params()
    sm_lift = (mu1 - mu0) / mu0
    grad = np.array([-mu1 / (mu0**2), 1.0 / mu0])
    sm_lift_se = math.sqrt(float(grad @ V_late @ grad))
    sm_delta_se = math.sqrt(float(np.array([-1.0, 1.0]) @ V_late @ np.array([-1.0, 1.0])))

    assert abs(inf_delta.std_error - sm_delta_se) <= 1e-10 * sm_delta_se
    assert abs(inf_lift.estimate - sm_lift) <= 1e-10 * abs(sm_lift)
    assert abs(inf_lift.std_error - sm_lift_se) <= 1e-10 * sm_lift_se

    # 3. Independent live R `lm` + `sandwich::vcovHC(type="HC0")` on the exact same 10k sample
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        csv_path = tmp.name
    try:
        pd.DataFrame({"t": t, "y7": y7, "y30": y30, "late": late}).to_csv(csv_path, index=False)
        r_ref = _run_r_json(f"""
library(sandwich)
df <- read.csv("{csv_path}")
fit_a <- lm(y7 ~ t, data = df)
fit_b <- lm(y30 ~ t, data = df)
fit_late_ind <- lm(late ~ 0 + I(as.numeric(t == 0)) + I(as.numeric(t == 1)), data = df)
V_ind <- vcovHC(fit_late_ind, type = "HC0")
mu0 <- unname(coef(fit_late_ind)[1L])
mu1 <- unname(coef(fit_late_ind)[2L])
grad_lift <- c(-mu1 / (mu0^2), 1 / mu0)
result <- list(
  a = unname(coef(fit_a)["t"]),
  b = unname(coef(fit_b)["t"]),
  delta_se = sqrt(as.numeric(t(c(-1, 1)) %*% V_ind %*% c(-1, 1))),
  lift = (mu1 - mu0) / mu0,
  lift_se = sqrt(as.numeric(t(grad_lift) %*% V_ind %*% grad_lift))
)
""")
    finally:
        if os.path.exists(csv_path):
            os.unlink(csv_path)

    assert abs(a.value - r_ref["a"]) <= 1e-10 * abs(r_ref["a"])
    assert abs(b.value - r_ref["b"]) <= 1e-10 * abs(r_ref["b"])
    assert abs(inf_delta.std_error - r_ref["delta_se"]) <= 1e-10 * r_ref["delta_se"]
    assert abs(inf_lift.estimate - r_ref["lift"]) <= 1e-10 * abs(r_ref["lift"])
    assert abs(inf_lift.std_error - r_ref["lift_se"]) <= 1e-10 * r_ref["lift_se"]


@requires_r_sandwich
def test_oracle_general_multicovariate_unbalanced_clusters_vs_r_sandwich_and_statsmodels() -> None:
    """General p=5, n=600, G=30 unbalanced-cluster nonlinear contrast vs R sandwich & statsmodels."""
    rng = np.random.default_rng(2026)
    n = 600
    g_sizes = np.array([10 + (i % 5) * 5 for i in range(30)], dtype=np.int64)
    assert int(np.sum(g_sizes)) == n
    cluster = np.repeat(np.arange(100, 130, dtype=np.int64), g_sizes)
    rng.shuffle(cluster)
    ids = np.arange(1000, 1000 + n, dtype=np.int64)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    t = (rng.uniform(size=n) < 0.45).astype(float)
    cl_eff = (cluster - 115) * 0.08
    y1 = 3.0 + 1.4 * t + 0.7 * x1 - 0.5 * x2 + 0.3 * x3 + cl_eff + rng.normal(scale=0.8, size=n)
    y2 = y1 + 2.5 + 0.8 * t - 0.2 * x1 + 0.4 * x3 + 0.5 * cl_eff + rng.normal(scale=0.6, size=n)
    base = 5.0 + 0.4 * x2 + 0.3 * cl_eff + rng.normal(scale=0.5, size=n)
    ctrl = t == 0.0

    df = {
        "id": ids,
        "cluster": cluster,
        "t": t,
        "x1": x1,
        "x2": x2,
        "x3": x3,
        "y1": y1,
        "y2": y2,
        "base": base,
        "ctrl": ctrl,
    }
    s = so.infer.sample(df, unit="id", cluster="cluster")
    e1 = s.ols("y1 ~ t + x1 + x2 + x3", term="t")
    e2 = s.ols("y2 ~ t + x1 + x2 + x3", term="t")
    m0 = s.mean("base", where="ctrl")
    expr = (e2 - e1) / m0

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        csv_path = tmp.name
    try:
        pd.DataFrame(df).to_csv(csv_path, index=False)
        r_ref = _run_r_json(f"""
library(sandwich)
df <- read.csv("{csv_path}")
df$ctrl <- as.logical(df$ctrl)
f1 <- lm(y1 ~ t + x1 + x2 + x3, data = df)
f2 <- lm(y2 ~ t + x1 + x2 + x3, data = df)
fm <- lm(base ~ 1, data = df[df$ctrl, ])

psi1 <- (estfun(f1) %*% bread(f1))[, "t"] / nobs(f1)
psi2 <- (estfun(f2) %*% bread(f2))[, "t"] / nobs(f2)
psim <- numeric(nrow(df))
psim[df$ctrl] <- (estfun(fm) %*% bread(fm))[, 1L] / nobs(fm)

b1 <- unname(coef(f1)["t"])
b2 <- unname(coef(f2)["t"])
bm <- unname(coef(fm)[1L])
est <- (b2 - b1) / bm
psi_expr <- (psi2 - psi1) / bm - ((b2 - b1) / (bm^2)) * psim

se_hc0 <- sqrt(sum(psi_expr^2))
se_cr0 <- sqrt(sum(rowsum(psi_expr, df$cluster, reorder = FALSE)^2))
h0 <- 0.1
alpha <- 0.01
zc <- qnorm(1 - alpha / 2)
z_hc0 <- (est - h0) / se_hc0
z_cr0 <- (est - h0) / se_cr0

result <- list(
  e1 = b1, e2 = b2, m0 = bm, est = est,
  e1_se_cr0 = sqrt(unname(vcovCL(f1, cluster = df$cluster, type = "HC0", cadjust = FALSE, fix = FALSE)["t", "t"])),
  se_hc0 = se_hc0, se_cr0 = se_cr0,
  z_hc0 = z_hc0, z_cr0 = z_cr0,
  p_hc0 = 2 * pnorm(-abs(z_hc0)), p_cr0 = 2 * pnorm(-abs(z_cr0)),
  log_p_cr0 = log(2) + pnorm(-abs(z_cr0), log.p = TRUE),
  ci_cr0_lo = est - zc * se_cr0, ci_cr0_hi = est + zc * se_cr0
)
""")
    finally:
        if os.path.exists(csv_path):
            os.unlink(csv_path)

    # Independent statsmodels single-model cluster SE check on e1
    X_sm = np.column_stack([np.ones(n), t, x1, x2, x3])
    sm_e1_cr0 = sm.OLS(y1, X_sm).fit(
        cov_type="cluster", cov_kwds={"groups": cluster, "use_correction": False}
    )

    inf_e1_cr0 = e1.infer("cr0")
    assert inf_e1_cr0.std_error is not None
    assert abs(inf_e1_cr0.std_error - r_ref["e1_se_cr0"]) <= 1e-10 * r_ref["e1_se_cr0"]
    assert abs(inf_e1_cr0.std_error - float(sm_e1_cr0.bse[1])) <= 1e-10 * float(sm_e1_cr0.bse[1])

    inf_hc0 = expr.infer("hc0", alpha=0.01, null=0.1)
    inf_cr0 = expr.infer("cr0", alpha=0.01, null=0.1)
    assert inf_hc0.std_error is not None and inf_cr0.std_error is not None
    assert inf_hc0.statistic is not None and inf_cr0.statistic is not None
    assert inf_hc0.p_value is not None and inf_cr0.p_value is not None
    assert inf_cr0.log_p_value is not None and inf_cr0.conf_int is not None

    assert abs(inf_cr0.estimate - r_ref["est"]) <= 1e-10 * abs(r_ref["est"])
    assert abs(inf_hc0.std_error - r_ref["se_hc0"]) <= 1e-10 * r_ref["se_hc0"]
    assert abs(inf_cr0.std_error - r_ref["se_cr0"]) <= 1e-10 * r_ref["se_cr0"]
    assert abs(inf_hc0.statistic - r_ref["z_hc0"]) <= 1e-10 * abs(r_ref["z_hc0"])
    assert abs(inf_cr0.statistic - r_ref["z_cr0"]) <= 1e-10 * abs(r_ref["z_cr0"])
    assert abs(inf_hc0.p_value - r_ref["p_hc0"]) <= max(1e-12, 1e-10 * r_ref["p_hc0"])
    assert abs(inf_cr0.p_value - r_ref["p_cr0"]) <= max(1e-12, 1e-10 * r_ref["p_cr0"])
    assert abs(inf_cr0.log_p_value - r_ref["log_p_cr0"]) <= 1e-10 * abs(r_ref["log_p_cr0"])
    assert abs(inf_cr0.conf_int.lower - r_ref["ci_cr0_lo"]) <= 1e-10 * abs(r_ref["ci_cr0_lo"])
    assert abs(inf_cr0.conf_int.upper - r_ref["ci_cr0_hi"]) <= 1e-10 * abs(r_ref["ci_cr0_hi"])


@requires_r_sandwich
def test_oracle_information_preservation_identical_gram_different_hc0() -> None:
    """Identical augmented Gram matrices must yield distinct HC0 slope variances 0.08 vs 0.02."""
    x = np.array([-2.0, -1.0, 0.0, 0.0, 1.0, 2.0])
    y1 = np.array([-2.0, -1.0, 0.0, 0.0, 3.0, 6.0])
    y2 = np.array([-3.0, 0.0, 0.0, 0.0, 4.0, 5.0])
    X = np.column_stack([np.ones(6), x])

    # Confirm exact identical augmented Gram matrices [(1, x, y)'(1, x, y)]
    G1 = np.column_stack([X, y1]).T @ np.column_stack([X, y1])
    G2 = np.column_stack([X, y2]).T @ np.column_stack([X, y2])
    np.testing.assert_allclose(G1, G2, rtol=0.0, atol=1e-15)

    r_ref = _run_r_json(r"""
library(sandwich)
x <- c(-2, -1, 0, 0, 1, 2)
y1 <- c(-2, -1, 0, 0, 3, 6)
y2 <- c(-3, 0, 0, 0, 4, 5)
result <- list(
  v1 = unname(vcovHC(lm(y1 ~ x), type = "HC0")["x", "x"]),
  v2 = unname(vcovHC(lm(y2 ~ x), type = "HC0")["x", "x"])
)
""")
    sm1 = sm.OLS(y1, X).fit(cov_type="HC0")
    sm2 = sm.OLS(y2, X).fit(cov_type="HC0")

    s = so.infer.sample_from_ids([1, 2, 3, 4, 5, 6])
    v1 = _infer_var(s.ols_xy(X, y1, 1), "hc0")
    v2 = _infer_var(s.ols_xy(X, y2, 1), "hc0")

    assert abs(v1 - 0.08) < 1e-13
    assert abs(v2 - 0.02) < 1e-13
    assert abs(v1 - r_ref["v1"]) < 1e-13
    assert abs(v2 - r_ref["v2"]) < 1e-13
    assert abs(v1 - float(sm1.cov_params()[1, 1])) < 1e-13
    assert abs(v2 - float(sm2.cov_params()[1, 1])) < 1e-13


def test_oracle_identities_invariances_and_exact_two_part_center() -> None:
    """Verify exact identities, cluster relabeling invariance, singleton=HC0, and q=2^-53."""
    df = _eight_row_dict()
    s = so.infer.sample(df, unit="id", cluster="site")
    a = s.ols("y7 ~ t", term="t")

    # a - a -> Degenerate; a + a -> 2 * SE; -a -> flipped point, identical SE
    deg = (a - a).infer("hc0")
    assert deg.status == "degenerate" and deg.std_error == 0.0
    assert deg.conf_int is None and deg.statistic is None and deg.p_value is None

    se_a = a.infer("cr0").std_error
    se_2a = (a + a).infer("cr0").std_error
    inf_neg = (-a).infer("cr0")
    assert se_a is not None and se_2a is not None and inf_neg.std_error is not None
    assert abs(se_2a - 2.0 * se_a) < 1e-14
    assert abs(inf_neg.estimate + a.value) < 1e-15
    assert abs(inf_neg.std_error - se_a) < 1e-15

    # Singleton clusters reproduce HC0 exactly
    s_sing = so.infer.sample(
        {**df, "singleton_cl": np.arange(100, 108, dtype=np.int64)},
        unit="id",
        cluster="singleton_cl",
    )
    a_sing = s_sing.ols("y7 ~ t", term="t")
    assert abs(_infer_var(a_sing, "cr0") - _infer_var(a_sing, "hc0")) < 1e-15

    # Arbitrary bijection relabeling of clusters preserves CR0 identically
    relabel = {8: -999, 2: 500001, 7: 0, 3: 42}
    relabeled = np.array([relabel[int(c)] for c in df["site"]], dtype=np.int64)
    s_rel = so.infer.sample({**df, "site2": relabeled}, unit="id", cluster="site2")
    assert abs(_infer_var(s_rel.ols("y7 ~ t", term="t"), "cr0") - _infer_var(a, "cr0")) < 1e-15

    # Exact Fraction + scipy.stats.norm check on q = 2^-53 two-part center
    q = 2.0**-53
    ids = np.arange(128, dtype=np.int64)
    g = ids // 2
    x = np.tile([0.875, 1.125, 0.875, 1.125 + 4.0 * q], 32)
    s_q = so.infer.sample({"id": ids, "g": g, "x": x}, unit="id", cluster="g")
    mx = s_q.mean("x")
    out = mx.infer("cr0", alpha=0.05, null=1.0)
    assert out.status == "ok" and out.std_error is not None
    assert out.statistic is not None and out.p_value is not None

    exact_mean = Fraction(1, 1) + Fraction(1, 1 << 53)
    exact_se = Fraction(1, 8 * (1 << 53))
    exact_z = float((exact_mean - 1) / exact_se)
    exact_p = float(2.0 * sp_stats.norm.sf(abs(exact_z)))
    assert abs(out.std_error - float(exact_se)) < 1e-30
    assert abs(out.statistic - exact_z) < 1e-14
    assert abs(out.p_value - exact_p) <= 1e-14 * exact_p


@requires_r_sandwich
def test_oracle_missing_excluded_selection_across_containers_vs_r_sandwich() -> None:
    """Shuffled missing-excluded selection (review7 fixture) vs R sandwich across all containers."""
    raw = {
        "id": np.array([40, 10, 20, 30, 50, 60, 70, 80], dtype=np.int64),
        "g": np.array([9, 1, 1, 2, 2, 3, 3, 9], dtype=np.int64),
        "t": np.array([float("nan"), 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]),
        "y": np.array([99.0, 2.0, 1.0, 5.0, 10.0, 8.0, 10.0, float("nan")]),
        "keep": np.array([False, True, True, True, True, True, True, False]),
    }

    r_ref = _run_r_json(r"""
library(sandwich)
df <- data.frame(
  id = c(40L, 10L, 20L, 30L, 50L, 60L, 70L, 80L),
  g = c(9L, 1L, 1L, 2L, 2L, 3L, 3L, 9L),
  t = c(NA_real_, 0, 1, 0, 1, 0, 1, 1),
  y = c(99, 2, 1, 5, 10, 8, 10, NA_real_),
  keep = c(FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, FALSE)
)
sub <- df[df$keep, ]
fit <- lm(y ~ t, data = sub)
result <- list(
  slope = unname(coef(fit)["t"]),
  var_hc0 = unname(vcovHC(fit, type = "HC0")["t", "t"]),
  var_cr0 = unname(vcovCL(fit, cluster = sub$g, type = "HC0", cadjust = FALSE, fix = FALSE)["t", "t"])
)
""")

    assert abs(r_ref["slope"] - 2.0) < 1e-12
    assert abs(r_ref["var_hc0"] - 8.0) < 1e-12
    assert abs(r_ref["var_cr0"] - 2.0) < 1e-12

    for container in (raw, pd.DataFrame(raw), pa.table(raw), pl.DataFrame(raw)):
        s = so.infer.sample(container, unit="id", cluster="g")
        est = s.ols("y ~ t", term="t", where="keep")
        assert abs(est.value - r_ref["slope"]) < 1e-12
        assert abs(_infer_var(est, "hc0") - r_ref["var_hc0"]) < 1e-12
        assert abs(_infer_var(est, "cr0") - r_ref["var_cr0"]) < 1e-12


def _extract_signed_contributions_via_polarization(
    s_root: so.infer.Sample,
    est: so.infer.Estimate,
) -> np.ndarray:
    """Recover root-aligned unit signed contributions via HC0 polarization (black-box oracle)."""
    n_root = s_root.n_root
    out = np.empty(n_root, dtype=np.float64)
    v_est = _infer_var(est, "hc0")
    for u in range(n_root):
        basis = np.zeros(n_root, dtype=np.float64)
        basis[u] = 1.0
        probe = s_root.from_contributions(0.0, basis, label=f"e_{u}")
        out[u] = 0.5 * (_infer_var(est + probe, "hc0") - v_est - 1.0)
    return out


def _dyadic48_oracle_data() -> dict[str, Any]:
    """Closed-form 48-unit / 8-cluster exact-dyadic Logit fixture."""
    n = 48
    ids = np.array([100 + 7 * i for i in range(n)], dtype=np.int64)
    cluster = np.array([i // 6 for i in range(n)], dtype=np.int64)
    t = np.array([float((5 * i + (i // 6)) % 2) for i in range(n)], dtype=np.float64)
    x1 = np.array([(((7 * i + 3) % 11) - 5) / 4.0 for i in range(n)], dtype=np.float64)
    z = np.array([(((13 * i + 1) % 9) - 4) / 4.0 for i in range(n)], dtype=np.float64)
    innov = np.array([(((19 * i + 7) % 13) - 6) / 4.0 for i in range(n)], dtype=np.float64)
    y_bin = (-0.35 + 1.10 * t + 0.85 * x1 - 0.55 * z + innov > 0.0).astype(np.float64)
    noise2 = np.array([(((11 * i + 2) % 7) - 3) / 8.0 for i in range(n)], dtype=np.float64)
    y2 = 1.25 + 1.75 * y_bin - 0.50 * z + 0.25 * x1 + noise2

    fit_idx = [i for i in range(n) if i % 7 != 2]
    c_cf = [i for i in range(n) if i % 4 != 3]
    cf_idx = c_cf[1::2] + list(reversed(c_cf[0::2]))
    ols_idx = list(reversed([i for i in range(n) if i % 5 != 0]))
    return {
        "table": {
            "id": ids,
            "cluster": cluster,
            "t": t,
            "x1": x1,
            "z": z,
            "y_bin": y_bin,
            "y2": y2,
        },
        "fit_idx": fit_idx,
        "cf_idx": cf_idx,
        "ols_idx": ols_idx,
    }


@requires_r_sandwich
def test_oracle_phase2_multistage_ols_pipeline_vs_r_sandwich_and_statsmodels() -> None:
    """Multi-stage OLS (residual_mean + 3-branch lift) vs live R stacked bread & statsmodels WLS FD."""
    rng = np.random.default_rng(20261216)
    n_clusters = 30
    # Unbalanced cluster sizes summing to N = 240 (sizes 5..11)
    sizes = [5 + (c % 7) for c in range(n_clusters)]
    while sum(sizes) < 240:
        sizes[sum(sizes) % n_clusters] += 1
    while sum(sizes) > 240:
        sizes[sum(sizes) % n_clusters] -= 1
    n = sum(sizes)
    assert n == 240

    cluster = np.concatenate([np.full(sz, c, dtype=np.int64) for c, sz in enumerate(sizes)])
    ids = np.arange(1000, 1000 + 3 * n, 3, dtype=np.int64)
    u_x = rng.normal(size=n_clusters)[cluster]
    u_d = rng.normal(size=n_clusters)[cluster]
    u_y = rng.normal(size=n_clusters)[cluster]
    t = (rng.uniform(size=n) < 0.5).astype(np.float64)
    x1 = 0.6 * u_x + rng.normal(size=n)
    x2 = rng.normal(size=n)
    z = 0.5 * u_x + rng.normal(size=n)
    d = 2.4 + 0.9 * t + 1.1 * x1 - 0.7 * x2 + 0.8 * u_d + rng.normal(scale=0.9, size=n)
    y = 1.2 + 0.55 * d + 0.35 * z + 0.6 * u_y + rng.normal(scale=0.7, size=n)

    fit_idx = [i for i in range(n) if i % 5 != 4]  # 80% = 192
    res_idx = rng.permutation([i for i in range(n) if i % 3 != 0]).tolist()
    a_idx = rng.permutation([i for i in range(n) if i % 4 != 0]).tolist()
    b_idx = rng.permutation([i for i in range(n) if i % 4 != 1]).tolist()
    m_idx = [i for i in range(n) if i % 2 == 0]

    raw = {"id": ids, "g": cluster, "t": t, "x1": x1, "x2": x2, "z": z, "d": d, "y": y}
    s = so.infer.sample(raw, unit="id", cluster="g")
    s_fit = s.select(ids[fit_idx])
    s_res = s.select(ids[res_idx])
    s_a = s.select(ids[a_idx])
    s_b = s.select(ids[b_idx])
    s_m = s.select(ids[m_idx])

    stage1 = s_fit.fit_ols("d ~ t + x1 + x2")
    q_res = s_res.residual_mean(stage1.predict_table(s_res), "d")
    p_a = stage1.predict_table(s_a)
    p_b = stage1.predict_table(s_b)
    p_m = stage1.predict_table(s_m)

    est_a = s_a.ols_columns([np.ones(len(a_idx)), p_a, z[a_idx]], y[a_idx], 1, label="a")
    est_b = s_b.ols_columns([np.ones(len(b_idx)), p_b, z[b_idx]], y[b_idx], 1, label="b")
    est_m = so.infer.mean_generated(p_m)
    est_lift = (est_b - est_a) / est_m

    # Oracle 1: Live R `stats::lm` + exact 12x12 stacked asymmetric M-estimation bread solve.
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
        csv_path = tf.name
        pd.DataFrame(raw).to_csv(tf, index=False)
    try:
        r_fit = ",".join(str(i + 1) for i in fit_idx)
        r_res = ",".join(str(i + 1) for i in res_idx)
        r_a = ",".join(str(i + 1) for i in a_idx)
        r_b = ",".join(str(i + 1) for i in b_idx)
        r_m = ",".join(str(i + 1) for i in m_idx)
        r_ref = _run_r_json(
            f"""
library(sandwich)
df <- read.csv("{csv_path}")
N <- nrow(df)
fit_idx <- c({r_fit})
res_idx <- c({r_res})
a_idx <- c({r_a})
b_idx <- c({r_b})
m_idx <- c({r_m})

fit1 <- lm(d ~ t + x1 + x2, data = df[fit_idx, ])
beta1 <- unname(coef(fit1))
X_all <- cbind(1, df$t, df$x1, df$x2)
p_all <- as.numeric(X_all %*% beta1)

q_hat <- mean(df$d[res_idx] - p_all[res_idx])
fit_a <- lm(y ~ p + z, data = data.frame(y = df$y[a_idx], p = p_all[a_idx], z = df$z[a_idx]))
fit_b <- lm(y ~ p + z, data = data.frame(y = df$y[b_idx], p = p_all[b_idx], z = df$z[b_idx]))
ga <- unname(coef(fit_a))
gb <- unname(coef(fit_b))
m_hat <- mean(p_all[m_idx])
lift_hat <- (gb[2] - ga[2]) / m_hat

# Assemble 12xN score matrix Psi and 12x12 block lower-triangular asymmetric bread B = -dPsi/dtheta
Psi <- matrix(0, nrow = 12L, ncol = N)
XF <- X_all[fit_idx, , drop = FALSE]
r1 <- df$d[fit_idx] - p_all[fit_idx]
Psi[1:4, fit_idx] <- t(XF * r1)
Psi[5, res_idx] <- df$d[res_idx] - p_all[res_idx] - q_hat

Wa <- cbind(1, p_all[a_idx], df$z[a_idx])
ea <- df$y[a_idx] - as.numeric(Wa %*% ga)
Psi[6:8, a_idx] <- t(Wa * ea)

Wb <- cbind(1, p_all[b_idx], df$z[b_idx])
eb <- df$y[b_idx] - as.numeric(Wb %*% gb)
Psi[9:11, b_idx] <- t(Wb * eb)

Psi[12, m_idx] <- p_all[m_idx] - m_hat

B <- matrix(0, nrow = 12L, ncol = 12L)
B[1:4, 1:4] <- crossprod(XF)
B[5, 1:4] <- colSums(X_all[res_idx, , drop = FALSE])
B[5, 5] <- length(res_idx)

e2 <- c(0, 1, 0)
Xa <- X_all[a_idx, , drop = FALSE]
B[6:8, 1:4] <- ga[2] * crossprod(Wa, Xa) - outer(e2, as.numeric(crossprod(ea, Xa)))
B[6:8, 6:8] <- crossprod(Wa)

Xb <- X_all[b_idx, , drop = FALSE]
B[9:11, 1:4] <- gb[2] * crossprod(Wb, Xb) - outer(e2, as.numeric(crossprod(eb, Xb)))
B[9:11, 9:11] <- crossprod(Wb)

B[12, 1:4] <- -colSums(X_all[m_idx, , drop = FALSE])
B[12, 12] <- length(m_idx)

C <- solve(B, Psi)
c_q <- C[5, ]
c_a <- C[7, ]
c_b <- C[10, ]
c_m <- C[12, ]
c_lift <- (c_b - c_a) / m_hat - ((gb[2] - ga[2]) / (m_hat^2)) * c_m

pack <- function(val, cc) {{
  se_hc0 <- sqrt(sum(cc^2))
  se_cr0 <- sqrt(sum(rowsum(cc, df$g, reorder = FALSE)^2))
  z_cr0 <- val / se_cr0
  log_p_cr0 <- log(2) + pnorm(abs(z_cr0), lower.tail = FALSE, log.p = TRUE)
  p_cr0 <- 2 * pnorm(abs(z_cr0), lower.tail = FALSE)
  z99 <- qnorm(0.995)
  list(
    point = val, se_hc0 = se_hc0, se_cr0 = se_cr0,
    z_cr0 = z_cr0, p_cr0 = p_cr0, log_p_cr0 = log_p_cr0,
    ci99_lo = val - z99 * se_cr0, ci99_hi = val + z99 * se_cr0
  )
}}

result <- list(
  q_res = pack(q_hat, c_q),
  a = pack(ga[2], c_a),
  b = pack(gb[2], c_b),
  m = pack(m_hat, c_m),
  lift = pack(lift_hat, c_lift)
)
"""
        )
    finally:
        os.unlink(csv_path)

    for key, est in (
        ("q_res", q_res),
        ("a", est_a),
        ("b", est_b),
        ("m", est_m),
        ("lift", est_lift),
    ):
        ref = r_ref[key]
        h = est.infer("hc0")
        c99 = est.infer("cr0", alpha=0.01)
        assert h.status == "ok" and c99.status == "ok", key
        assert h.std_error is not None and c99.std_error is not None
        assert c99.statistic is not None and c99.p_value is not None
        assert c99.log_p_value is not None and c99.conf_int is not None
        assert math.isclose(h.estimate, ref["point"], rel_tol=1e-10, abs_tol=1e-12), key
        assert math.isclose(h.std_error, ref["se_hc0"], rel_tol=1e-10, abs_tol=1e-12), key
        assert math.isclose(c99.std_error, ref["se_cr0"], rel_tol=1e-10, abs_tol=1e-12), key
        assert math.isclose(c99.statistic, ref["z_cr0"], rel_tol=1e-10, abs_tol=1e-12), key
        assert math.isclose(c99.p_value, ref["p_cr0"], rel_tol=1e-10, abs_tol=1e-12), key
        assert math.isclose(c99.log_p_value, ref["log_p_cr0"], rel_tol=1e-10, abs_tol=1e-12), key
        assert math.isclose(c99.conf_int.lower, ref["ci99_lo"], rel_tol=1e-10, abs_tol=1e-12), key
        assert math.isclose(c99.conf_int.upper, ref["ci99_hi"], rel_tol=1e-10, abs_tol=1e-12), key

    # Oracle 2: Independent `statsmodels.WLS` central finite-difference case-weight refits (2N=480).
    X_all = np.column_stack([np.ones(n), t, x1, x2])
    eps = 3e-5

    def _eval_pipeline_sm(weights: np.ndarray) -> tuple[float, float]:
        beta1 = sm.WLS(d[fit_idx], X_all[fit_idx], weights=weights[fit_idx]).fit().params
        p_all = X_all @ beta1
        q_val = float(np.average(d[res_idx] - p_all[res_idx], weights=weights[res_idx]))
        Wa = np.column_stack([np.ones(len(a_idx)), p_all[a_idx], z[a_idx]])
        Wb = np.column_stack([np.ones(len(b_idx)), p_all[b_idx], z[b_idx]])
        a_val = float(sm.WLS(y[a_idx], Wa, weights=weights[a_idx]).fit().params[1])
        b_val = float(sm.WLS(y[b_idx], Wb, weights=weights[b_idx]).fit().params[1])
        m_val = float(np.average(p_all[m_idx], weights=weights[m_idx]))
        return q_val, (b_val - a_val) / m_val

    c_fd_q = np.empty(n, dtype=np.float64)
    c_fd_lift = np.empty(n, dtype=np.float64)
    w_base = np.ones(n, dtype=np.float64)
    for u in range(n):
        w_base[u] = 1.0 + eps
        qp, lp = _eval_pipeline_sm(w_base)
        w_base[u] = 1.0 - eps
        qm, lm = _eval_pipeline_sm(w_base)
        w_base[u] = 1.0
        c_fd_q[u] = (qp - qm) / (2.0 * eps)
        c_fd_lift[u] = (lp - lm) / (2.0 * eps)

    c_so_q = _extract_signed_contributions_via_polarization(s, q_res)
    c_so_lift = _extract_signed_contributions_via_polarization(s, est_lift)
    assert float(np.max(np.abs(c_so_q - c_fd_q))) <= 1e-9
    assert float(np.max(np.abs(c_so_lift - c_fd_lift))) <= 1e-9

    for est, c_fd in ((q_res, c_fd_q), (est_lift, c_fd_lift)):
        fd_hc0 = float(np.sqrt(np.sum(c_fd**2)))
        fd_cr0 = float(np.sqrt(np.sum(np.bincount(cluster, weights=c_fd) ** 2)))
        assert math.isclose(est.infer("hc0").std_error or 0.0, fd_hc0, rel_tol=1e-9)
        assert math.isclose(est.infer("cr0").std_error or 0.0, fd_cr0, rel_tol=1e-9)


@requires_r_sandwich
def test_oracle_phase2_logit_counterfactual_and_stage2_ols_vs_r_glm_and_statsmodels() -> None:
    """Logit counterfactual ATE/RR & Stage-2 OLS vs live R glm/lm/sandwich & statsmodels GLM FD."""
    # Workload A: Deterministic Dyadic48 across all 4 tabular containers + statsmodels GLM FD.
    d48 = _dyadic48_oracle_data()

    # Workload B: Seeded N=200, G=25 unbalanced-cluster dataset.
    rng = np.random.default_rng(20260228)
    g25 = 25
    sizes = [6 + (c % 5) for c in range(g25)]
    while sum(sizes) < 200:
        sizes[sum(sizes) % g25] += 1
    while sum(sizes) > 200:
        sizes[sum(sizes) % g25] -= 1
    n200 = sum(sizes)
    assert n200 == 200
    cl200 = np.concatenate([np.full(sz, c, dtype=np.int64) for c, sz in enumerate(sizes)])
    ids200 = np.arange(500, 500 + 2 * n200, 2, dtype=np.int64)
    uc_x = rng.normal(size=g25)[cl200]
    uc_y = rng.normal(size=g25)[cl200]
    x1_200 = 0.6 * uc_x + rng.normal(scale=0.8, size=n200)
    z_200 = 0.5 * uc_x + rng.normal(scale=0.8, size=n200)
    t_200 = (0.4 * x1_200 + rng.normal(size=n200) > 0.0).astype(np.float64)
    p_true = 1.0 / (1.0 + np.exp(-(-0.4 + 1.15 * t_200 + 0.9 * x1_200 - 0.65 * z_200)))
    xi = math.sqrt(0.5) * uc_y + math.sqrt(0.5) * rng.normal(size=n200)
    yb_200 = (sp_stats.norm.cdf(xi) < p_true).astype(np.float64)
    y2_200 = 1.1 + 1.8 * yb_200 - 0.45 * z_200 + 0.5 * uc_y + rng.normal(scale=0.6, size=n200)
    d200 = {
        "table": {
            "id": ids200,
            "cluster": cl200,
            "t": t_200,
            "x1": x1_200,
            "z": z_200,
            "y_bin": yb_200,
            "y2": y2_200,
        },
        "fit_idx": [i for i in range(n200) if i % 6 != 5],
        "cf_idx": rng.permutation([i for i in range(n200) if i % 5 != 0]).tolist(),
        "ols_idx": rng.permutation([i for i in range(n200) if i % 5 != 1]).tolist(),
    }

    for label_w, ds in (("dyadic48", d48), ("n200_g25", d200)):
        raw = ds["table"]
        fit_idx = ds["fit_idx"]
        cf_idx = ds["cf_idx"]
        ols_idx = ds["ols_idx"]
        ids = raw["id"]

        # Oracle 1: Live R `stats::glm(..., family=binomial())` + `stats::lm` + `sandwich::vcovCL`.
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
            csv_path = tf.name
            pd.DataFrame(raw).to_csv(tf, index=False)
        try:
            r_fit = ",".join(str(i + 1) for i in fit_idx)
            r_cf = ",".join(str(i + 1) for i in cf_idx)
            r_ols = ",".join(str(i + 1) for i in ols_idx)
            r_ref = _run_r_json(
                f"""
library(sandwich)
df <- read.csv("{csv_path}")
N <- nrow(df)
fit_idx <- c({r_fit})
cf_idx <- c({r_cf})
ols_idx <- c({r_ols})

fit_g <- glm(
  y_bin ~ t + x1 + z,
  data = df[fit_idx, ],
  family = binomial(link = "logit"),
  control = glm.control(epsilon = 1e-13, maxit = 100)
)
beta <- unname(coef(fit_g))
X_all <- cbind(1, df$t, df$x1, df$z)
X_F <- X_all[fit_idx, , drop = FALSE]
mu_F <- plogis(as.numeric(X_F %*% beta))
w_F <- mu_F * (1 - mu_F)

X_cf1 <- X_all[cf_idx, , drop = FALSE]; X_cf1[, 2] <- 1
X_cf0 <- X_all[cf_idx, , drop = FALSE]; X_cf0[, 2] <- 0
p1 <- plogis(as.numeric(X_cf1 %*% beta)); v1 <- p1 * (1 - p1)
p0 <- plogis(as.numeric(X_cf0 %*% beta)); v0 <- p0 * (1 - p0)
mu1_hat <- mean(p1); mu0_hat <- mean(p0)
ate_hat <- mu1_hat - mu0_hat
rr_hat <- mu1_hat / mu0_hat

X_ols <- X_all[ols_idx, , drop = FALSE]
p_ols <- plogis(as.numeric(X_ols %*% beta)); v_ols <- p_ols * (1 - p_ols)
fit_s2 <- lm(y2 ~ p_hat + z, data = data.frame(y2 = df$y2[ols_idx], p_hat = p_ols, z = df$z[ols_idx]))
gamma <- unname(coef(fit_s2))
W <- cbind(1, p_ols, df$z[ols_idx])
e_s2 <- df$y2[ols_idx] - as.numeric(W %*% gamma)

# 9xN stacked score matrix & 9x9 block lower-triangular asymmetric bread B
Psi <- matrix(0, nrow = 9L, ncol = N)
Psi[1:4, fit_idx] <- t(X_F * (df$y_bin[fit_idx] - mu_F))
Psi[5, cf_idx] <- p1 - mu1_hat
Psi[6, cf_idx] <- p0 - mu0_hat
Psi[7:9, ols_idx] <- t(W * e_s2)

B <- matrix(0, nrow = 9L, ncol = 9L)
B[1:4, 1:4] <- crossprod(X_F, X_F * w_F)
B[5, 1:4] <- -colSums(X_cf1 * v1)
B[5, 5] <- length(cf_idx)
B[6, 1:4] <- -colSums(X_cf0 * v0)
B[6, 6] <- length(cf_idx)
G_ols <- X_ols * v_ols
e2 <- c(0, 1, 0)
B[7:9, 1:4] <- gamma[2] * crossprod(W, G_ols) - outer(e2, as.numeric(crossprod(e_s2, G_ols)))
B[7:9, 7:9] <- crossprod(W)

C <- solve(B, Psi)
c_ate <- C[5, ] - C[6, ]
c_rr <- (C[5, ] - rr_hat * C[6, ]) / mu0_hat
c_gp <- C[8, ]
c_gz <- C[9, ]

pack <- function(val, cc) {{
  list(
    point = val,
    se_hc0 = sqrt(sum(cc^2)),
    se_cr0 = sqrt(sum(rowsum(cc, df$cluster, reorder = FALSE)^2))
  )
}}

# Frozen-Stage-1 sandwich::vcovCL negative control
vc_frozen_cr0 <- vcovCL(
  fit_s2,
  cluster = df$cluster[ols_idx],
  type = "HC0",
  cadjust = FALSE,
  fix = FALSE
)

result <- list(
  beta = beta,
  ate = pack(ate_hat, c_ate),
  rr = pack(rr_hat, c_rr),
  gamma_p = pack(gamma[2], c_gp),
  gamma_z = pack(gamma[3], c_gz),
  frozen_gp_se_cr0 = sqrt(unname(vc_frozen_cr0["p_hat", "p_hat"]))
)
"""
            )
        finally:
            os.unlink(csv_path)

        cf1_raw = {
            "id": ids[cf_idx],
            "t": np.ones(len(cf_idx), dtype=np.float64),
            "x1": raw["x1"][cf_idx],
            "z": raw["z"][cf_idx],
        }
        cf0_raw = {
            "id": ids[cf_idx],
            "t": np.zeros(len(cf_idx), dtype=np.float64),
            "x1": raw["x1"][cf_idx],
            "z": raw["z"][cf_idx],
        }
        for tbl_c, cf1_c, cf0_c in (
            (raw, cf1_raw, cf0_raw),
            (pd.DataFrame(raw), pd.DataFrame(cf1_raw), pd.DataFrame(cf0_raw)),
            (pa.table(raw), pa.table(cf1_raw), pa.table(cf0_raw)),
            (pl.DataFrame(raw), pl.DataFrame(cf1_raw), pl.DataFrame(cf0_raw)),
        ):
            s = so.infer.sample(tbl_c, unit="id", cluster="cluster")
            s_fit = s.select(ids[fit_idx])
            s_cf = s.select(ids[cf_idx])
            s_ols = s.select(ids[ols_idx])

            st = s_fit.fit_logit("y_bin ~ t + x1 + z")
            assert np.allclose(st.coefficients, r_ref["beta"], rtol=1e-9, atol=1e-11), label_w
            mu1 = st.predict_table(s_cf, data=cf1_c).mean()
            mu0 = st.predict_table(s_cf, data=cf0_c).mean()
            ate = mu1 - mu0
            rr = mu1 / mu0
            p_ols = st.predict_table(s_ols)
            gp = s_ols.ols_columns(
                [np.ones(len(ols_idx)), p_ols, raw["z"][ols_idx]], raw["y2"][ols_idx], 1
            )
            gz = s_ols.ols_columns(
                [np.ones(len(ols_idx)), p_ols, raw["z"][ols_idx]], raw["y2"][ols_idx], 2
            )

            for key, est in (("ate", ate), ("rr", rr), ("gamma_p", gp), ("gamma_z", gz)):
                ref = r_ref[key]
                ih = est.infer("hc0")
                ic = est.infer("cr0")
                assert ih.status == "ok" and ic.status == "ok", f"{label_w}:{key}"
                assert math.isclose(ih.estimate, ref["point"], rel_tol=1e-9, abs_tol=1e-11)
                assert math.isclose(ih.std_error or 0.0, ref["se_hc0"], rel_tol=1e-8, abs_tol=1e-11)
                assert math.isclose(ic.std_error or 0.0, ref["se_cr0"], rel_tol=1e-8, abs_tol=1e-11)

            # Negative control: frozen-Stage-1 R sandwich::vcovCL disagrees materially from true CR0.
            assert abs((gp.infer("cr0").std_error or 0.0) - r_ref["frozen_gp_se_cr0"]) > 1e-2

    # Oracle 2: Independent `statsmodels.GLM` (`freq_weights`) + `sm.WLS` central FD on Dyadic48.
    raw48 = d48["table"]
    fit48 = d48["fit_idx"]
    cf48 = d48["cf_idx"]
    ols48 = d48["ols_idx"]
    X48 = np.column_stack([np.ones(48), raw48["t"], raw48["x1"], raw48["z"]])
    X_cf1_48 = X48[cf48].copy()
    X_cf1_48[:, 1] = 1.0
    X_cf0_48 = X48[cf48].copy()
    X_cf0_48[:, 1] = 0.0

    def _eval_logit_sm(weights: np.ndarray) -> tuple[float, float, float]:
        beta = (
            sm.GLM(
                raw48["y_bin"][fit48],
                X48[fit48],
                family=sm.families.Binomial(),
                freq_weights=weights[fit48],
            )
            .fit(tol=1e-13, maxiter=100)
            .params
        )
        p1 = 1.0 / (1.0 + np.exp(-(X_cf1_48 @ beta)))
        p0 = 1.0 / (1.0 + np.exp(-(X_cf0_48 @ beta)))
        mu1_v = float(np.average(p1, weights=weights[cf48]))
        mu0_v = float(np.average(p0, weights=weights[cf48]))
        p_o = 1.0 / (1.0 + np.exp(-(X48[ols48] @ beta)))
        W_o = np.column_stack([np.ones(len(ols48)), p_o, raw48["z"][ols48]])
        gp_v = float(sm.WLS(raw48["y2"][ols48], W_o, weights=weights[ols48]).fit().params[1])
        return mu1_v - mu0_v, mu1_v / mu0_v, gp_v

    eps = 1e-6
    w48 = np.ones(48, dtype=np.float64)
    fd_ate = np.empty(48, dtype=np.float64)
    fd_rr = np.empty(48, dtype=np.float64)
    fd_gp = np.empty(48, dtype=np.float64)
    for u in range(48):
        w48[u] = 1.0 + eps
        ap, rp, gp_p = _eval_logit_sm(w48)
        w48[u] = 1.0 - eps
        am, rm, gp_m = _eval_logit_sm(w48)
        w48[u] = 1.0
        fd_ate[u] = (ap - am) / (2.0 * eps)
        fd_rr[u] = (rp - rm) / (2.0 * eps)
        fd_gp[u] = (gp_p - gp_m) / (2.0 * eps)

    s48 = so.infer.sample(raw48, unit="id", cluster="cluster")
    st48 = s48.select(raw48["id"][fit48]).fit_logit_xy(X48[fit48], raw48["y_bin"][fit48])
    s_cf48 = s48.select(raw48["id"][cf48])
    s_ols48 = s48.select(raw48["id"][ols48])
    mu1_48 = st48.predict(s_cf48, X_cf1_48).mean()
    mu0_48 = st48.predict(s_cf48, X_cf0_48).mean()
    ate_48 = mu1_48 - mu0_48
    rr_48 = mu1_48 / mu0_48
    gp_48 = s_ols48.ols_columns(
        [np.ones(len(ols48)), st48.predict(s_ols48, X48[ols48]), raw48["z"][ols48]],
        raw48["y2"][ols48],
        1,
    )

    for est, c_fd in ((ate_48, fd_ate), (rr_48, fd_rr), (gp_48, fd_gp)):
        c_so = _extract_signed_contributions_via_polarization(s48, est)
        assert float(np.max(np.abs(c_so - c_fd))) <= 1e-8
        fd_hc0 = float(np.sqrt(np.sum(c_fd**2)))
        fd_cr0 = float(np.sqrt(np.sum(np.bincount(raw48["cluster"], weights=c_fd) ** 2)))
        assert math.isclose(est.infer("hc0").std_error or 0.0, fd_hc0, rel_tol=1e-8)
        assert math.isclose(est.infer("cr0").std_error or 0.0, fd_cr0, rel_tol=1e-8)
