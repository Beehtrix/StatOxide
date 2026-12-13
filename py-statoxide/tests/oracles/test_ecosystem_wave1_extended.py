"""Extended ecosystem-absorbed oracle parity suite for Wave 1 StatOxide kernel APIs.

Verifies ALL 84 newly bound Wave 1 Python APIs across the five kernel pillars alongside
all remaining Boost reference tables in ``scipy.special.tests.data/boost.npz`` and
absorbed test cases from SciPy (``special``, ``stats``, ``linalg``, ``optimize``),
``mpmath``, ``scikit-learn``, and live R (``stats``, ``splines``):

  A. ``statoxide.special`` (38 new APIs + remaining Boost tables + SciPy edge suites)
  B. ``statoxide.dist``    (6 new APIs: all 33 continuous, 14 discrete, 9 multivariate
                            samplers, all 9 bijectors, and ``lkj_log_normalizer``)
  C. ``statoxide.linalg``  (17 new APIs: LU, Cholesky, SVD, PSD sqrt, discrete Sylvester,
                            Kronecker, Khatri-Rao, Woodbury, sparse CSC CG & Cholesky)
  D. ``statoxide.formula`` (9 new symbols: stateful ``FormulaEncoding``, ``BSplineBasis``,
                            ``NaturalSplineBasis``, ``PolyState``, and ``contrast_matrix``)
  E. ``statoxide.optim``   (14 new solvers: 1D root/min, Nelder-Mead, Powell, BFGS/L-BFGS/
                            L-BFGS-B, Trust-Region NCG, Levenberg-Marquardt, simplex proj,
                            ``compute_lambda_max``, ElasticNet path, and FISTA)
"""

from __future__ import annotations

import functools
import importlib.resources
import json
import math
import shutil
import subprocess
from typing import Any

import mpmath as mp
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import scipy.integrate as sint
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.special as sc
from scipy import stats
from scipy.optimize._tstutils import get_tests as _get_scipy_root_tests
from sklearn.linear_model import enet_path

import statoxide as so

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None
requires_r = pytest.mark.skipif(not HAS_RSCRIPT, reason="Rscript not found in PATH")


@functools.lru_cache(maxsize=4)
def _load_scipy_special_npz(filename: str) -> dict[str, np.ndarray]:
    """Dynamically load an installed SciPy ``special/tests/data/*.npz`` archive."""
    data_dir = importlib.resources.files("scipy.special.tests.data")
    with (
        importlib.resources.as_file(data_dir.joinpath(filename)) as path,
        np.load(path) as archive,
    ):
        return {key: np.array(archive[key], copy=True) for key in archive.files}


def _run_r_json(r_body: str) -> dict[str, Any]:
    """Execute an R snippet printing JSON to stdout and parse the decoded payload."""
    wrapper = f"""
options(digits = 17, scipen = 999)
fmt_num <- function(x) {{
  if (is.na(x) || is.nan(x)) return("null")
  if (is.infinite(x)) return(if (x > 0) '"Inf"' else '"-Inf"')
  sprintf("%.17g", x)
}}
to_json_vec <- function(v) {{
  paste0("[", paste(vapply(as.numeric(v), fmt_num, character(1)), collapse = ","), "]")
}}
to_json_mat <- function(m) {{
  m <- as.matrix(m)
  rows <- apply(m, 1, to_json_vec)
  paste0("[", paste(rows, collapse = ","), "]")
}}
{r_body}
"""
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-e", wrapper],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _assert_close(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-12,
    atol: float = 1e-12,
    label: str = "",
) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=label)


def _ks_one_sample_pvalue(cdf_vals: np.ndarray) -> tuple[float, float]:
    """Exact 1-sample Kolmogorov-Smirnov statistic and p-value against Uniform(0, 1)."""
    u = np.sort(np.asarray(cdf_vals, dtype=np.float64))
    n = len(u)
    d_plus = float(np.max(np.arange(1, n + 1, dtype=np.float64) / n - u))
    d_minus = float(np.max(u - np.arange(0, n, dtype=np.float64) / n))
    stat = max(d_plus, d_minus)
    return stat, float(stats.kstwo.sf(stat, n))


# =============================================================================
# Pillar A: `statoxide.special` (38 new APIs + remaining Boost tables + SciPy)
# =============================================================================


def test_special_boost_bessel_j_and_y_tables() -> None:
    boost = _load_scipy_special_npz("boost.npz")

    # Integer-order Bessel J_n(x): all 224 rows
    j_int = boost["bessel_j_int_data_ipp-bessel_j_int_data"]
    got_jn = np.array([so.special.bessel_jn(round(float(r[0])), float(r[1])) for r in j_int])
    _assert_close(got_jn, j_int[:, 2], rtol=1e-13, atol=1e-15, label="Boost bessel_j_int_data")

    m_j0 = j_int[:, 0] == 0.0
    m_j1 = j_int[:, 0] == 1.0
    _assert_close(
        so.special.bessel_j0(j_int[m_j0, 1]),
        j_int[m_j0, 2],
        rtol=1e-14,
        atol=1e-15,
        label="Boost bessel_j0",
    )
    _assert_close(
        so.special.bessel_j1(j_int[m_j1, 1]),
        j_int[m_j1, 2],
        rtol=1e-14,
        atol=1e-15,
        label="Boost bessel_j1",
    )

    # Bessel Y_0, Y_1 (100 rows) and Y_n (300 rows)
    y01 = boost["bessel_y01_data_ipp-bessel_y01_data"]
    m_y0 = y01[:, 0] == 0.0
    m_y1 = y01[:, 0] == 1.0
    _assert_close(
        so.special.bessel_y0(y01[m_y0, 1]),
        y01[m_y0, 2],
        rtol=1e-14,
        atol=1e-15,
        label="Boost bessel_y0",
    )
    _assert_close(
        so.special.bessel_y1(y01[m_y1, 1]),
        y01[m_y1, 2],
        rtol=1e-14,
        atol=1e-15,
        label="Boost bessel_y1",
    )

    yn = boost["bessel_yn_data_ipp-bessel_yn_data"]
    got_yn = np.array([so.special.bessel_yn(round(float(r[0])), float(r[1])) for r in yn])
    _assert_close(got_yn, yn[:, 2], rtol=1e-12, atol=1e-15, label="Boost bessel_yn_data")


@pytest.mark.parametrize(
    "dataset",
    [
        "test_gamma_data_ipp-near_0",
        "test_gamma_data_ipp-near_1",
        "test_gamma_data_ipp-near_2",
        "test_gamma_data_ipp-near_m10",
        "test_gamma_data_ipp-near_m55",
        "test_gamma_data_ipp-factorials",
    ],
)
def test_special_boost_tgamma(dataset: str) -> None:
    d = _load_scipy_special_npz("boost.npz")[dataset]
    mask = np.isfinite(d[:, 1])
    _assert_close(
        so.special.tgamma(d[mask, 0]),
        d[mask, 1],
        rtol=1e-13,
        atol=1e-300,
        label=f"Boost tgamma {dataset}",
    )


def test_special_boost_tgamma_ratios() -> None:
    boost = _load_scipy_special_npz("boost.npz")

    ratio = boost["tgamma_ratio_data_ipp-tgamma_ratio_data"]
    m_pos = (ratio[:, 0] < 170.0) & (ratio[:, 1] < 170.0) & np.isfinite(ratio[:, 2])
    _assert_close(
        so.special.tgamma(ratio[m_pos, 0]) / so.special.tgamma(ratio[m_pos, 1]),
        ratio[m_pos, 2],
        rtol=1e-13,
        atol=1e-300,
        label="Boost tgamma_ratio direct",
    )
    _assert_close(
        np.exp(so.special.lgamma(ratio[:, 0]) - so.special.lgamma(ratio[:, 1])),
        ratio[:, 2],
        rtol=1e-12,
        atol=1e-300,
        label="Boost tgamma_ratio via lgamma",
    )

    for key in (
        "tgamma_delta_ratio_data_ipp-tgamma_delta_ratio_data",
        "tgamma_delta_ratio_int_ipp-tgamma_delta_ratio_int",
        "tgamma_delta_ratio_int2_ipp-tgamma_delta_ratio_int2",
    ):
        d = boost[key]
        a, delta, r_plus = d[:, 0], d[:, 1], d[:, 2]
        m = np.isfinite(r_plus) & (r_plus > 0.0) & (a + delta > 0.0)
        est = np.exp(so.special.lgamma(a[m]) - so.special.lgamma(a[m] + delta[m]))
        _assert_close(est, r_plus[m], rtol=1e-11, atol=1e-300, label=f"Boost {key}")


def test_special_boost_expint_and_expi() -> None:
    boost = _load_scipy_special_npz("boost.npz")

    e1 = boost["expint_1_data_ipp-expint_1_data"]
    _assert_close(so.special.exp1(e1[:, 1]), e1[:, 2], rtol=1e-13, atol=1e-300, label="expint_1")

    for key in ("expint_data_ipp-expint_data", "expint_small_data_ipp-expint_small_data"):
        d = boost[key]
        m1 = d[:, 0] == 1.0
        _assert_close(
            so.special.exp1(d[m1, 1]),
            d[m1, 2],
            rtol=1e-13,
            atol=1e-300,
            label=f"exp1 {key}",
        )

    for key in ("expinti_data_ipp-expinti_data", "expinti_data_double_ipp-expinti_data_double"):
        d = boost[key]
        mask = np.isfinite(d[:, 1])
        _assert_close(
            so.special.expi(d[mask, 0]),
            d[mask, 1],
            rtol=1e-13,
            atol=1e-300,
            label=f"expi {key}",
        )

    e_long = boost["expinti_data_long_ipp-expinti_data_long"]
    got_long = so.special.expi(e_long[:, 0])
    assert np.all(np.isposinf(got_long[np.isposinf(e_long[:, 1])]))


@pytest.mark.parametrize(
    ("dataset", "rtol"),
    [
        ("zeta_data_ipp-zeta_data", 1e-13),
        ("zeta_neg_data_ipp-zeta_neg_data", 1e-12),
        ("zeta_1_up_data_ipp-zeta_1_up_data", 1e-13),
        ("zeta_1_below_data_ipp-zeta_1_below_data", 1e-13),
    ],
)
def test_special_boost_zeta_tables(dataset: str, rtol: float) -> None:
    d = _load_scipy_special_npz("boost.npz")[dataset]
    _assert_close(
        so.special.zeta(d[:, 0]),
        d[:, 1],
        rtol=rtol,
        atol=1e-14,
        label=f"Boost {dataset}",
    )


def test_special_boost_binomial_and_discrete_quantiles() -> None:
    boost = _load_scipy_special_npz("boost.npz")

    for key in ("binomial_data_ipp-binomial_data", "binomial_large_data_ipp-binomial_large_data"):
        d = boost[key]
        m = (d[:, 2] > 0.0) & np.isfinite(d[:, 2])
        n = np.round(d[m, 0]).astype(np.int64)
        k = np.round(d[m, 1]).astype(np.int64)
        _assert_close(
            so.special.ln_binomial(n, k),
            np.log(d[m, 2]),
            rtol=1e-13,
            atol=1e-13,
            label=f"Boost {key}",
        )

    # Binomial, negative binomial, and Poisson Boost quantile tables vs so.dist.eval_discrete
    b_q = boost["binomial_quantile_ipp-binomial_quantile_data"]
    for row in b_q[::15]:
        n_f, p, prob, q_lo, _ = row
        if not np.isfinite(q_lo) or n_f != round(n_f):
            continue
        params = {"n": round(float(n_f)), "p": float(p)}
        ppf_k = int(so.dist.eval_discrete("binomial", params, [0], [float(prob)])["ppf"][0])
        cdfs = so.dist.eval_discrete("binomial", params, [max(0, ppf_k - 1), ppf_k])["cdf"]
        assert cdfs[1] >= prob - 1e-12
        assert ppf_k == 0 or cdfs[0] < prob + 1e-12
        assert abs(ppf_k - math.ceil(q_lo)) <= 1

    nb_q = boost["negative_binomial_quantile_ipp-negative_binomial_quantile_data"]
    for row in nb_q[::5]:
        r_param, p, prob, q_lo, _ = row
        if not np.isfinite(q_lo) or q_lo > 1e7:
            continue
        params_nb = {"r": float(r_param), "p": float(p)}
        ppf_k = int(so.dist.eval_discrete("negbin", params_nb, [0], [float(prob)])["ppf"][0])
        cdfs = so.dist.eval_discrete("negbin", params_nb, [max(0, ppf_k - 1), ppf_k])["cdf"]
        assert cdfs[1] >= prob - 1e-11
        assert ppf_k == 0 or cdfs[0] < prob + 1e-11
        assert abs(ppf_k - math.ceil(q_lo)) <= 1

    p_q = boost["poisson_quantile_ipp-poisson_quantile_data"]
    for row in p_q[::4]:
        lam, prob, q_lo, _ = row
        if not np.isfinite(q_lo) or q_lo > 1e7:
            continue
        params_p = {"lam": float(lam)}
        ppf_k = int(so.dist.eval_discrete("poisson", params_p, [0], [float(prob)])["ppf"][0])
        cdfs = so.dist.eval_discrete("poisson", params_p, [max(0, ppf_k - 1), ppf_k])["cdf"]
        assert cdfs[1] >= prob - 1e-11
        assert ppf_k == 0 or cdfs[0] < prob + 1e-11
        assert abs(ppf_k - math.ceil(q_lo)) <= 1


@pytest.mark.parametrize(
    ("dataset", "rtol"),
    [
        ("ncbeta_ipp-ncbeta", 1e-11),
        ("ncbeta_big_ipp-ncbeta_big", 1e-11),
    ],
)
def test_special_boost_ncbeta_via_ncf_cdf(dataset: str, rtol: float) -> None:
    # Exact identity: B = (df1 * F) / (df1 * F + df2) ~ NoncentralBeta(df1/2, df2/2, nc)
    d = _load_scipy_special_npz("boost.npz")[dataset]
    a, b, nc, x, p_ref = d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 4]
    f_val = (b / a) * (x / (1.0 - x))
    actual = so.special.ncf_cdf(f_val, 2.0 * a, 2.0 * b, nc)
    _assert_close(actual, p_ref, rtol=rtol, atol=1e-300, label=f"Boost {dataset}")


def test_special_bessel_jy_and_scaled_ik_scalar_and_array() -> None:
    xj = np.array([-10.0, -1.5, 0.0, 0.1, 1.5, 7.5, 25.0, 100.0, 1000.0])
    _assert_close(so.special.bessel_j0(xj), sc.j0(xj), rtol=1e-13, atol=1e-14)
    _assert_close(so.special.bessel_j1(xj), sc.j1(xj), rtol=1e-13, atol=1e-14)
    _assert_close(so.special.bessel_j0(3.7), float(sc.j0(3.7)), rtol=1e-14, atol=1e-15)
    _assert_close(so.special.bessel_j1(3.7), float(sc.j1(3.7)), rtol=1e-14, atol=1e-15)

    for n in (-10, -3, -1, 0, 1, 2, 5, 15, 50):
        _assert_close(
            so.special.bessel_jn(n, xj),
            sc.jv(n, xj),
            rtol=1e-12,
            atol=1e-14,
            label=f"bessel_jn({n})",
        )

    xy = np.array([1e-6, 0.05, 0.5, 2.5, 15.0, 100.0, 1000.0])
    _assert_close(so.special.bessel_y0(xy), sc.y0(xy), rtol=1e-13, atol=1e-14)
    _assert_close(so.special.bessel_y1(xy), sc.y1(xy), rtol=1e-13, atol=1e-14)
    assert np.isneginf(so.special.bessel_y0(0.0))
    assert np.isneginf(so.special.bessel_y1(0.0))
    assert math.isnan(so.special.bessel_y0(-1.0))
    assert math.isnan(so.special.bessel_y1(-1.0))

    for n in (-10, -2, -1, 0, 1, 3, 12, 25):
        _assert_close(
            so.special.bessel_yn(n, xy),
            sc.yv(n, xy),
            rtol=1e-11,
            atol=1e-14,
            label=f"bessel_yn({n})",
        )

    xik = np.array([1e-6, 0.01, 0.5, 2.0, 10.0, 100.0, 1000.0, 1e5])
    for nu in (-2.5, -1.0, 0.0, 0.25, 1.0, 2.5, 10.0, 30.0):
        _assert_close(
            so.special.bessel_ive(nu, xik),
            sc.ive(nu, xik),
            rtol=1e-12,
            atol=1e-300,
            label=f"bessel_ive({nu})",
        )
        _assert_close(
            so.special.bessel_kve(nu, xik),
            sc.kve(nu, xik),
            rtol=1e-12,
            atol=1e-300,
            label=f"bessel_kve({nu})",
        )
    # Scalar & broadcasting calls for bessel_ive and bessel_kve
    _assert_close(so.special.bessel_ive(2.5, 10.0), float(sc.ive(2.5, 10.0)), rtol=1e-13)
    _assert_close(so.special.bessel_kve(2.5, 10.0), float(sc.kve(2.5, 10.0)), rtol=1e-13)
    nus = np.array([0.0, 1.0, 2.5, 5.0])
    _assert_close(so.special.bessel_ive(nus, 4.0), sc.ive(nus, 4.0), rtol=1e-12)
    _assert_close(so.special.bessel_kve(nus, 4.0), sc.kve(nus, 4.0), rtol=1e-12)


def test_special_bessel_ive_half_order_small_x_cancellation() -> None:
    xs = np.array([1e-17, 1e-12, 1e-10, 1e-8])
    _assert_close(so.special.bessel_ive(0.5, xs), sc.ive(0.5, xs), rtol=1e-12, atol=0.0)


def test_special_gamma_beta_lgamma_sign_and_combinatorics() -> None:
    # tgamma edges
    assert math.isnan(so.special.tgamma(-1.0))
    assert math.isnan(so.special.tgamma(-3.0))
    assert np.isposinf(so.special.tgamma(0.0))
    assert np.isposinf(so.special.tgamma(172.0))
    assert np.isposinf(so.special.tgamma(math.inf))
    assert math.isnan(so.special.tgamma(-math.inf))
    _assert_close(so.special.tgamma(171.5), float(sc.gamma(171.5)), rtol=1e-13)

    # beta (including large args where naive tgamma(a)*tgamma(b) overflows)
    a_arr = np.array([0.5, 1.0, 2.5, 10.0, 100.0, 200.0, 500.0, 0.5])
    b_arr = np.array([0.5, 1.0, 4.5, 20.0, 100.0, 200.0, 3.0, 300.0])
    _assert_close(so.special.beta(a_arr, b_arr), sc.beta(a_arr, b_arr), rtol=1e-12, atol=1e-300)
    _assert_close(so.special.beta(1e-8, 1e-8), float(sc.beta(1e-8, 1e-8)), rtol=1e-13)
    assert np.isposinf(so.special.beta(0.0, 1.0))

    # lgamma_sign scalar & array
    xs = np.array([-5.5, -2.5, -1.5, -0.5, 0.5, 1.0, 3.5, 25.0])
    lgs, sgns = so.special.lgamma_sign(xs)
    _assert_close(lgs, sc.gammaln(xs), rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(sgns, sc.gammasgn(xs).astype(np.int64))
    lg_s, sgn_s = so.special.lgamma_sign(-2.5)
    _assert_close(lg_s, float(sc.gammaln(-2.5)), rtol=1e-14)
    assert sgn_s == -1

    # Absorbed from scipy/special/tests/test_spfun_stats.py: multivariate gamma identity
    a_mg = np.array([2.5, 10.0, 25.0])
    mg2 = 0.5 * math.log(math.pi) + so.special.lgamma(a_mg) + so.special.lgamma(a_mg - 0.5)
    _assert_close(mg2, sc.multigammaln(a_mg, 2), rtol=1e-13, atol=1e-14)

    # ln_factorial & ln_binomial
    ns = np.array([0, 1, 2, 5, 10, 50, 170, 1000, 100_000], dtype=np.int64)
    ref_fact = np.array([math.lgamma(int(n) + 1) for n in ns])
    _assert_close(so.special.ln_factorial(ns), ref_fact, rtol=1e-14, atol=1e-14)
    _assert_close(so.special.ln_factorial(100), math.lgamma(101), rtol=1e-14)

    assert so.special.ln_binomial(0, 0) == 0.0
    assert so.special.ln_binomial(5, 0) == 0.0
    assert so.special.ln_binomial(5, 5) == 0.0
    assert np.isneginf(so.special.ln_binomial(5, 6))
    _assert_close(
        so.special.ln_binomial(1000, 500),
        math.log(math.comb(1000, 500)),
        rtol=1e-14,
    )
    _assert_close(
        so.special.ln_binomial(1_000_000, 3),
        math.log(math.comb(1_000_000, 3)),
        rtol=1e-14,
    )


def test_special_numerics_and_links_scipy_edges() -> None:
    # log_norm_sf across extreme tails
    xs_sf = np.array([-30.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0, 30.0, 100.0, 1e5])
    _assert_close(
        so.special.log_norm_sf(xs_sf),
        sc.log_ndtr(-xs_sf),
        rtol=1e-13,
        atol=1e-300,
        label="log_norm_sf",
    )

    # Absorbed from scipy/special/tests/test_logit.py (mpmath exact float64 reference)
    a_logit = np.concatenate((np.linspace(0.0, 1.0, 10), [1e-8, 0.4999999999999, 0.50000000001]))
    exp_logit = np.array(
        [
            -np.inf,
            -2.079441541679836,
            -1.252762968495368,
            -0.6931471805599454,
            -0.22314355131420985,
            0.22314355131420985,
            0.6931471805599452,
            1.2527629684953674,
            2.0794415416798353,
            np.inf,
            -18.420680733952366,
            -3.999023334699814e-13,
            4.000000330961484e-11,
        ]
    )
    got_logit = so.special.logit(a_logit)
    assert np.isneginf(got_logit[0]) and np.isposinf(got_logit[9])
    m_fin = np.isfinite(exp_logit)
    _assert_close(got_logit[m_fin], exp_logit[m_fin], rtol=16 * np.finfo(float).eps, atol=0.0)
    assert np.all(np.isnan(so.special.logit(np.array([-3.0, -0.01, 1.01, 3.0]))))

    # expit across extreme tails & roundtrip with logit
    xs_expit = np.array([-750.0, -700.0, -37.0, -4.0, -1e-15, 0.0, 1e-15, 4.0, 37.0, 700.0, 750.0])
    _assert_close(so.special.expit(xs_expit), sc.expit(xs_expit), rtol=1e-14, atol=1e-320)
    ps_rt = np.array([1e-12, 1e-6, 0.25, 0.5, 0.75, 1.0 - 1e-12])
    _assert_close(so.special.expit(so.special.logit(ps_rt)), ps_rt, rtol=1e-14, atol=0.0)

    # softplus overflow/underflow-free accuracy vs mpmath (350 dps for x = -700)
    xs_sp = np.array([-750.0, -700.0, -40.0, -1e-10, 0.0, 1e-10, 20.0, 40.0, 700.0, 1e10])
    with mp.workdps(350):
        ref_sp = np.array([float(mp.log1p(mp.exp(mp.mpf(float(v))))) for v in xs_sp])
    _assert_close(so.special.softplus(xs_sp), ref_sp, rtol=1e-14, atol=1e-320)

    # logaddexp & logsubexp (including near-cancellation a - b = 1e-14)
    a_la = np.array([-1000.0, -10.0, 0.0, 5.0, 1000.0])
    b_la = np.array([-1001.0, -10.0, -5.0, 2.0, 999.0])
    _assert_close(so.special.logaddexp(a_la, b_la), np.logaddexp(a_la, b_la), rtol=1e-14)
    assert np.isneginf(so.special.logaddexp(-math.inf, -math.inf))
    assert np.isposinf(so.special.logaddexp(math.inf, -math.inf))

    for eps in (1e-1, 1e-5, 1e-10, 1e-14):
        with mp.workdps(50):
            ref_sub = float(mp.log(mp.exp(mp.mpf(10.0 + eps)) - mp.exp(mp.mpf(10.0))))
        _assert_close(so.special.logsubexp(10.0 + eps, 10.0), ref_sub, rtol=1e-13, atol=0.0)
    assert np.isneginf(so.special.logsubexp(1.0, 1.0))
    assert math.isnan(so.special.logsubexp(1.0, 2.0))
    assert np.isposinf(so.special.logsubexp(math.inf, 1.0))
    assert math.isnan(so.special.logsubexp(math.inf, math.inf))
    assert so.special.logsubexp(1.0, -math.inf) == 1.0

    # Absorbed from scipy/special/tests/test_logsumexp.py
    assert np.isneginf(so.special.logsumexp(np.array([], dtype=np.float64)))
    a200 = np.arange(200.0, dtype=np.float64)
    _assert_close(so.special.logsumexp(a200), float(sc.logsumexp(a200)), rtol=1e-14)
    _assert_close(
        so.special.logsumexp(np.array([1000.0, 1000.0])),
        1000.0 + math.log(2.0),
        rtol=1e-14,
    )
    _assert_close(
        so.special.logsumexp(np.full(1000, 10_000.0)),
        10_000.0 + math.log(1000.0),
        rtol=1e-14,
    )
    assert np.isneginf(so.special.logsumexp(np.array([-np.inf, -np.inf])))
    assert np.isposinf(so.special.logsumexp(np.array([np.inf, 1.0])))
    assert np.isposinf(so.special.logsumexp(np.array([np.inf, -np.inf])))
    assert math.isnan(so.special.logsumexp(np.array([np.nan, 1.0])))


def test_special_tier_b_exp1_expi_spence_wright_omega() -> None:
    # Absorbed from scipy/special/tests/test_exponential_integrals.py
    assert math.isnan(so.special.exp1(-1.0))
    xs_e1 = np.array([1e-300, 1e-100, 1e-15, 0.9999, 1.0, 1.0001, 50.0, 500.0, 700.0, 750.0])
    _assert_close(so.special.exp1(xs_e1), sc.exp1(xs_e1), rtol=1e-13, atol=1e-320)

    # expi branch cut & root neighborhood (x0 ~= 0.37250741078136663446)
    _assert_close(so.special.expi(-1.0), -0.21938393439552027368, rtol=1e-14, atol=0.0)
    x0 = 0.37250741078136663446
    for dx in (-1e-6, -1e-10, 0.0, 1e-10, 1e-6):
        _assert_close(
            so.special.expi(x0 + dx),
            float(mp.ei(mp.mpf(x0 + dx))),
            rtol=1e-12,
            atol=1e-15,
        )

    # Absorbed from scipy/special/tests/test_spence.py (Zagier special points + wide range)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    zagier = [
        (1.0, 0.0),
        (2.0, -(math.pi**2) / 12.0),
        (0.5, math.pi**2 / 12.0 - math.log(2.0) ** 2 / 2.0),
        (0.0, math.pi**2 / 6.0),
        ((-1.0 + math.sqrt(5.0)) / 2.0, math.pi**2 / 15.0 - math.log(phi) ** 2),
        ((3.0 - math.sqrt(5.0)) / 2.0, math.pi**2 / 10.0 - math.log(phi) ** 2),
        (phi, -(math.pi**2) / 15.0 + math.log(phi) ** 2 / 2.0),
        ((3.0 + math.sqrt(5.0)) / 2.0, -(math.pi**2) / 10.0 - math.log(phi) ** 2),
    ]
    for z, expected in zagier:
        _assert_close(so.special.spence(z), expected, rtol=1e-14, atol=1e-15)
    assert math.isnan(so.special.spence(-1.0))
    xs_spence = np.logspace(-30, 300, 200)
    _assert_close(so.special.spence(xs_spence), sc.spence(xs_spence), rtol=1e-13, atol=1e-15)

    # Absorbed from scipy/special/tests/test_wrightomega.py (crossovers & limits)
    assert so.special.wright_omega(-math.inf) == 0.0
    assert np.isposinf(so.special.wright_omega(math.inf))
    assert math.isnan(so.special.wright_omega(math.nan))
    for x in (
        np.nextafter(1e20, -np.inf),
        np.nextafter(1e20, np.inf),
        np.nextafter(-50.0, np.inf),
        np.nextafter(-50.0, -np.inf),
    ):
        _assert_close(
            so.special.wright_omega(float(x)),
            float(sc.wrightomega(float(x))),
            rtol=4 * np.finfo(float).eps,
            atol=0.0,
        )
    xs_wo = np.array([-100.0, -10.0, -2.0, -1.0, 0.0, 1.0, 10.0, 1e6, 1e12])
    _assert_close(so.special.wright_omega(xs_wo), sc.wrightomega(xs_wo), rtol=1e-14, atol=1e-300)


def test_special_tier_b_zeta_and_hurwitz_zeta() -> None:
    # Absorbed from scipy/special/tests/test_zeta.py
    assert so.special.zeta(math.inf) == 1.0
    assert math.isnan(so.special.zeta(-math.inf))
    assert so.special.zeta(0.0) == -0.5
    assert np.isposinf(so.special.zeta(1.0))
    np.testing.assert_array_equal(
        so.special.zeta(np.array([-2.0, -4.0, -6.0, -8.0, -10.0])),
        np.zeros(5),
    )
    _assert_close(so.special.zeta(2.0), math.pi**2 / 6.0, rtol=1e-14)
    _assert_close(so.special.zeta(4.0), math.pi**4 / 90.0, rtol=1e-14)

    # hurwitz_zeta for s > 1 vs scipy.special.zeta(s, q) and 0 <= s < 1 vs mpmath
    pairs_gt1 = [(2.0, 1.0), (2.0, 0.5), (3.5, 0.25), (1.001, 2.5), (10.0, 5.0), (2.5, 100.0)]
    for s, q in pairs_gt1:
        _assert_close(
            so.special.hurwitz_zeta(s, q),
            float(sc.zeta(s, q)),
            rtol=1e-13,
            atol=1e-15,
            label=f"hurwitz_zeta({s},{q})",
        )
    for s, q in [(0.5, 1.5), (0.5, 0.25), (0.0, 0.3), (0.25, 2.0)]:
        _assert_close(
            so.special.hurwitz_zeta(s, q),
            float(mp.zeta(s, q)),
            rtol=1e-13,
            atol=1e-15,
            label=f"hurwitz_zeta({s},{q}) vs mpmath",
        )
    assert np.isposinf(so.special.hurwitz_zeta(1.0, 1.0))
    assert math.isnan(so.special.hurwitz_zeta(2.0, 0.0))
    assert math.isnan(so.special.hurwitz_zeta(2.0, -1.0))


def test_special_zeta_avoid_overflow() -> None:
    s = -260.00000000001
    desired = -5.6966307844402683127e297
    _assert_close(so.special.zeta(s), desired, rtol=5e-14, atol=0.0)


def test_special_hurwitz_zeta_negative_s_cancellation() -> None:
    for s in (-25.5, -12.5, -8.5, -5.5, -3.5, -1.5, -0.5, 0.5, 2.0):
        for q in (0.1, 0.7, 1.0, 2.5):
            _assert_close(
                so.special.hurwitz_zeta(s, q),
                float(mp.zeta(s, q)),
                rtol=1e-13,
                atol=0.0,
                label=f"hurwitz_zeta({s}, {q})",
            )


def test_special_tier_b_ndtri_exp_log1mexp_xlogy_boxcox() -> None:
    # Absorbed from scipy/special/tests/test_ndtri_exp.py (all 5 regimes + extreme tails)
    rng = np.random.default_rng(1234)
    u = rng.random(400)
    for scale in (-1e1, -1e2, -1e10, -1e20, -1e100, -1e300):
        pts = scale * (0.5 * u + 0.5)
        rt = so.special.log_ndtr(so.special.ndtri_exp(pts))
        _assert_close(rt, pts, rtol=1e-13, atol=0.0, label=f"ndtri_exp scale={scale}")
    for (lo, hi), rtol in (
        ((-10.0, -2.0), 1e-13),
        ((-2.0, -0.14542), 1e-12),
        ((-0.14542, -1e-6), 1e-10),
        ((-1e-6, -1e-15), 1e-6),
    ):
        pts = lo + (hi - lo) * u
        rt = so.special.log_ndtr(so.special.ndtri_exp(pts))
        _assert_close(rt, pts, rtol=rtol, atol=0.0, label=f"ndtri_exp [{lo},{hi}]")
    assert np.isposinf(so.special.ndtri_exp(0.0))
    assert np.isneginf(so.special.ndtri_exp(-math.inf))
    assert math.isnan(so.special.ndtri_exp(0.5))

    # Absorbed from scipy/special/tests/test_log1mexp.py (mpmath reference from -1e-300 to -745)
    xs_l1m = np.concatenate((-np.logspace(-1, -300, 20), np.linspace(-745.0, -1.0, 20)))
    with mp.workdps(324):
        ref_l1m = np.array([float(mp.log(1 - mp.exp(mp.mpf(float(v))))) for v in xs_l1m])
    _assert_close(so.special.log1mexp(xs_l1m), ref_l1m, rtol=1e-13, atol=5e-324)
    assert np.isneginf(so.special.log1mexp(0.0))
    assert so.special.log1mexp(-math.inf) == 0.0
    assert math.isnan(so.special.log1mexp(0.1))

    # xlogy & xlog1py edge cases
    assert so.special.xlogy(0.0, 0.0) == 0.0
    assert so.special.xlogy(0.0, -1.0) == 0.0
    assert math.isnan(so.special.xlogy(0.0, math.nan))
    assert math.isnan(so.special.xlogy(math.nan, 0.0))
    assert so.special.xlog1py(0.0, -1.0) == 0.0
    assert math.isnan(so.special.xlog1py(0.0, math.nan))
    xs_xl = np.array([0.0, 0.5, 2.0, -3.5])
    ys_xl = np.array([0.0, 0.25, 1.5, 4.0])
    _assert_close(so.special.xlogy(xs_xl, ys_xl), sc.xlogy(xs_xl, ys_xl), rtol=1e-14)
    ys_1p = np.array([-1.0, -0.5, 1e-14, 3.0])
    _assert_close(so.special.xlog1py(xs_xl, ys_1p), sc.xlog1py(xs_xl, ys_1p), rtol=1e-14)

    # Absorbed from scipy/special/tests/test_boxcox.py
    x_bc = np.array([0.5, 1.0, 2.0, 4.0])
    _assert_close(so.special.boxcox(x_bc, 0.0), np.log(x_bc), rtol=1e-14)
    _assert_close(so.special.boxcox(x_bc, 1.0), x_bc - 1.0, rtol=1e-14)
    _assert_close(so.special.boxcox(x_bc, 2.0), 0.5 * (x_bc**2 - 1.0), rtol=1e-14)
    lams_pos = np.array([0.5, 1.0, 2.0])
    _assert_close(so.special.boxcox(0.0, lams_pos), -1.0 / lams_pos, rtol=1e-14)
    _assert_close(so.special.boxcox(1.0 + 1e-15, 1e-306), math.log(1.0 + 1e-15), rtol=1e-14)
    assert np.all(np.isnan(so.special.boxcox(np.array([-1.0, -0.5]), np.array([0.5, -1.5]))))
    assert np.all(np.isneginf(so.special.boxcox(0.0, np.array([-2.5, 0.0]))))

    x_bc1p = np.array([-0.25, -1e-20, 0.0, 1e-20, 0.25, 1.0, 3.0])
    _assert_close(so.special.boxcox1p(x_bc1p, 0.0), np.log1p(x_bc1p), rtol=1e-14)
    _assert_close(so.special.boxcox1p(x_bc1p, 1.0), x_bc1p, rtol=1e-14)
    _assert_close(so.special.boxcox1p(x_bc1p, 2.0), 0.5 * x_bc1p * (2.0 + x_bc1p), rtol=1e-14)
    _assert_close(so.special.boxcox1p(-1.0, lams_pos), -1.0 / lams_pos, rtol=1e-14)
    _assert_close(
        so.special.boxcox1p(np.array([1e-15, 1e-306]), np.array([1e-306, 1e-18])),
        np.log1p(np.array([1e-15, 1e-306])),
        rtol=1e-14,
    )
    assert np.all(np.isnan(so.special.boxcox1p(np.array([-2.0, -1.5]), np.array([0.5, -1.5]))))
    assert np.all(np.isneginf(so.special.boxcox1p(-1.0, np.array([-2.5, 0.0]))))


def test_special_nan_inputs_all_float_functions() -> None:
    """Absorbed from scipy/special/tests/test_nan_inputs.py across all so.special float APIs."""
    nan = float("nan")
    unary = [
        "lgamma",
        "tgamma",
        "digamma",
        "trigamma",
        "erf",
        "erfc",
        "erfcx",
        "erfinv",
        "erfcinv",
        "norm_cdf",
        "norm_sf",
        "log_ndtr",
        "log_norm_sf",
        "norm_ppf",
        "norm_isf",
        "ndtri_exp",
        "bessel_i0",
        "bessel_i1",
        "bessel_i0e",
        "bessel_i1e",
        "bessel_k0",
        "bessel_k1",
        "bessel_k0e",
        "bessel_k1e",
        "bessel_j0",
        "bessel_j1",
        "bessel_y0",
        "bessel_y1",
        "lambert_w0",
        "lambert_wm1",
        "wright_omega",
        "exp1",
        "expi",
        "zeta",
        "spence",
        "expit",
        "logit",
        "softplus",
        "log1mexp",
    ]
    for name in unary:
        assert math.isnan(getattr(so.special, name)(nan)), f"{name}(nan) was not NaN"

    lg_nan, _ = so.special.lgamma_sign(nan)
    assert math.isnan(lg_nan)
    assert math.isnan(so.special.polygamma(2, nan))
    assert math.isnan(so.special.bessel_jn(3, nan))
    assert math.isnan(so.special.bessel_yn(3, nan))

    binary = [
        "lbeta",
        "beta",
        "gammainc",
        "gammaincc",
        "gammaincinv",
        "gammainccinv",
        "owens_t",
        "bessel_iv",
        "bessel_ive",
        "bessel_kv",
        "bessel_kve",
        "hurwitz_zeta",
        "logaddexp",
        "logsubexp",
        "xlogy",
        "xlog1py",
        "boxcox",
        "boxcox1p",
    ]
    for name in binary:
        fn = getattr(so.special, name)
        assert math.isnan(fn(nan, 1.5)), f"{name}(nan, 1.5) was not NaN"
        assert math.isnan(fn(1.5, nan)), f"{name}(1.5, nan) was not NaN"
        assert math.isnan(fn(nan, nan)), f"{name}(nan, nan) was not NaN"

    for name in ("betainc", "betaincc", "betaincinv", "betainccinv", "nchisq_cdf", "nct_cdf"):
        fn = getattr(so.special, name)
        assert math.isnan(fn(nan, 2.0, 0.5))
        assert math.isnan(fn(2.0, nan, 0.5))
        assert math.isnan(fn(2.0, 2.0, nan))

    for name in ("ncf_cdf", "hyp2f1"):
        fn = getattr(so.special, name)
        assert math.isnan(fn(nan, 2.0, 3.0, 0.5))
        assert math.isnan(fn(2.0, 2.0, 3.0, nan))


def test_special_quadrature_nodes_weights_and_adaptive() -> None:
    for n in (1, 2, 3, 5, 16, 32, 64):
        gh_x, gh_w = so.special.gauss_hermite_nodes_weights(n)
        np_gh_x, np_gh_w = np.polynomial.hermite.hermgauss(n)
        _assert_close(gh_x, np_gh_x, rtol=1e-13, atol=1e-14, label=f"GH nodes n={n}")
        _assert_close(gh_w, np_gh_w, rtol=1e-12, atol=1e-15, label=f"GH weights n={n}")

        gl_x, gl_w = so.special.gauss_legendre_nodes_weights(n)
        np_gl_x, np_gl_w = np.polynomial.legendre.leggauss(n)
        _assert_close(gl_x, np_gl_x, rtol=1e-14, atol=1e-15, label=f"GL nodes n={n}")
        _assert_close(gl_w, np_gl_w, rtol=1e-12, atol=1e-15, label=f"GL weights n={n}")

    # Exact degree 2n-1 polynomial integration with 8-point Gauss-Legendre
    gl8_x, gl8_w = so.special.gauss_legendre_nodes_weights(8)
    _assert_close(float(np.dot(gl8_w, gl8_x**14)), 2.0 / 15.0, rtol=1e-14)
    # Exact Gaussian moment E[Z^4] = 3 via physicist Gauss-Hermite
    gh5_x, gh5_w = so.special.gauss_hermite_nodes_weights(5)
    e_z4 = float(np.dot(gh5_w, (math.sqrt(2.0) * gh5_x) ** 4) / math.sqrt(math.pi))
    _assert_close(e_z4, 3.0, rtol=1e-14)

    # quad_adaptive on oscillatory, singular-endpoint, peaked, reversed, and zero-width integrals
    osc_f = lambda x: math.sin(10.0 * x) * math.exp(-x)
    val_osc, err_osc = so.special.quad_adaptive(osc_f, 0.0, 5.0, tol=1e-11)
    ref_osc, _ = sint.quad(osc_f, 0.0, 5.0, epsabs=1e-13, epsrel=1e-13)
    _assert_close(val_osc, ref_osc, rtol=1e-10, atol=1e-11)
    assert err_osc < 1e-9

    val_sing, _ = so.special.quad_adaptive(
        lambda x: 1.0 / math.sqrt(x), 0.0, 1.0, tol=1e-9, max_depth=60
    )
    _assert_close(val_sing, 2.0, rtol=1e-8, atol=1e-8)

    val_log, _ = so.special.quad_adaptive(lambda x: math.log(x), 0.0, 1.0, tol=1e-10, max_depth=60)
    _assert_close(val_log, -1.0, rtol=1e-9, atol=1e-9)

    peak_f = lambda x: 1.0 / (1.0 + 1000.0 * (x - 0.3) ** 2)
    val_peak, _ = so.special.quad_adaptive(peak_f, 0.0, 1.0, tol=1e-11, max_depth=60)
    ref_peak, _ = sint.quad(peak_f, 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
    _assert_close(val_peak, ref_peak, rtol=1e-10, atol=1e-11)

    val_rev, _ = so.special.quad_adaptive(math.sin, 1.0, 0.0, tol=1e-12)
    _assert_close(val_rev, math.cos(1.0) - 1.0, rtol=1e-12)
    assert so.special.quad_adaptive(math.sin, 1.0, 1.0)[0] == 0.0


@pytest.mark.parametrize("n", [1, 2, 7, 8, 9, 13, 15, 16, 17, 31, 64, 97, 100, 127, 256])
def test_special_fft_ifft_rfft_all_lengths(n: int) -> None:
    rng = np.random.default_rng(1000 + n)
    xr = rng.standard_normal(n)
    xi = rng.standard_normal(n)
    xc = xr + 1j * xi

    f_so = so.special.fft(xc)
    f_split = so.special.fft(xr, xi)
    f_np = np.fft.fft(xc)
    _assert_close(f_so, f_np, rtol=1e-12, atol=1e-12, label=f"fft n={n}")
    _assert_close(f_split, f_np, rtol=1e-12, atol=1e-12, label=f"fft split n={n}")

    inv_so = so.special.ifft(f_so)
    _assert_close(inv_so, xc, rtol=1e-12, atol=1e-12, label=f"ifft roundtrip n={n}")

    rf_so = so.special.rfft(xr)
    rf_np = np.fft.rfft(xr)
    _assert_close(rf_so, rf_np, rtol=1e-12, atol=1e-12, label=f"rfft n={n}")

    # Parseval energy theorem: sum |x|^2 == (1/n) sum |FFT(x)|^2
    _assert_close(
        float(np.sum(np.abs(xc) ** 2)),
        float(np.sum(np.abs(f_so) ** 2) / n),
        rtol=1e-12,
    )


def test_special_fft_empty_and_convolution_theorem() -> None:
    assert len(so.special.fft(np.array([], dtype=np.complex128))) == 0
    rng = np.random.default_rng(77)
    a = rng.standard_normal(19)
    b = rng.standard_normal(19)
    circ_conv_fft = so.special.ifft(so.special.fft(a) * so.special.fft(b)).real
    circ_conv_direct = np.array([sum(a[k] * b[(n - k) % 19] for k in range(19)) for n in range(19)])
    _assert_close(circ_conv_fft, circ_conv_direct, rtol=1e-12, atol=1e-12)


# =============================================================================
# Pillar B: `statoxide.dist` (ALL 6 new APIs: 33 cont, 14 disc, 9 MV, 9 bij, LKJ)
# =============================================================================

_CONTINUOUS_FAMILIES: list[tuple[str, dict[str, Any]]] = [
    ("normal", {"mu": -2.5, "sigma": 1.7}),
    ("lognormal", {"mu": 0.3, "sigma": 0.6}),
    ("half_normal", {"sigma": 2.1}),
    ("truncated_normal", {"mu": 0.5, "sigma": 1.5, "low": -1.0, "high": 2.5}),
    ("student_t", {"df": 5.0}),
    ("noncentral_t", {"df": 8.0, "nc": 2.0}),
    ("cauchy", {"loc": 1.2, "scale": 0.8}),
    ("laplace", {"loc": -0.5, "scale": 1.4}),
    ("logistic", {"loc": 0.7, "scale": 1.1}),
    ("uniform", {"low": -3.0, "high": 4.5}),
    ("exponential", {"rate": 1.6}),
    ("gamma", {"shape": 3.2, "rate": 1.4}),
    ("invgamma", {"shape": 4.5, "scale": 2.0}),
    ("chi2", {"df": 6.0}),
    ("noncentral_chi2", {"df": 5.0, "nc": 3.5}),
    ("f", {"df1": 6.0, "df2": 12.0}),
    ("noncentral_f", {"df1": 5.0, "df2": 15.0, "nc": 4.0}),
    ("beta", {"alpha": 2.3, "beta": 4.1}),
    ("beta_prime", {"alpha": 3.0, "beta": 5.0}),
    ("skewnorm", {"loc": 0.5, "scale": 1.3, "alpha": 4.0}),
    ("hansen_skew_t", {"nu": 6.0, "lam": -0.35}),
    ("ged", {"loc": 0.2, "scale": 1.1, "beta": 1.5}),
    ("weibull", {"shape": 2.2, "scale": 1.7}),
    ("loglogistic", {"shape": 4.5, "scale": 1.3}),
    ("invgauss", {"mu": 2.0, "lambda": 3.5}),
    ("gompertz", {"shape": 0.8, "scale": 1.5}),
    ("generalized_gamma", {"scale": 1.4, "d": 2.5, "p": 1.8}),
    ("rayleigh", {"scale": 2.3}),
    ("gumbel", {"loc": 1.0, "scale": 0.9}),
    ("gev", {"loc": 0.5, "scale": 1.2, "shape": 0.15}),
    ("gpd", {"loc": 0.0, "scale": 1.5, "shape": 0.1}),
    ("pareto", {"scale": 1.5, "shape": 4.5}),
    ("vonmises", {"mu": 0.7, "kappa": 2.5}),
]


@pytest.mark.parametrize(
    ("name", "params"), _CONTINUOUS_FAMILIES, ids=[x[0] for x in _CONTINUOUS_FAMILIES]
)
def test_dist_sample_continuous_all_33_families(name: str, params: dict[str, Any]) -> None:
    n = 15_000
    s1 = so.dist.sample_continuous(name, params, n, seed=12345)
    s2 = so.dist.sample_continuous(name, params, n, seed=12345)
    s3 = so.dist.sample_continuous(name, params, 256, seed=99999)
    assert s1.shape == (n,)
    assert np.all(np.isfinite(s1))
    np.testing.assert_array_equal(s1, s2)
    assert not np.array_equal(s1[:256], s3)

    ev = so.dist.eval_continuous(name, params, s1)
    lo, hi = ev["support"]
    assert float(np.min(s1)) >= lo - 1e-12
    assert float(np.max(s1)) <= hi + 1e-12

    ks_stat, pval = _ks_one_sample_pvalue(ev["cdf"])
    assert pval > 0.001, f"{name} KS GoF failed: stat={ks_stat:.4f}, p={pval:.4e}"

    mean_ref, var_ref = ev["mean"], ev["variance"]
    if (
        mean_ref is not None
        and var_ref is not None
        and np.isfinite(mean_ref)
        and np.isfinite(var_ref)
    ):
        se = math.sqrt(var_ref / n)
        assert abs(float(np.mean(s1)) - mean_ref) < 5.0 * se
        # Variance convergence check (generous for heavy-tailed finite-variance families)
        kurt = ev["excess_kurtosis"]
        var_tol = 0.08 if (kurt is not None and np.isfinite(kurt) and kurt < 10.0) else 0.35
        assert abs(float(np.var(s1, ddof=1)) - var_ref) / var_ref < var_tol


@pytest.mark.parametrize(
    ("label", "name", "params"),
    [
        (
            "truncnorm_right_tail",
            "truncated_normal",
            {"mu": 0.0, "sigma": 1.0, "low": 4.0, "high": 6.0},
        ),
        (
            "truncnorm_left_tail",
            "truncated_normal",
            {"mu": 0.0, "sigma": 1.0, "low": -6.0, "high": -4.0},
        ),
        ("gamma_small_shape", "gamma", {"shape": 0.15, "rate": 2.0}),
        ("beta_u_shaped", "beta", {"alpha": 0.2, "beta": 0.2}),
        ("vonmises_high_kappa", "vonmises", {"mu": 1.5, "kappa": 50.0}),
        ("gev_neg_xi", "gev", {"loc": 0.0, "scale": 1.0, "shape": -0.25}),
        ("gev_zero_xi", "gev", {"loc": 1.0, "scale": 2.0, "shape": 0.0}),
        ("gpd_zero_xi", "gpd", {"loc": 0.0, "scale": 1.5, "shape": 0.0}),
        ("ged_unit_var", "ged", {"beta": 1.3, "unit_variance": True}),
        ("ncchi2_df_lt_1", "noncentral_chi2", {"df": 0.5, "nc": 2.0}),
        ("hansen_pos_lam", "hansen_skew_t", {"nu": 4.5, "lam": 0.6}),
    ],
)
def test_dist_sample_continuous_extreme_regimes(
    label: str, name: str, params: dict[str, Any]
) -> None:
    s = so.dist.sample_continuous(name, params, 12_000, seed=2026)
    ev = so.dist.eval_continuous(name, params, s)
    ks_stat, pval = _ks_one_sample_pvalue(ev["cdf"])
    assert pval > 0.001, f"{label} KS GoF failed: stat={ks_stat:.4f}, p={pval:.4e}"


_DISCRETE_FAMILIES: list[tuple[str, dict[str, Any]]] = [
    ("bernoulli", {"p": 0.37}),
    ("binomial", {"n": 15, "p": 0.42}),
    ("betabinom", {"n": 12, "alpha": 2.5, "beta": 3.5}),
    ("poisson", {"lam": 4.7}),
    ("negbin", {"r": 5.0, "p": 0.4}),
    ("zip", {"pi": 0.3, "lam": 3.5}),
    ("zinb", {"pi": 0.25, "r": 4.0, "p": 0.45}),
    ("geometric", {"p": 0.35}),
    ("hypergeom", {"population": 30, "successes": 12, "draws": 10}),
    ("discrete_uniform", {"low": -3, "high": 7}),
    ("categorical", {"probs": [0.1, 0.25, 0.4, 0.15, 0.1]}),
    ("skellam", {"mu1": 5.0, "mu2": 3.2}),
    ("zipf", {"a": 2.5}),
    ("cmp", {"lam": 3.0, "nu": 1.4}),
]


@pytest.mark.parametrize(
    ("name", "params"), _DISCRETE_FAMILIES, ids=[x[0] for x in _DISCRETE_FAMILIES]
)
def test_dist_sample_discrete_all_14_families(name: str, params: dict[str, Any]) -> None:
    n = 20_000
    s1 = so.dist.sample_discrete(name, params, n, seed=54321)
    s2 = so.dist.sample_discrete(name, params, n, seed=54321)
    assert s1.shape == (n,)
    np.testing.assert_array_equal(s1, s2)

    vals, counts = np.unique(s1, return_counts=True)
    k_lo, k_hi = int(vals.min()), int(vals.max())
    k_grid = vals if (k_hi - k_lo > 200) else np.arange(k_lo, k_hi + 1, dtype=np.int64)
    ev = so.dist.eval_discrete(name, params, k_grid)
    probs = ev["pmf"]
    obs_map = dict(zip(vals.tolist(), counts.tolist(), strict=True))
    obs = np.array([obs_map.get(int(k), 0) for k in k_grid], dtype=np.float64)
    exp = probs * n

    big = exp >= 10.0
    o_bins = obs[big].tolist()
    e_bins = exp[big].tolist()
    rem_prob = max(0.0, 1.0 - float(np.sum(probs[big])))
    rem_obs = float(n - np.sum(obs[big]))
    if rem_prob * n >= 5.0:
        o_bins.append(rem_obs)
        e_bins.append(rem_prob * n)
    else:
        o_bins[-1] += rem_obs
        e_bins[-1] += rem_prob * n

    chi2_stat, pval = stats.chisquare(o_bins, f_exp=e_bins)
    assert pval > 0.001, f"{name} chi-square GoF failed: stat={chi2_stat:.2f}, p={pval:.4e}"

    mean_ref, var_ref = ev["mean"], ev["variance"]
    if (
        mean_ref is not None
        and var_ref is not None
        and np.isfinite(mean_ref)
        and np.isfinite(var_ref)
    ):
        se = math.sqrt(var_ref / n)
        assert abs(float(np.mean(s1)) - mean_ref) < 5.0 * se
        assert abs(float(np.var(s1, ddof=1)) - var_ref) / var_ref < 0.08


def test_dist_sample_multivariate_all_9_families() -> None:
    n = 15_000

    # 1. MVN
    mu = np.array([1.5, -2.0, 0.7])
    cov = np.array([[2.0, 0.6, -0.4], [0.6, 1.5, 0.3], [-0.4, 0.3, 1.2]])
    s_mvn = so.dist.sample_multivariate("mvn", {"mean": mu, "cov": cov}, n, seed=101)
    s_mvn2 = so.dist.sample_multivariate("mvn", {"mean": mu, "cov": cov}, n, seed=101)
    assert s_mvn.shape == (n, 3)
    np.testing.assert_array_equal(s_mvn, s_mvn2)
    _assert_close(s_mvn.mean(axis=0), mu, rtol=0.0, atol=0.06)
    _assert_close(np.cov(s_mvn, rowvar=False), cov, rtol=0.0, atol=0.08)

    # 2. MVT
    df_t = 8.0
    s_mvt = so.dist.sample_multivariate("mvt", {"loc": mu, "scale": cov, "df": df_t}, n, seed=102)
    assert s_mvt.shape == (n, 3)
    _assert_close(s_mvt.mean(axis=0), mu, rtol=0.0, atol=0.08)
    _assert_close(np.cov(s_mvt, rowvar=False), cov * (df_t / (df_t - 2.0)), rtol=0.0, atol=0.15)

    # 3. Dirichlet
    alpha = np.array([1.5, 3.0, 2.5, 4.0])
    s_dir = so.dist.sample_multivariate("dirichlet", {"alpha": alpha}, n, seed=103)
    assert s_dir.shape == (n, 4)
    assert np.all(s_dir > 0.0)
    _assert_close(s_dir.sum(axis=1), np.ones(n), rtol=0.0, atol=1e-13)
    a0 = float(alpha.sum())
    dir_mean = alpha / a0
    dir_cov = (np.diag(dir_mean) - np.outer(dir_mean, dir_mean)) / (a0 + 1.0)
    _assert_close(s_dir.mean(axis=0), dir_mean, rtol=0.0, atol=0.01)
    _assert_close(np.cov(s_dir, rowvar=False), dir_cov, rtol=0.0, atol=0.005)

    # 4. Multinomial
    probs = np.array([0.15, 0.35, 0.25, 0.25])
    n_trials = 20
    s_mult = so.dist.sample_multivariate(
        "multinomial", {"n": n_trials, "probs": probs}, n, seed=104
    )
    assert s_mult.shape == (n, 4)
    assert np.all(s_mult >= 0.0)
    _assert_close(s_mult.sum(axis=1), np.full(n, float(n_trials)), rtol=0.0, atol=1e-12)
    m_cov = n_trials * (np.diag(probs) - np.outer(probs, probs))
    _assert_close(s_mult.mean(axis=0), n_trials * probs, rtol=0.0, atol=0.12)
    _assert_close(np.cov(s_mult, rowvar=False), m_cov, rtol=0.0, atol=0.2)

    # 5. Wishart
    df_w = 7.0
    v_mat = np.array([[1.8, 0.5, -0.2], [0.5, 1.3, 0.4], [-0.2, 0.4, 2.1]])
    s_w = so.dist.sample_multivariate("wishart", {"df": df_w, "scale": v_mat}, n, seed=105)
    assert s_w.shape == (n, 3, 3)
    for i in range(40):
        _assert_close(s_w[i], s_w[i].T, rtol=0.0, atol=1e-12)
        assert float(np.min(np.linalg.eigvalsh(s_w[i]))) > 0.0
    _assert_close(s_w.mean(axis=0), df_w * v_mat, rtol=0.0, atol=0.35)

    # 6. Inverse-Wishart
    df_iw = 10.0
    s_iw = so.dist.sample_multivariate("invwishart", {"df": df_iw, "scale": v_mat}, n, seed=106)
    assert s_iw.shape == (n, 3, 3)
    for i in range(40):
        _assert_close(s_iw[i], s_iw[i].T, rtol=0.0, atol=1e-12)
        assert float(np.min(np.linalg.eigvalsh(s_iw[i]))) > 0.0
    _assert_close(s_iw.mean(axis=0), v_mat / (df_iw - 3.0 - 1.0), rtol=0.0, atol=0.02)

    # 7 & 8. LKJ Cholesky & LKJ Correlation
    dim_lkj, eta = 4, 2.5
    exp_offdiag_var = 1.0 / (2.0 * eta + dim_lkj - 1.0)
    s_lkjc = so.dist.sample_multivariate("lkj_cholesky", {"dim": dim_lkj, "eta": eta}, n, seed=107)
    assert s_lkjc.shape == (n, dim_lkj, dim_lkj)
    _assert_close(np.triu(s_lkjc[:40], k=1), 0.0, rtol=0.0, atol=1e-15)
    assert np.all(np.diagonal(s_lkjc[:40], axis1=1, axis2=2) > 0.0)
    rs_from_chol = np.einsum("nij,nkj->nik", s_lkjc, s_lkjc)
    _assert_close(np.diagonal(rs_from_chol[:40], axis1=1, axis2=2), 1.0, rtol=0.0, atol=1e-13)
    assert abs(float(np.mean(rs_from_chol[:, 0, 1]))) < 0.02
    assert abs(float(np.var(rs_from_chol[:, 0, 1])) - exp_offdiag_var) < 0.015

    s_lkj = so.dist.sample_multivariate("lkj_corr", {"dim": dim_lkj, "eta": eta}, n, seed=108)
    assert s_lkj.shape == (n, dim_lkj, dim_lkj)
    for i in range(40):
        _assert_close(s_lkj[i], s_lkj[i].T, rtol=0.0, atol=1e-13)
        _assert_close(np.diag(s_lkj[i]), np.ones(dim_lkj), rtol=0.0, atol=1e-13)
        assert float(np.min(np.linalg.eigvalsh(s_lkj[i]))) > 0.0
    assert abs(float(np.mean(s_lkj[:, 0, 1]))) < 0.02
    assert abs(float(np.var(s_lkj[:, 0, 1])) - exp_offdiag_var) < 0.015

    # 9. Matrix Normal (row-major vec covariance == U \otimes V)
    m_mat = np.array([[1.0, -0.5, 2.0], [0.3, 1.2, -1.0]])
    u_cov = np.array([[1.5, 0.4], [0.4, 1.2]])
    v_cov = np.array([[2.0, -0.3, 0.2], [-0.3, 1.1, 0.5], [0.2, 0.5, 1.6]])
    s_mn = so.dist.sample_multivariate(
        "matrix_normal", {"mean": m_mat, "row_cov": u_cov, "col_cov": v_cov}, n, seed=109
    )
    assert s_mn.shape == (n, 2, 3)
    _assert_close(s_mn.mean(axis=0), m_mat, rtol=0.0, atol=0.08)
    _assert_close(
        np.cov(s_mn.reshape(n, 6), rowvar=False), np.kron(u_cov, v_cov), rtol=0.0, atol=0.12
    )


@pytest.mark.parametrize(
    ("kind", "z", "kwargs"),
    [
        ("identity", np.array([-1.2, 0.0, 2.5]), {}),
        ("exp", np.array([-1.5, 0.3, 1.8]), {}),
        ("lower_bound", np.array([-0.7, 0.4, 1.2]), {"low": -3.5}),
        ("upper_bound", np.array([-0.5, 0.8, 1.1]), {"high": 5.0}),
        ("interval", np.array([-1.1, 0.2, 1.7]), {"low": -2.0, "high": 3.5}),
        ("simplex", np.array([-0.6, 0.4, -0.2, 0.9]), {}),
        ("ordered", np.array([-1.0, 0.3, -0.4, 0.7]), {}),
        ("cholesky_corr", np.array([0.3, -0.5, 0.2, 0.4, -0.3, 0.6]), {"dim": 4}),
        ("lower_cholesky_pos_diag", np.array([0.2, -0.4, 0.5, 0.3, -0.2, -0.1]), {"dim": 3}),
    ],
)
def test_dist_bijectors_all_9_variants_roundtrip_and_fd_jacobian(
    kind: str, z: np.ndarray, kwargs: dict[str, Any]
) -> None:
    fwd = so.dist.bijector_forward(kind, z, **kwargs)
    x = fwd["constrained"]
    ldj = float(fwd["log_det_jacobian"])
    z_rt = so.dist.bijector_inverse(kind, x, **kwargs)
    _assert_close(z_rt, z, rtol=1e-12, atol=1e-12, label=f"bijector roundtrip {kind}")

    # Manifold structural invariants
    if kind == "exp":
        assert np.all(x > 0.0)
    elif kind == "lower_bound":
        assert np.all(x > kwargs["low"])
    elif kind == "upper_bound":
        assert np.all(x < kwargs["high"])
    elif kind == "interval":
        assert np.all((x > kwargs["low"]) & (x < kwargs["high"]))
    elif kind == "simplex":
        assert np.all(x > 0.0)
        _assert_close(float(np.sum(x)), 1.0, rtol=0.0, atol=1e-14)
    elif kind == "ordered":
        assert np.all(np.diff(x) > 0.0)
    elif kind == "cholesky_corr":
        d = kwargs["dim"]
        chol = np.zeros((d, d))
        idx = 0
        for i in range(d):
            for j in range(i + 1):
                chol[i, j] = x[idx]
                idx += 1
        assert np.all(np.diag(chol) > 0.0)
        _assert_close(np.diag(chol @ chol.T), np.ones(d), rtol=0.0, atol=1e-14)
    elif kind == "lower_cholesky_pos_diag":
        d = kwargs["dim"]
        diag_vals = [x[i * (i + 1) // 2 + i] for i in range(d)]
        assert all(v > 0.0 for v in diag_vals)

    # Central finite-difference log|det(J)| verification
    def free_coords(val: np.ndarray) -> np.ndarray:
        if kind == "simplex":
            return val[:-1]
        if kind == "cholesky_corr":
            d = kwargs["dim"]
            return np.array([val[i * (i + 1) // 2 + j] for i in range(1, d) for j in range(i)])
        return val

    eps = 1e-6
    m = len(z)
    jac = np.zeros((m, m))
    for col in range(m):
        zp = z.copy()
        zm = z.copy()
        zp[col] += eps
        zm[col] -= eps
        fp = free_coords(so.dist.bijector_forward(kind, zp, **kwargs)["constrained"])
        fm = free_coords(so.dist.bijector_forward(kind, zm, **kwargs)["constrained"])
        jac[:, col] = (fp - fm) / (2.0 * eps)
    _, ldj_fd = np.linalg.slogdet(jac)
    _assert_close(ldj, float(ldj_fd), rtol=1e-7, atol=1e-7, label=f"bijector ldj {kind}")


def test_dist_bijector_invalid_domain_errors() -> None:
    for kind, bad_x, kw in [
        ("exp", [-1.0], {}),
        ("lower_bound", [1.0], {"low": 2.0}),
        ("upper_bound", [5.0], {"high": 3.0}),
        ("interval", [1.0], {"low": 1.0, "high": 2.0}),
        ("simplex", [0.3, 0.3, 0.3], {}),
        ("ordered", [1.0, 3.0, 2.0], {}),
        ("cholesky_corr", [1.0, 0.5], {"dim": 3}),
    ]:
        with pytest.raises((so.StatOxideError, ValueError)):
            so.dist.bijector_inverse(kind, bad_x, **kw)


@pytest.mark.parametrize("dim", [2, 3, 4, 5])
@pytest.mark.parametrize("eta", [0.5, 1.0, 2.5, 5.0])
def test_dist_lkj_log_normalizer_exact(dim: int, eta: float) -> None:
    # Lewandowski-Kurowicka-Joe (2009) Eq. (16)
    expected = -sum(
        (dim - k)
        * (
            (2.0 * eta - 2.0 + dim - k) * math.log(2.0)
            + float(sc.betaln(eta + 0.5 * (dim - 1 - k), eta + 0.5 * (dim - 1 - k)))
        )
        for k in range(1, dim)
    )
    _assert_close(so.dist.lkj_log_normalizer(dim, eta), expected, rtol=1e-13, atol=1e-13)


# =============================================================================
# Pillar C: `statoxide.linalg` (ALL 17 newly bound functions + SciPy regimes)
# =============================================================================


def test_linalg_lu_family_and_overflow_safe_logdet() -> None:
    rng = np.random.default_rng(2026)
    a = rng.standard_normal((10, 10))
    b1 = rng.standard_normal(10)
    b2 = rng.standard_normal((10, 4))

    _assert_close(so.linalg.lu_solve(a, b1), sla.solve(a, b1), rtol=1e-12, atol=1e-12)
    _assert_close(so.linalg.lu_solve(a, b2), sla.solve(a, b2), rtol=1e-12, atol=1e-12)
    _assert_close(so.linalg.lu_inverse(a), sla.inv(a), rtol=1e-12, atol=1e-12)
    _assert_close(so.linalg.lu_det(a), float(sla.det(a)), rtol=1e-12, atol=1e-12)

    sgn_so, lad_so = so.linalg.lu_log_abs_det(a)
    sgn_np, lad_np = np.linalg.slogdet(a)
    assert sgn_so == float(sgn_np)
    _assert_close(lad_so, float(lad_np), rtol=1e-13, atol=1e-13)

    # Overflow-safe log_abs_det where det > 1e308
    a_big = 10.0 * np.eye(400) + 0.01 * rng.standard_normal((400, 400))
    sgn_b, lad_b = so.linalg.lu_log_abs_det(a_big)
    sgn_bn, lad_bn = np.linalg.slogdet(a_big)
    assert sgn_b == float(sgn_bn)
    _assert_close(lad_b, float(lad_bn), rtol=1e-12, atol=1e-12)

    # 1x1 and singular matrix rejection
    _assert_close(so.linalg.lu_solve(np.array([[3.5]]), np.array([7.0])), np.array([2.0]))
    singular = np.array([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(so.StatOxideError):
        so.linalg.lu_solve(singular, np.array([1.0, 2.0]))
    with pytest.raises(so.StatOxideError):
        so.linalg.lu_inverse(singular)


def test_linalg_cholesky_solve_and_inverse() -> None:
    rng = np.random.default_rng(2027)
    m = rng.standard_normal((12, 12))
    spd = m.T @ m + 0.25 * np.eye(12)
    b1 = rng.standard_normal(12)
    b2 = rng.standard_normal((12, 3))

    _assert_close(
        so.linalg.cholesky_solve(spd, b1),
        sla.solve(spd, b1, assume_a="pos"),
        rtol=1e-12,
        atol=1e-12,
    )
    _assert_close(
        so.linalg.cholesky_solve(spd, b2),
        sla.solve(spd, b2, assume_a="pos"),
        rtol=1e-12,
        atol=1e-12,
    )
    inv_so = so.linalg.cholesky_inverse(spd)
    _assert_close(inv_so, sla.inv(spd), rtol=1e-12, atol=1e-12)
    _assert_close(inv_so, inv_so.T, rtol=0.0, atol=1e-13)

    # Ill-conditioned SPD (cond ~= 1e6)
    q_orth, _ = sla.qr(rng.standard_normal((8, 8)))
    spd_ill = q_orth @ np.diag(np.geomspace(1.0, 1e-6, 8)) @ q_orth.T
    spd_ill = 0.5 * (spd_ill + spd_ill.T)
    b_ill = rng.standard_normal(8)
    _assert_close(
        so.linalg.cholesky_solve(spd_ill, b_ill),
        sla.solve(spd_ill, b_ill, assume_a="pos"),
        rtol=1e-9,
        atol=1e-9,
    )

    # Non-SPD matrix rejected cleanly
    indef = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(so.StatOxideError):
        so.linalg.cholesky_solve(indef, np.array([1.0, 1.0]))
    with pytest.raises(so.StatOxideError):
        so.linalg.cholesky_inverse(indef)


def test_linalg_svd_solve_ls_cond_and_rank() -> None:
    rng = np.random.default_rng(2028)
    for shape in ((14, 5), (5, 14), (8, 8), (1, 1)):
        x = rng.standard_normal(shape)
        res = so.linalg.svd(x)
        u, s, vt = res["u"], res["s"], res["vt"]
        _, s_ref, _ = sla.svd(x, full_matrices=False)
        k = min(shape)
        assert u.shape == (shape[0], k)
        assert s.shape == (k,)
        assert vt.shape == (k, shape[1])
        _assert_close(u @ np.diag(s) @ vt, x, rtol=1e-12, atol=1e-12)
        _assert_close(u.T @ u, np.eye(k), rtol=1e-12, atol=1e-12)
        _assert_close(vt @ vt.T, np.eye(k), rtol=1e-12, atol=1e-12)
        _assert_close(s, s_ref, rtol=1e-12, atol=1e-12)
        _assert_close(so.linalg.svd_cond(x), float(np.linalg.cond(x)), rtol=1e-11)
        assert so.linalg.svd_rank(x) == k

    # Rank-deficient minimum-norm least squares
    u0 = rng.standard_normal((16, 3))
    v0 = rng.standard_normal((3, 7))
    x_rd = u0 @ v0
    y_rd = rng.standard_normal(16)
    x_ls = so.linalg.svd_solve_ls(x_rd, y_rd)
    x_ref = sla.lstsq(x_rd, y_rd)[0]
    _assert_close(x_ls, x_ref, rtol=1e-11, atol=1e-11)
    assert so.linalg.svd_rank(x_rd) == 3

    # Explicit rank tolerance & zero matrix & ill-conditioned Hilbert(8)
    d_mat = np.diag([10.0, 1.0, 1e-4, 1e-9])
    assert so.linalg.svd_rank(d_mat, tol=1e-3) == 2
    assert so.linalg.svd_rank(d_mat, tol=1e-6) == 3
    assert so.linalg.svd_rank(np.zeros((4, 4))) == 0
    assert np.isposinf(so.linalg.svd_cond(np.zeros((4, 4))))

    h8 = sla.hilbert(8)
    _assert_close(so.linalg.svd_cond(h8), float(np.linalg.cond(h8)), rtol=1e-6)


def test_linalg_sym_eig_sqrt_psd() -> None:
    rng = np.random.default_rng(2029)
    m = rng.standard_normal((8, 8))
    spd = m.T @ m + 0.5 * np.eye(8)
    r_spd = so.linalg.sym_eig_sqrt_psd(spd)
    _assert_close(r_spd, r_spd.T, rtol=0.0, atol=1e-13)
    _assert_close(r_spd @ r_spd, spd, rtol=1e-12, atol=1e-12)
    _assert_close(r_spd, sla.sqrtm(spd).real, rtol=1e-11, atol=1e-11)

    # Singular rank-3 PSD matrix
    u = rng.standard_normal((6, 3))
    psd = u @ u.T
    r_psd = so.linalg.sym_eig_sqrt_psd(psd)
    _assert_close(r_psd, r_psd.T, rtol=0.0, atol=1e-13)
    _assert_close(r_psd @ r_psd, psd, rtol=1e-12, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(r_psd))) >= -1e-13
    _assert_close(so.linalg.sym_eig_sqrt_psd(np.zeros((4, 4))), np.zeros((4, 4)), atol=1e-15)


def test_linalg_solve_discrete_sylvester() -> None:
    rng = np.random.default_rng(2030)
    a = np.array([[0.5, 0.2, -0.1], [-0.1, 0.4, 0.25], [0.05, -0.15, 0.35]])
    b = np.array(
        [
            [0.3, -0.2, 0.1, 0.0],
            [0.1, 0.55, 0.0, -0.1],
            [0.0, 0.15, 0.45, 0.2],
            [-0.05, 0.0, 0.1, 0.4],
        ]
    )
    q = rng.standard_normal((3, 4))
    x = so.linalg.solve_discrete_sylvester(a, b, q)
    _assert_close(x - a @ x @ b, q, rtol=1e-12, atol=1e-12)

    # Independent verification via Kronecker system (I - B^T \otimes A) vec(X) = vec(Q)
    k_sys = np.eye(12) - np.kron(b.T, a)
    x_ref = sla.solve(k_sys, q.reshape(-1, order="F")).reshape((3, 4), order="F")
    _assert_close(x, x_ref, rtol=1e-12, atol=1e-12)

    # Consistency with solve_discrete_lyapunov when B = A^T
    q_sym = rng.standard_normal((3, 3))
    q_sym = q_sym.T @ q_sym + np.eye(3)
    x_syl = so.linalg.solve_discrete_sylvester(a, a.T, q_sym)
    x_lyap = so.linalg.solve_discrete_lyapunov(a, q_sym)
    _assert_close(x_syl, x_lyap, rtol=1e-12, atol=1e-12)


def test_linalg_kronecker_khatri_rao_and_woodbury() -> None:
    rng = np.random.default_rng(2031)
    a = rng.standard_normal((3, 4))
    b = rng.standard_normal((5, 2))
    c = rng.standard_normal((4, 2))
    d = rng.standard_normal((2, 3))

    _assert_close(so.linalg.kronecker(a, b), np.kron(a, b), rtol=1e-14, atol=1e-14)
    # Mixed-product identity: (A \otimes B)(C \otimes D) == (AC) \otimes (BD)
    _assert_close(
        so.linalg.kronecker(a, b) @ so.linalg.kronecker(c, d),
        so.linalg.kronecker(a @ c, b @ d),
        rtol=1e-12,
        atol=1e-12,
    )

    b2 = rng.standard_normal((5, 4))
    kr = so.linalg.khatri_rao(a, b2)
    _assert_close(kr, sla.khatri_rao(a, b2), rtol=1e-14, atol=1e-14)
    # Identity: (A \odot B)^T (A \odot B) == (A^T A) * (B^T B)
    _assert_close(kr.T @ kr, (a.T @ a) * (b2.T @ b2), rtol=1e-12, atol=1e-12)

    # Woodbury identity: (A + U C V)^{-1}
    m = rng.standard_normal((8, 8))
    a_mat = m.T @ m + np.eye(8)
    a_inv = sla.inv(a_mat)
    u = rng.standard_normal((8, 3))
    c_mat = np.array([[2.5, 0.4, -0.2], [0.4, 1.8, 0.3], [-0.2, 0.3, 1.4]])
    v = rng.standard_normal((3, 8))
    w_so = so.linalg.woodbury_update(a_inv, u, sla.inv(c_mat), v)
    w_ref = sla.inv(a_mat + u @ c_mat @ v)
    _assert_close(w_so, w_ref, rtol=1e-12, atol=1e-12)


def test_linalg_sparse_csc_spd_cg_and_cholesky() -> None:
    rng = np.random.default_rng(2032)
    # 2D 5-point finite-difference Laplacian SPD system (20x20 = 400 unknowns)
    nx = 20
    l1 = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(nx, nx), format="csc")
    i1 = sp.eye(nx, format="csc")
    l2 = (
        sp.kron(i1, l1, format="csc")
        + sp.kron(l1, i1, format="csc")
        + 0.05 * sp.eye(nx * nx, format="csc")
    ).tocsc()
    rhs = rng.standard_normal(nx * nx)
    x_ref = spla.spsolve(l2, rhs)

    x_cg = so.linalg.sparse_csc_solve_spd_cg(
        l2.shape[0], l2.shape[1], l2.indptr, l2.indices, l2.data, rhs, tol=1e-12, max_iter=5000
    )
    x_chol = so.linalg.sparse_csc_solve_spd_cholesky(
        l2.shape[0], l2.shape[1], l2.indptr, l2.indices, l2.data, rhs
    )
    _assert_close(x_cg, x_ref, rtol=1e-10, atol=1e-10)
    _assert_close(x_chol, x_ref, rtol=1e-12, atol=1e-12)

    # Non-SPD sparse matrix rejected cleanly
    indef_csc = sp.csc_matrix(np.array([[1.0, 3.0], [3.0, 1.0]]))
    with pytest.raises(so.StatOxideError):
        so.linalg.sparse_csc_solve_spd_cholesky(
            2, 2, indef_csc.indptr, indef_csc.indices, indef_csc.data, np.array([1.0, 1.0])
        )


# =============================================================================
# Pillar D: `statoxide.formula` (ALL 9 newly bound symbols + live R parity)
# =============================================================================


@requires_r
def test_formula_encoding_out_of_sample_vs_r_and_tables() -> None:
    rng = np.random.default_rng(401)
    df_train = pd.DataFrame(
        {
            "y": rng.standard_normal(45),
            "x1": rng.uniform(0.0, 10.0, 45),
            "x2": rng.normal(5.0, 2.0, 45),
            "cat": np.resize(["A", "B", "C"], 45),
        }
    )
    df_test = pd.DataFrame(
        {
            "x1": np.array([1.2, 4.5, 8.7, 2.9]),
            "x2": np.array([3.0, 6.5, 9.0, 4.1]),
            "cat": ["B", "C", "A", "B"],
        }
    )

    formula_str = "y ~ scale(x2) + center(x1) + bs(x1, df=4) + ns(x2, df=3) + poly(x1, 2) + C(cat)"
    enc = so.formula.fit_formula(formula_str, df_train)
    assert isinstance(enc, so.formula.FormulaEncoding)
    assert enc.has_intercept is True
    assert enc.n_cols == 14
    assert enc.raw == formula_str
    assert len(enc.col_names) == 14

    tr_pd = enc.transform(df_test)
    assert tr_pd["y"] is None
    assert tr_pd["kept_rows"] == [0, 1, 2, 3]

    # Exact parity across Polars, PyArrow, and dict inputs
    tr_pl = enc.transform(pl.from_pandas(df_test))
    tr_pa = enc.transform(pa.Table.from_pandas(df_test))
    _assert_close(tr_pl["x"], tr_pd["x"], rtol=0.0, atol=1e-15)
    _assert_close(tr_pa["x"], tr_pd["x"], rtol=0.0, atol=1e-15)

    # Parity vs live R model.matrix(delete.response(terms(fit)), newdata)
    fmt = lambda arr: ",".join(f"{float(v):.17g}" for v in arr)
    r_res = _run_r_json(
        f"""
library(splines)
df_tr <- data.frame(
  y = c({fmt(df_train["y"])}),
  x1 = c({fmt(df_train["x1"])}),
  x2 = c({fmt(df_train["x2"])}),
  cat = factor(c({",".join(repr(s) for s in df_train["cat"])}))
)
df_te <- data.frame(
  x1 = c({fmt(df_test["x1"])}),
  x2 = c({fmt(df_test["x2"])}),
  cat = factor(c({",".join(repr(s) for s in df_test["cat"])}), levels = levels(df_tr[["cat"]]))
)
fit <- lm(y ~ scale(x2) + scale(x1, scale=FALSE) + bs(x1, df=4) + ns(x2, df=3) + poly(x1, 2) + cat, data=df_tr)
mm <- model.matrix(delete.response(terms(fit)), data=df_te)
cat(sprintf('{{"mm":%s}}', to_json_mat(mm)))
"""
    )
    _assert_close(tr_pd["x"], np.array(r_res["mm"]), rtol=1e-13, atol=1e-13)

    # Missing policies & unseen categorical level -> StatOxideError
    df_na = df_test.copy()
    df_na.loc[1, "x1"] = np.nan
    tr_omit = enc.transform(df_na, missing="omit")
    assert tr_omit["kept_rows"] == [0, 2, 3]
    tr_prop = enc.transform(df_na, missing="propagate")
    assert tr_prop["kept_rows"] == [0, 1, 2, 3]
    assert np.isnan(tr_prop["x"][1, 2])
    with pytest.raises(so.StatOxideError):
        enc.transform(df_na, missing="raise")

    df_unseen = pd.DataFrame({"x1": [2.0], "x2": [5.0], "cat": ["UNSEEN"]})
    with pytest.raises(so.StatOxideError):
        enc.transform(df_unseen)


@requires_r
def test_formula_bspline_natural_spline_and_poly_out_of_sample_vs_r() -> None:
    rng = np.random.default_rng(402)
    x_train = np.sort(rng.uniform(-2.0, 5.0, size=60))
    x_in = np.array([-1.5, 0.0, 1.25, 3.7, 4.8])
    x_extrap = np.array([-3.5, -2.5, -1.0, 1.5, 5.0, 6.2, 8.0])

    fmt = lambda arr: ",".join(f"{float(v):.17g}" for v in arr)
    r_res = _run_r_json(
        f"""
library(splines)
xt <- c({fmt(x_train)})
xi <- c({fmt(x_in)})
xe <- c({fmt(x_extrap)})
bs0 <- bs(xt, df=6, degree=3, intercept=FALSE)
bs1 <- bs(xt, df=6, degree=3, intercept=TRUE)
bs2 <- bs(xt, df=5, degree=2, intercept=FALSE)
ns0 <- ns(xt, df=5, intercept=FALSE)
ns1 <- ns(xt, df=5, intercept=TRUE)
po_o <- poly(xt, degree=4, raw=FALSE)
po_r <- poly(xt, degree=4, raw=TRUE)
cat(sprintf(
  '{{"bs0":%s,"bs1":%s,"bs2":%s,"ns0":%s,"ns1":%s,"po_o":%s,"po_r":%s}}',
  to_json_mat(predict(bs0, xi)),
  to_json_mat(predict(bs1, xi)),
  to_json_mat(predict(bs2, xi)),
  to_json_mat(predict(ns0, xe)),
  to_json_mat(predict(ns1, xe)),
  to_json_mat(predict(po_o, xe)),
  to_json_mat(predict(po_r, xe))
))
"""
    )

    # BSplineBasis
    bs0 = so.formula.fit_bspline_basis(x_train, df=6, degree=3, include_intercept=False)
    bs1 = so.formula.fit_bspline_basis(x_train, df=6, degree=3, include_intercept=True)
    bs2 = so.formula.fit_bspline_basis(x_train, df=5, degree=2, include_intercept=False)
    assert isinstance(bs0, so.formula.BSplineBasis)
    assert bs0.df == 6 and bs0.degree == 3 and bs0.include_intercept is False
    assert bs0.boundary_knots == (float(x_train.min()), float(x_train.max()))
    assert len(bs0.interior_knots) == 3
    assert len(bs0.knots) == len(bs0.interior_knots) + 2 * (bs0.degree + 1)
    _assert_close(bs0.eval(x_in), np.array(r_res["bs0"]), rtol=1e-13, atol=1e-13)
    _assert_close(bs1.eval(x_in), np.array(r_res["bs1"]), rtol=1e-13, atol=1e-13)
    _assert_close(bs2.eval(x_in), np.array(r_res["bs2"]), rtol=1e-13, atol=1e-13)
    # Partition of unity when include_intercept=True
    _assert_close(bs1.eval(x_in).sum(axis=1), np.ones(len(x_in)), rtol=0.0, atol=1e-14)

    # NaturalSplineBasis (including linear extrapolation & analytic second derivative)
    ns0 = so.formula.fit_natural_spline_basis(x_train, df=5, include_intercept=False)
    ns1 = so.formula.fit_natural_spline_basis(x_train, df=5, include_intercept=True)
    assert isinstance(ns0, so.formula.NaturalSplineBasis)
    assert ns0.df == 5 and ns0.include_intercept is False
    assert ns0.boundary_knots == (float(x_train.min()), float(x_train.max()))
    assert len(ns0.interior_knots) == 4
    _assert_close(ns0.eval(x_extrap), np.array(r_res["ns0"]), rtol=1e-13, atol=1e-13)
    _assert_close(ns1.eval(x_extrap), np.array(r_res["ns1"]), rtol=1e-13, atol=1e-13)

    eps = 1e-5
    x_inner = np.linspace(-1.0, 4.0, 12)
    d2_ana = ns0.eval_second_deriv(x_inner)
    d2_fd = (ns0.eval(x_inner + eps) - 2.0 * ns0.eval(x_inner) + ns0.eval(x_inner - eps)) / (eps**2)
    _assert_close(d2_ana, d2_fd, rtol=1e-5, atol=1e-5)
    # Exact zero second derivative outside boundary knots (natural linear extrapolation)
    x_outside = np.array([-6.0, -2.5, 5.5, 10.0])
    np.testing.assert_array_equal(ns0.eval_second_deriv(x_outside), np.zeros((4, 5)))

    # PolyState (orthogonal & raw)
    po_o = so.formula.fit_poly_basis(x_train, degree=4, raw=False)
    po_r = so.formula.fit_poly_basis(x_train, degree=4, raw=True)
    assert isinstance(po_o, so.formula.PolyState)
    assert po_o.degree == 4 and po_o.raw is False
    assert po_r.degree == 4 and po_r.raw is True
    _assert_close(po_o.eval(x_extrap), np.array(r_res["po_o"]), rtol=1e-12, atol=1e-12)
    _assert_close(po_r.eval(x_extrap), np.array(r_res["po_r"]), rtol=1e-12, atol=1e-12)
    # Training-set column orthonormality for orthogonal polynomial basis
    p_train = po_o.eval(x_train)
    _assert_close(p_train.T @ p_train, np.eye(4), rtol=1e-12, atol=1e-12)


@requires_r
def test_formula_contrast_matrix_vs_r() -> None:
    r_res = _run_r_json(
        """
cat(sprintf(
  '{"treat0":%s,"treat2":%s,"sum":%s,"helmert":%s,"poly":%s}',
  to_json_mat(contr.treatment(4, base=1)),
  to_json_mat(contr.treatment(4, base=3)),
  to_json_mat(contr.sum(4)),
  to_json_mat(contr.helmert(4)),
  to_json_mat(contr.poly(4))
))
"""
    )
    c_t0 = so.formula.contrast_matrix("treatment", 4, ref_level=0)
    c_t2 = so.formula.contrast_matrix("treatment", 4, ref_level=2)
    c_sum = so.formula.contrast_matrix("sum", 4)
    c_hlm = so.formula.contrast_matrix("helmert", 4)
    c_ply = so.formula.contrast_matrix("poly", 4)
    c_full = so.formula.contrast_matrix("treatment", 4, full_rank=True)

    _assert_close(c_t0["matrix"], np.array(r_res["treat0"]), rtol=1e-14, atol=1e-14)
    _assert_close(c_t2["matrix"], np.array(r_res["treat2"]), rtol=1e-14, atol=1e-14)
    _assert_close(c_sum["matrix"], np.array(r_res["sum"]), rtol=1e-14, atol=1e-14)
    _assert_close(c_hlm["matrix"], np.array(r_res["helmert"]), rtol=1e-14, atol=1e-14)
    _assert_close(c_ply["matrix"], np.array(r_res["poly"]), rtol=1e-14, atol=1e-14)
    _assert_close(c_full["matrix"], np.eye(4), rtol=0.0, atol=1e-15)
    assert len(c_t0["names"]) == 3 and len(c_full["names"]) == 4


# =============================================================================
# Pillar E: `statoxide.optim` (ALL 14 new solvers + SciPy & sklearn parity)
# =============================================================================


def _rosen(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def _rosen_grad(x: np.ndarray) -> np.ndarray:
    g = np.zeros_like(x)
    g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
    g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
    return g


def _rosen_hvp(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    n = len(x)
    h = np.zeros((n, n))
    for i in range(n - 1):
        h[i, i] += 1200.0 * x[i] ** 2 - 400.0 * x[i + 1] + 2.0
        h[i, i + 1] += -400.0 * x[i]
        h[i + 1, i] += -400.0 * x[i]
        h[i + 1, i + 1] += 200.0
    return h @ v


def _himmelblau(x: np.ndarray) -> float:
    return float((x[0] ** 2 + x[1] - 11.0) ** 2 + (x[0] + x[1] ** 2 - 7.0) ** 2)


def _himmelblau_grad(x: np.ndarray) -> np.ndarray:
    a = x[0] ** 2 + x[1] - 11.0
    b = x[0] + x[1] ** 2 - 7.0
    return np.array([4.0 * x[0] * a + 2.0 * b, 2.0 * a + 4.0 * x[1] * b])


def _beale(x: np.ndarray) -> float:
    x0, x1 = x[0], x[1]
    return float(
        (1.5 - x0 + x0 * x1) ** 2 + (2.25 - x0 + x0 * x1**2) ** 2 + (2.625 - x0 + x0 * x1**3) ** 2
    )


def _powell_quartic(x: np.ndarray) -> float:
    return float(
        (x[0] + 10.0 * x[1]) ** 2
        + 5.0 * (x[2] - x[3]) ** 2
        + (x[1] - 2.0 * x[2]) ** 4
        + 10.0 * (x[0] - x[3]) ** 4
    )


def test_optim_brent_root_scipy_benchmark_suite() -> None:
    # Absorbs all 160 SciPy _tstutils (original + Alefeld-Potra-Shi) root benchmarks
    total = 0
    for collection in ("original", "aps"):
        for tc in _get_scipy_root_tests(collection):
            f_raw = tc["f"]
            args = tc.get("args", ())
            f = lambda x, _f=f_raw, _a=args: float(_f(x, *_a))
            a = float(tc.get("a", tc.get("x0")))
            b = float(tc.get("b", tc.get("x1")))
            root_ref = float(tc["root"])
            got = so.optim.brent_root(f, a, b, tol=1e-12, max_iter=200)
            assert abs(got - root_ref) < 1e-8 or abs(f(got)) < 1e-8
            total += 1
    assert total >= 160

    # Direct parity with scipy.optimize.brentq & invalid bracket error
    cubic = lambda x: x**3 - 2.0 * x - 5.0
    _assert_close(
        so.optim.brent_root(cubic, 2.0, 3.0, tol=1e-13),
        float(sopt.brentq(cubic, 2.0, 3.0, xtol=1e-14, rtol=1e-14)),
        rtol=1e-12,
    )
    with pytest.raises(so.StatOxideError):
        so.optim.brent_root(lambda x: x**2 + 1.0, -1.0, 1.0)


def test_optim_1d_brent_min_and_golden_section_min() -> None:
    cases = [
        (lambda x: (x - 1.7) ** 2 + 0.5 * math.cos(3.0 * x), 0.0, 3.0),
        (lambda x: math.exp(x) - 3.0 * x, -1.0, 4.0),
        (lambda x: (x - 2.345) ** 4 + 0.1 * (x - 2.345) ** 2, 0.0, 5.0),
    ]
    for f, a, b in cases:
        ref = sopt.minimize_scalar(f, bounds=(a, b), method="bounded", options={"xatol": 1e-13})
        xb, fb = so.optim.brent_min(f, a, b, tol=1e-12)
        xg, fg = so.optim.golden_section_min(f, a, b, tol=1e-12)
        _assert_close(xb, float(ref.x), rtol=1e-7, atol=1e-7)
        _assert_close(fb, float(ref.fun), rtol=1e-12, atol=1e-12)
        _assert_close(xg, float(ref.x), rtol=1e-7, atol=1e-7)
        _assert_close(fg, float(ref.fun), rtol=1e-12, atol=1e-12)


def test_optim_derivative_free_nelder_mead_and_powell() -> None:
    x0_r = np.array([-1.2, 1.0])
    nm_r = so.optim.nelder_mead(_rosen, x0_r, tol=1e-10, max_iter=5000)
    assert nm_r["converged"] is True
    _assert_close(nm_r["x"], np.ones(2), rtol=1e-6, atol=1e-6)
    assert nm_r["value"] < 1e-12

    nm_beale = so.optim.nelder_mead(_beale, np.array([1.0, 1.0]), tol=1e-10, max_iter=5000)
    assert nm_beale["converged"] is True
    _assert_close(nm_beale["x"], np.array([3.0, 0.5]), rtol=1e-6, atol=1e-6)

    pw_r = so.optim.powell(_rosen, x0_r, tol=1e-10, max_iter=2000)
    assert pw_r["converged"] is True
    _assert_close(pw_r["x"], np.ones(2), rtol=1e-6, atol=1e-6)

    pw_q = so.optim.powell(
        _powell_quartic, np.array([3.0, -1.0, 0.0, 1.0]), tol=1e-10, max_iter=5000
    )
    assert pw_q["converged"] is True
    assert pw_q["value"] < 1e-12
    _assert_close(pw_q["x"], np.zeros(4), rtol=0.0, atol=1e-3)


def test_optim_bfgs_and_lbfgs_analytic_and_fd() -> None:
    x0_r = np.array([-1.2, 1.0])
    sp_r = sopt.minimize(_rosen, x0_r, jac=_rosen_grad, method="BFGS", tol=1e-12)

    bfgs_ana = so.optim.minimize_bfgs(_rosen, x0_r, grad=_rosen_grad, tol=1e-10)
    bfgs_fd = so.optim.minimize_bfgs(_rosen, x0_r, grad=None, tol=1e-8)
    assert bfgs_ana["converged"] is True and bfgs_fd["converged"] is True
    _assert_close(bfgs_ana["x"], sp_r.x, rtol=1e-8, atol=1e-8)
    _assert_close(bfgs_fd["x"], sp_r.x, rtol=1e-5, atol=1e-5)

    x0_6 = np.array([-1.2, 1.0, -1.2, 1.0, -1.2, 1.0])
    lbfgs_ana = so.optim.minimize_lbfgs(
        _rosen, x0_6, grad=_rosen_grad, m=10, tol=1e-10, max_iter=1000
    )
    assert lbfgs_ana["converged"] is True
    _assert_close(lbfgs_ana["x"], np.ones(6), rtol=1e-8, atol=1e-8)

    lbfgs_h_ana = so.optim.minimize_lbfgs(
        _himmelblau, np.array([0.0, 0.0]), grad=_himmelblau_grad, tol=1e-10
    )
    lbfgs_h_fd = so.optim.minimize_lbfgs(_himmelblau, np.array([0.0, 0.0]), grad=None, tol=1e-8)
    assert lbfgs_h_ana["converged"] is True and lbfgs_h_fd["converged"] is True
    _assert_close(lbfgs_h_ana["x"], np.array([3.0, 2.0]), rtol=1e-8, atol=1e-8)
    _assert_close(lbfgs_h_fd["x"], np.array([3.0, 2.0]), rtol=1e-5, atol=1e-5)


def test_optim_lbfgs_b_box_constrained_analytic_and_fd() -> None:
    q = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, -0.4], [0.5, -0.4, 2.0]])
    c = np.array([-6.0, 2.0, -5.0])
    quad_f = lambda x: float(0.5 * x @ q @ x + c @ x)
    quad_g = lambda x: q @ x + c

    lo = [0.0, -0.5, None]
    hi = [1.0, 2.0, 1.5]
    x0 = np.array([0.5, 0.5, 0.0])
    sp_res = sopt.minimize(
        quad_f,
        x0,
        jac=quad_g,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0), (-0.5, 2.0), (None, 1.5)],
        options={"ftol": 1e-15, "gtol": 1e-13},
    )
    lb_ana = so.optim.minimize_lbfgs_b(quad_f, x0, lower=lo, upper=hi, grad=quad_g, tol=1e-11)
    lb_fd = so.optim.minimize_lbfgs_b(quad_f, x0, lower=lo, upper=hi, grad=None, tol=1e-9)
    assert lb_ana["converged"] is True and lb_fd["converged"] is True
    _assert_close(lb_ana["x"], sp_res.x, rtol=1e-9, atol=1e-9)
    _assert_close(lb_fd["x"], sp_res.x, rtol=1e-6, atol=1e-6)

    # Box-constrained Rosenbrock with active upper bound x[0] <= 0.5
    sp_rb = sopt.minimize(
        _rosen,
        np.array([0.0, 0.0]),
        jac=_rosen_grad,
        method="L-BFGS-B",
        bounds=[(-2.0, 0.5), (-2.0, 2.0)],
        options={"ftol": 1e-15, "gtol": 1e-13},
    )
    lb_rb = so.optim.minimize_lbfgs_b(
        _rosen,
        np.array([0.0, 0.0]),
        lower=np.array([-2.0, -2.0]),
        upper=np.array([0.5, 2.0]),
        grad=_rosen_grad,
        tol=1e-10,
    )
    assert lb_rb["converged"] is True
    _assert_close(lb_rb["x"], sp_rb.x, rtol=1e-8, atol=1e-8)


def test_optim_trust_region_ncg_rosenbrock_and_high_dim() -> None:
    x0_r = np.array([-1.2, 1.0])
    tr_r = so.optim.minimize_trust_region_ncg(
        _rosen, _rosen_grad, _rosen_hvp, x0_r, tol=1e-10, max_iter=500
    )
    sp_r = sopt.minimize(
        _rosen, x0_r, jac=_rosen_grad, hessp=_rosen_hvp, method="trust-ncg", tol=1e-10
    )
    assert tr_r["converged"] is True
    _assert_close(tr_r["x"], sp_r.x, rtol=1e-8, atol=1e-8)

    # 40-dimensional SPD convex quadratic
    rng = np.random.default_rng(99)
    a_hd = rng.standard_normal((40, 40))
    h_hd = a_hd.T @ a_hd + 2.0 * np.eye(40)
    b_hd = rng.standard_normal(40)
    x_true = sla.solve(h_hd, b_hd, assume_a="pos")
    tr_hd = so.optim.minimize_trust_region_ncg(
        lambda x: float(0.5 * x @ h_hd @ x - b_hd @ x),
        lambda x: h_hd @ x - b_hd,
        lambda x, v: h_hd @ v,
        np.zeros(40),
        tol=1e-10,
        max_iter=200,
    )
    assert tr_hd["converged"] is True
    _assert_close(tr_hd["x"], x_true, rtol=1e-9, atol=1e-9)


def test_optim_levenberg_marquardt_analytic_and_fd() -> None:
    # Exponential decay nonlinear least squares
    t = np.linspace(0.0, 4.0, 30)
    y_obs = 2.5 * np.exp(-0.7 * t) + 0.4 + 0.01 * np.sin(5.0 * t)
    exp_res = lambda p: p[0] * np.exp(-p[1] * t) + p[2] - y_obs
    exp_jac = lambda p: np.column_stack(
        [np.exp(-p[1] * t), -p[0] * t * np.exp(-p[1] * t), np.ones_like(t)]
    )

    x0 = np.array([1.5, 0.3, 0.1])
    sp_lm = sopt.least_squares(
        exp_res, x0, jac=exp_jac, method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14
    )
    lm_ana = so.optim.minimize_levenberg_marquardt(exp_res, x0, jacobian=exp_jac, tol=1e-12)
    lm_fd = so.optim.minimize_levenberg_marquardt(exp_res, x0, jacobian=None, tol=1e-10)
    assert lm_ana["converged"] is True and lm_fd["converged"] is True
    _assert_close(lm_ana["x"], sp_lm.x, rtol=1e-10, atol=1e-10)
    _assert_close(lm_fd["x"], sp_lm.x, rtol=1e-8, atol=1e-8)

    # Rosenbrock residual system
    lm_rosen = so.optim.minimize_levenberg_marquardt(
        lambda x: np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]]),
        np.array([-1.2, 1.0]),
        tol=1e-12,
    )
    assert lm_rosen["converged"] is True
    _assert_close(lm_rosen["x"], np.ones(2), rtol=1e-10, atol=1e-10)


def test_optim_project_simplex_kkt_and_optimality() -> None:
    rng = np.random.default_rng(505)
    cases = [
        (np.array([1.2, -0.3, 0.8, 2.5, 0.1]), 1.0),
        (np.array([-10.0, -5.0, -2.0]), 1.0),
        (np.array([1000.0, 1000.5, 999.8]), 1.0),
        (np.array([0.2, 0.3, 0.5]), 1.0),
        (np.array([1.0, 2.0, 3.0, 4.0]), 2.5),
        (rng.standard_normal(20), 0.75),
    ]
    for v, radius in cases:
        p = so.optim.project_simplex(v, radius=radius)
        assert np.all(p >= -1e-15)
        _assert_close(float(np.sum(p)), radius, rtol=1e-12, atol=1e-12)
        # Exact KKT condition: p_i == max(v_i - tau, 0) for common threshold tau
        pos = p > 1e-13
        tau = float(np.mean(v[pos] - p[pos]))
        _assert_close(p, np.maximum(v - tau, 0.0), rtol=1e-12, atol=1e-12)
        # Strict Euclidean distance minimality vs random simplex points
        d_opt = float(np.sum((p - v) ** 2))
        rand_pts = rng.dirichlet(np.ones(len(v)), size=200) * radius
        d_rand = np.sum((rand_pts - v) ** 2, axis=1)
        assert float(np.min(d_rand)) >= d_opt - 1e-12


def test_optim_lambda_max_and_elastic_net_path_vs_sklearn() -> None:
    rng = np.random.default_rng(606)
    n, p = 80, 12
    x = rng.standard_normal((n, p))
    beta_true = np.array([2.0, -1.5, 0.0, 0.8, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 1.1, 0.0])
    y = 1.3 + x @ beta_true + 0.5 * rng.standard_normal(n)

    alpha = 0.7
    lmax = so.optim.compute_lambda_max(x, y, alpha=alpha, standardize=False, fit_intercept=True)
    xc = x - x.mean(axis=0)
    yc = y - y.mean()
    lmax_exact = float(np.max(np.abs(xc.T @ yc)) / (n * alpha))
    _assert_close(lmax, lmax_exact, rtol=1e-13, atol=1e-14)

    # Exact KKT threshold: beta == 0 above lmax, non-zero below lmax
    r_above = so.optim.solve_elastic_net_cd(x, y, lmax * (1.0 + 1e-6), alpha=alpha, tol=1e-12)
    r_below = so.optim.solve_elastic_net_cd(x, y, lmax * 0.98, alpha=alpha, tol=1e-12)
    assert float(np.max(np.abs(r_above["coef"]))) == 0.0
    assert float(np.max(np.abs(r_below["coef"]))) > 1e-4

    # Warm-started ElasticNet path vs sklearn.linear_model.enet_path
    lams = np.geomspace(lmax, lmax * 0.01, 15)
    path_so = so.optim.solve_elastic_net_path(
        x, y, lams, alpha=alpha, standardize=False, fit_intercept=True, tol=1e-12
    )
    _, coefs_sk, _ = enet_path(xc, yc, l1_ratio=alpha, alphas=lams, tol=1e-12, max_iter=20_000)
    assert np.all(path_so["converged"])
    _assert_close(path_so["coefs"], coefs_sk.T, rtol=1e-9, atol=1e-9)

    # Standardized + weighted + non-negative path matches per-lambda CD solves
    x_scaled = x * np.geomspace(0.05, 50.0, p) + 2.0
    w = rng.uniform(0.5, 2.0, size=n)
    lmax_sw = so.optim.compute_lambda_max(
        x_scaled, y, alpha=0.5, standardize=True, fit_intercept=True, weights=w
    )
    lams_sw = np.geomspace(lmax_sw, lmax_sw * 0.05, 6)
    path_sw = so.optim.solve_elastic_net_path(
        x_scaled,
        y,
        lams_sw,
        alpha=0.5,
        standardize=True,
        fit_intercept=True,
        non_negative=True,
        weights=w,
        tol=1e-11,
    )
    assert float(np.min(path_sw["coefs"])) >= 0.0
    for idx, lam in enumerate(lams_sw):
        cd_single = so.optim.solve_elastic_net_cd(
            x_scaled,
            y,
            float(lam),
            alpha=0.5,
            standardize=True,
            fit_intercept=True,
            non_negative=True,
            weights=w,
            tol=1e-12,
        )
        _assert_close(path_sw["coefs"][idx], cd_single["coef"], rtol=1e-9, atol=1e-9)


def test_optim_minimize_fista_lasso_and_simplex_qp() -> None:
    rng = np.random.default_rng(707)
    n, p = 70, 10
    x = rng.standard_normal((n, p))
    xc = x - x.mean(axis=0)
    yc = xc @ np.array(
        [1.5, -1.2, 0.0, 0.7, 0.0, 0.0, -0.4, 0.0, 0.9, 0.0]
    ) + 0.4 * rng.standard_normal(n)
    yc -= yc.mean()

    lam = 0.25
    lasso_f = lambda b: float(0.5 / n * np.sum((xc @ b - yc) ** 2))
    lasso_g = lambda b: (xc.T @ (xc @ b - yc)) / n
    soft_thresh = lambda v, step: np.sign(v) * np.maximum(np.abs(v) - step * lam, 0.0)

    res_fista = so.optim.minimize_fista(
        lasso_f, lasso_g, soft_thresh, np.zeros(p), step_size=0.1, tol=1e-11, max_iter=5000
    )
    res_cd = so.optim.solve_elastic_net_cd(xc, yc, lam, alpha=1.0, fit_intercept=False, tol=1e-12)
    assert res_fista["converged"] is True
    _assert_close(res_fista["x"], res_cd["coef"], rtol=1e-9, atol=1e-9)

    # Simplex-constrained convex QP via FISTA (analytic grad & grad=None FD fallback)
    q = np.array([[3.0, 0.5, -0.2], [0.5, 2.0, 0.4], [-0.2, 0.4, 4.0]])
    c = np.array([-1.0, -2.5, -0.5])
    f_q = lambda z: float(0.5 * z @ q @ z + c @ z)
    g_q = lambda z: q @ z + c
    prox_s = lambda v, _step: so.optim.project_simplex(v, radius=1.0)
    x0 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    r_ana = so.optim.minimize_fista(f_q, g_q, prox_s, x0, step_size=0.2, tol=1e-11, max_iter=2000)
    r_fd = so.optim.minimize_fista(f_q, None, prox_s, x0, step_size=0.2, tol=1e-9, max_iter=2000)
    assert r_ana["converged"] is True and r_fd["converged"] is True
    _assert_close(r_ana["x"], np.array([0.0, 1.0, 0.0]), rtol=0.0, atol=1e-11)
    _assert_close(r_fd["x"], r_ana["x"], rtol=0.0, atol=1e-9)
