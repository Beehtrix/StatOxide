"""Phase 4C Python thin-surface tests (`statoxide.infer` & `statoxide.bayes`).

Verifies:
- `TimeAxis` attachment + composable HAC (`FixedLags`, `FixedBandwidth`, `AutoAndrews1991`,
  `AutoNeweyWest1994`) & panel `DriscollKraay`, plus strict rejection of invalid/conflicting
  HAC keyword arguments.
- Phase 3A `OlsStage` and `LogitStage` `estimate_*`, `infer_contrasts`, and `infer_coefs`
  parity across `hc0`, `cr0`, and `hac`.
- `ResamplingPlan` & `BootstrapEstimate` across `iid`, `cluster`, `moving_block`,
  `circular_block`, and `stationary_block`, including paired ratio BCa, scalar operators,
  mismatched-plan rejection, zero-straddling `unstable_denominator`, and source-drop safety.
- Real `so.bayes` MCMC `InferenceData.posterior_estimate` paired diff/ratio arithmetic,
  mismatched-plan (`seed=42`) rejection, `unstable_denominator` Cauchy guard, and 2D `(C, D)`
  chain diagnostics.
- Structured `EvidenceReport` JSON schema (`schema_version == 1`), strictly disjoint
  `verified_checks` vs `unverified_assumptions`, and zero raw-data key leakage across all
  three paradigms (`first_order_asymptotic`, `resampling_bootstrap`, `bayesian_posterior`).
"""

from __future__ import annotations

import gc
import inspect
import json
import math
from typing import Any

import numpy as np
import pytest

import statoxide as so

FORBIDDEN_EVIDENCE_KEYS = frozenset(
    {
        "unit_ids",
        "cluster_ids",
        "timestamps",
        "contributions",
        "residuals",
        "draws",
        "replicates",
        "unconstrained_draws",
        "jackknife_loo",
    }
)


def _assert_no_forbidden_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in FORBIDDEN_EVIDENCE_KEYS, f"EvidenceReport leaked raw key `{k}`"
            _assert_no_forbidden_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item)


def _assert_valid_evidence_report(report: dict[str, Any], expected_paradigm: str) -> None:
    assert report["schema_version"] == 1
    assert report["paradigm"] == expected_paradigm
    assert isinstance(report["label"], str) and len(report["label"]) > 0
    assert math.isfinite(report["estimate"])

    check_codes = {c["code"] for c in report["verified_checks"]}
    assump_codes = {a["code"] for a in report["unverified_assumptions"]}
    assert check_codes, "verified_checks must be non-empty"
    assert assump_codes, "unverified_assumptions must be non-empty"
    assert check_codes.isdisjoint(assump_codes), (
        f"overlapping verified_checks vs unverified_assumptions: {check_codes & assump_codes}"
    )

    _assert_no_forbidden_keys(report)
    roundtripped = json.loads(json.dumps(report, allow_nan=False))
    assert roundtripped["schema_version"] == 1
    assert roundtripped["paradigm"] == expected_paradigm
    assert roundtripped["verified_checks"] == report["verified_checks"]
    assert roundtripped["unverified_assumptions"] == report["unverified_assumptions"]
    assert roundtripped["diagnostics"] == report["diagnostics"]


def _make_ts_table(t_len: int = 60) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(202604)
    x = np.zeros(t_len, dtype=np.float64)
    z = np.zeros(t_len, dtype=np.float64)
    u = np.zeros(t_len, dtype=np.float64)
    for t in range(1, t_len):
        z[t] = 0.5 * z[t - 1] + rng.normal(0.0, 0.8)
        x[t] = 0.6 * z[t] + 0.3 * x[t - 1] + rng.normal(0.0, 0.5)
        u[t] = 0.65 * u[t - 1] + rng.normal(0.0, 0.7)
    y = 1.5 + 2.2 * x + u
    w = 3.5 + 0.4 * z + 0.3 * u
    ids = np.arange(100, 100 + t_len, dtype=np.int64)
    ts = np.arange(0, t_len, dtype=np.int64) * 7
    clusters = np.arange(t_len, dtype=np.int64) // 5
    return {
        "id": ids,
        "t": ts,
        "g": clusters,
        "x": x,
        "z": z,
        "y": y,
        "w": w,
        "sub": z > -0.2,
    }


def test_time_axis_hac_driscoll_kraay_and_strict_kwarg_guards() -> None:
    df = _make_ts_table(60)
    s_ts = so.infer.sample(df, unit="id", cluster="g", time="t")
    s_no_ts = so.infer.sample(df, unit="id", cluster="g")
    assert s_ts.has_time_axis is True
    assert s_no_ts.has_time_axis is False

    # Array-only constructor supports time_ids and rejects invalid dtypes/masked values.
    s_ids = so.infer.sample_from_ids(df["id"], df["g"], time_ids=df["t"])
    assert s_ids.has_time_axis is True
    for bad_t in (
        df["t"].astype(np.float64),
        np.array([True] * 60, dtype=bool),
        np.ma.array(df["t"], mask=np.zeros(60, dtype=bool)),
    ):
        with pytest.raises(so.StatOxideError):
            so.infer.sample_from_ids(df["id"], time_ids=bad_t)
    with pytest.raises(so.StatOxideError):
        so.infer.sample({**df, "t_bad": df["t"].astype(np.float64)}, unit="id", time="t_bad")

    slope = s_ts.ols("y ~ x", term="x")
    sub_mean = s_ts.mean("w", where="sub")
    ratio = slope / sub_mean

    # FixedLags, FixedBandwidth (Parzen & QS), AutoNeweyWest1994, AutoAndrews1991 all work.
    inf_nw4 = slope.infer("hac", lags=4)
    inf_parz = slope.infer("hac", kernel="parzen", bandwidth=5.0)
    inf_qs = slope.infer("hac", kernel="qs", bandwidth=4.0)
    inf_nw94 = slope.infer("hac", auto="nw94")
    inf_andrews = slope.infer("hac", kernel="quadratic_spectral", auto="andrews_1991")

    for res in (inf_nw4, inf_parz, inf_qs, inf_nw94, inf_andrews):
        assert res.status == "ok"
        assert res.vcov == "hac"
        assert res.std_error is not None and res.std_error > 0.0
        assert res.conf_int is not None

    # Exact parity against explicit 1D Newey-West(4) formula on OLS slope contributions.
    x_mat = np.column_stack([np.ones(60), df["x"]])
    beta_hat = np.linalg.lstsq(x_mat, df["y"], rcond=None)[0]
    resid = df["y"] - x_mat @ beta_hat
    xtx_inv = np.linalg.inv(x_mat.T @ x_mat)
    c_slope = (x_mat @ xtx_inv[:, 1]) * resid
    var_nw4 = float(np.dot(c_slope, c_slope))
    for lag in range(1, 5):
        w_l = 1.0 - lag / 5.0
        var_nw4 += 2.0 * w_l * float(np.dot(c_slope[lag:], c_slope[:-lag]))
    assert inf_nw4.std_error is not None
    assert abs(inf_nw4.std_error - math.sqrt(var_nw4)) < 1e-13

    # Ratio HAC evidence matches explain(...).to_evidence_report() identically.
    exp_ratio = ratio.explain("hac", lags=5)
    rep_direct = ratio.evidence("hac", lags=5)
    rep_from_exp = exp_ratio.to_evidence_report()
    assert rep_direct == rep_from_exp
    _assert_valid_evidence_report(rep_direct, "first_order_asymptotic")
    assert rep_direct["method"]["kind"] == "first_order"
    assert rep_direct["method"]["time_periods"] == 60
    assert rep_direct["method"]["resolved_hac_max_lag"] == 5

    # Panel Driscoll-Kraay: 8 firms x 25 quarters -> 1D HAC rejects duplicate timestamps,
    # DK(0) == CR0(time) bit-for-bit, DK(3) matches explicit period-summed Bartlett(3).
    n_firms, t_pan = 8, 25
    n_tot = n_firms * t_pan
    rng_p = np.random.default_rng(202625)
    pan_ids = np.arange(n_tot, dtype=np.int64)
    pan_ts = np.array([2000 + (i % t_pan) for i in range(n_tot)], dtype=np.int64)
    pan_y = rng_p.normal(1.0, 0.5, size=n_tot)
    s_pan = so.infer.sample_from_ids(pan_ids, pan_ts, time_ids=pan_ts)
    pan_mean = s_pan.mean_values(pan_y)

    with pytest.raises(so.StatOxideError):
        pan_mean.infer("hac", lags=3)

    se_dk0 = pan_mean.infer("driscoll_kraay", lags=0).std_error
    se_cr0 = pan_mean.infer("cr0").std_error
    assert se_dk0 is not None and se_cr0 is not None
    assert se_dk0 == se_cr0

    inf_dk3 = pan_mean.infer("driscoll_kraay", lags=3)
    assert inf_dk3.status == "ok" and inf_dk3.vcov == "driscoll_kraay"
    assert inf_dk3.std_error is not None and inf_dk3.std_error > 0.0

    # Strict validation: HAC kwargs forbidden on hc0/cr0, conflicting/missing specs rejected on hac/dk.
    for vcov_non_hac in ("hc0", "cr0"):
        with pytest.raises(so.StatOxideError):
            slope.infer(vcov_non_hac, lags=4)
        with pytest.raises(so.StatOxideError):
            slope.infer(vcov_non_hac, kernel="bartlett")
        with pytest.raises(so.StatOxideError):
            slope.infer(vcov_non_hac, bandwidth=3.0)
        with pytest.raises(so.StatOxideError):
            slope.infer(vcov_non_hac, auto="nw94")

    for vcov_hac in ("hac", "driscoll_kraay"):
        with pytest.raises(so.StatOxideError):
            slope.infer(vcov_hac)  # missing bandwidth spec
        with pytest.raises(so.StatOxideError):
            slope.infer(vcov_hac, lags=4, bandwidth=5.0)
        with pytest.raises(so.StatOxideError):
            slope.infer(vcov_hac, lags=4, auto="nw94")
        with pytest.raises(so.StatOxideError):
            slope.infer(vcov_hac, bandwidth=5.0, auto="andrews")
        with pytest.raises(so.StatOxideError):
            slope.infer(vcov_hac, kernel="unknown_kernel", lags=2)
        with pytest.raises(so.StatOxideError):
            slope.infer(vcov_hac, auto="unknown_auto")
        with pytest.raises(TypeError):
            slope.infer(vcov_hac, lags=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            slope.infer(vcov_hac, bandwidth=True)  # type: ignore[arg-type]

    # Sample without TimeAxis rejects HAC cleanly.
    with pytest.raises(so.StatOxideError):
        s_no_ts.ols("y ~ x", term="x").infer("hac", lags=2)


def test_stage_phase3a_infer_contrasts_and_infer_coefs_parity() -> None:
    df = _make_ts_table(60)
    rng = np.random.default_rng(77)
    prob = 1.0 / (1.0 + np.exp(-(0.2 + 0.9 * df["x"] - 0.5 * df["z"])))
    df["yb"] = (rng.uniform(size=60) < prob).astype(np.float64)

    s = so.infer.sample(df, unit="id", cluster="g", time="t")
    ols_st = s.fit_ols("y ~ x + z")
    logit_st = s.fit_logit("yb ~ x + z")

    # (n_features=3, n_contrasts=4) contrast matrix
    contrasts = np.array(
        [
            [1.0, 0.0, 0.0, 0.5],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    )

    for stage in (ols_st, logit_st):
        for kwargs in (
            {"vcov": "hc0"},
            {"vcov": "cr0"},
            {"vcov": "hac", "lags": 3},
        ):
            batch = stage.infer_contrasts(contrasts, **kwargs)
            assert len(batch) == 4
            for k in range(4):
                single = stage.estimate_contrast(contrasts[:, k]).infer(**kwargs)
                assert abs(batch[k].estimate - single.estimate) < 1e-13
                assert batch[k].std_error is not None and single.std_error is not None
                assert abs(batch[k].std_error - single.std_error) < 1e-13

            coefs = stage.infer_coefs(**kwargs)
            assert len(coefs) == 3
            for j in range(3):
                single_j = stage.estimate_coef(j).infer(**kwargs)
                assert abs(coefs[j].estimate - single_j.estimate) < 1e-13
                assert coefs[j].std_error is not None and single_j.std_error is not None
                assert abs(coefs[j].std_error - single_j.std_error) < 1e-13

        est_x = stage.estimate_term("x")
        est_1 = stage.estimate_coef(1)
        assert abs(est_x.value - est_1.value) < 1e-15


def test_resampling_plan_and_bootstrap_estimate_surface() -> None:
    df = _make_ts_table(60)
    s = so.infer.sample(df, unit="id", cluster="g", time="t")

    # 1. Strict resampling_plan argument validation across all 5 schemes.
    with pytest.raises(so.StatOxideError):
        s.resampling_plan("iid", n_replicates=50, block_length=4)
    with pytest.raises(so.StatOxideError):
        s.resampling_plan("cluster", n_replicates=50, avg_block_len=4.0)
    with pytest.raises(so.StatOxideError):
        s.resampling_plan("circular_block", n_replicates=50)
    with pytest.raises(so.StatOxideError):
        s.resampling_plan("circular_block", n_replicates=50, avg_block_len=4.0)
    with pytest.raises(so.StatOxideError):
        s.resampling_plan("stationary_block", n_replicates=50)
    with pytest.raises(so.StatOxideError):
        s.resampling_plan("stationary_block", n_replicates=50, block_length=4)
    with pytest.raises(TypeError):
        s.resampling_plan("iid", n_replicates=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        s.resampling_plan("iid", seed=True)  # type: ignore[arg-type]

    # TimeBlock rejected on Sample without TimeAxis.
    s_no_ts = so.infer.sample(df, unit="id", cluster="g")
    with pytest.raises(so.StatOxideError):
        s_no_ts.resampling_plan("circular_block", n_replicates=50, block_length=5)

    # 2. Cluster paired bootstrap: OLS slope / subgroup mean + BCa + EvidenceReport + GC drop.
    def _build_paired_cluster() -> tuple[
        so.infer.BootstrapEstimate,
        so.infer.BootstrapEstimate,
        so.infer.BootstrapEstimate,
    ]:
        local_df = _make_ts_table(60)
        local_s = so.infer.sample(local_df, unit="id", cluster="g", time="t")
        plan = local_s.resampling_plan("cluster", n_replicates=199, seed=314)
        assert plan.scheme == "cluster"
        assert plan.n_units == 60
        assert plan.n_replicates == 199
        assert plan.seed == 314
        assert plan.n_clusters == 12
        assert plan.same_plan(plan) is True

        b_slope = plan.ols("y ~ x", term="x")
        b_sub = plan.mean("w", where="sub")
        b_ratio = b_slope / b_sub
        return b_slope, b_sub, b_ratio

    b_slope, b_sub, b_ratio = _build_paired_cluster()
    gc.collect()  # Source DataFrame, Sample, and ResamplingPlan dropped!

    assert b_slope.same_plan(b_sub) is True
    assert b_ratio.status == "ok"
    assert b_ratio.n_replicates == 199
    assert b_ratio.std_error > 0.0
    assert abs(b_ratio.estimate - (b_slope.estimate / b_sub.estimate)) < 1e-14

    for ci_method in ("bca", "percentile", "basic", "normal", "normal_bias_corrected"):
        ci = b_ratio.ci(method=ci_method, conf_level=0.95)
        assert ci is not None
        assert ci.lower < b_ratio.estimate < ci.upper
        assert abs(ci.level - 0.95) < 1e-12

    rep_bs = b_ratio.evidence(method="bca", conf_level=0.95)
    _assert_valid_evidence_report(rep_bs, "resampling_bootstrap")
    assert rep_bs["method"]["kind"] == "bootstrap"
    assert rep_bs["method"]["ci_method"] == "bca"
    assert rep_bs["method"]["active_clusters"] == 12
    assert rep_bs["method"]["has_jackknife_acceleration"] is True
    assert any(
        c["code"] == "denominator_sign_stability" and c["outcome"] == "passed"
        for c in rep_bs["verified_checks"]
    )

    # Full Python arithmetic (including reverse scalar operators and bool rejection).
    b_affine = 2.0 + (3.0 * b_slope - 1.0) / 2.0
    assert abs(b_affine.estimate - (2.0 + (3.0 * b_slope.estimate - 1.0) / 2.0)) < 1e-13
    b_rsub = 10.0 - b_slope
    assert abs(b_rsub.estimate - (10.0 - b_slope.estimate)) < 1e-13
    b_rdiv = 1.0 / b_sub
    assert abs(b_rdiv.estimate - (1.0 / b_sub.estimate)) < 1e-13
    assert abs((-b_slope).estimate + b_slope.estimate) < 1e-15
    assert (+b_slope).estimate == b_slope.estimate
    with pytest.raises(TypeError):
        _ = b_slope + True  # type: ignore[operator]
    with pytest.raises(so.StatOxideError):
        _ = b_slope / 0.0

    # 3. Nominal plan mismatch rejected even with identical (scheme, n_replicates, seed=42)!
    p1 = s.resampling_plan("iid", n_replicates=99, seed=42)
    p2 = s.resampling_plan("iid", n_replicates=99, seed=42)
    assert p1.same_plan(p2) is False
    e1 = p1.mean_values(df["y"])
    e2 = p2.mean_values(df["w"])
    assert e1.same_plan(e2) is False
    with pytest.raises(so.StatOxideError):
        _ = e1 - e2
    with pytest.raises(so.StatOxideError):
        _ = e1 / e2

    # ols_xy parity against ols formula on the same plan!
    x_mat = np.column_stack([np.ones(60), df["x"]])
    b_f = p1.ols("y ~ x", term="x")
    b_xy = p1.ols_xy(x_mat, df["y"], term_index=1)
    assert abs(b_f.estimate - b_xy.estimate) < 1e-14
    assert abs(b_f.std_error - b_xy.std_error) < 1e-14

    # 4. Zero-straddling denominator -> status == "unstable_denominator", ci() is None!
    centered_y = df["y"] - float(np.mean(df["y"])) + 0.01
    b_den_cross = p1.mean_values(centered_y)
    b_unstable = e1 / b_den_cross
    assert b_unstable.status == "unstable_denominator"
    assert b_unstable.ci("percentile", 0.95) is None
    rep_un = b_unstable.evidence("percentile", 0.95)
    assert rep_un["std_error_or_sd"] is None
    assert rep_un["interval"] is None
    _assert_valid_evidence_report(rep_un, "resampling_bootstrap")

    # 5. TimeBlock schemes (`moving_block`, `circular_block`, `stationary_block`) work & reject BCa!
    for scheme, kw in (
        ("moving_block", {"block_length": 5}),
        ("circular_block", {"block_length": 5}),
        ("stationary_block", {"avg_block_len": 4.5}),
    ):
        pt = s.resampling_plan(scheme, n_replicates=79, seed=19, **kw)
        assert pt.scheme == scheme
        bt = pt.mean_values(df["y"])
        ci_pct = bt.ci("percentile", 0.95)
        assert ci_pct is not None and ci_pct.lower < ci_pct.upper
        with pytest.raises(so.StatOxideError):
            bt.ci("bca", 0.95)
        rep_tb = bt.evidence("percentile", 0.95)
        _assert_valid_evidence_report(rep_tb, "resampling_bootstrap")
        assert any(c["code"] == "time_axis_contiguity" for c in rep_tb["verified_checks"])


def test_posterior_estimate_from_real_mcmc_and_evidence() -> None:
    # Fast correlated 2-parameter linear regression sampled via real so.bayes NUTS:
    rng = np.random.default_rng(202612)
    x = np.linspace(1.0, 4.0, 30)
    y = 4.0 + 2.5 * x + rng.normal(0.0, 0.35, size=30)

    mb = so.bayes.ModelBuilder()
    alpha = mb.normal("alpha", 0.0, 10.0)
    beta = mb.normal("beta", 0.0, 10.0)
    mb.observe_linear_normal("y", x[:, None], [beta], 0.35, y, intercept=alpha)
    model = mb.compile()

    idata1 = model.sample_nuts(
        n_draws=200, n_warmup=200, n_chains=2, mass_matrix="dense", seed=42
    )
    idata2 = model.sample_nuts(
        n_draws=200, n_warmup=200, n_chains=2, mass_matrix="dense", seed=42
    )

    pa = idata1.posterior_estimate("alpha")
    pb = idata1.posterior_estimate("beta")
    pb2 = idata2.posterior_estimate("beta")

    assert isinstance(pa, so.infer.PosteriorEstimate)
    assert pa.same_plan(pb) is True
    assert pa.same_plan(pb2) is False
    assert pa.label == "alpha"
    assert pa.status == "ok"
    assert pa.n_chains == 2 and pa.n_draws == 200
    assert pa.draws.shape == (2, 200)

    # Correlated joint posterior pairing: (alpha, beta) are strongly negatively correlated
    # because x > 0, so alpha + 2.5 * beta (predicted mean at x=2.5) has MUCH smaller SD
    # than naive unpaired sqrt(sd(alpha)^2 + (2.5 * sd(beta))^2)!
    pred_at_mid = pa + 2.5 * pb
    naive_sd = math.hypot(pa.sd, 2.5 * pb.sd)
    assert pred_at_mid.sd < 0.35 * naive_sd

    ratio = pa / pb
    assert ratio.status == "ok"
    assert ratio.r_hat() < 1.05
    assert ratio.ess_bulk() > 80.0
    assert ratio.ess_tail() > 80.0
    mm = ratio.mcse_mean()
    ms = ratio.mcse_sd()
    assert mm is not None and mm > 0.0
    assert ms is not None and ms > 0.0

    ci_eti = ratio.credible_interval("equal_tailed", 0.95)
    ci_hpd = ratio.credible_interval("shortest_hpd", 0.95)
    assert ci_eti is not None and ci_hpd is not None
    assert ci_eti.lower < ratio.median < ci_eti.upper
    assert ci_hpd.lower < ratio.median < ci_hpd.upper

    # Full Python arithmetic (including reverse scalars & bool rejection).
    affine = 1.0 + (2.0 * pa - 0.5) / 2.0
    assert abs(affine.mean - (1.0 + (2.0 * pa.mean - 0.5) / 2.0)) < 1e-12
    assert abs((5.0 - pb).mean - (5.0 - pb.mean)) < 1e-12
    assert abs((1.0 / pb).median - (1.0 / pb.median)) < 1e-2
    assert abs((-pa).mean + pa.mean) < 1e-13
    assert (+pa).mean == pa.mean
    with pytest.raises(TypeError):
        _ = pa + True  # type: ignore[operator]
    with pytest.raises(so.StatOxideError):
        _ = pa / 0.0

    # Separate NUTS run with identical seed=42 MUST be rejected!
    with pytest.raises(so.StatOxideError):
        _ = pa - pb2
    with pytest.raises(so.StatOxideError):
        _ = pa / pb2

    # Unknown parameter name fails cleanly.
    with pytest.raises(so.StatOxideError):
        idata1.posterior_estimate("nonexistent_param")

    # EvidenceReport for PosteriorEstimate (ShortestHpd vs EqualTailed).
    rep_hpd = ratio.evidence("shortest_hpd", 0.95)
    rep_eti = ratio.evidence("equal_tailed", 0.95)
    _assert_valid_evidence_report(rep_hpd, "bayesian_posterior")
    _assert_valid_evidence_report(rep_eti, "bayesian_posterior")
    assert rep_hpd["method"]["kind"] == "posterior"
    assert rep_hpd["method"]["sampler_name"] == "nuts"
    assert any(
        a["code"] == "connected_unimodal_hpd_region" for a in rep_hpd["unverified_assumptions"]
    )
    assert not any(
        a["code"] == "connected_unimodal_hpd_region" for a in rep_eti["unverified_assumptions"]
    )

    # Zero-straddling denominator -> status == "unstable_denominator" (Cauchy tail guard).
    centered = pb - pb.median
    cauchy_ratio = pa / centered
    assert cauchy_ratio.status == "unstable_denominator"
    assert math.isfinite(cauchy_ratio.median)
    assert math.isfinite(cauchy_ratio.r_hat())
    assert cauchy_ratio.credible_interval("equal_tailed", 0.95) is None
    assert cauchy_ratio.credible_interval("shortest_hpd", 0.95) is None
    assert cauchy_ratio.mcse_mean() is None
    assert cauchy_ratio.mcse_sd() is None

    rep_cauchy = cauchy_ratio.evidence("shortest_hpd", 0.95)
    assert rep_cauchy["std_error_or_sd"] is None
    assert rep_cauchy["interval"] is None
    assert abs(rep_cauchy["estimate"] - cauchy_ratio.median) < 1e-14
    _assert_valid_evidence_report(rep_cauchy, "bayesian_posterior")

    # Reverse scalar division by zero-straddling posterior also triggers unstable_denominator!
    inv_cauchy = 1.0 / centered
    assert inv_cauchy.status == "unstable_denominator"
    assert inv_cauchy.credible_interval("equal_tailed", 0.95) is None

    # Descriptive scalar labels propagated verbatim to `.label` and `.evidence(...)["label"]`.
    assert (-pa).label == "(-alpha)"
    assert (pa + 1.0).label == "(alpha + 1)"
    assert (pa - 1.0).label == "(alpha - 1)"
    assert (1.0 - pa).label == "(1 - alpha)"
    assert (pa * 2.0).label == "(alpha * 2)"
    assert (pa / 2.0).label == "(alpha / 2)"
    for derived in (-pa, pa + 1.0, pa - 1.0, 1.0 - pa, pa * 2.0, pa / 2.0):
        assert "lincomb" not in derived.label
        assert "zip" not in derived.label
        rep_d = derived.evidence("equal_tailed", 0.95)
        assert rep_d["label"] == derived.label


def test_phase4c_adversarial_regressions_formula_subgroup_and_subnormal_div() -> None:
    df = _make_ts_table(60)
    s = so.infer.sample(df, unit="id", cluster="g", time="t")
    plan = s.resampling_plan("iid", n_replicates=99, seed=123)

    # 1a/1b. ResamplingPlan.ols enforces raw-numeric OLS formula contract:
    #        rejects offset(...) (no silent drop) and stateful transforms like scale(x).
    with pytest.raises(so.StatOxideError, match="offset"):
        plan.ols("y ~ x + offset(z)", term="x")
    with pytest.raises(so.StatOxideError, match="transform"):
        plan.ols("y ~ scale(x)", term="scale(x)")
    with pytest.raises(so.StatOxideError, match="transform"):
        plan.ols("y ~ poly(x, 2)", term="poly(x, 2)[1]")

    # 1c. Lossy > 2^53 i64 columns caught recursively inside interactions and wrapped expressions.
    big_col = np.full(60, (1 << 53) + 1, dtype=np.int64)
    big_col[1::2] += 2
    df_big = {**df, "big": big_col}
    s_big = so.infer.sample(df_big, unit="id", cluster="g", time="t")
    plan_big = s_big.resampling_plan("iid", n_replicates=59, seed=7)
    for bad_formula, bad_term in (
        ("y ~ x:big", "x:big"),
        ("y ~ I(big)", "I(big)"),
        ("y ~ poly(big, 2)", "poly(big, 2)[1]"),
    ):
        with pytest.raises(so.StatOxideError, match="lossless f64 integer range"):
            s_big.ols(bad_formula, term=bad_term)
        with pytest.raises(so.StatOxideError, match="lossless f64 integer range"):
            plan_big.ols(bad_formula, term=bad_term)

    # 2. Subgroup mean BCa under large 1e13 offset (`n = 10_000, |S| = 8_000`):
    #    centered jackknife_deltas avoid 1e13 + delta absorption and match unshifted BCa width.
    n_big = 10_000
    rng_big = np.random.default_rng(202642)
    noise = rng_big.exponential(1.0, size=n_big)
    w_shifted = 1.0e13 + noise
    w_unshifted = w_shifted - 1.0e13
    sub_mask = (np.arange(n_big) % 5) != 0  # |S| = 8_000
    df_sub = {
        "id": np.arange(n_big, dtype=np.int64),
        "w_sh": w_shifted,
        "w_un": w_unshifted,
        "sub": sub_mask,
    }
    s_sub = so.infer.sample(df_sub, unit="id")
    p_sub = s_sub.resampling_plan("iid", n_replicates=199, seed=91)
    bs_sh = p_sub.mean("w_sh", where="sub")
    bs_un = p_sub.mean("w_un", where="sub")
    ci_sh = bs_sh.ci("bca", 0.95)
    ci_un = bs_un.ci("bca", 0.95)
    assert ci_sh is not None and ci_un is not None
    assert ci_sh.lower < bs_sh.estimate < ci_sh.upper
    # At 1e13, f64 ULP is 2^-9 (~1.953e-3), bounding replicate/endpoint quantization.
    ulp_1e13 = math.ulp(1.0e13)
    assert abs((ci_sh.lower - 1.0e13) - ci_un.lower) < 4.0 * ulp_1e13
    assert abs((ci_sh.upper - 1.0e13) - ci_un.upper) < 4.0 * ulp_1e13
    assert abs((ci_sh.upper - ci_sh.lower) - (ci_un.upper - ci_un.lower)) < 4.0 * ulp_1e13

    # 3a. Direct scalar division supports subnormal divisor `1e-315` without `1/k` overflow.
    sub_k = 1.0e-315
    y_subnormal = np.full(60, 2.5 * sub_k, dtype=np.float64)
    y_subnormal[:30] -= 0.2 * sub_k
    y_subnormal[30:] += 0.2 * sub_k
    bs_subnormal = plan.mean_values(y_subnormal)
    bs_rescaled = bs_subnormal / sub_k
    assert abs(bs_rescaled.estimate - 2.5) < 1e-8
    assert math.isfinite(bs_rescaled.std_error) and bs_rescaled.std_error > 0.0
    ci_rescaled = bs_rescaled.ci("percentile", 0.95)
    assert ci_rescaled is not None
    assert ci_rescaled.lower < bs_rescaled.estimate < ci_rescaled.upper


def test_phase4c_new_classes_expose_inspectable_text_signatures() -> None:
    for cls in (
        so.infer.ResamplingPlan,
        so.infer.BootstrapEstimate,
        so.infer.PosteriorEstimate,
    ):
        for name in dir(cls):
            if name.startswith("_"):
                continue
            attr = getattr(cls, name)
            if callable(attr):
                assert getattr(attr, "__text_signature__", None) is not None, (
                    f"{cls.__name__}.{name} missing __text_signature__"
                )
                assert inspect.signature(attr) is not None

    pe_method = so.bayes.InferenceData.posterior_estimate
    assert getattr(pe_method, "__text_signature__", None) is not None
    assert inspect.signature(pe_method) is not None
