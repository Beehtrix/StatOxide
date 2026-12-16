"""Comprehensive Step 4 Python AutoInference (`statoxide.infer`) tests.

Covers the 8-row lift fixture, partial-overlap shuffled different-design fixture,
10,000-row NumPy 2.5.5 demo, `q = 2^-53` two-part diagnostic passthrough, reverse
scalar arithmetic, source-drop lifetime independence, ID tampering guards,
denominator stability, degeneracy, single-cluster arms, and failure semantics.
"""

from __future__ import annotations

import gc
import math
from typing import Any

import numpy as np
import pytest

import statoxide as so


def _eight_row_dict() -> dict[str, np.ndarray]:
    ids = np.array([41, 9, 70, 18, 23, 88, 4, 55], dtype=np.int64)
    site = np.array([8, 8, 2, 2, 7, 7, 3, 3], dtype=np.int64)
    t = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    y7 = np.array([4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0], dtype=np.float64)
    late = np.array([2.0, 4.0, 6.0, 5.0, 4.0, 9.0, 4.0, 6.0], dtype=np.float64)
    y30 = y7 + late
    control = t == 0.0
    treated = t == 1.0
    return {
        "id": ids,
        "site": site,
        "t": t,
        "y7": y7,
        "late": late,
        "y30": y30,
        "control": control,
        "treated": treated,
    }


def _var(est: so.infer.Estimate, vcov: str) -> float:
    out = est.infer(vcov)
    assert out.status == "ok"
    assert out.std_error is not None
    return out.std_error * out.std_error


def _cov_polar(a: so.infer.Estimate, b: so.infer.Estimate, vcov: str) -> float:
    return 0.5 * (_var(a + b, vcov) - _var(a, vcov) - _var(b, vcov))


def test_eight_row_lift_joint_cov_and_source_drop() -> None:
    def _build() -> tuple[
        so.infer.Estimate,
        so.infer.Estimate,
        so.infer.Estimate,
        so.infer.Estimate,
        so.infer.Estimate,
    ]:
        df = _eight_row_dict()
        s = so.infer.sample(df, unit="id", cluster="site")
        assert s.n_root == 8
        assert s.n_selected == 8
        assert len(s) == 8
        assert s.has_clusters is True
        assert s.n_clusters == 4

        a = s.ols("y7 ~ t", term="t")
        b = s.ols("y30 ~ t", term="t")
        direct_late = s.ols("late ~ t", term="t")
        m_ctrl = s.mean("late", where="control")
        m_trt = s.mean("late", where="treated")

        assert abs(a.value - 2.0) < 1e-12
        assert abs(b.value - 4.0) < 1e-12
        assert abs(m_ctrl.value - 4.0) < 1e-12

        # Exact 3x3 joint HC0 & CR0 covariances
        assert abs(_var(a, "hc0") - 46.0 / 16.0) < 1e-12
        assert abs(_var(b, "hc0") - 106.0 / 16.0) < 1e-12
        assert abs(_var(m_ctrl, "hc0") - 8.0 / 16.0) < 1e-12
        assert abs(_cov_polar(a, b, "hc0") - 65.0 / 16.0) < 1e-12
        assert abs(_cov_polar(a, m_ctrl, "hc0") - (-8.0 / 16.0)) < 1e-12
        assert abs(_cov_polar(b, m_ctrl, "hc0") - (-16.0 / 16.0)) < 1e-12

        assert abs(_var(a, "cr0") - 6.0 / 16.0) < 1e-12
        assert abs(_var(b, "cr0") - 42.0 / 16.0) < 1e-12
        assert abs(_var(m_ctrl, "cr0") - 8.0 / 16.0) < 1e-12
        assert abs(_cov_polar(a, b, "cr0") - 15.0 / 16.0) < 1e-12
        assert abs(_cov_polar(a, m_ctrl, "cr0") - 0.0) < 1e-12
        assert abs(_cov_polar(b, m_ctrl, "cr0") - (-6.0 / 16.0)) < 1e-12

        delta = b - a
        lift = delta / m_ctrl
        return lift, delta, direct_late, m_ctrl, m_trt

    lift, delta, direct_late, m_ctrl, m_trt = _build()
    gc.collect()  # Source dict and Sample have been dropped.

    hc0 = lift.infer(vcov="hc0", alpha=0.05)
    cr0 = lift.infer(vcov="cr0", alpha=0.05)
    audit = lift.explain(vcov="cr0")

    assert hc0.status == "ok" and cr0.status == "ok"
    assert hc0.vcov == "hc0" and cr0.vcov == "cr0"
    assert abs(hc0.estimate - 0.5) < 1e-12
    assert abs(cr0.estimate - 0.5) < 1e-12
    assert hc0.std_error is not None and cr0.std_error is not None
    assert abs(hc0.std_error**2 - 1.0 / 8.0) < 1e-12
    assert abs(cr0.std_error**2 - 13.0 / 128.0) < 1e-12
    assert hc0.conf_int is not None and cr0.conf_int is not None
    assert hc0.half_width is not None and cr0.half_width is not None
    assert abs((hc0.conf_int.upper - hc0.conf_int.lower) - 2.0 * hc0.half_width) < 1e-14
    assert hc0.ci_resolution_loss is False
    assert hc0.p_value_underflow is False

    # Audit trail fields match Rust exactly.
    assert audit.n_root == 8
    assert audit.union_support_len == 8
    assert audit.union_active_clusters == 4
    assert len(audit.leaves) == 3
    assert len(audit.denominator_checks) == 1
    assert audit.denominator_checks[0].stable is True
    assert len(audit.checked_inputs) >= 3
    assert len(audit.assumptions) >= 3
    d = cr0.to_dict()
    assert abs(d["estimate"] - 0.5) < 1e-12
    assert abs(d["std_error"] - math.sqrt(13.0 / 128.0)) < 1e-12

    # Delta vs direct `late ~ t`
    assert abs(delta.value - direct_late.value) < 1e-12
    assert abs(_var(delta, "hc0") - 11.0 / 8.0) < 1e-12
    assert abs(_var(delta, "cr0") - 9.0 / 8.0) < 1e-12
    assert abs(_var(direct_late, "hc0") - 11.0 / 8.0) < 1e-12
    assert abs(_var(direct_late, "cr0") - 9.0 / 8.0) < 1e-12

    # Disjoint subgroups share clusters: HC0 cov = 0, CR0 cov = 1/8.
    assert abs(_cov_polar(m_ctrl, m_trt, "hc0") - 0.0) < 1e-12
    assert abs(_cov_polar(m_ctrl, m_trt, "cr0") - 1.0 / 8.0) < 1e-12


def test_partial_overlap_shuffled_formula_array_and_id_verification() -> None:
    df = _eight_row_dict()
    s = so.infer.sample(df, unit="id", cluster="site")

    # Subset A: first 6 rows
    df_a = {k: v[:6].copy() for k, v in df.items()}
    s_a = s.select(df_a["id"], data=df_a)
    u = s_a.ols("y7 ~ t", term="t")

    # Subset B: select 7 shuffled rows including root 0, then filter out root 0
    perm7 = [7, 2, 0, 5, 6, 3, 4]
    keep = [True, True, False, True, True, True, True]
    kept_idx = [i for i, k in zip(perm7, keep, strict=True) if k]
    s_b = s.select(df["id"][perm7]).filter(keep)
    df_b = {k: v[kept_idx].copy() for k, v in df.items()}

    # Both parent-sliced table and explicit `data=df_b` match identically.
    v_parent = s_b.ols("y30 ~ t + y7", term="t")
    v_explicit = s_b.ols("y30 ~ t + y7", term="t", data=df_b)

    # Zero-based matrix `ols_xy` matches formula exactly.
    x_b = np.column_stack([np.ones(len(kept_idx)), df_b["t"], df_b["y7"]])
    v_xy = s_b.ols_xy(x_b, df_b["y30"], term_index=1)

    for v in (v_parent, v_explicit, v_xy):
        assert abs(v.value - 221.0 / 114.0) < 1e-12
        assert abs(_var(v, "hc0") - 61_932_271.0 / 28_149_336.0) < 1e-12
        assert abs(_var(v, "cr0") - 83_914_903.0 / 28_149_336.0) < 1e-12

    diff = v_explicit - u
    assert abs(diff.value - (-7.0 / 114.0)) < 1e-12
    assert abs(_var(diff, "hc0") - 97_087_895.0 / 28_149_336.0) < 1e-12
    assert abs(_var(diff, "cr0") - 42_723_359.0 / 28_149_336.0) < 1e-12

    # Wrong ID order in `data=` is caught by verify_table_ids before fitting.
    df_wrong = {k: v.copy() for k, v in df_b.items()}
    df_wrong["id"][0], df_wrong["id"][1] = df_wrong["id"][1], df_wrong["id"][0]
    with pytest.raises(so.StatOxideError):
        s_b.ols("y30 ~ t + y7", term="t", data=df_wrong)

    # In-place mutation of the original table's ID column is caught on reborrow!
    df_mut = _eight_row_dict()
    s_mut = so.infer.sample(df_mut, unit="id", cluster="site")
    df_mut["id"][0], df_mut["id"][1] = df_mut["id"][1], df_mut["id"][0]
    with pytest.raises(so.StatOxideError):
        s_mut.ols("y7 ~ t", term="t")

    # Negative 0-based term_index rejected explicitly.
    with pytest.raises(so.StatOxideError):
        s_b.ols_xy(x_b, df_b["y30"], term_index=-1)


def test_ten_thousand_row_numpy_demo_matches_plan_reference() -> None:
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

    assert abs(a.value - 0.82184611391254) < 1e-10
    assert abs(b.value - 1.44514416855496) < 1e-10
    assert abs(delta.value - 0.62329805464242) < 1e-10
    assert abs(delta.infer("hc0").std_error - 0.11843328239848) < 1e-10
    assert abs(m.value - 8.99817853185798) < 1e-10
    lift_hc0 = lift.infer("hc0")
    assert abs(lift_hc0.estimate - 0.06926935850802) < 1e-10
    assert abs(lift_hc0.std_error - 0.01361312252075) < 1e-10


def test_q_fixture_two_part_precision_and_diagnostic_passthrough() -> None:
    q = 2.0**-53
    ids = np.arange(128, dtype=np.int64)
    clusters = ids // 2
    x = np.tile([0.875, 1.125, 0.875, 1.125 + 4.0 * q], 32)
    y = np.tile([0.875, 1.125, 0.875, 1.125], 32)
    df = {"id": ids, "g": clusters, "x": x, "y": y, "d": x - y}

    s = so.infer.sample(df, unit="id", cluster="g")
    mx = s.mean("x")
    my = s.mean("y")
    md = s.mean("d")

    # Direct `mean(x)` with CR0 and null=1.0: estimate & null both display as 1.0,
    # yet native z=8.0, CI=[1.0, 1.0 + 2^-52], ci_resolution_loss=False, and diagnostics
    # must pass through verbatim without recomputation.
    out_cr = mx.infer("cr0", alpha=0.05, null=1.0)
    exp_cr = mx.explain("cr0", alpha=0.05, null=1.0)
    assert out_cr.status == "ok"
    assert out_cr.estimate == 1.0
    assert out_cr.null == 1.0
    assert out_cr.std_error is not None and abs(out_cr.std_error - q / 8.0) < 1e-28
    assert out_cr.statistic is not None and abs(out_cr.statistic - 8.0) < 1e-12
    assert out_cr.p_value is not None and abs(out_cr.p_value - 1.2441921148543513e-15) < 1e-26
    assert out_cr.conf_int is not None
    assert out_cr.conf_int.as_tuple() == (1.0, 1.0 + 2.0**-52)
    assert out_cr.ci_resolution_loss is False
    assert out_cr.half_width is not None and out_cr.half_width > 0.0
    assert any("two-part center" in msg for msg in out_cr.diagnostics)
    assert any("two-part center" in msg for msg in exp_cr.diagnostics)

    # Regular HC0 control has no spurious low-limb warning and |z| < 1e-12.
    out_hc = mx.infer("hc0", alpha=0.05, null=1.0)
    assert out_hc.status == "ok"
    assert out_hc.statistic is not None and abs(out_hc.statistic) < 1e-12
    assert not any("two-part center" in msg for msg in out_hc.diagnostics)

    # Composed expressions agree identically with direct `mean(x - y)`.
    for expr in (md, mx - my, (md + 1.0) - 1.0):
        assert expr.value == q
        hc = expr.infer("hc0")
        cr = expr.infer("cr0")
        assert hc.statistic is not None and abs(hc.statistic - math.sqrt(128.0 / 3.0)) < 1e-12
        assert cr.statistic is not None and abs(cr.statistic - 8.0) < 1e-12
    for expr in (mx - 1.0, -(1.0 - mx)):
        assert expr.value == q
        cr = expr.infer("cr0")
        assert cr.statistic is not None and abs(cr.statistic - 8.0) < 1e-12

    # Separate check: positive half_width below 0.5 ulp collapses endpoints -> ci_resolution_loss=True.
    s4 = so.infer.sample_from_ids([0, 1, 2, 3])
    collapsed = s4.from_contributions(1e16, [0.125, -0.125, 0.125, -0.125], label="big").infer(
        "hc0", null=1e16
    )
    assert collapsed.status == "ok"
    assert collapsed.ci_resolution_loss is True
    assert collapsed.conf_int is not None and collapsed.conf_int.as_tuple() == (1e16, 1e16)
    assert collapsed.half_width is not None and collapsed.half_width > 0.0
    assert any("collapsed" in msg for msg in collapsed.diagnostics)


def test_arithmetic_reverse_ops_denominator_stability_degeneracy_and_failures() -> None:
    df = _eight_row_dict()
    s1 = so.infer.sample(df, unit="id", cluster="site")
    s2 = so.infer.sample(df, unit="id", cluster="site")  # Distinct root with identical keys!
    a1 = s1.ols("y7 ~ t", term="t")
    a2 = s2.ols("y7 ~ t", term="t")
    m1 = s1.mean("late", where="control")

    # 1. Mixed roots fail explicitly.
    with pytest.raises(so.StatOxideError):
        _ = a1 - a2

    # 2. Reverse scalar operators & unary ops.
    assert abs((10.0 - a1).value - 8.0) < 1e-12
    assert abs((10.0 + a1).value - 12.0) < 1e-12
    assert abs((3.0 * a1).value - 6.0) < 1e-12
    assert abs((-a1).value - (-2.0)) < 1e-12
    assert abs((+a1).value - 2.0) < 1e-12
    assert abs((a1 / 2.0).value - 1.0) < 1e-12
    inv_m = 1.0 / m1
    assert abs(inv_m.value - 0.25) < 1e-12
    assert abs(_var(inv_m, "hc0") - (8.0 / 16.0) / (4.0**4)) < 1e-12

    # 3. Exact cancellation -> Degenerate with None for absent fields.
    zero = a1 - a1
    deg = zero.infer("hc0")
    assert deg.status == "degenerate"
    assert deg.std_error == 0.0
    assert deg.conf_int is None
    assert deg.half_width is None
    assert deg.statistic is None
    assert deg.p_value is None
    assert deg.log_p_value is None

    # 4. Exact zero division fails immediately; bool/non-numeric arithmetic raises TypeError.
    with pytest.raises(so.StatOxideError):
        _ = a1 / 0.0
    with pytest.raises(so.StatOxideError):
        _ = 1.0 / zero
    with pytest.raises(so.StatOxideError):
        _ = a1 + float("nan")
    with pytest.raises(TypeError):
        _ = a1 + True  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = True - a1  # type: ignore[operator]

    # 5. Unstable denominator crossing zero (design & level switching + cancellation priority).
    s4 = so.infer.sample_from_ids([1, 2, 3, 4], [0, 0, 1, 1])
    x_leaf = s4.mean_values([1.25, 1.25, 1.25, 1.25])
    y_leaf = s4.mean_values([2.25, 2.25, 0.25, 0.25])
    ratio = x_leaf / y_leaf
    assert ratio.infer("hc0", alpha=0.05).status == "ok"
    for bad in (ratio.infer("cr0", alpha=0.05), ratio.infer("hc0", alpha=0.01)):
        assert bad.status == "unstable_denominator"
        assert bad.std_error is None
        assert bad.conf_int is None
        assert bad.statistic is None
        assert bad.p_value is None
        assert bad.denominator_checks[0].stable is False
    # Unstable denominator takes precedence over exact cancellation.
    assert (ratio - ratio).infer("cr0", alpha=0.05).status == "unstable_denominator"
    assert (0.0 * ratio).infer("cr0", alpha=0.05).status == "unstable_denominator"

    # 6. Single-cluster arm: HC0 ok (var = 10/9), CR0 raises StatOxideError for both OLS & mean diff.
    df_arm = {
        "id": np.arange(8, dtype=np.int64),
        "g": np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64),
        "t": np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        "y": np.array([1.0, 3.0, 3.0, 5.0, 5.0, 7.0, 7.0, 9.0]),
        "ctrl": np.array([True, True, False, False, False, False, False, False]),
        "trt": np.array([False, False, True, True, True, True, True, True]),
    }
    s_arm = so.infer.sample(df_arm, unit="id", cluster="g")
    ols_arm = s_arm.ols("y ~ t", term="t")
    mean_arm = s_arm.mean("y", where="trt") - s_arm.mean("y", where="ctrl")
    for est in (ols_arm, mean_arm):
        assert abs(est.value - 4.0) < 1e-12
        assert abs(_var(est, "hc0") - 10.0 / 9.0) < 1e-12
        with pytest.raises(so.StatOxideError):
            est.infer("cr0")
        with pytest.raises(so.StatOxideError):
            est.explain("cr0")

    # 7. Paired binary OLS row-order CR0 invariance (n = 64).
    n = 64
    p_ids = np.arange(n, dtype=np.int64)
    p_g = p_ids // 2
    s_pair = so.infer.sample_from_ids(p_ids, p_g)
    order, t_rev, y_rev = [], [], []
    for pair in range(n // 2):
        base = float(pair + 1)
        order.extend([2 * pair + 1, 2 * pair])
        t_rev.extend([1.0, 0.0])
        y_rev.extend([base + 2.0, base])
    s_rev = s_pair.select(order)
    e_rev = s_rev.ols_xy(np.column_stack([np.ones(n), t_rev]), y_rev, term_index=1)
    assert abs(e_rev.value - 2.0) < 1e-12
    assert e_rev.infer("cr0").status == "degenerate"
    assert e_rev.infer("cr0").std_error == 0.0

    # 8. Explicit vcov required & unsupported vcov / missing / invalid types rejected.
    with pytest.raises(TypeError):
        a1.infer()  # type: ignore[call-arg]
    for bad_vcov in ("hc1", "ols", "cluster", "cr1", "hac"):
        with pytest.raises(so.StatOxideError):
            a1.infer(bad_vcov)
    s_noclust = so.infer.sample_from_ids([1, 2, 3, 4])
    with pytest.raises(so.StatOxideError):
        s_noclust.mean_values([1.0, 2.0, 3.0, 4.0]).infer("cr0")
    with pytest.raises(so.StatOxideError):
        so.infer.sample_from_ids([1, 1, 2, 3])  # duplicate IDs
    with pytest.raises(so.StatOxideError):
        so.infer.sample_from_ids([1.0, 2.0, 3.0, 4.0])  # float IDs
    with pytest.raises(so.StatOxideError):
        so.infer.sample_from_ids([True, False])  # bool IDs
    with pytest.raises(so.StatOxideError):
        s1.mean("late", where="t")  # non-bool column as where
    with pytest.raises(so.StatOxideError):
        s1.mean("late", where=[1, 0, 1, 0, 1, 0, 1, 0])  # int mask as where

    # 9. Same-leaf restriction precedence (both orders -> structural InsufficientObservations).
    r_a = a1.with_cr0_restriction("structural", 1).with_cr0_numerical_uncertainty("ambiguous")
    r_b = a1.with_cr0_numerical_uncertainty("ambiguous").with_cr0_restriction("structural", 1)
    for r in (r_a, r_b):
        assert r.infer("hc0").status == "ok"
        with pytest.raises(so.StatOxideError, match="(?i)insufficient"):
            r.infer("cr0")

    # 10. Custom from_contributions producer composed with native OLS.
    y7_vals = df["y7"]
    late_vals = df["late"]
    x_bar = float(np.mean(late_vals))
    y_bar = float(np.mean(y7_vals))
    r_hat = x_bar / y_bar
    signed = (late_vals - r_hat * y7_vals) / (len(y7_vals) * y_bar)
    custom = so.infer.Estimate.from_contributions(s1, r_hat, signed, label="custom_ratio")
    native = s1.mean("late") / s1.mean("y7")
    for vcov in ("hc0", "cr0"):
        assert abs(_var(custom - a1, vcov) - _var(native - a1, vcov)) < 1e-12


def test_arrow_dataframe_interop_when_available() -> None:
    df = _eight_row_dict()
    for mod_name, ctor in (
        ("polars", lambda m, d: m.DataFrame(d)),
        ("pyarrow", lambda m, d: m.table(d)),
        ("pandas", lambda m, d: m.DataFrame(d)),
    ):
        try:
            mod = __import__(mod_name)
        except ImportError:
            continue
        tbl = ctor(mod, df)
        s = so.infer.sample(tbl, unit="id", cluster="site")
        lift = (s.ols("y30 ~ t", term="t") - s.ols("y7 ~ t", term="t")) / s.mean(
            "late", where="control"
        )
        assert abs(lift.value - 0.5) < 1e-12
        assert abs(_var(lift, "hc0") - 1.0 / 8.0) < 1e-12
        assert abs(_var(lift, "cr0") - 13.0 / 128.0) < 1e-12


def test_masked_array_rejection_all_paths() -> None:
    ids = [1, 2, 3, 4]
    clusters = [1, 1, 2, 2]
    y = np.array([1.0, 2.0, 3.0, 999.0])
    x = np.ones((4, 1))
    keep = [True, True, True, False]
    s = so.infer.sample_from_ids(ids, clusters)

    def masked(data):
        return np.ma.array(data, mask=[False, False, False, True])

    class SubMasked(np.ma.MaskedArray):
        pass

    with pytest.raises(so.StatOxideError):
        so.infer.sample_from_ids(masked(ids))
    with pytest.raises(so.StatOxideError):
        so.infer.sample_from_ids(ids, masked(clusters))
    with pytest.raises(so.StatOxideError):
        s.select(masked(ids))
    with pytest.raises(so.StatOxideError):
        s.filter(masked([True] * 4))
    with pytest.raises(so.StatOxideError):
        s.mean_values(masked(y))
    with pytest.raises(so.StatOxideError):
        s.mean_values(np.ma.array(y, mask=False))
    with pytest.raises(so.StatOxideError):
        s.mean_values(masked(y).view(SubMasked))
    with pytest.raises(so.StatOxideError):
        s.ols_xy(x, masked(y), 0)
    with pytest.raises(so.StatOxideError):
        s.ols_xy(np.ma.array(x, mask=[[0], [0], [0], [1]]), y, 0)
    with pytest.raises(so.StatOxideError):
        s.from_contributions(2.0, masked(y))
    with pytest.raises(so.StatOxideError):
        s.from_contributions(np.ma.masked, y)
    with pytest.raises(so.StatOxideError):
        so.infer.sample({"id": masked(ids)}, "id")
    with pytest.raises(so.StatOxideError):
        so.infer.sample({"id": ids, "y": masked(y)}, "id").mean("y")
    with pytest.raises(so.StatOxideError):
        so.infer.sample({"id": ids, "y": y, "k": masked([True] * 4)}, "id").mean("y", where="k")

    # Explicit data= override and mutated table reborrow also reject MaskedArray.
    d_mut: dict[str, object] = {"id": np.array(ids, dtype=np.int64), "y": y.copy()}
    s_mut = so.infer.sample(d_mut, "id")
    with pytest.raises(so.StatOxideError):
        s_mut.mean("y", data={"id": ids, "y": masked(y)})
    d_mut["y"] = masked(y)
    with pytest.raises(so.StatOxideError):
        s_mut.mean("y")

    # Masked scalar constant in arithmetic/infer/explain also fails cleanly.
    est = s.mean_values(y)
    with pytest.raises(so.StatOxideError):
        _ = est + np.ma.masked
    with pytest.raises(so.StatOxideError):
        est.infer("hc0", null=np.ma.masked)

    # Valid explicit subset & dense ndarray path remains exact.
    assert abs(s.filter(keep).mean_values(y[:3]).value - 2.0) < 1e-12


def test_strict_bool_rejection_and_numpy_scalar_acceptance() -> None:
    ids = [1, 2, 3, 4]
    y = np.array([1.0, 2.0, 3.0, 999.0])
    x2 = np.column_stack([np.ones(4), [0.0, 0.0, 1.0, 1.0]])
    s = so.infer.sample_from_ids(ids, [1, 1, 2, 2])
    est = s.mean_values(y)

    # Mixed bool+int in ID/cluster columns and raw ID vectors rejected.
    with pytest.raises(so.StatOxideError):
        so.infer.sample_from_ids([True, 2, 3, 4])
    with pytest.raises(so.StatOxideError):
        so.infer.sample({"id": [True, 2, 3, 4]}, "id")
    with pytest.raises(so.StatOxideError):
        so.infer.sample({"id": ids, "g": [True, 1, 2, 2]}, "id", "g")

    # bool / np.bool_ / None / float rejected for integer indices and scalar parameters.
    for bad_idx in (True, False, np.bool_(True), 0.0, -1, None):
        with pytest.raises((TypeError, so.StatOxideError)):
            s.ols_xy(x2, y, bad_idx)  # type: ignore[arg-type]
    with pytest.raises((TypeError, so.StatOxideError)):
        est.with_cr0_restriction("msg", True)  # type: ignore[arg-type]

    for bad_scalar in (True, False, np.bool_(True), None):
        with pytest.raises((TypeError, so.StatOxideError)):
            est.infer("hc0", null=bad_scalar)  # type: ignore[arg-type]
        with pytest.raises((TypeError, so.StatOxideError)):
            est.infer("hc0", alpha=bad_scalar)  # type: ignore[arg-type]
        with pytest.raises((TypeError, so.StatOxideError)):
            est.explain("hc0", null=bad_scalar)  # type: ignore[arg-type]
        with pytest.raises((TypeError, so.StatOxideError)):
            est.explain("hc0", alpha=bad_scalar)  # type: ignore[arg-type]
        with pytest.raises((TypeError, so.StatOxideError)):
            s.from_contributions(bad_scalar, [0.0, 0.0, 0.0, 0.0])  # type: ignore[arg-type]

    # Genuine NumPy numeric scalars remain accepted.
    slope = s.ols_xy(x2, y, np.int64(1))
    assert abs(slope.value - 499.5) < 1e-12
    inf = est.infer("hc0", alpha=np.float64(0.05), null=np.float64(1.0))
    assert inf.status == "ok"
    assert inf.null == 1.0
    exp = est.explain("hc0", alpha=np.float32(0.05), null=np.int64(1))
    assert exp.null == 1.0

    # Excluded missing rows via where succeed; included missing rows fail.
    keep = [True, True, True, False]
    d = so.infer.sample({"id": ids, "y": [1.0, 2.0, 3.0, float("nan")], "k": keep}, "id")
    assert abs(d.mean("y", where="k").value - 2.0) < 1e-12
    assert abs(d.ols("y ~ 1", "(Intercept)", where="k").value - 2.0) < 1e-12
    with pytest.raises(so.StatOxideError):
        d.mean("y")
    with pytest.raises(so.StatOxideError):
        d.mean("y", data={"id": ids[::-1], "y": y})

    # Inspectable Python signatures expose exact defaults (0.05, 0.0) and required vcov.
    import inspect

    for method in (est.infer, est.explain):
        sig = inspect.signature(method)
        assert sig.parameters["vcov"].default is inspect.Parameter.empty
        assert sig.parameters["alpha"].default == 0.05
        assert sig.parameters["null"].default == 0.0


def test_table_read_reuse_and_stress_workloads() -> None:
    # 1. Table-read instrumentation: 2 OLS + 1 mean perform zero additional Arrow table reads
    #    during composition, HC0/CR0 switching, alpha/null changes, and explain().
    #    (Internal Rust solver invocation counts are separately asserted in `so-reg` unit tests.)
    class SpyTable:
        def __init__(self, inner: object) -> None:
            self._inner = inner
            self.reads = 0

        def __arrow_c_stream__(self, requested_schema=None):
            self.reads += 1
            return self._inner.__arrow_c_stream__(requested_schema)

    try:
        import pyarrow as pa
    except ImportError:
        pa = None

    if pa is not None:
        spy = SpyTable(pa.table(_eight_row_dict()))
        s = so.infer.sample(spy, unit="id", cluster="site")
        assert spy.reads == 1
        a = s.ols("y7 ~ t", term="t")
        assert spy.reads == 2
        b = s.ols("y30 ~ t", term="t")
        assert spy.reads == 3
        m = s.mean("late", where="control")
        assert spy.reads == 4
        lift = (b - a) / m
        _ = lift.infer("hc0")
        _ = lift.infer("cr0")
        _ = lift.infer("cr0", alpha=0.01, null=0.25)
        _ = lift.explain("hc0")
        _ = lift.explain("cr0")
        assert spy.reads == 4  # ZERO additional source-table accesses after leaf extraction!

    # 2. Deep DAG self-reuse (64 iterations): bounded label, single leaf, exact Degenerate.
    s4 = so.infer.sample_from_ids([1, 2, 3, 4], [0, 0, 1, 1])
    v = s4.mean_values([1.0, 2.0, 3.0, 4.0])
    for _ in range(64):
        v = v - v
    assert len(v.label) <= 128
    assert len(v.leaves) == 1
    deg = v.infer("cr0")
    assert deg.status == "degenerate"
    assert deg.std_error == 0.0

    # 3. Extreme z triggers p_value_underflow = True with finite log_p_value.
    big_z = s4.from_contributions(1000.0, [-0.5, 0.5, -0.5, 0.5], label="extreme_z")
    inf_z = big_z.infer("hc0", null=0.0)
    assert inf_z.status == "ok"
    assert inf_z.p_value_underflow is True
    assert inf_z.log_p_value is not None and math.isfinite(inf_z.log_p_value)
    assert inf_z.log_p_value < -700.0

    # 4. 50,000-row unbalanced-cluster shuffled partial-overlap stress workload.
    rng = np.random.default_rng(2026)
    n = 50_000
    ids = np.arange(n, dtype=np.int64) * 3 + 5
    clusters = (np.arange(n, dtype=np.int64) // 20) + (np.arange(n, dtype=np.int64) % 100 == 0) * 5000
    t = (np.arange(n) % 2).astype(float)
    x = rng.normal(size=n)
    y7 = 5.0 + 1.5 * t + 0.5 * x + rng.normal(size=n)
    late = 3.0 + 0.7 * t + 0.3 * x + rng.normal(scale=0.5, size=n)
    df50 = {"id": ids, "g": clusters, "t": t, "x": x, "y7": y7, "y30": y7 + late, "late": late, "ctrl": t == 0.0}
    s50 = so.infer.sample(df50, unit="id", cluster="g")
    perm_a = rng.permutation(ids[:40_000])
    perm_b = rng.permutation(ids[10_000:])
    ea = s50.select(perm_a).ols("y7 ~ t + x", term="t")
    eb = s50.select(perm_b).ols("y30 ~ t + x", term="t")
    em = s50.mean("late", where="ctrl")
    lift50 = (eb - ea) / em
    hc0_50 = lift50.infer("hc0")
    cr0_50 = lift50.infer("cr0")
    exp_50 = lift50.explain("cr0")
    assert hc0_50.status == "ok" and cr0_50.status == "ok"
    assert hc0_50.std_error is not None and hc0_50.std_error > 0.0
    assert cr0_50.std_error is not None and cr0_50.std_error > 0.0
    assert exp_50.n_root == n and exp_50.union_support_len == n and len(exp_50.leaves) == 3


def _dyadic48_data() -> dict[str, Any]:
    """Closed-form 48-unit / 8-cluster exact-dyadic Logit fixture (zero RNG / zero CSV)."""
    n = 48
    ids = np.array([100 + 7 * i for i in range(n)], dtype=np.int64)
    cluster = np.array([i // 6 for i in range(n)], dtype=np.int64)
    t = np.array([float((5 * i + (i // 6)) % 2) for i in range(n)], dtype=np.float64)
    x1 = np.array([(((7 * i + 3) % 11) - 5) / 4.0 for i in range(n)], dtype=np.float64)
    z = np.array([(((13 * i + 1) % 9) - 4) / 4.0 for i in range(n)], dtype=np.float64)
    innov = np.array([(((19 * i + 7) % 13) - 6) / 4.0 for i in range(n)], dtype=np.float64)
    eta_true = -0.35 + 1.10 * t + 0.85 * x1 - 0.55 * z + innov
    y_bin = (eta_true > 0.0).astype(np.float64)
    noise2 = np.array([(((11 * i + 2) % 7) - 3) / 8.0 for i in range(n)], dtype=np.float64)
    y2 = 1.25 + 1.75 * y_bin - 0.50 * z + 0.25 * x1 + noise2

    fit_idx = [i for i in range(n) if i % 7 != 2]
    b_sub = [i for i in range(n) if i % 3 != 1]
    sub_idx = b_sub[0::2] + list(reversed(b_sub[1::2]))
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
        "sub_idx": sub_idx,
        "cf_idx": cf_idx,
        "ols_idx": ols_idx,
    }


def test_phase2_m1_eight_row_residual_mean_and_two_part_offset() -> None:
    """M1: 8-row exact rational residual-mean table, permutation invariance, and 2^53 offset."""
    df = _eight_row_dict()
    s = so.infer.sample(df, unit="id", cluster="site")

    # Row 1: full-sample formula & array stages -> exact Degenerate (0.0) under HC0 & CR0.
    st_f = s.fit_ols("y7 ~ t")
    st_f_refit = s.fit_ols("y7 ~ t")
    assert st_f.same_stage(st_f) is True
    assert st_f.same_stage(st_f_refit) is False
    assert st_f.predictor_columns == ["t"]
    assert st_f.n_root == 8 and st_f.n_selected == 8 and st_f.n_features == 2
    assert np.allclose(st_f.coefficients, [7.0, 2.0], atol=1e-13)

    x_full = np.column_stack([np.ones(8), df["t"]])
    st_xy = s.fit_ols_xy(x_full, df["y7"], label="ols_xy")
    assert st_xy.predictor_columns is None
    assert np.allclose(st_xy.coefficients, st_f.coefficients, atol=1e-13)

    p_full_tbl = st_f.predict_table(s)
    p_full_arr = st_xy.predict(s, x_full)
    assert len(p_full_tbl) == 8 and p_full_tbl.n_selected == 8 and p_full_tbl.n_root == 8
    assert np.allclose(p_full_tbl.values, p_full_arr.values, atol=1e-14)

    q_full = s.residual_mean(p_full_tbl, "y7")
    q_full_arr = so.infer.residual_mean_values(p_full_arr, df["y7"])
    for q_est in (q_full, q_full_arr):
        for vcov in ("hc0", "cr0"):
            inf = q_est.infer(vcov)
            assert inf.status == "degenerate"
            assert inf.estimate == 0.0
            assert inf.std_error == 0.0
            assert inf.conf_int is None and inf.statistic is None and inf.p_value is None
    audit_full = q_full.explain("cr0")
    assert len(audit_full.leaves) == 2
    assert audit_full.n_root == 8
    assert audit_full.union_support_len == 8
    assert audit_full.union_active_clusters == 4

    # No-threshold guard: tiny 1e-13 perturbation breaks exact cancellation -> status == "ok".
    y_pert = df["y7"].copy()
    y_pert[0] += 1e-13
    inf_pert = p_full_arr.residual_mean_values(y_pert).infer("hc0")
    assert inf_pert.status == "ok"
    assert inf_pert.std_error is not None and inf_pert.std_error > 0.0

    # Row 2: shuffled subset [18, 9, 70, 41] -> exact rational variances & 8 root contributions.
    sub_ids = [18, 9, 70, 41]
    s_sub = s.select(sub_ids)
    p_sub = st_f.predict_table(s_sub)
    q_sub = s_sub.residual_mean(p_sub, "y7")
    assert abs(q_sub.value - (-1.5)) < 1e-12
    assert abs(_var(q_sub, "hc0") - 23.0 / 32.0) < 1e-12
    assert abs(_var(q_sub, "cr0") - 43.0 / 32.0) < 1e-12

    # Recover all 8 signed root contributions via polarization against unit basis vectors.
    expected_8c = [0.0, -1.0, 4.0, 3.0, 1.0, -1.0, -3.0, -3.0]
    for r in range(8):
        basis = np.zeros(8, dtype=np.float64)
        basis[r] = 1.0
        probe = s.from_contributions(0.0, basis, label=f"e_{r}")
        c_r = _cov_polar(q_sub, probe, "hc0")
        assert abs(8.0 * c_r - expected_8c[r]) < 1e-12

    audit_sub = q_sub.explain("cr0")
    assert len(audit_sub.leaves) == 2
    sel_counts = sorted((leaf.selected_count, leaf.active_clusters) for leaf in audit_sub.leaves)
    assert sel_counts == [(4, 2), (8, 4)]

    # Evaluation row-permutation invariance across 3 distinct orderings.
    for perm_ids in ([41, 9, 70, 18], [70, 41, 18, 9], [9, 18, 41, 70]):
        s_p = s.select(perm_ids)
        q_p = s_p.residual_mean(st_f.predict_table(s_p), "y7")
        assert abs(q_p.value - q_sub.value) < 1e-13
        assert abs(_var(q_p, "hc0") - 23.0 / 32.0) < 1e-12
        assert abs(_var(q_p, "cr0") - 43.0 / 32.0) < 1e-12

    # Row 3: frozen Stage-1 negative control gives identical point (-1.5) but wrong variances.
    id_to_pos = {int(v): idx for idx, v in enumerate(df["id"])}
    y_sub = np.array([df["y7"][id_to_pos[uid]] for uid in sub_ids], dtype=np.float64)
    q_frozen = s_sub.mean_values(y_sub - p_sub.values)
    assert abs(q_frozen.value - (-1.5)) < 1e-12
    assert abs(_var(q_frozen, "hc0") - 17.0 / 16.0) < 1e-12
    assert abs(_var(q_frozen, "cr0") - 2.0) < 1e-12

    # Two-part 2^53 offset precision preservation.
    b53 = float(1 << 53)
    y4 = np.array([b53, b53 + 2.0, b53, b53 + 2.0], dtype=np.float64)
    s4 = so.infer.sample_from_ids([1, 2, 3, 4], [0, 0, 1, 1])
    x4 = np.ones((4, 1), dtype=np.float64)
    st4 = s4.fit_ols_xy(x4, y4, label="offset_stage")
    pred4 = st4.predict(s4, x4)
    assert pred4.has_two_part is True
    assert pred4.err_bound >= 0.0

    deg4 = pred4.residual_mean_values(y4).infer("hc0")
    assert deg4.status == "degenerate" and deg4.estimate == 0.0 and deg4.std_error == 0.0

    s4_sub = s4.select([1, 3])
    pred4_sub = st4.predict(s4_sub, np.ones((2, 1), dtype=np.float64))
    res4_sub = pred4_sub.residual_mean_values(np.array([b53, b53])).infer("hc0")
    assert res4_sub.status == "ok"
    assert abs(res4_sub.estimate - (-1.0)) < 1e-13
    assert res4_sub.std_error is not None and abs(res4_sub.std_error - 0.5) < 1e-13
    assert res4_sub.statistic is not None and abs(res4_sub.statistic - (-2.0)) < 1e-13

    mg4 = so.infer.mean_generated(pred4).infer("hc0", null=b53)
    assert any("two-part center" in d for d in mg4.diagnostics)


def test_phase2_m2_96_unit_three_branch_lift_and_unstable_denominator() -> None:
    """M2: 96-unit / 12-cluster 3-branch generated-regressor lift & UnstableDenominator."""
    import csv
    from pathlib import Path

    csv_path = (
        Path(__file__).resolve().parents[2]
        / "crates"
        / "statoxide"
        / "tests"
        / "fixtures"
        / "phase2b_units.csv"
    )
    rows_raw: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows_raw = list(csv.DictReader(fh))
    assert len(rows_raw) == 96

    units = np.array([int(r["unit"]) for r in rows_raw], dtype=np.int64)
    clusters = np.array([int(r["cluster"]) for r in rows_raw], dtype=np.int64)
    x1 = np.array([float(r["x1"]) for r in rows_raw], dtype=np.float64)
    x2 = np.array([float(r["x2"]) for r in rows_raw], dtype=np.float64)
    d = np.array([float(r["d"]) for r in rows_raw], dtype=np.float64)
    z = np.array([float(r["z"]) for r in rows_raw], dtype=np.float64)
    y = np.array([float(r["y"]) for r in rows_raw], dtype=np.float64)

    def _order_idx(col: str) -> list[int]:
        pairs = [(int(r[col]), idx) for idx, r in enumerate(rows_raw) if int(r[col]) >= 0]
        pairs.sort(key=lambda pair: pair[0])
        return [idx for _, idx in pairs]

    fit_idx = _order_idx("fit_order")
    a_idx = _order_idx("a_order")
    b_idx = _order_idx("b_order")
    m_idx = _order_idx("m_order")

    # Never pass reference `c_*` columns into StatOxide.
    tbl = {"unit": units, "cluster": clusters, "x1": x1, "x2": x2, "d": d, "z": z, "y": y}
    s = so.infer.sample(tbl, unit="unit", cluster="cluster")
    s_fit = s.select(units[fit_idx])
    s_a = s.select(units[a_idx])
    s_b = s.select(units[b_idx])
    s_m = s.select(units[m_idx])

    stage1 = s_fit.fit_ols("d ~ x1 + x2")
    p_a = stage1.predict_table(s_a)
    p_b = stage1.predict_table(s_b)
    p_m = stage1.predict_table(s_m)

    a = s_a.ols_columns([np.ones(len(a_idx)), p_a, z[a_idx]], y[a_idx], 1, label="branch_a")
    b = s_b.ols_columns([np.ones(len(b_idx)), p_b, z[b_idx]], y[b_idx], 1, label="branch_b")
    m = p_m.mean()
    delta = b - a
    lift = delta / m

    expected = {
        "a": (a, 0.5384047274645756, 0.07695707164761938, 0.07715647627164537),
        "b": (b, 0.5805020491969887, 0.07676141135806307, 0.05585667140425119),
        "m": (m, 3.063945397421258, 0.2957323631007807, 0.1730974558510573),
        "delta": (delta, 0.042097321732413095, 0.06485606513248722, 0.05656976815158547),
        "lift": (lift, 0.013739579617784287, 0.02123910346148244, 0.018668869127869154),
    }
    for name, (est, pt_ref, hc0_ref, cr0_ref) in expected.items():
        h = est.infer("hc0")
        c = est.infer("cr0")
        assert h.status == "ok" and c.status == "ok", name
        assert h.std_error is not None and c.std_error is not None
        assert math.isclose(h.estimate, pt_ref, rel_tol=1e-12, abs_tol=1e-13), name
        assert math.isclose(h.std_error, hc0_ref, rel_tol=1e-12, abs_tol=1e-13), name
        assert math.isclose(c.std_error, cr0_ref, rel_tol=1e-12, abs_tol=1e-13), name

    audit = lift.explain("cr0")
    assert len(audit.leaves) == 4
    assert audit.n_root == 96
    assert len(audit.denominator_checks) == 1
    assert audit.denominator_checks[0].stable is True

    # UnstableDenominator takes precedence over exact cancellation (Degenerate) on r - r & 0 * r.
    m_small = m - m.value + 0.01
    r = delta / m_small
    for expr in (r - r, 0.0 * r):
        out = expr.infer("cr0")
        assert out.status == "unstable_denominator"
        assert out.std_error is None
        assert out.conf_int is None and out.statistic is None and out.p_value is None


def test_phase2_m3_dyadic48_logit_counterfactual_stage2_ols_and_containers() -> None:
    """M3: Dyadic48 Logit score identity, counterfactual ATE/RR, Stage-2 OLS, 4 containers, GC."""
    import pandas as pd
    import polars as pl
    import pyarrow as pa

    data = _dyadic48_data()
    raw = data["table"]
    fit_idx = data["fit_idx"]
    cf_idx = data["cf_idx"]
    ols_idx = data["ols_idx"]

    ids = raw["id"]
    x_all = np.column_stack([np.ones(48), raw["t"], raw["x1"], raw["z"]])

    # 1. Build via array path first as reference, verifying post-GC lifetime independence.
    def _build_array_targets() -> tuple[
        so.infer.Estimate,
        so.infer.Estimate,
        so.infer.Estimate,
        so.infer.Estimate,
        so.infer.Estimate,
        so.infer.Estimate,
        so.infer.Estimate,
        so.infer.Estimate,
    ]:
        s = so.infer.sample(raw, unit="id", cluster="cluster")
        s_fit = s.select(ids[fit_idx])
        s_cf = s.select(ids[cf_idx])
        s_ols = s.select(ids[ols_idx])

        st = s_fit.fit_logit_xy(x_all[fit_idx], raw["y_bin"][fit_idx], label="logit_xy")
        assert st.predictor_columns is None
        assert st.n_features == 4 and st.n_selected == len(fit_idx) and st.n_root == 48

        p_fit = st.predict(s_fit, x_all[fit_idx])
        train_mean_p = so.infer.mean_generated(p_fit)
        train_mean_y = s_fit.mean("y_bin")
        train_res = p_fit.residual_mean_values(raw["y_bin"][fit_idx])

        x_cf1 = x_all[cf_idx].copy()
        x_cf1[:, 1] = 1.0
        x_cf0 = x_all[cf_idx].copy()
        x_cf0[:, 1] = 0.0
        mu1 = st.predict(s_cf, x_cf1).mean()
        mu0 = st.predict(s_cf, x_cf0).mean()
        ate = mu1 - mu0
        rr = mu1 / mu0

        p_ols = st.predict(s_ols, x_all[ols_idx])
        gamma_p = s_ols.ols_columns(
            [np.ones(len(ols_idx)), p_ols, raw["z"][ols_idx]],
            raw["y2"][ols_idx],
            1,
            label="gamma_p",
        )
        gamma_z = s_ols.ols_columns(
            [np.ones(len(ols_idx)), p_ols, raw["z"][ols_idx]],
            raw["y2"][ols_idx],
            2,
            label="gamma_z",
        )
        return train_mean_p, train_mean_y, train_res, ate, rr, gamma_p, gamma_z, mu1

    train_mean_p, train_mean_y, train_res, ate_arr, rr_arr, gp_arr, gz_arr, mu1_arr = (
        _build_array_targets()
    )
    gc.collect()  # Source dict, Sample, LogitStage, and GeneratedColumn handles are all dropped.

    # Training-sample canonical score identity (general iterative Logit: <= 1e-12 residual).
    for vcov in ("hc0", "cr0"):
        ip = train_mean_p.infer(vcov)
        iy = train_mean_y.infer(vcov)
        assert ip.status == "ok" and iy.status == "ok"
        assert ip.std_error is not None and iy.std_error is not None
        assert abs(ip.estimate - iy.estimate) <= 1e-12
        assert abs(ip.std_error - iy.std_error) <= 1e-12
        ir = train_res.infer(vcov)
        assert abs(ir.estimate) <= 1e-12
        assert ir.std_error is not None and ir.std_error <= 1e-12

    # Exact Phase 2C reference values (stacked 10x10 LU).
    refs = {
        "cf_mu1": (mu1_arr, 0.79185920647115, 0.08930405404373, 0.11813610907843),
        "cf_ate": (ate_arr, 0.49747768095305, 0.11971096917509, 0.17770376875622),
        "cf_rr": (rr_arr, 2.68990795219745, 0.85009772010962, 1.06357088891579),
        "ols_gamma_p": (gp_arr, 2.44010114121828, 0.22311958429709, 0.27283042016049),
        "ols_gamma_z": (gz_arr, -0.62112616692507, 0.13505690042100, 0.15423694223449),
    }
    for name, (est, pt_ref, hc0_ref, cr0_ref) in refs.items():
        ih = est.infer("hc0")
        ic = est.infer("cr0")
        assert ih.status == "ok" and ic.status == "ok", name
        assert ih.std_error is not None and ic.std_error is not None
        assert math.isclose(ih.estimate, pt_ref, rel_tol=1e-10, abs_tol=1e-12), name
        assert math.isclose(ih.std_error, hc0_ref, rel_tol=1e-10, abs_tol=1e-12), name
        assert math.isclose(ic.std_error, cr0_ref, rel_tol=1e-10, abs_tol=1e-12), name

    # Shared-stage deduplication: 1 shared LogitStage + 2 downstream mean_generated leaves = 3.
    exp_ate = ate_arr.explain("cr0")
    exp_rr = rr_arr.explain("cr0")
    assert len(exp_ate.leaves) == 3 and len(exp_rr.leaves) == 3
    assert len(exp_rr.denominator_checks) == 1 and exp_rr.denominator_checks[0].stable is True

    # 2. Formula + counterfactual predict_table (with `y_bin` omitted!) across all 4 containers.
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
    containers = [
        (raw, cf1_raw, cf0_raw),
        (pd.DataFrame(raw), pd.DataFrame(cf1_raw), pd.DataFrame(cf0_raw)),
        (pa.table(raw), pa.table(cf1_raw), pa.table(cf0_raw)),
        (pl.DataFrame(raw), pl.DataFrame(cf1_raw), pl.DataFrame(cf0_raw)),
    ]
    for tbl_c, cf1_c, cf0_c in containers:
        s_c = so.infer.sample(tbl_c, unit="id", cluster="cluster")
        s_fit_c = s_c.select(ids[fit_idx])
        s_cf_c = s_c.select(ids[cf_idx])
        s_ols_c = s_c.select(ids[ols_idx])
        st_f = s_fit_c.fit_logit("y_bin ~ t + x1 + z")
        assert st_f.predictor_columns == ["t", "x1", "z"]
        assert st_f.same_stage(st_f) is True

        mu1_t = so.infer.mean_generated(st_f.predict_table(s_cf_c, data=cf1_c))
        mu0_t = so.infer.mean_generated(st_f.predict_table(s_cf_c, data=cf0_c))
        ate_t = mu1_t - mu0_t
        rr_t = mu1_t / mu0_t
        p_ols_t = st_f.predict_table(s_ols_c)
        gp_t = s_ols_c.ols_columns(
            [np.ones(len(ols_idx)), p_ols_t, raw["z"][ols_idx]], raw["y2"][ols_idx], 1
        )
        for vcov in ("hc0", "cr0"):
            assert abs(ate_t.infer(vcov).estimate - ate_arr.infer(vcov).estimate) < 1e-13
            assert (
                abs((ate_t.infer(vcov).std_error or 0.0) - (ate_arr.infer(vcov).std_error or 0.0))
                < 1e-13
            )
            assert abs(rr_t.infer(vcov).estimate - rr_arr.infer(vcov).estimate) < 1e-13
            assert (
                abs((rr_t.infer(vcov).std_error or 0.0) - (rr_arr.infer(vcov).std_error or 0.0))
                < 1e-13
            )
            assert (
                abs((gp_t.infer(vcov).std_error or 0.0) - (gp_arr.infer(vcov).std_error or 0.0))
                < 1e-13
            )

        # Frozen-p negative control diverges materially from true Stage-2 HC0 SE.
        frozen_gp = s_ols_c.ols_xy(
            np.column_stack([np.ones(len(ols_idx)), p_ols_t.values, raw["z"][ols_idx]]),
            raw["y2"][ols_idx],
            1,
        )
        assert abs((frozen_gp.infer("hc0").std_error or 0.0) - 0.310108966981) < 1e-9

    # 3. Covariate rescaling invariance ([1.0, 1e4, 1e-4, 250.0]).
    scale = np.array([1.0, 1e4, 1e-4, 250.0], dtype=np.float64)
    x_scaled = x_all * scale
    s_sc = so.infer.sample(raw, unit="id", cluster="cluster")
    s_fit_sc = s_sc.select(ids[fit_idx])
    s_cf_sc = s_sc.select(ids[cf_idx])
    s_ols_sc = s_sc.select(ids[ols_idx])
    st_sc = s_fit_sc.fit_logit_xy(x_scaled[fit_idx], raw["y_bin"][fit_idx])
    xcf1_sc = x_all[cf_idx].copy()
    xcf1_sc[:, 1] = 1.0
    xcf0_sc = x_all[cf_idx].copy()
    xcf0_sc[:, 1] = 0.0
    ate_sc = st_sc.predict(s_cf_sc, xcf1_sc * scale).mean() - st_sc.predict(
        s_cf_sc, xcf0_sc * scale
    ).mean()
    gp_sc = s_ols_sc.ols_columns(
        [np.ones(len(ols_idx)), st_sc.predict(s_ols_sc, x_scaled[ols_idx]), raw["z"][ols_idx]],
        raw["y2"][ols_idx],
        1,
    )
    for vcov in ("hc0", "cr0"):
        assert math.isclose(ate_sc.infer(vcov).estimate, ate_arr.infer(vcov).estimate, rel_tol=1e-11)
        assert math.isclose(
            ate_sc.infer(vcov).std_error or 0.0,
            ate_arr.infer(vcov).std_error or 0.0,
            rel_tol=1e-11,
        )
        assert math.isclose(
            gp_sc.infer(vcov).std_error or 0.0,
            gp_arr.infer(vcov).std_error or 0.0,
            rel_tol=1e-11,
        )

    # 4. SpyTable 0-read proof after stage fit and predict_table.
    class SpyTable:
        def __init__(self, inner: object) -> None:
            self._inner = inner
            self.reads = 0

        def __arrow_c_stream__(self, requested_schema=None):
            self.reads += 1
            return self._inner.__arrow_c_stream__(requested_schema)

    spy = SpyTable(pa.table(raw))
    s_spy = so.infer.sample(spy, unit="id", cluster="cluster")
    assert spy.reads == 1
    st_spy = s_spy.fit_logit("y_bin ~ t + x1 + z")
    assert spy.reads == 2
    p_spy = st_spy.predict_table(s_spy)
    assert spy.reads == 3
    m_spy = so.infer.mean_generated(p_spy)
    _ = (m_spy + m_spy).infer("hc0")
    _ = m_spy.infer("cr0")
    _ = m_spy.explain("cr0")
    assert spy.reads == 3


def test_phase2_m4_negative_alignment_cr0_and_ffi_boundary_traps() -> None:
    """M4: Root/selection isolation, use-site columns, where, CR0, separation, and FFI traps."""
    df = _eight_row_dict()
    s1 = so.infer.sample(df, unit="id", cluster="site")
    s2 = so.infer.sample(df, unit="id", cluster="site")  # Distinct root with identical IDs!
    st_ols = s1.fit_ols("y7 ~ t")
    x8 = np.column_stack([np.ones(8), df["t"]])
    st_ols_xy = s1.fit_ols_xy(x8, df["y7"])
    p_all = st_ols.predict_table(s1)

    # 1. Cross-root predict / predict_table and same_selection mismatch guards.
    with pytest.raises(so.StatOxideError):
        st_ols.predict(s2, x8)
    with pytest.raises(so.StatOxideError):
        st_ols.predict_table(s2)
    with pytest.raises(so.StatOxideError):
        st_ols_xy.predict_table(s1)  # Array-fitted stage has no formula spec.

    s_sub = s1.select([41, 9, 70, 18])
    s_sub_rev = s1.select([18, 70, 9, 41])
    p_sub = st_ols.predict_table(s_sub)
    with pytest.raises(so.StatOxideError):
        s_sub_rev.residual_mean(p_sub, "y7")
    with pytest.raises(so.StatOxideError):
        s1.residual_mean(p_sub, "y7")
    with pytest.raises(so.StatOxideError):
        s_sub_rev.ols_columns([np.ones(4), p_sub], df["y30"][:4], 1)

    # 2. Use-site column & selection-first `where` guards.
    with pytest.raises(so.StatOxideError):
        st_ols.predict_table(s1, data={"id": df["id"], "y7": df["y7"]})  # Missing predictor `t`
    df_nan_y = {"id": df["id"], "t": df["t"], "y7": np.full(8, float("nan"))}
    p_ok = st_ols.predict_table(s1, data=df_nan_y)  # Response column ignored during predict_table!
    assert len(p_ok) == 8
    with pytest.raises(so.StatOxideError):
        s1.residual_mean(p_ok, "y7", data=df_nan_y)  # Fails at residual_mean use site!
    with pytest.raises(so.StatOxideError):
        s1.residual_mean(p_ok, "control")  # Bool column rejected in numeric outcome slot!

    # Selection-first `where`: NaN in excluded rows succeeds across fit_ols, fit_logit, predict_table, residual_mean.
    ids10 = np.arange(1, 11, dtype=np.int64)
    g10 = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    keep10 = np.array([False, True, True, True, True, True, True, True, True, False])
    t10 = np.array([float("nan"), 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    x10 = np.array([0.0, -1.0, -1.0, 0.5, 0.5, -0.5, -0.5, 1.0, 1.0, float("nan")])
    y10 = np.array([float("nan"), 1.0, 3.0, 2.0, 4.0, 1.5, 5.0, 2.5, 3.5, float("nan")])
    yb10 = np.array([float("nan"), 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, float("nan")])
    df10 = {"id": ids10, "g": g10, "t": t10, "x": x10, "y": y10, "yb": yb10, "keep": keep10}
    s10 = so.infer.sample(df10, unit="id", cluster="g")
    st10_o = s10.fit_ols("y ~ t + x", where="keep")
    st10_l = s10.fit_logit("yb ~ t + x", where="keep")
    p10_o = st10_o.predict_table(s10, where="keep")
    p10_l = st10_l.predict_table(s10, where="keep")
    r10_o = s10.residual_mean(p10_o, "y", where="keep")
    r10_l = s10.residual_mean(p10_l, "yb", where="keep")
    assert abs(r10_o.value) < 1e-12 and abs(r10_l.value) < 1e-12

    # 3. `ols_columns` sequence, 2D-ndarray, and 0-based `term_index` guards.
    with pytest.raises(TypeError):
        s1.ols_columns(x8, df["y30"], 1)  # 2D ndarray directly as `columns`
    with pytest.raises(TypeError):
        s1.ols_columns(df["t"], df["y30"], 0)  # 1D ndarray directly as `columns`
    with pytest.raises(TypeError):
        s1.ols_columns("t", df["y30"], 0)
    with pytest.raises(TypeError):
        s1.ols_columns(b"t", df["y30"], 0)
    with pytest.raises(TypeError):
        s1.ols_columns({"t": df["t"]}, df["y30"], 0)
    with pytest.raises(TypeError):
        s1.ols_columns(p_all, df["y30"], 0)
    with pytest.raises(TypeError):
        s1.ols_columns([np.ones(8), x8], df["y30"], 1)  # 2D ndarray inside `columns`
    for bad_idx in (-1, 2, True, False, np.bool_(True), 1.0, None):
        with pytest.raises((TypeError, so.StatOxideError)):
            s1.ols_columns([np.ones(8), p_all], df["y30"], bad_idx)  # type: ignore[arg-type]

    # 4. MaskedArray / MaskedConstant / bool array rejection across numeric slots.
    ma1 = np.ma.array(df["y7"], mask=[False] * 8)
    ma2 = np.ma.array(x8, mask=np.zeros_like(x8, dtype=bool))
    bool1 = np.array([True, False] * 4, dtype=bool)
    bool2 = np.column_stack([np.ones(8, dtype=bool), bool1])
    for bad_x in (ma2, bool2):
        with pytest.raises(so.StatOxideError):
            s1.fit_ols_xy(bad_x, df["y7"])
        with pytest.raises(so.StatOxideError):
            s1.fit_logit_xy(bad_x, np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]))
        with pytest.raises(so.StatOxideError):
            st_ols_xy.predict(s1, bad_x)
    for bad_y in (ma1, bool1):
        with pytest.raises(so.StatOxideError):
            s1.fit_ols_xy(x8, bad_y)
        with pytest.raises(so.StatOxideError):
            p_all.residual_mean_values(bad_y)
        with pytest.raises(so.StatOxideError):
            s1.ols_columns([np.ones(8), bad_y], df["y30"], 1)
        with pytest.raises(so.StatOxideError):
            s1.ols_columns([np.ones(8), p_all], bad_y, 1)

    # 5. C-contiguous, F-contiguous, strided, and read-only NumPy view parity.
    x_c = np.ascontiguousarray(x8)
    x_f = np.asfortranarray(x8)
    x_pad = np.zeros((16, 4), dtype=np.float64)
    x_pad[::2, ::-2] = x8
    x_strided = x_pad[::2, ::-2]
    x_ro = x_c.copy()
    x_ro.flags.writeable = False
    y_ro = df["y7"].copy()
    y_ro.flags.writeable = False
    y_pad = np.zeros(16, dtype=np.float64)
    y_pad[::2] = df["y7"]
    y_strided = y_pad[::2]

    ref_est = s1.ols_columns([x_c[:, 0], st_ols_xy.predict(s1, x_c)], df["y30"], 1).infer("cr0")
    for x_v, y_v in ((x_f, y_ro), (x_strided, y_strided), (x_ro, y_ro)):
        st_v = s1.fit_ols_xy(x_v, y_v)
        pv = st_v.predict(s1, x_v)
        est_v = s1.ols_columns([x_v[:, 0], pv], df["y30"], 1).infer("cr0")
        assert abs(est_v.estimate - ref_est.estimate) < 1e-14
        assert abs((est_v.std_error or 0.0) - (ref_est.std_error or 0.0)) < 1e-14

    # 6. Single-cluster arm & direction-wise Stage-1 cluster dummy CR0 guards (OLS & Logit).
    s_1c = s1.select([41, 9])  # Only cluster 8
    st_1c = s_1c.fit_ols("y7 ~ 1")
    e_1c = st_1c.predict_table(s_1c).mean()
    assert e_1c.infer("hc0").status == "ok"
    with pytest.raises(so.StatOxideError):
        e_1c.infer("cr0")

    cl_ids = np.arange(1, 11, dtype=np.int64)
    cl_g = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    t_cl = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    d0_cl = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    y_cl = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    x_cl = np.column_stack([np.ones(10), t_cl, d0_cl])
    s_cl = so.infer.sample_from_ids(cl_ids, cl_g)
    s_cl_out = s_cl.select(cl_ids[2:])
    s_cl_c0 = s_cl.select(cl_ids[:2])
    for st_dir in (s_cl.fit_ols_xy(x_cl, y_cl), s_cl.fit_logit_xy(x_cl, y_cl)):
        assert st_dir.predict(s_cl_out, x_cl[2:]).mean().infer("cr0").status == "ok"
        c0_est = st_dir.predict(s_cl_c0, x_cl[:2]).mean()
        assert c0_est.infer("hc0").status == "ok"
        with pytest.raises(so.StatOxideError):
            c0_est.infer("cr0")

    # 7. Model failure contracts: collinearity, non-binary/constant y, complete separation.
    with pytest.raises(so.StatOxideError):
        s1.ols_columns([np.ones(8), p_all, p_all], df["y30"], 1)  # Collinear Stage-2
    with pytest.raises(so.StatOxideError):
        s1.fit_logit_xy(x8, np.array([0.0, 0.5, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]))  # Non-binary
    with pytest.raises(so.StatOxideError):
        s1.fit_logit_xy(x8, np.ones(8))  # Constant y
    x_sep = np.column_stack([np.ones(8), np.array([-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0])])
    y_sep = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    with pytest.raises(so.StatOxideError):
        s1.fit_logit_xy(x_sep, y_sep)  # Complete binary separation

    # 8. ndarray subclasses (np.memmap & custom subclass) and unordered set/frozenset as `columns`,
    #    plus bool ndarray subclasses in numeric slots.
    import tempfile

    class _SubArr(np.ndarray):
        pass

    sub_2d = np.ascontiguousarray(x8.T).view(_SubArr)  # shape (2, 8)
    with pytest.raises(TypeError):
        s1.ols_columns(sub_2d, df["y30"], 1)
    with tempfile.TemporaryFile() as tf:
        mm = np.memmap(tf, dtype=np.float64, mode="w+", shape=(2, 8))
        mm[:] = x8.T
        mm.flush()
        with pytest.raises(TypeError):
            s1.ols_columns(mm, df["y30"], 1)
    with pytest.raises(TypeError):
        s1.ols_columns({tuple(np.ones(8)), tuple(df["t"])}, df["y30"], 1)
    with pytest.raises(TypeError):
        s1.ols_columns(frozenset({tuple(np.ones(8)), tuple(df["t"])}), df["y30"], 1)
    bool_sub = bool2.view(_SubArr)
    with pytest.raises(so.StatOxideError):
        s1.fit_ols_xy(bool_sub, df["y7"])
    with pytest.raises(so.StatOxideError):
        s1.ols_columns([np.ones(8), bool1.view(_SubArr)], df["y30"], 1)

    # 9. Lossy 64-bit integers exceeding ±2^53 must fail loudly across array, sequence, and
    #    formula/table entry points instead of silently rounding (2^53 + 1 -> 2^53).
    lim = 1 << 53
    y_i64_lossy = np.array([lim, lim + 1, lim, lim + 1], dtype=np.int64)
    y_u64_lossy = np.array([lim, lim + 1, lim, lim + 1], dtype=np.uint64)
    y_py_lossy = [lim, lim + 1, lim, lim + 1]
    y_py_huge = [0, 1 << 130, 0, 1]
    s4_i64 = so.infer.sample_from_ids([1, 2, 3, 4], [0, 0, 1, 1])
    x4_ones = np.ones((4, 1), dtype=np.float64)
    st4_const = s4_i64.fit_ols_xy(x4_ones, np.full(4, float(lim), dtype=np.float64))
    p4_const = st4_const.predict(s4_i64, x4_ones)

    for bad_vec in (y_i64_lossy, y_u64_lossy, y_py_lossy, y_py_huge):
        with pytest.raises(so.StatOxideError):
            p4_const.residual_mean_values(bad_vec)
        with pytest.raises(so.StatOxideError):
            so.infer.residual_mean_values(p4_const, bad_vec)
        with pytest.raises(so.StatOxideError):
            s4_i64.mean_values(bad_vec)
        with pytest.raises(so.StatOxideError):
            s4_i64.ols_xy(x4_ones, bad_vec, 0)
        with pytest.raises(so.StatOxideError):
            s4_i64.fit_ols_xy(x4_ones, bad_vec)
        with pytest.raises(so.StatOxideError):
            s4_i64.ols_columns([x4_ones[:, 0], bad_vec], np.array([1.0, 2.0, 3.0, 4.0]), 1)
        with pytest.raises(so.StatOxideError):
            s4_i64.ols_columns([x4_ones[:, 0], np.array([0.0, 1.0, 0.0, 1.0])], bad_vec, 1)

    x4_i64_lossy = np.column_stack([np.ones(4, dtype=np.int64), y_i64_lossy])
    x4_py_lossy = [[1, lim], [1, lim + 1], [1, -lim - 1], [1, 0]]
    for bad_mat in (x4_i64_lossy, x4_py_lossy):
        with pytest.raises(so.StatOxideError):
            s4_i64.fit_ols_xy(bad_mat, np.array([1.0, 2.0, 3.0, 4.0]))
        with pytest.raises(so.StatOxideError):
            s4_i64.fit_logit_xy(bad_mat, np.array([0.0, 1.0, 0.0, 1.0]))
        with pytest.raises(so.StatOxideError):
            st4_const.predict(s4_i64, np.array([[lim], [lim + 1], [lim], [lim]], dtype=np.int64))

    # Formula & table paths reject lossy i64 (> ±2^53) in response & predictors.
    df_lossy = {
        "id": np.array([1, 2, 3, 4], dtype=np.int64),
        "g": np.array([0, 0, 1, 1], dtype=np.int64),
        "x": np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64),
        "x_lossy": y_i64_lossy,
        "y_lossy": y_i64_lossy,
        "yb": np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64),
    }
    s4_tbl = so.infer.sample(df_lossy, unit="id", cluster="g")
    st4_tbl = s4_tbl.fit_ols("yb ~ x")
    with pytest.raises(so.StatOxideError):
        s4_tbl.ols("y_lossy ~ x", term="x")
    with pytest.raises(so.StatOxideError):
        s4_tbl.ols("yb ~ x_lossy", term="x_lossy")
    with pytest.raises(so.StatOxideError):
        s4_tbl.fit_ols("y_lossy ~ x")
    with pytest.raises(so.StatOxideError):
        s4_tbl.fit_ols("yb ~ x_lossy")
    with pytest.raises(so.StatOxideError):
        s4_tbl.fit_logit("yb ~ x_lossy")
    with pytest.raises(so.StatOxideError):
        st4_tbl.predict_table(s4_tbl, data={"id": df_lossy["id"], "x": y_i64_lossy})

    # Exact ±2^53 integers remain lossless and accepted.
    y_i64_exact = np.array([lim, lim, lim, lim], dtype=np.int64)
    assert p4_const.residual_mean_values(y_i64_exact).infer("hc0").status == "degenerate"
    assert s4_i64.mean_values([lim, lim, lim, lim]).value == float(lim)
