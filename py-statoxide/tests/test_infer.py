"""Comprehensive Step 4 Python AutoInference (`statoxide.infer`) tests.

Covers the 8-row lift fixture, partial-overlap shuffled different-design fixture,
10,000-row NumPy 2.5.5 demo, `q = 2^-53` two-part diagnostic passthrough, reverse
scalar arithmetic, source-drop lifetime independence, ID tampering guards,
denominator stability, degeneracy, single-cluster arms, and failure semantics.
"""

from __future__ import annotations

import gc
import math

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
