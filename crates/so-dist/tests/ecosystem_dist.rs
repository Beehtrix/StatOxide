#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use so_autodiff::lower_tri_index;
use so_core::{SoResult, SoRng};
use so_dist::{
    Beta, Bijector, ContinuousDist, Gamma, InverseGaussian, NoncentralChiSquared, NoncentralF,
    NoncentralT, Normal, Pareto, SkewNormal, TruncatedNormal,
};
use so_linalg::{LuSolver, Mat};

fn assert_rel_close(got: f64, expected: f64, rel_tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite comparison got={got}, expected={expected}"
    );
    let rel = (got - expected).abs() / expected.abs().max(1e-300);
    assert!(
        rel <= rel_tol,
        "{ctx}: got={got:.16e}, expected={expected:.16e}, rel_err={rel:.3e} > tol={rel_tol:.3e}"
    );
}

/// Numerical log |det J| of `extract(bijector.forward(z))` via central finite differences.
fn fd_log_abs_det_jacobian<F>(bijector: &Bijector, z: &[f64], extract: F) -> SoResult<f64>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let m = z.len();
    let h = 1e-6_f64;
    let mut jac = Mat::<f64>::zeros(m, m);
    let mut z_work = z.to_vec();
    for j in 0..m {
        let z0 = z[j];
        z_work[j] = z0 + h;
        let fp = extract(&bijector.forward(&z_work)?);
        z_work[j] = z0 - h;
        let fm = extract(&bijector.forward(&z_work)?);
        z_work[j] = z0;
        for i in 0..m {
            jac[(i, j)] = (fp[i] - fm[i]) / (2.0 * h);
        }
    }
    let lu = LuSolver::factor(jac.as_ref())?;
    let (_sign, log_abs_det) = lu.log_abs_det();
    Ok(log_abs_det)
}

fn ks_statistic<D: ContinuousDist>(dist: &D, n: usize, seed: u64) -> f64 {
    let mut rng = SoRng::seed(seed);
    let mut samples: Vec<f64> = (0..n).map(|_| dist.sample(&mut rng)).collect();
    samples.sort_by(f64::total_cmp);
    let nf = n as f64;
    let mut d_max = 0.0_f64;
    for (i, &x) in samples.iter().enumerate() {
        let cdf = dist.cdf(x);
        let d_plus = ((i + 1) as f64 / nf - cdf).abs();
        let d_minus = (cdf - (i as f64) / nf).abs();
        d_max = d_max.max(d_plus).max(d_minus);
    }
    d_max
}

#[test]
fn bijectors_roundtrip_and_match_finite_difference_jacobians() {
    let elementwise_cases: Vec<(&str, Bijector, Vec<f64>)> = vec![
        ("Identity", Bijector::Identity, vec![-1.2, 0.4, 2.3]),
        ("Exp", Bijector::Exp, vec![-0.8, 0.3, 1.4]),
        (
            "LowerBound",
            Bijector::lower_bound(-2.5).expect("valid LowerBound"),
            vec![-0.5, 0.9],
        ),
        (
            "UpperBound",
            Bijector::upper_bound(5.0).expect("valid UpperBound"),
            vec![-0.4, 0.7],
        ),
        (
            "Interval",
            Bijector::interval(-1.5, 3.5).expect("valid Interval"),
            vec![-1.1, 0.2, 1.6],
        ),
        ("Ordered", Bijector::Ordered, vec![-0.7, 0.3, -0.5, 0.8]),
        (
            "LowerCholeskyPosDiag(3)",
            Bijector::lower_cholesky_pos_diag(3).expect("valid LowerCholeskyPosDiag"),
            vec![0.2, -0.4, 0.5, 0.3, -0.6, -0.1],
        ),
    ];

    for (name, bij, z) in elementwise_cases {
        let x = bij.forward(&z).expect("forward");
        let z_rec = bij.inverse(&x).expect("inverse");
        for (&a, &b) in z.iter().zip(z_rec.iter()) {
            assert!(
                (a - b).abs() < 1e-11,
                "{name} roundtrip mismatch: {a} vs {b}"
            );
        }
        let analytic = bij.log_det_jacobian_forward(&z).expect("analytic logdet");
        let numeric = fd_log_abs_det_jacobian(&bij, &z, <[f64]>::to_vec).expect("fd logdet");
        assert!(
            (analytic - numeric).abs() < 1e-6,
            "{name} logdet mismatch: analytic={analytic}, fd={numeric}"
        );
    }

    // Simplex: R^3 -> Delta^3 (Jacobian wrt first 3 free coordinates)
    let simplex = Bijector::Simplex;
    let z_s = vec![-0.6, 0.4, -0.2];
    let x_s = simplex.forward(&z_s).expect("simplex forward");
    assert!((x_s.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    let z_s_rec = simplex.inverse(&x_s).expect("simplex inverse");
    for (&a, &b) in z_s.iter().zip(z_s_rec.iter()) {
        assert!((a - b).abs() < 1e-11, "Simplex roundtrip");
    }
    let analytic_s = simplex.log_det_jacobian_forward(&z_s).expect("simplex ld");
    let numeric_s =
        fd_log_abs_det_jacobian(&simplex, &z_s, |v| v[..3].to_vec()).expect("simplex fd ld");
    assert!(
        (analytic_s - numeric_s).abs() < 1e-6,
        "Simplex logdet mismatch: {analytic_s} vs {numeric_s}"
    );

    // CholeskyCorr(dim=3): R^3 -> packed lower triangle (Jacobian wrt 3 strictly lower entries)
    let corr = Bijector::cholesky_corr(3).expect("valid CholeskyCorr");
    let z_c = vec![0.35, -0.5, 0.42];
    let x_c = corr.forward(&z_c).expect("corr forward");
    let z_c_rec = corr.inverse(&x_c).expect("corr inverse");
    for (&a, &b) in z_c.iter().zip(z_c_rec.iter()) {
        assert!((a - b).abs() < 1e-11, "CholeskyCorr roundtrip");
    }
    let analytic_c = corr.log_det_jacobian_forward(&z_c).expect("corr ld");
    let numeric_c = fd_log_abs_det_jacobian(&corr, &z_c, |v| {
        vec![
            v[lower_tri_index(1, 0)],
            v[lower_tri_index(2, 0)],
            v[lower_tri_index(2, 1)],
        ]
    })
    .expect("corr fd ld");
    assert!(
        (analytic_c - numeric_c).abs() < 1e-6,
        "CholeskyCorr logdet mismatch: {analytic_c} vs {numeric_c}"
    );
}

#[test]
fn continuous_samplers_pass_kolmogorov_smirnov_gof() {
    let n = 4_000;
    let ks_tol = 0.035;

    let normal = Normal::new(1.5, 2.0).expect("Normal");
    assert!(ks_statistic(&normal, n, 101) < ks_tol);

    let gamma = Gamma::new(2.5, 1.5).expect("Gamma");
    assert!(ks_statistic(&gamma, n, 102) < ks_tol);

    let beta = Beta::new(0.7, 2.3).expect("Beta");
    assert!(ks_statistic(&beta, n, 103) < ks_tol);

    let pareto = Pareto::new(2.0, 3.0).expect("Pareto");
    assert!(ks_statistic(&pareto, n, 104) < ks_tol);

    let invgauss = InverseGaussian::new(2.0, 3.0).expect("InverseGaussian");
    assert!(ks_statistic(&invgauss, n, 105) < ks_tol);

    let skewnorm = SkewNormal::new(0.5, 1.5, 4.0).expect("SkewNormal");
    assert!(ks_statistic(&skewnorm, n, 106) < ks_tol);
}

#[test]
fn deep_tail_log_cdf_sf_and_quantile_delegation_fixes() {
    // 1. Pareto::log_cdf deep right tail must not underflow to 0.0
    let pareto = Pareto::new(2.0, 3.0).expect("Pareto");
    assert_rel_close(
        pareto.log_cdf(2.0e8),
        -1.0e-24,
        1e-12,
        "Pareto deep-tail log_cdf",
    );

    // 2. TruncatedNormal::log_cdf & log_sf deep tails must not cancel to 0.0
    // Exact 60-digit value of ln(1 - sf(15)/sf(5)) = -1.28063703793671795980e-44.
    let tn_right = TruncatedNormal::new(0.0, 1.0, 5.0, f64::INFINITY).expect("TN right");
    assert_rel_close(
        tn_right.log_cdf(15.0),
        -1.280_637_037_936_718e-44,
        1e-10,
        "TruncatedNormal(5, +inf) deep log_cdf",
    );
    let tn_left = TruncatedNormal::new(0.0, 1.0, f64::NEG_INFINITY, -5.0).expect("TN left");
    assert_rel_close(
        tn_left.log_sf(-15.0),
        -1.280_637_037_936_718e-44,
        1e-10,
        "TruncatedNormal(-inf, -5) deep log_sf",
    );
    let tn_two = TruncatedNormal::new(0.0, 1.0, -10.0, 20.0).expect("TN two-sided");
    assert_rel_close(
        tn_two.log_cdf(12.0),
        -1.776_482_112_077_679e-33,
        1e-10,
        "TruncatedNormal(-10, 20) deep log_cdf",
    );

    // 3. Upper-tail ppf(1 - eps) <-> isf(eps) and lower-tail isf(1 - eps) <-> ppf(eps)
    //    delegation for all 5 numerically-inverted distributions.
    //    Use an exact dyadic eps = 2^-33 (~1.164e-10) so `1.0 - eps` suffers zero IEEE-754
    //    input rounding error (whereas `1.0 - 1e-10` rounds `1 - p_hi` by 8.27e-8 relative).
    let eps = 2.0_f64.powi(-33);
    let p_hi = 1.0 - eps;

    let nct = NoncentralT::new(8.0, 2.0).expect("NoncentralT");
    let x_nct_hi = nct.ppf(p_hi);
    assert_rel_close(nct.sf(x_nct_hi), eps, 1e-8, "NoncentralT sf(ppf(1-eps))");
    let x_nct_lo = nct.isf(p_hi);
    assert_rel_close(nct.cdf(x_nct_lo), eps, 1e-8, "NoncentralT cdf(isf(1-eps))");

    let ncx2 = NoncentralChiSquared::new(5.0, 4.0).expect("NoncentralChiSquared");
    let x_ncx2_hi = ncx2.ppf(p_hi);
    assert_rel_close(
        ncx2.sf(x_ncx2_hi),
        eps,
        1e-8,
        "NoncentralChiSquared sf(ppf(1-eps))",
    );
    let x_ncx2_lo = ncx2.isf(p_hi);
    assert_rel_close(
        ncx2.cdf(x_ncx2_lo),
        eps,
        1e-8,
        "NoncentralChiSquared cdf(isf(1-eps))",
    );

    let ncf = NoncentralF::new(5.0, 12.0, 3.0).expect("NoncentralF");
    let x_ncf_hi = ncf.ppf(p_hi);
    assert_rel_close(ncf.sf(x_ncf_hi), eps, 1e-8, "NoncentralF sf(ppf(1-eps))");
    let x_ncf_lo = ncf.isf(p_hi);
    assert_rel_close(ncf.cdf(x_ncf_lo), eps, 1e-8, "NoncentralF cdf(isf(1-eps))");

    let ig = InverseGaussian::new(2.0, 3.0).expect("InverseGaussian");
    let x_ig_hi = ig.ppf(p_hi);
    assert_rel_close(ig.sf(x_ig_hi), eps, 1e-8, "InverseGaussian sf(ppf(1-eps))");
    let x_ig_lo = ig.isf(p_hi);
    assert_rel_close(
        ig.cdf(x_ig_lo),
        eps,
        1e-8,
        "InverseGaussian cdf(isf(1-eps))",
    );

    let sn = SkewNormal::new(0.0, 1.0, 3.0).expect("SkewNormal");
    let x_sn_hi = sn.ppf(p_hi);
    assert_rel_close(sn.sf(x_sn_hi), eps, 1e-8, "SkewNormal sf(ppf(1-eps))");
    let x_sn_lo = sn.isf(p_hi);
    assert_rel_close(sn.cdf(x_sn_lo), eps, 1e-8, "SkewNormal cdf(isf(1-eps))");
}
