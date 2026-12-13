#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use so_core::SoRng;
use so_linalg::Mat;
use so_panel::{
    IvConfig, IvEstimator, IvModel, PanelVcovSpec, c_statistic, endogeneity_c_statistic,
};

struct IvSyntheticData {
    y: Vec<f64>,
    x_exog: Mat<f64>,
    x_endog: Mat<f64>,
    z_excl: Mat<f64>,
    u_err: Vec<f64>,
}

fn generate_iv_data(n: usize, n_excl: usize, rho_endog: f64, seed: u64) -> IvSyntheticData {
    let mut rng = SoRng::seed(seed);
    let mut x_exog = Mat::<f64>::zeros(n, 2);
    let mut x_endog = Mat::<f64>::zeros(n, 1);
    let mut z_excl = Mat::<f64>::zeros(n, n_excl);
    let mut y = Vec::with_capacity(n);
    let mut u_err = Vec::with_capacity(n);

    let beta_0 = 1.5;
    let beta_exog = -0.8;
    let beta_endog = 2.0;

    for i in 0..n {
        let x1 = rng.standard_normal();
        x_exog[(i, 0)] = 1.0;
        x_exog[(i, 1)] = x1;

        let mut z_signal = 0.0_f64;
        for j in 0..n_excl {
            let z_ij = rng.standard_normal();
            z_excl[(i, j)] = z_ij;
            z_signal += (0.55 / (n_excl as f64).sqrt()) * z_ij;
        }

        let u = rng.standard_normal();
        let v = rho_endog * u + (1.0 - rho_endog * rho_endog).sqrt() * rng.standard_normal();
        let x_e = 0.3 * x1 + z_signal + v;
        x_endog[(i, 0)] = x_e;
        u_err.push(u);
        y.push(beta_0 + beta_exog * x1 + beta_endog * x_e + u);
    }

    IvSyntheticData {
        y,
        x_exog,
        x_endog,
        z_excl,
        u_err,
    }
}

#[test]
fn iv_cue_unscaled_invariance_and_centered_j() {
    let d = generate_iv_data(240, 3, 0.55, 101);
    let cfg = IvConfig {
        estimator: IvEstimator::Cue,
        vcov: PanelVcovSpec::HC0,
        small_sample: false,
        ..IvConfig::default()
    };

    let fit_base = IvModel::fit(
        &d.y,
        Some(d.x_exog.as_ref()),
        d.x_endog.as_ref(),
        d.z_excl.as_ref(),
        &cfg,
    )
    .expect("baseline CUE fit");

    // Badly scale excluded instruments across 7 orders of magnitude: CUE must be invariant.
    let scales = [1e-3_f64, 1e4_f64, 25.0_f64];
    let z_scaled = Mat::from_fn(d.z_excl.nrows(), d.z_excl.ncols(), |i, j| {
        d.z_excl[(i, j)] * scales[j]
    });
    let fit_scaled = IvModel::fit(
        &d.y,
        Some(d.x_exog.as_ref()),
        d.x_endog.as_ref(),
        z_scaled.as_ref(),
        &cfg,
    )
    .expect("scaled CUE fit");

    for (a, b) in fit_base
        .coefficients
        .iter()
        .zip(fit_scaled.coefficients.iter())
    {
        assert!(
            (a - b).abs() < 1e-5,
            "CUE must be invariant to instrument rescaling: base={a}, scaled={b}"
        );
    }

    let q_base = fit_base.gmm_objective.expect("CUE objective");
    let q_scaled = fit_scaled.gmm_objective.expect("scaled CUE objective");
    assert!(
        (q_base - q_scaled).abs() < 1e-5,
        "CUE objective invariance failed: base={q_base}, scaled={q_scaled}"
    );

    let centered_j = fit_base
        .diagnostics
        .centered_j_test
        .as_ref()
        .expect("overidentified CUE should populate centered_j_test");
    assert!(centered_j.statistic.is_finite() && centered_j.statistic >= 0.0);
    assert!(centered_j.p_value.is_finite() && (0.0..=1.0).contains(&centered_j.p_value));
}

#[test]
fn iv_jive_and_ujive_recover_true_slope_with_many_instruments() {
    let d = generate_iv_data(300, 12, 0.70, 202);

    let cfg_2sls = IvConfig {
        estimator: IvEstimator::TwoSls,
        vcov: PanelVcovSpec::HC1,
        ..IvConfig::default()
    };
    let cfg_jive = IvConfig {
        estimator: IvEstimator::Jive,
        vcov: PanelVcovSpec::HC1,
        ..IvConfig::default()
    };
    let cfg_ujive = IvConfig {
        estimator: IvEstimator::Ujive,
        vcov: PanelVcovSpec::HC1,
        ..IvConfig::default()
    };

    let fit_2sls = IvModel::fit(
        &d.y,
        Some(d.x_exog.as_ref()),
        d.x_endog.as_ref(),
        d.z_excl.as_ref(),
        &cfg_2sls,
    )
    .expect("2SLS fit");
    let fit_jive = IvModel::fit(
        &d.y,
        Some(d.x_exog.as_ref()),
        d.x_endog.as_ref(),
        d.z_excl.as_ref(),
        &cfg_jive,
    )
    .expect("JIVE fit");
    let fit_ujive = IvModel::fit(
        &d.y,
        Some(d.x_exog.as_ref()),
        d.x_endog.as_ref(),
        d.z_excl.as_ref(),
        &cfg_ujive,
    )
    .expect("UJIVE fit");

    // Endogenous slope is at index 2 (after intercept and x1).
    let b_jive = fit_jive.coefficients[2];
    let b_ujive = fit_ujive.coefficients[2];
    assert!(
        (b_jive - 2.0).abs() < 0.35,
        "JIVE slope={b_jive}, 2SLS slope={}",
        fit_2sls.coefficients[2]
    );
    assert!(
        (b_ujive - 2.0).abs() < 0.35,
        "UJIVE slope={b_ujive}, 2SLS slope={}",
        fit_2sls.coefficients[2]
    );
    assert!(
        fit_jive
            .std_errors
            .iter()
            .all(|&s| s.is_finite() && s > 0.0)
    );
    assert!(
        fit_ujive
            .std_errors
            .iter()
            .all(|&s| s.is_finite() && s > 0.0)
    );
}

#[test]
fn iv_c_statistic_and_endogeneity_c_statistic() {
    let d = generate_iv_data(300, 3, 0.65, 303);
    let cfg = IvConfig {
        estimator: IvEstimator::Gmm { steps: 2 },
        vcov: PanelVcovSpec::HC0,
        small_sample: false,
        ..IvConfig::default()
    };

    // Valid excluded instruments: C-stat on suspect column 2 should not reject.
    let valid_c = c_statistic(
        &d.y,
        Some(d.x_exog.as_ref()),
        d.x_endog.as_ref(),
        d.z_excl.as_ref(),
        &[2],
        &cfg,
    )
    .expect("valid C-statistic");
    assert!(valid_c.statistic >= 0.0 && valid_c.statistic.is_finite());
    assert!(valid_c.p_value > 0.05, "unexpected rejection: {valid_c}");

    // Contaminate excluded instrument 2 with the structural error u: C-stat must strongly reject.
    let z_bad = Mat::from_fn(d.z_excl.nrows(), d.z_excl.ncols(), |i, j| {
        if j == 2 {
            d.z_excl[(i, j)] + 0.9 * d.u_err[i]
        } else {
            d.z_excl[(i, j)]
        }
    });
    let invalid_c = IvModel::c_statistic(
        &d.y,
        Some(d.x_exog.as_ref()),
        d.x_endog.as_ref(),
        z_bad.as_ref(),
        &[2],
        &cfg,
    )
    .expect("contaminated C-statistic");
    assert!(
        invalid_c.p_value < 0.01,
        "contaminated instrument should be rejected: {invalid_c}"
    );

    // Endogeneity C-statistic: detects strong endogeneity (rho = 0.65) and does not reject when rho = 0.
    let endog_c = endogeneity_c_statistic(
        &d.y,
        Some(d.x_exog.as_ref()),
        d.x_endog.as_ref(),
        d.z_excl.as_ref(),
        None,
        &cfg,
    )
    .expect("endogeneity C-statistic");
    assert!(
        endog_c.p_value < 0.01,
        "strong endogeneity should be detected: {endog_c}"
    );

    let d_exog = generate_iv_data(300, 3, 0.0, 404);
    let exog_c = IvModel::endogeneity_c_statistic(
        &d_exog.y,
        Some(d_exog.x_exog.as_ref()),
        d_exog.x_endog.as_ref(),
        d_exog.z_excl.as_ref(),
        Some(&[0]),
        &cfg,
    )
    .expect("exogenous C-statistic");
    assert!(
        exog_c.p_value > 0.05,
        "exogenous regressor should not reject: {exog_c}"
    );
}

#[test]
fn iv_wald_test_null_vs_alternative() {
    let d = generate_iv_data(250, 3, 0.5, 505);
    let cfg = IvConfig {
        estimator: IvEstimator::TwoSls,
        vcov: PanelVcovSpec::HC1,
        ..IvConfig::default()
    };
    let fit = IvModel::fit(
        &d.y,
        Some(d.x_exog.as_ref()),
        d.x_endog.as_ref(),
        d.z_excl.as_ref(),
        &cfg,
    )
    .expect("2SLS fit for Wald test");

    // Joint hypothesis H0: beta_exog = -0.8, beta_endog = 2.0 (true DGP).
    let mut r_mat = Mat::<f64>::zeros(2, 3);
    r_mat[(0, 1)] = 1.0;
    r_mat[(1, 2)] = 1.0;

    let w_true = fit
        .wald_test(r_mat.as_ref(), &[-0.8, 2.0])
        .expect("Wald test at true null");
    assert!(w_true.statistic.is_finite() && w_true.statistic >= 0.0);
    assert!(w_true.p_value > 0.01, "true null rejected: {w_true}");

    let w_false = fit
        .wald_test(r_mat.as_ref(), &[0.0, 0.0])
        .expect("Wald test at false null");
    assert!(
        w_false.p_value < 1e-6,
        "false null should be strongly rejected: {w_false}"
    );
}
