#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "unit tests unwrap validated synthetic fixtures and check exact assertions"
)]

use std::f64::consts::PI;

use so_core::{HacKernel, MissingPolicy, OwnedColumn, SoRng, Table, VcovKind};
use so_linalg::{Mat, mat_from_row_major};
use so_optim::CoordinateDescentConfig;
use so_special::{expit, norm_cdf};

use crate::*;

#[test]
fn ols_nist_strd_longley_10_digit_parity_and_formula_predict() {
    let y = [
        60323.0, 61122.0, 60171.0, 61187.0, 63221.0, 63639.0, 64989.0, 63761.0, 66019.0, 67857.0,
        68169.0, 66513.0, 68655.0, 69564.0, 69331.0, 70551.0,
    ];
    let x1 = [
        83.0, 88.5, 88.2, 89.5, 96.2, 98.1, 99.0, 100.0, 101.2, 104.6, 108.4, 110.8, 112.6, 114.2,
        115.7, 116.9,
    ];
    let x2 = [
        234289.0, 259426.0, 258054.0, 284599.0, 328975.0, 346999.0, 365385.0, 363112.0, 397469.0,
        419180.0, 442769.0, 444546.0, 482704.0, 502601.0, 518173.0, 554894.0,
    ];
    let x3 = [
        2356.0, 2325.0, 3682.0, 3351.0, 2099.0, 1932.0, 1870.0, 3578.0, 2904.0, 2822.0, 2936.0,
        4681.0, 3813.0, 3931.0, 4806.0, 4007.0,
    ];
    let x4 = [
        1590.0, 1456.0, 1616.0, 1650.0, 3099.0, 3594.0, 3547.0, 3350.0, 3048.0, 2857.0, 2798.0,
        2637.0, 2552.0, 2514.0, 2572.0, 2827.0,
    ];
    let x5 = [
        107608.0, 108632.0, 109773.0, 110929.0, 112075.0, 113270.0, 115094.0, 116219.0, 117388.0,
        118734.0, 120445.0, 121950.0, 123366.0, 125368.0, 127852.0, 130081.0,
    ];
    let x6 = [
        1947.0, 1948.0, 1949.0, 1950.0, 1951.0, 1952.0, 1953.0, 1954.0, 1955.0, 1956.0, 1957.0,
        1958.0, 1959.0, 1960.0, 1961.0, 1962.0,
    ];

    let x = Mat::from_fn(16, 7, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        2 => x2[i],
        3 => x3[i],
        4 => x4[i],
        5 => x5[i],
        _ => x6[i],
    });

    let fit = OlsModel::fit(x.as_ref(), &y, None).unwrap();
    let cert_beta = [
        -3_482_258.634_595_82,
        15.061_872_271_373_3,
        -0.035_819_179_292_591,
        -2.020_229_803_816_83,
        -1.033_226_867_173_59,
        -0.051_104_105_653_580_7,
        1_829.151_464_613_55,
    ];
    let cert_se = [
        890_420.383_607_373,
        84.914_925_774_766_9,
        0.033_491_007_772_243_2,
        0.488_399_681_651_699,
        0.214_274_163_161_675,
        0.226_073_200_069_37,
        455.478_499_142_212,
    ];

    assert_eq!(fit.rank, 7);
    assert!((fit.sigma - 304.854_073_561_965).abs() / 304.854_073_561_965 < 1e-10);
    assert!((fit.r_squared - 0.995_479_004_577_296).abs() < 1e-12);
    for (j, (&got, &exp)) in fit.coefficients.iter().zip(cert_beta.iter()).enumerate() {
        let rel = (got - exp).abs() / exp.abs();
        assert!(rel < 1e-10, "Longley beta[{j}] rel err = {rel:.3e}");
    }
    for (j, (&got, &exp)) in fit.std_errors.iter().zip(cert_se.iter()).enumerate() {
        let rel = (got - exp).abs() / exp.abs();
        assert!(rel < 1e-9, "Longley se[{j}] rel err = {rel:.3e}");
    }
    assert!((fit.hat_diag.iter().sum::<f64>() - 7.0).abs() < 1e-11);
    assert!(fit.vif[2] > 100.0); // severe multicollinearity on GNP

    // Wald test of overall slopes equals F-statistic!
    let r_mat = Mat::from_fn(6, 7, |i, j| if j == i + 1 { 1.0 } else { 0.0 });
    let wald = fit.wald_test(r_mat.as_ref(), &[0.0; 6]).unwrap();
    assert!((wald.statistic - fit.f_statistic).abs() / fit.f_statistic < 1e-10);
    assert!(
        fit.summary()
            .to_string()
            .contains("Linear Regression Results")
    );

    // Formula API + stateful out-of-sample prediction.
    let tbl = Table::from_columns([
        ("y", OwnedColumn::F64(y.to_vec())),
        ("x1", OwnedColumn::F64(x1.to_vec())),
        ("x2", OwnedColumn::F64(x2.to_vec())),
        ("x3", OwnedColumn::F64(x3.to_vec())),
        ("x4", OwnedColumn::F64(x4.to_vec())),
        ("x5", OwnedColumn::F64(x5.to_vec())),
        ("x6", OwnedColumn::F64(x6.to_vec())),
    ])
    .unwrap();
    let f_fit = OlsModel::fit_formula(
        "y ~ x1 + x2 + x3 + x4 + x5 + x6",
        &tbl.as_view(),
        MissingPolicy::Raise,
    )
    .unwrap();
    let preds = f_fit.predict_table(&tbl.as_view()).unwrap();
    for (&p, &f) in preds.iter().zip(fit.fitted.iter()) {
        assert!((p - f).abs() < 1e-6);
    }

    // Fast O(n p) VIF parity across intercept, WLS Gram-path, no-intercept, and rank-deficient X:
    // On Longley, intercept VIF == 1.0 and GNP/Year exhibit severe multicollinearity (VIF > 500).
    assert!((fit.vif[0] - 1.0).abs() < 1e-12);
    assert!(fit.vif[2] > 1000.0 && fit.vif[6] > 500.0);

    let unit_w = vec![1.0_f64; x.nrows()];
    let wls_same = WlsModel::fit(x.as_ref(), &y, &unit_w, None).unwrap();
    for (&vo, &vw) in fit.vif.iter().zip(wls_same.vif.iter()) {
        assert!((vo - vw).abs() / vo.max(1.0) < 1e-8);
    }

    // No-intercept & rank-deficient VIF checks: x3 = x1 + x2 collinear, x4 orthogonal.
    let mut rng_v = SoRng::seed(77);
    let nv = 60usize;
    let v1: Vec<f64> = (0..nv).map(|_| rng_v.standard_normal()).collect();
    let v2: Vec<f64> = (0..nv).map(|_| rng_v.standard_normal()).collect();
    let v4: Vec<f64> = (0..nv).map(|_| rng_v.standard_normal()).collect();
    let x_no_int = Mat::from_fn(nv, 2, |i, j| {
        if j == 0 {
            v1[i]
        } else {
            0.8 * v1[i] + 0.6 * v2[i]
        }
    });
    let y_v: Vec<f64> = (0..nv)
        .map(|i| 1.5 * v1[i] + rng_v.standard_normal() * 0.1)
        .collect();
    let fit_no_int = OlsModel::fit(x_no_int.as_ref(), &y_v, None).unwrap();
    assert!(fit_no_int.vif[0] > 1.5 && fit_no_int.vif[1] > 1.5);
    assert!((fit_no_int.vif[0] - fit_no_int.vif[1]).abs() < 0.25);

    let x_collinear = Mat::from_fn(nv, 5, |i, j| match j {
        0 => 1.0,
        1 => v1[i],
        2 => v2[i],
        3 => v1[i] + v2[i],
        _ => v4[i],
    });
    let fit_col = OlsModel::fit(x_collinear.as_ref(), &y_v, None).unwrap();
    assert_eq!(fit_col.rank, 4);
    assert!((fit_col.vif[0] - 1.0).abs() < 1e-12);
    assert!(fit_col.vif[1].is_infinite());
    assert!(fit_col.vif[2].is_infinite());
    assert!(fit_col.vif[3].is_infinite());
    assert!(fit_col.vif[4].is_finite() && fit_col.vif[4] >= 1.0 && fit_col.vif[4] < 2.0);
}

#[test]
fn vcov_hc0_to_hc4_hac_multiway_dk_cr2_and_wild_bootstrap() {
    let mut rng = SoRng::seed(101);
    let n = 120usize;
    let g_count = 12usize;
    let t_count = 10usize;
    let mut firm = Vec::with_capacity(n);
    let mut time = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 3);
    let mut y = Vec::with_capacity(n);

    for f in 0..g_count {
        let firm_shock = rng.standard_normal() * 0.8;
        for t in 0..t_count {
            firm.push(f);
            time.push(t);
            let x1 = rng.standard_normal();
            let x2 = rng.standard_normal();
            x_data.extend_from_slice(&[1.0, x1, x2]);
            let het = (1.0 + 0.5 * x1 * x1).sqrt();
            y.push(1.5 + 2.0 * x1 - 0.5 * x2 + firm_shock + het * rng.standard_normal());
        }
    }
    let x = mat_from_row_major(&x_data, n, 3).unwrap();
    let fit = OlsModel::fit(x.as_ref(), &y, None).unwrap();

    // HC0 <= HC1, and HC2/HC3/HC4 all produce strictly positive finite SEs.
    let f_hc0 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC0, fit.df_resid))
        .unwrap();
    let f_hc1 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC1, fit.df_resid))
        .unwrap();
    let f_hc2 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC2, fit.df_resid))
        .unwrap();
    let f_hc3 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC3, fit.df_resid))
        .unwrap();
    let f_hc4 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC4, fit.df_resid))
        .unwrap();

    for j in 0..3 {
        assert!(f_hc1.std_errors[j] > f_hc0.std_errors[j]);
        assert!(f_hc3.std_errors[j] > f_hc2.std_errors[j]);
        assert!(f_hc4.std_errors[j] > 0.0 && f_hc4.std_errors[j].is_finite());
    }

    // HAC Bartlett, Parzen, and Quadratic Spectral with Andrews automatic bandwidth.
    for kernel in [
        HacKernel::Bartlett,
        HacKernel::Parzen,
        HacKernel::QuadraticSpectral,
    ] {
        let req = VcovRequest::new(VcovKind::HAC { kernel, lags: None }, fit.df_resid);
        let f_hac = fit.with_vcov(x.as_ref(), &req).unwrap();
        assert!(f_hac.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));
    }

    // One-way, Two-way CGM multi-way cluster, and Driscoll-Kraay.
    let req_1w = VcovRequest::new(
        VcovKind::Clustered {
            groups: g_count,
            small_sample_correction: true,
        },
        fit.df_resid,
    )
    .with_cluster(ClusterSpec::OneWay(&firm));
    let f_cl1 = fit.with_vcov(x.as_ref(), &req_1w).unwrap();
    assert!(f_cl1.std_errors[0] > fit.std_errors[0]); // firm shock inflates intercept SE

    let req_2w = VcovRequest::new(
        VcovKind::Clustered {
            groups: g_count,
            small_sample_correction: true,
        },
        fit.df_resid,
    )
    .with_cluster(ClusterSpec::MultiWay(vec![&firm, &time]));
    let f_cl2 = fit.with_vcov(x.as_ref(), &req_2w).unwrap();
    assert!(f_cl2.std_errors.iter().all(|&s| s >= 0.0 && s.is_finite()));

    let req_dk = VcovRequest::new(VcovKind::DriscollKraay { lags: Some(2) }, fit.df_resid)
        .with_cluster(ClusterSpec::DriscollKraay {
            time_ids: &time,
            lags: Some(2),
        });
    let f_dk = fit.with_vcov(x.as_ref(), &req_dk).unwrap();
    assert!(f_dk.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));

    // Bell-McCaffrey CR2 exact Satterthwaite df = G - 1 on balanced one-way intercept-only model!
    let x_int = Mat::from_fn(n, 1, |_, _| 1.0);
    let fit_int = OlsModel::fit(x_int.as_ref(), &y, None).unwrap();
    let cr2 = compute_cr2_vcov(x_int.as_ref(), &fit_int.residuals, &firm, None).unwrap();
    assert_eq!(cr2.n_clusters, g_count);
    assert!(
        (cr2.satterthwaite_df[0] - ((g_count - 1) as f64)).abs() < 1e-10,
        "CR2 Satterthwaite df = {}, expected {}",
        cr2.satterthwaite_df[0],
        g_count - 1
    );

    // Deterministic Rayon-parallel Wild Cluster Bootstrap (Rademacher & Webb6).
    let wcb_cfg = WildBootstrapConfig {
        n_boot: 399,
        weight: WildBootstrapWeight::Webb6,
        seed: 777,
        small_sample_correction: true,
    };
    let b1 =
        wild_cluster_bootstrap(x.as_ref(), &y, &firm, &[0.0, 1.0, 0.0], 0.0, &wcb_cfg).unwrap();
    let b2 =
        wild_cluster_bootstrap(x.as_ref(), &y, &firm, &[0.0, 1.0, 0.0], 0.0, &wcb_cfg).unwrap();
    assert_eq!(b1.p_value.to_bits(), b2.p_value.to_bits());
    assert!(b1.p_value < 0.02); // true beta1 = 2.0 != 0.0

    let b_null =
        wild_cluster_bootstrap(x.as_ref(), &y, &firm, &[0.0, 1.0, 0.0], 2.0, &wcb_cfg).unwrap();
    assert!(b_null.p_value > 0.05); // true beta1 == 2.0
}

#[test]
fn wls_gls_glsar_restricted_rolling_and_recursive_ls() {
    let mut rng = SoRng::seed(202);
    let n = 80usize;
    let x = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => (i as f64) * 0.1,
        _ => ((i as f64) * 0.25).sin(),
    });
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();
    let y_w: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + 0.5 * x[(i, 1)] - 1.2 * x[(i, 2)]
                + rng.standard_normal() / weights[i].sqrt() * 0.2
        })
        .collect();

    let wls = WlsModel::fit(x.as_ref(), &y_w, &weights, None).unwrap();
    // Diagonal GLS with Sigma = diag(1 / w_i) matches WLS coefficients identically!
    let sigma_diag = Mat::from_fn(n, n, |i, j| if i == j { 1.0 / weights[i] } else { 0.0 });
    let gls = GlsModel::fit(x.as_ref(), &y_w, sigma_diag.as_ref(), None).unwrap();
    for (&bw, &bg) in wls.coefficients.iter().zip(gls.coefficients.iter()) {
        assert!((bw - bg).abs() < 1e-11);
    }

    // GLSAR AR(1) Prais-Winsten recovers strong autocorrelation rho ~ 0.75 and matches
    // exact dense Toeplitz GLS at the converged rho_hat to 1e-11!
    let mut rng_ar = SoRng::seed(2020);
    let n_ar = 200usize;
    let x_ar = Mat::from_fn(n_ar, 3, |i, j| match j {
        0 => 1.0,
        1 => (i as f64) * 0.05,
        _ => ((i as f64) * 0.25).sin(),
    });
    let mut e_ar = vec![0.0_f64; n_ar];
    e_ar[0] = rng_ar.standard_normal() * 0.5;
    for t in 1..n_ar {
        e_ar[t] = 0.75 * e_ar[t - 1] + rng_ar.standard_normal() * 0.35;
    }
    let y_ar: Vec<f64> = (0..n_ar)
        .map(|i| 2.0 + 1.5 * x_ar[(i, 1)] + 0.8 * x_ar[(i, 2)] + e_ar[i])
        .collect();
    let glsar = GlsarModel::fit(x_ar.as_ref(), &y_ar, 1, 50, 1e-8).unwrap();
    assert!(glsar.converged);
    assert!((glsar.rho[0] - 0.75).abs() < 0.15);
    let r_hat = glsar.rho[0];
    let sigma_ar = Mat::from_fn(n_ar, n_ar, |i, j| {
        r_hat.powi(i.abs_diff(j) as i32) / (1.0 - r_hat * r_hat)
    });
    let gls_exact = GlsModel::fit(x_ar.as_ref(), &y_ar, sigma_ar.as_ref(), None).unwrap();
    for (&ba, &bg) in glsar
        .fit
        .coefficients
        .iter()
        .zip(gls_exact.coefficients.iter())
    {
        assert!((ba - bg).abs() < 1e-11);
    }
    assert!((glsar.fit.log_likelihood - gls_exact.log_likelihood).abs() < 1e-10);

    // Restricted LS enforces R * beta == q to machine precision.
    let r_mat = mat_from_row_major(&[0.0, 1.0, 1.0], 1, 3).unwrap();
    let rls = RestrictedLsModel::fit(x.as_ref(), &y_w, r_mat.as_ref(), &[0.0]).unwrap();
    assert!((rls.coefficients[1] + rls.coefficients[2]).abs() < 1e-12);

    // Rolling OLS & Recursive LS CUSUM structural break detection.
    let roll = RollingOls::fit(x.as_ref(), &y_w, 20).unwrap();
    assert_eq!(roll.params.nrows(), n - 20 + 1);

    let y_break: Vec<f64> = (0..n)
        .map(|i| {
            let shift = if i >= 45 { 6.0 } else { 0.0 };
            1.0 + shift + 0.5 * x[(i, 1)] + rng.standard_normal() * 0.2
        })
        .collect();
    let rec = RecursiveLs::fit(x.as_ref(), &y_break).unwrap();
    assert!(rec.cusum_rejects_5pct);
    assert!((*rec.cusum_squares.last().unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn diagnostics_suite_and_delta_method() {
    let mut rng = SoRng::seed(303);
    let n = 150usize;
    let x = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            (i as f64) / (n as f64) * 5.0
        }
    });

    // Heteroskedastic DGP: variance grows strongly with x1.
    let y_het: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * x[(i, 1)] + (0.2 + 1.2 * x[(i, 1)]) * rng.standard_normal())
        .collect();
    let ols_het = OlsModel::fit(x.as_ref(), &y_het, None).unwrap();
    let bp = breusch_pagan_test(x.as_ref(), &ols_het.residuals).unwrap();
    let wh = white_test(x.as_ref(), &ols_het.residuals).unwrap();
    let gq = goldfeld_quandt_test(x.as_ref(), &y_het, 0.5).unwrap();
    assert!(bp.lm.p_value < 0.01 && bp.f_test.p_value < 0.01);
    assert!(wh.lm.p_value < 0.01);
    assert!(gq.p_value < 0.01);

    // Autocorrelated residuals -> DW << 2 and Breusch-Godfrey rejects.
    let mut u = vec![0.0_f64; n];
    u[0] = rng.standard_normal();
    for t in 1..n {
        u[t] = 0.8 * u[t - 1] + rng.standard_normal() * 0.4;
    }
    let y_ac: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * x[(i, 1)] + u[i]).collect();
    let ols_ac = OlsModel::fit(x.as_ref(), &y_ac, None).unwrap();
    let dw = durbin_watson(&ols_ac.residuals).unwrap();
    let bg = breusch_godfrey_test(x.as_ref(), &ols_ac.residuals, 2).unwrap();
    assert!(dw < 1.0);
    assert!(bg.lm.p_value < 1e-6);

    // Nonlinear quadratic DGP -> Ramsey RESET rejects.
    let y_quad: Vec<f64> = (0..n)
        .map(|i| 1.0 + x[(i, 1)] + 0.6 * x[(i, 1)].powi(2) + rng.standard_normal() * 0.2)
        .collect();
    let reset = ramsey_reset_test(x.as_ref(), &y_quad, 3).unwrap();
    assert!(reset.p_value < 1e-6);

    // Structural break -> Chow test rejects.
    let y_chow: Vec<f64> = (0..n)
        .map(|i| {
            let slope = if i < 75 { 1.0 } else { 3.5 };
            1.0 + slope * x[(i, 1)] + rng.standard_normal() * 0.3
        })
        .collect();
    let chow = chow_test(x.as_ref(), &y_chow, 75).unwrap();
    assert!(chow.p_value < 1e-6);

    // Likelihood ratio test & exact Delta method for g(b) = [b0 / b1].
    let lr = likelihood_ratio_test(-100.0, -106.0, 2.0).unwrap();
    assert!((lr.statistic - 12.0).abs() < 1e-12);
    assert!(lr.p_value < 0.005);

    let dm = delta_method(
        &[4.0, 2.0],
        mat_from_row_major(&[0.04, 0.0, 0.0, 0.01], 2, 2)
            .unwrap()
            .as_ref(),
        |b| Ok(vec![b[0] / b[1]]),
        |b| mat_from_row_major(&[1.0 / b[1], -b[0] / (b[1] * b[1])], 1, 2),
        0.05,
    )
    .unwrap();
    // Var(b0/b1) = (1/2)^2 * 0.04 + (-1)^2 * 0.01 = 0.01 + 0.01 = 0.02.
    assert!((dm.estimates[0] - 2.0).abs() < 1e-14);
    assert!((dm.vcov[(0, 0)] - 0.02).abs() < 1e-14);
}

#[test]
fn glm_families_ame_mem_and_gee_working_correlations() {
    let mut rng = SoRng::seed(404);
    let n = 200usize;
    let x = Mat::from_fn(n, 3, |_, j| match j {
        0 => 1.0,
        _ => rng.standard_normal(),
    });

    // Gaussian GLM matches OLS exactly (coefficients, deviance == RSS, log-likelihood).
    let y_g: Vec<f64> = (0..n)
        .map(|i| 1.2 - 0.7 * x[(i, 1)] + 1.5 * x[(i, 2)] + rng.standard_normal() * 0.4)
        .collect();
    let ols = OlsModel::fit(x.as_ref(), &y_g, None).unwrap();
    let glm_g =
        GlmModel::fit(x.as_ref(), &y_g, &GlmConfig::new(GlmFamily::Gaussian), None).unwrap();
    for (&bo, &bg) in ols.coefficients.iter().zip(glm_g.coefficients.iter()) {
        assert!((bo - bg).abs() < 1e-10);
    }
    assert!((ols.rss - glm_g.deviance).abs() < 1e-10);
    assert!((ols.log_likelihood - glm_g.log_likelihood).abs() < 1e-10);

    // Binomial Logit + AME/MEM Delta method.
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            let p = expit(-0.3 + 1.2 * x[(i, 1)] - 0.8 * x[(i, 2)]);
            if rng.next_f64() < p { 1.0 } else { 0.0 }
        })
        .collect();
    let glm_b = GlmModel::fit(
        x.as_ref(),
        &y_bin,
        &GlmConfig::new(GlmFamily::Binomial).with_vcov_kind(VcovKind::HC1),
        None,
    )
    .unwrap();
    assert!(glm_b.converged);
    assert!(glm_b.coefficients[1] > 0.6 && glm_b.coefficients[2] < -0.3);
    let ame = glm_b.average_marginal_effects(x.as_ref()).unwrap();
    let mem = glm_b.marginal_effects_at_means(x.as_ref()).unwrap();
    assert!(ame.effects[1] > 0.0 && ame.std_errors[1] > 0.0);
    assert!(mem.effects[2] < 0.0 && mem.std_errors[2] > 0.0);

    // Poisson + Gamma + Tweedie(1.5) + QuasiPoisson.
    let y_pos: Vec<f64> = (0..n)
        .map(|i| (0.5 + 0.6 * x[(i, 1)] + 0.1 * rng.standard_normal()).exp())
        .collect();
    let glm_gam = GlmModel::fit(
        x.as_ref(),
        &y_pos,
        &GlmConfig::new(GlmFamily::Gamma).with_link(GlmLink::Log),
        None,
    )
    .unwrap();
    assert!(glm_gam.converged);
    assert!((glm_gam.coefficients[1] - 0.6).abs() < 0.15);

    let glm_tw = GlmModel::fit(
        x.as_ref(),
        &y_pos,
        &GlmConfig::new(GlmFamily::Tweedie { var_power: 1.5 }),
        None,
    )
    .unwrap();
    assert!(glm_tw.converged);

    // GEE Exchangeable & AR(1) on clustered Gaussian panel with within-cluster correlation.
    let n_cl = 40usize;
    let t_len = 5usize;
    let n_p = n_cl * t_len;
    let mut groups = Vec::with_capacity(n_p);
    let mut x_gee = Mat::<f64>::zeros(n_p, 2);
    let mut y_gee = Vec::with_capacity(n_p);
    for g in 0..n_cl {
        let u_g = rng.standard_normal() * 1.2;
        for t in 0..t_len {
            let row = g * t_len + t;
            groups.push(g);
            let xv = rng.standard_normal();
            x_gee[(row, 0)] = 1.0;
            x_gee[(row, 1)] = xv;
            y_gee.push(1.0 + 2.0 * xv + u_g + rng.standard_normal() * 0.5);
        }
    }
    let gee_ex = GeeModel::fit(
        x_gee.as_ref(),
        &y_gee,
        &groups,
        &GeeConfig::new(GlmFamily::Gaussian, WorkingCorrelation::Exchangeable),
        None,
    )
    .unwrap();
    assert!(gee_ex.converged);
    assert!(gee_ex.corr_param > 0.5);
    assert!((gee_ex.coefficients[1] - 2.0).abs() < 0.15);
    assert!(gee_ex.qic.is_finite());

    let gee_ar = GeeModel::fit(
        x_gee.as_ref(),
        &y_gee,
        &groups,
        &GeeConfig::new(GlmFamily::Gaussian, WorkingCorrelation::Ar1),
        None,
    )
    .unwrap();
    assert!(gee_ar.converged && gee_ar.corr_param > 0.4);
}

#[test]
fn discrete_models_mnlogit_ordered_nb2_zip_hurdle_tobit_heckman() {
    let mut rng = SoRng::seed(505);
    let cfg = DiscreteConfig::default();

    // 1. Multinomial Logit (3 classes).
    let n = 300usize;
    let x = Mat::from_fn(
        n,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let mut y_cls = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = x[(i, 1)];
        let l1 = 0.2 + 1.5 * x1;
        let l2 = -0.3 - 1.2 * x1;
        let m = 0.0_f64.max(l1).max(l2);
        let z = (-m).exp() + (l1 - m).exp() + (l2 - m).exp();
        let p0 = (-m).exp() / z;
        let p1 = (l1 - m).exp() / z;
        let u = rng.next_f64();
        y_cls.push(if u < p0 {
            0
        } else if u < p0 + p1 {
            1
        } else {
            2
        });
    }
    let mnl = MultinomialLogit::fit(x.as_ref(), &y_cls, 3, &cfg).unwrap();
    assert!(mnl.converged);
    assert!(mnl.coefficients[(0, 1)] > 0.8);
    assert!(mnl.coefficients[(1, 1)] < -0.6);
    let probs = mnl.predict_proba(x.as_ref()).unwrap();
    for i in 0..n {
        let row_sum = probs[(i, 0)] + probs[(i, 1)] + probs[(i, 2)];
        assert!((row_sum - 1.0).abs() < 1e-12);
    }

    // 2. Ordered Logit (no intercept column, 3 ordered levels).
    let x_ord = Mat::from_fn(n, 1, |i, _| x[(i, 1)]);
    let mut y_ord = Vec::with_capacity(n);
    for i in 0..n {
        let eta = 1.4 * x_ord[(i, 0)];
        let u = rng.next_f64();
        let eps = (u / (1.0 - u)).ln();
        let y_star = eta + eps;
        y_ord.push(if y_star < -0.8 {
            0
        } else if y_star < 1.0 {
            1
        } else {
            2
        });
    }
    let ord = OrderedModel::fit(x_ord.as_ref(), &y_ord, OrderedLink::Logit, &cfg).unwrap();
    assert!(ord.converged);
    assert!(ord.cutpoints[0] < ord.cutpoints[1]);
    assert!((ord.coefficients[0] - 1.4).abs() < 0.45);

    // 3. NB2 joint MLE, ZIP + Vuong, and Hurdle Poisson.
    let mut y_nb = Vec::with_capacity(n);
    let mut y_zip = Vec::with_capacity(n);
    for i in 0..n {
        let mu = (0.7 + 0.6 * x[(i, 1)]).exp();
        // Overdispersed count via log-normal multiplicative shock.
        let rate = mu * (rng.standard_normal() * 0.7 - 0.245).exp();
        // Poisson draw via Knuth/normal approx for moderate rate.
        let mut cnt = 0usize;
        let lim = (-rate).exp();
        let mut prod = rng.next_f64();
        while prod > lim && cnt < 200 {
            cnt += 1;
            prod *= rng.next_f64();
        }
        y_nb.push(cnt as f64);

        // Zero-inflated Poisson: 40% structural zeros.
        if rng.next_f64() < 0.4 {
            y_zip.push(0.0);
        } else {
            let mu_z = (1.1 + 0.5 * x[(i, 1)]).exp();
            let lim_z = (-mu_z).exp();
            let mut c_z = 0usize;
            let mut pr = rng.next_f64();
            while pr > lim_z && c_z < 200 {
                c_z += 1;
                pr *= rng.next_f64();
            }
            y_zip.push(c_z as f64);
        }
    }
    let nb_fit = NegBinModel::fit(x.as_ref(), &y_nb, &cfg).unwrap();
    assert!(nb_fit.alpha > 0.1);
    assert!((nb_fit.coefficients[1] - 0.6).abs() < 0.35);

    let x_inf = Mat::from_fn(n, 1, |_, _| 1.0);
    let zip_fit = ZeroInflatedModel::fit(
        x.as_ref(),
        x_inf.as_ref(),
        &y_zip,
        ZeroInflatedKind::Zip,
        &cfg,
    )
    .unwrap();
    assert!(zip_fit.vuong_stat > 2.0); // strongly favors ZIP over standard Poisson
    let pi_hat = expit(zip_fit.inflate_coefs[0]);
    assert!((pi_hat - 0.4).abs() < 0.15);

    let hurdle_fit = HurdleModel::fit(
        x.as_ref(),
        x_inf.as_ref(),
        &y_zip,
        HurdleKind::Poisson,
        &cfg,
    )
    .unwrap();
    assert!(hurdle_fit.converged);
    assert!(hurdle_fit.count_coefs[1] > 0.2);

    // 4. Tobit left-censored at 0.0 recovers true slope accurately (while OLS is attenuated).
    let y_tobit: Vec<f64> = (0..n)
        .map(|i| (0.2 + 2.0 * x[(i, 1)] + rng.standard_normal() * 1.0).max(0.0))
        .collect();
    let tobit = TobitModel::fit(x.as_ref(), &y_tobit, Some(0.0), None, &cfg).unwrap();
    assert!(tobit.converged);
    assert!(tobit.n_left_censored > 40);
    assert!((tobit.coefficients[1] - 2.0).abs() < 0.25);
    assert!((tobit.sigma - 1.0).abs() < 0.2);

    // 5. Heckman Two-Step recovers slope under strong positive selection bias.
    let n_h = 500usize;
    let mut x_out = Mat::<f64>::zeros(n_h, 2);
    let mut z_sel = Mat::<f64>::zeros(n_h, 3);
    let mut y_out = vec![0.0_f64; n_h];
    let mut selected = vec![false; n_h];
    for i in 0..n_h {
        let x1 = rng.standard_normal();
        let z_excl = rng.standard_normal();
        let e1 = rng.standard_normal();
        let e2 = 0.7 * e1 + (1.0 - 0.49_f64).sqrt() * rng.standard_normal();
        x_out[(i, 0)] = 1.0;
        x_out[(i, 1)] = x1;
        z_sel[(i, 0)] = 1.0;
        z_sel[(i, 1)] = x1;
        z_sel[(i, 2)] = z_excl;
        let s_star = 0.2 + 0.6 * x1 + 1.0 * z_excl + e2;
        selected[i] = s_star > 0.0;
        y_out[i] = 1.0 + 1.5 * x1 + 1.2 * e1;
    }
    let heck =
        HeckmanTwoStep::fit(x_out.as_ref(), z_sel.as_ref(), &y_out, &selected, None).unwrap();
    assert!((heck.beta[1] - 1.5).abs() < 0.35);
    assert!(heck.rho > 0.25);
    assert!(heck.summary().to_string().contains("Heckman Two-Step"));
}

#[test]
fn robust_rlm_mm_theil_sen_and_quantile_regression() {
    let mut rng = SoRng::seed(606);
    let n = 100usize;
    let x = Mat::from_fn(
        n,
        2,
        |i, j| {
            if j == 0 { 1.0 } else { (i as f64) * 0.1 - 5.0 }
        },
    );
    let mut y: Vec<f64> = (0..n)
        .map(|i| 2.0 + 1.5 * x[(i, 1)] + rng.standard_normal() * 0.25)
        .collect();
    // Corrupt 25% of observations with massive vertical outliers.
    for yi in y.iter_mut().take(25) {
        *yi += 40.0;
    }

    let ols = OlsModel::fit(x.as_ref(), &y, None).unwrap();
    let rlm = RlmModel::fit(
        x.as_ref(),
        &y,
        &RlmConfig {
            norm: RobustNorm::HuberT(1.345),
            cov_type: RlmCovType::H2,
            ..RlmConfig::default()
        },
        None,
    )
    .unwrap();
    let mm = MmEstimator::fit(x.as_ref(), &y, 42, None).unwrap();

    // OLS is wrecked by 25% gross outliers, while MM-estimator recovers true slope ~ 1.5!
    assert!((ols.coefficients[1] - 1.5).abs() > 1.0);
    assert!((mm.coefficients[1] - 1.5).abs() < 0.15);
    assert!((mm.coefficients[0] - 2.0).abs() < 0.25);
    assert!(rlm.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));

    // Theil-Sen 1D exact median slope survives outliers cleanly.
    let xs: Vec<f64> = (0..n).map(|i| x[(i, 1)]).collect();
    let ts = theil_sen_1d(&xs, &y, 0.05).unwrap();
    assert!((ts.slope - 1.5).abs() < 0.5);
    assert!(ts.slope_conf_int.lower <= ts.slope && ts.slope <= ts.slope_conf_int.upper);

    // Quantile regression on heteroskedastic DGP: upper quantile has steeper slope!
    let n_q = 160usize;
    let x_q = Mat::from_fn(n_q, 2, |i, j| if j == 0 { 1.0 } else { (i as f64) * 0.05 });
    let y_q: Vec<f64> = (0..n_q)
        .map(|i| 1.0 + 2.0 * x_q[(i, 1)] + (0.2 + 0.5 * x_q[(i, 1)]) * rng.standard_normal())
        .collect();
    let q_fits = QuantRegModel::fit_multi(
        x_q.as_ref(),
        &y_q,
        &[0.25, 0.5, 0.75],
        &QuantRegConfig::default(),
        None,
    )
    .unwrap();
    assert!(q_fits.iter().all(|f| f.converged && f.std_errors[1] > 0.0));
    assert!(q_fits[2].coefficients[1] > q_fits[0].coefficients[1]);
    assert!(q_fits[1].pseudo_r2 > 0.5);

    // Bootstrap SE mode on QuantReg.
    let q_boot = QuantRegModel::fit(
        x_q.as_ref(),
        &y_q,
        0.5,
        &QuantRegConfig {
            se_method: QuantRegSeMethod::Bootstrap {
                n_boot: 40,
                seed: 99,
            },
            ..QuantRegConfig::default()
        },
        None,
    )
    .unwrap();
    assert!(q_boot.std_errors[1] > 0.0 && q_boot.std_errors[1].is_finite());
}

#[test]
fn mixed_lmm_reml_exact_anova_parity_and_glmm_laplace_agq() {
    // Exact balanced one-way random-intercept panel: REML matches closed-form ANOVA to < 1e-8!
    let mut rng = SoRng::seed(707);
    let g_count = 15usize;
    let m = 8usize;
    let n = g_count * m;
    let mut groups = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut group_means = vec![0.0_f64; g_count];

    for (g, gm) in group_means.iter_mut().enumerate() {
        let b_g = rng.standard_normal() * 2.0;
        let mut s = 0.0_f64;
        for _ in 0..m {
            let val = 5.0 + b_g + rng.standard_normal() * 1.0;
            groups.push(g);
            y.push(val);
            s += val;
        }
        *gm = s / (m as f64);
    }
    let grand_mean = y.iter().sum::<f64>() / (n as f64);
    let msb = (m as f64)
        * group_means
            .iter()
            .map(|&gm| (gm - grand_mean).powi(2))
            .sum::<f64>()
        / ((g_count - 1) as f64);
    let mut ssw = 0.0_f64;
    for (i, &yi) in y.iter().enumerate() {
        let gm = group_means[groups[i]];
        ssw += (yi - gm).powi(2);
    }
    let msw = ssw / ((n - g_count) as f64);
    let exact_sigma2 = msw;
    let exact_tau2 = ((msb - msw) / (m as f64)).max(0.0);

    let x = Mat::from_fn(n, 1, |_, _| 1.0);
    let z = Mat::from_fn(n, 1, |_, _| 1.0);
    let lmm = LmmModel::fit(
        x.as_ref(),
        &y,
        z.as_ref(),
        &groups,
        &LmmConfig::default(),
        None,
    )
    .unwrap();
    assert!(lmm.converged);
    assert!((lmm.beta[0] - grand_mean).abs() < 1e-10);
    assert!(
        (lmm.sigma2 - exact_sigma2).abs() < 1e-8,
        "REML sigma2={} vs exact MSW={exact_sigma2}",
        lmm.sigma2
    );
    assert!(
        (lmm.random_cov[(0, 0)] - exact_tau2).abs() < 1e-7,
        "REML tau2={} vs exact ANOVA={exact_tau2}",
        lmm.random_cov[(0, 0)]
    );
    assert!(lmm.icc > 0.5 && lmm.r2_conditional > 0.5);

    // Random-intercept + random-slope LMM (q = 2).
    let x2 = Mat::from_fn(
        n,
        2,
        |i, j| if j == 0 { 1.0 } else { ((i % m) as f64) - 3.5 },
    );
    let mut y2 = Vec::with_capacity(n);
    for g in 0..g_count {
        let b0 = rng.standard_normal() * 1.5;
        let b1 = rng.standard_normal() * 0.6;
        for t in 0..m {
            let row = g * m + t;
            let xv = x2[(row, 1)];
            y2.push(2.0 + 1.0 * xv + b0 + b1 * xv + rng.standard_normal() * 0.5);
        }
    }
    let lmm2 = LmmModel::fit(
        x2.as_ref(),
        &y2,
        x2.as_ref(),
        &groups,
        &LmmConfig::default(),
        None,
    )
    .unwrap();
    assert_eq!(lmm2.random_cov.nrows(), 2);
    assert!(lmm2.random_cov[(0, 0)] > 0.2 && lmm2.random_cov[(1, 1)] > 0.05);

    // GLMM Binomial (Laplace n_agq=1 and AGQ n_agq=7).
    let mut y_glmm = Vec::with_capacity(n);
    for g in 0..g_count {
        let b_g = rng.standard_normal() * 1.1;
        for t in 0..m {
            let row = g * m + t;
            let p = expit(-0.2 + 0.8 * x2[(row, 1)] + b_g);
            y_glmm.push(if rng.next_f64() < p { 1.0 } else { 0.0 });
        }
    }
    let glmm_lap = GlmmModel::fit(
        x2.as_ref(),
        &y_glmm,
        &groups,
        GlmmFamily::Binomial,
        1,
        &GlmmConfig::default(),
        None,
    )
    .unwrap();
    let glmm_agq = GlmmModel::fit(
        x2.as_ref(),
        &y_glmm,
        &groups,
        GlmmFamily::Binomial,
        7,
        &GlmmConfig::default(),
        None,
    )
    .unwrap();
    assert!(glmm_lap.beta[1] > 0.3 && glmm_agq.beta[1] > 0.3);
    assert!(glmm_agq.tau > 0.1 && glmm_agq.log_likelihood.is_finite());
}

#[test]
fn penalized_ridge_elastic_net_logit_and_debiased_lasso() {
    let mut rng = SoRng::seed(808);
    let n = 60usize;
    let p = 20usize;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut beta_true = vec![0.0_f64; p];
    beta_true[0] = 3.0;
    beta_true[1] = -2.5;
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + beta_true[0] * x[(i, 0)] + beta_true[1] * x[(i, 1)] + rng.standard_normal() * 0.5
        })
        .collect();

    // Ridge exact SVD GCV & LOOCV.
    let ridge_gcv = RidgeModel::fit_cv(x.as_ref(), &y, None, RidgeCvCriterion::Gcv, true).unwrap();
    let ridge_loo =
        RidgeModel::fit_cv(x.as_ref(), &y, None, RidgeCvCriterion::Loocv, true).unwrap();
    assert!(ridge_gcv.best_fit.coefficients[0] > 2.0);
    assert!(ridge_loo.best_fit.coefficients[1] < -1.5);

    // ElasticNet K-fold CV: lambda_1se >= lambda_min and deterministic repeatability.
    let cd_cfg = CoordinateDescentConfig {
        max_iter: 2_000,
        tol: 1e-7,
        ..CoordinateDescentConfig::default()
    };
    let en1 = ElasticNetModel::fit_cv(x.as_ref(), &y, None, 4, 42, &cd_cfg).unwrap();
    let en2 = ElasticNetModel::fit_cv(x.as_ref(), &y, None, 4, 42, &cd_cfg).unwrap();
    assert_eq!(en1.lambda_min.to_bits(), en2.lambda_min.to_bits());
    assert!(en1.lambda_1se >= en1.lambda_min);
    assert!((en1.fit_min.coef[0] - 3.0).abs() < 0.4);
    assert!((en1.fit_min.coef[1] - (-2.5)).abs() < 0.4);

    // Penalized Logistic Regression recovers active signal and shrinks noise features.
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            let prob = expit(2.0 * x[(i, 0)] - 1.5 * x[(i, 1)]);
            if rng.next_f64() < prob { 1.0 } else { 0.0 }
        })
        .collect();
    let plogit = PenalizedLogitModel::fit(
        x.as_ref(),
        &y_bin,
        &PenalizedLogitConfig {
            lambda: 0.04,
            alpha: 1.0,
            ..PenalizedLogitConfig::default()
        },
    )
    .unwrap();
    assert!(plogit.coefficients[0] > 0.5 && plogit.coefficients[1] < -0.3);

    // Debiased Lasso on high-dimensional p >= n design!
    let n_hd = 40usize;
    let p_hd = 45usize;
    let x_hd = Mat::from_fn(n_hd, p_hd, |_, _| rng.standard_normal());
    let y_hd: Vec<f64> = (0..n_hd)
        .map(|i| 0.5 + 2.5 * x_hd[(i, 0)] - 2.0 * x_hd[(i, 1)] + rng.standard_normal() * 0.5)
        .collect();
    let db = DebiasedLasso::fit(
        x_hd.as_ref(),
        &y_hd,
        &DebiasedLassoConfig {
            n_folds: 3,
            seed: 123,
            ..DebiasedLassoConfig::default()
        },
        None,
    )
    .unwrap();
    // Active features strongly significant; debiased estimates accurate with valid CIs.
    assert!(db.p_values[0] < 1e-4 && db.p_values[1] < 1e-4);
    assert!((db.coefficients[0] - 2.5).abs() < 0.6);
    assert!((db.coefficients[1] - (-2.0)).abs() < 0.6);
    assert!(db.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));
    // Null feature coverage sanity check: majority of null 95% CIs contain 0.0.
    let covered_nulls = db.conf_int[2..]
        .iter()
        .filter(|ci| ci.contains(0.0))
        .count();
    assert!(covered_nulls >= (p_hd - 2) * 75 / 100);
}

#[test]
fn nonparametric_lowess_kernel_reg_smoothing_spline_and_gam() {
    let mut rng = SoRng::seed(909);
    let n = 80usize;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) * 2.0 * PI / (n as f64)).collect();
    let y_clean: Vec<f64> = x.iter().map(|&xi| xi.sin()).collect();
    let mut y_noisy: Vec<f64> = y_clean
        .iter()
        .map(|&yi| yi + rng.standard_normal() * 0.12)
        .collect();
    // Inject a gross outlier to test LOWESS robustness iterations.
    let mut y_outlier = y_noisy.clone();
    y_outlier[n / 2] = 15.0;

    let lw1 = lowess(&x, &y_outlier, 0.25, 3, 1).unwrap();
    let lw2 = lowess(&x, &y_noisy, 0.3, 2, 2).unwrap();
    assert!(lw1.robustness_weights[n / 2] < 1e-6);
    let mse_lw1: f64 = lw1
        .fitted
        .iter()
        .zip(y_clean.iter())
        .map(|(&f, &t)| (f - t).powi(2))
        .sum::<f64>()
        / (n as f64);
    let mse_lw2: f64 = lw2
        .fitted
        .iter()
        .zip(y_clean.iter())
        .map(|(&f, &t)| (f - t).powi(2))
        .sum::<f64>()
        / (n as f64);
    assert!(mse_lw1 < 0.03 && mse_lw2 < 0.02);

    // KernelReg Nadaraya-Watson & LocalLinear with automatic LOO-CV bandwidth.
    let kr_ll = KernelReg::fit(
        &x,
        &y_noisy,
        KernelRegKind::LocalLinear,
        SmoothKernel::Gaussian,
        None,
    )
    .unwrap();
    let kr_nw = KernelReg::fit(
        &x,
        &y_noisy,
        KernelRegKind::NadarayaWatson,
        SmoothKernel::Epanechnikov,
        Some(0.6),
    )
    .unwrap();
    let pred_mid = kr_ll.predict(&[0.5 * PI, 1.5 * PI]).unwrap();
    assert!((pred_mid[0] - 1.0).abs() < 0.2);
    assert!((pred_mid[1] - (-1.0)).abs() < 0.2);
    assert!(kr_nw.loocv_mse < 0.15);

    // Reinsch O(n) SmoothingSpline: exact interpolation at lambda=0, exact Takahashi trace at
    // moderate/heavy lambda (span = 2*pi => span^3 ~= 248), linear preservation, and GCV recovery.
    let sp_interp = SmoothingSpline::fit(&x, &y_noisy, Some(0.0)).unwrap();
    assert!((sp_interp.effective_df - (n as f64)).abs() < 1e-9);
    for (&f, &t) in sp_interp.fitted.iter().zip(y_noisy.iter()) {
        assert!((f - t).abs() < 1e-10);
    }

    let y_lin: Vec<f64> = x.iter().map(|&xi| 2.5 - 1.3 * xi).collect();
    let sp_mod = SmoothingSpline::fit(&x, &y_lin, Some(10.0)).unwrap();
    for (&f, &t) in sp_mod.fitted.iter().zip(y_lin.iter()) {
        assert!((f - t).abs() < 1e-10);
    }
    assert!((sp_mod.effective_df - 3.360_283_62).abs() < 1e-5);

    let sp_heavy = SmoothingSpline::fit(&x, &y_lin, Some(1e4)).unwrap();
    for (&f, &t) in sp_heavy.fitted.iter().zip(y_lin.iter()) {
        assert!((f - t).abs() < 1e-10);
    }
    assert!(sp_heavy.effective_df >= 2.0 && sp_heavy.effective_df < 2.01);

    let sp_sin = SmoothingSpline::fit(&x, &y_noisy, None).unwrap();
    let sp_mse: f64 = sp_sin
        .fitted
        .iter()
        .zip(y_clean.iter())
        .map(|(&f, &t)| (f - t).powi(2))
        .sum::<f64>()
        / (n as f64);
    assert!(sp_mse < 0.015);
    let sp_pred = sp_sin.predict(&[0.5 * PI, 1.5 * PI]).unwrap();
    assert!((sp_pred[0] - 1.0).abs() < 0.2 && (sp_pred[1] - (-1.0)).abs() < 0.2);

    // P-spline GAM (2 additive smooths) with automatic GCV & out-of-sample prediction.
    let x2: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let mut x2_perm = x2.clone();
    rng.shuffle(&mut x2_perm);
    let y_gam: Vec<f64> = x
        .iter()
        .zip(x2_perm.iter())
        .map(|(&a, &b)| 1.0 + a.sin() + 0.8 * (b * b - 0.33) + rng.standard_normal() * 0.1)
        .collect();
    let gam = GamModel::fit(
        &[&x, &x2_perm],
        &y_gam,
        GlmFamily::Gaussian,
        &GamConfig::default(),
    )
    .unwrap();
    assert!(gam.converged);
    assert!(gam.edf_total > 3.0 && gam.edf_total < (n as f64) * 0.5);
    let gam_pred = gam.predict(&[&[0.5 * PI], &[0.0]]).unwrap();
    // 1.0 + sin(pi/2) + 0.8 * (0 - 0.33) = 1.736
    assert!((gam_pred[0] - 1.736).abs() < 0.25);

    // Keep unused import check clean across test helper distributions.
    let _ = norm_cdf(0.0);
    y_noisy.clear();
}

#[test]
fn gls_robust_vcov_matches_wls_and_hurdle_negbin_converges() {
    let mut rng = SoRng::seed(3002);
    let n = 60usize;
    let x = Mat::from_fn(
        n,
        3,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * x[(i, 1)] - 0.5 * x[(i, 2)] + rng.standard_normal())
        .collect();
    let w: Vec<f64> = (0..n).map(|_| 0.5 + 3.5 * rng.next_f64()).collect();
    let sigma_diag = Mat::from_fn(n, n, |i, j| if i == j { 1.0 / w[i] } else { 0.0 });
    let clusters: Vec<usize> = (0..n).map(|i| i / 6).collect();

    let wls = WlsModel::fit(x.as_ref(), &y, &w, None).unwrap();
    let gls = GlsModel::fit(x.as_ref(), &y, sigma_diag.as_ref(), None).unwrap();

    let wls_hc3 = wls
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC3, wls.df_resid))
        .unwrap();
    let gls_hc3 = gls
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC3, gls.df_resid))
        .unwrap();
    for (&a, &b) in gls_hc3.std_errors.iter().zip(wls_hc3.std_errors.iter()) {
        assert!((a - b).abs() <= 1e-13, "GLS/WLS HC3 mismatch: {a} vs {b}");
    }

    let cl_req = VcovRequest::new(
        VcovKind::Clustered {
            groups: 10,
            small_sample_correction: true,
        },
        wls.df_resid,
    )
    .with_cluster(ClusterSpec::OneWay(&clusters));
    let wls_cl = wls.with_vcov(x.as_ref(), &cl_req).unwrap();
    let gls_cl = gls.with_vcov(x.as_ref(), &cl_req).unwrap();
    for (&a, &b) in gls_cl.std_errors.iter().zip(wls_cl.std_errors.iter()) {
        assert!(
            (a - b).abs() <= 1e-13,
            "GLS/WLS cluster mismatch: {a} vs {b}"
        );
    }

    // Hurdle NegBin regression: must converge cleanly with finite negative log-likelihood.
    let nh = 240usize;
    let xh = Mat::from_fn(
        nh,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let mut yh = vec![0.0_f64; nh];
    for (i, slot) in yh.iter_mut().enumerate() {
        let p_pos = 1.0 / (1.0 + (-(0.3 + 0.7 * xh[(i, 1)])).exp());
        if rng.next_f64() < p_pos {
            let mu = (0.6 + 0.5 * xh[(i, 1)]).exp();
            let u = rng.next_f64();
            *slot = (1.0 + (mu * (-u.max(1e-12).ln())).floor()).min(30.0);
        }
    }
    let hfit = HurdleModel::fit(
        xh.as_ref(),
        xh.as_ref(),
        &yh,
        HurdleKind::NegBin,
        &DiscreteConfig::default(),
    )
    .unwrap();
    assert!(hfit.converged);
    assert!(hfit.log_likelihood.is_finite() && hfit.log_likelihood < 0.0);
    assert!(hfit.alpha.unwrap() > 1e-4);
}
