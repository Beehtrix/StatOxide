use so_core::{OwnedColumn, SoRng, Table};
use so_linalg::Mat;
use so_reg::OlsModel;

use crate::{
    AugSynthConfig, AugmentedSynth, BetweenModel, BorusyakConfig, BorusyakImputation,
    CallawaySantAnna, CallawaySantAnnaConfig, ControlGroup, DidAggregation, DidEstMethod,
    DynamicPanelConfig, DynamicPanelGmm, DynamicPanelMethod, EventStudy, EventStudyConfig,
    FamaMacBeth, FamaMacBethConfig, FamaMacBethSeMethod, FeOlsConfig, FeOlsModel,
    FirstDifferenceModel, HonestDidMethod, HonestDidSensitivity, IvConfig, IvEstimator, IvModel,
    PanelLinearConfig, PanelVcovSpec, PooledOlsModel, RandomEffectsConfig, RandomEffectsModel,
    RddConfig, RddKernel, RddModel, ReVarianceMethod, SdidConfig, SdidSeMethod, SunAbraham,
    SunAbrahamConfig, SurConfig, SurModel, SynthConfig, SyntheticControl, SyntheticDid,
    SystemEquation, ThreeSlsModel, hausman_test, pesaran_cd_test, rdd_density_test,
};

// ============================================================================
// 1. Panel HDFE, Random Effects, FD/Between/Pooled, Hausman, Pesaran CD, GMM
// ============================================================================

#[test]
fn fe_ols_two_way_hdfe_matches_full_dummy_ols_and_formula() {
    let mut rng = SoRng::seed(101);
    let n_firms = 12usize;
    let n_years = 6usize;

    let mut firms = Vec::new();
    let mut years = Vec::new();
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    let mut y = Vec::new();

    let firm_fe: Vec<f64> = (0..n_firms).map(|i| 0.7 * (i as f64) - 2.0).collect();
    let year_fe: Vec<f64> = (0..n_years).map(|t| -0.5 * (t as f64) + 1.0).collect();

    for f in 0..n_firms {
        for t in 0..n_years {
            // Make slightly unbalanced without creating singletons.
            if f == 0 && t == 0 {
                continue;
            }
            let v1 = 0.4 * firm_fe[f] + rng.standard_normal();
            let v2 = -0.3 * year_fe[t] + rng.standard_normal();
            let eps = 0.5 * rng.standard_normal();
            firms.push(f);
            years.push(t);
            x1.push(v1);
            x2.push(v2);
            y.push(2.5 * v1 - 1.3 * v2 + firm_fe[f] + year_fe[t] + eps);
        }
    }
    // Append a singleton firm to verify Correia singleton pruning.
    let n_non_sing = y.len();
    firms.push(999);
    years.push(0);
    x1.push(10.0);
    x2.push(-10.0);
    y.push(100.0);

    let n_all = y.len();
    let x_mat = Mat::from_fn(n_all, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });

    let fe_fit = FeOlsModel::fit(
        &y,
        x_mat.as_ref(),
        &[&firms, &years],
        &FeOlsConfig::default(),
    )
    .expect("FeOlsModel fit");
    assert_eq!(fe_fit.n_singletons_dropped, 1);
    assert_eq!(fe_fit.n_obs, n_non_sing);
    assert_eq!(fe_fit.absorbed_dof, n_firms + n_years - 1);

    // Build explicit full-dummy design on non-singleton rows: [x1, x2, firm_0..11, year_1..5].
    let p_dummy = 2 + n_firms + (n_years - 1);
    let mut x_dummy = Mat::<f64>::zeros(n_non_sing, p_dummy);
    for i in 0..n_non_sing {
        x_dummy[(i, 0)] = x1[i];
        x_dummy[(i, 1)] = x2[i];
        x_dummy[(i, 2 + firms[i])] = 1.0;
        if years[i] > 0 {
            x_dummy[(i, 2 + n_firms + years[i] - 1)] = 1.0;
        }
    }
    let ols_dummy =
        OlsModel::fit(x_dummy.as_ref(), &y[..n_non_sing], None).expect("explicit dummy OLS");

    for j in 0..2 {
        assert!(
            (fe_fit.coefficients[j] - ols_dummy.coefficients[j]).abs() < 1e-10,
            "beta[{j}]: fe={} vs dummy={}",
            fe_fit.coefficients[j],
            ols_dummy.coefficients[j]
        );
        assert!(
            (fe_fit.std_errors[j] - ols_dummy.std_errors[j]).abs() < 1e-10,
            "se[{j}]: fe={} vs dummy={}",
            fe_fit.std_errors[j],
            ols_dummy.std_errors[j]
        );
    }
    assert!((fe_fit.rss - ols_dummy.rss).abs() < 1e-10);
    assert!((fe_fit.df_resid - ols_dummy.df_resid).abs() < 1e-10);
    assert!(fe_fit.within_r2 > 0.9);
    assert!(fe_fit.overall_r2 > fe_fit.within_r2);

    // Formula interface y ~ x1 + x2 | firm + year matches direct fit.
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y.clone())),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("x2", OwnedColumn::F64(x2.clone())),
        (
            "firm",
            OwnedColumn::I64(firms.iter().map(|&v| v as i64).collect()),
        ),
        (
            "year",
            OwnedColumn::I64(years.iter().map(|&v| v as i64).collect()),
        ),
    ])
    .expect("build table");
    let tview = table.as_view();
    let fe_form =
        FeOlsModel::fit_formula("y ~ x1 + x2 | firm + year", &tview, &FeOlsConfig::default())
            .expect("fit_formula");
    for j in 0..2 {
        assert!((fe_form.coefficients[j] - fe_fit.coefficients[j]).abs() < 1e-10);
    }

    // One-way cluster, multi-way cluster, and Driscoll-Kraay covariances all succeed cleanly.
    let cl_cfg = FeOlsConfig {
        vcov: PanelVcovSpec::OneWayCluster {
            clusters: firms.clone(),
            small_sample_correction: true,
        },
        ..FeOlsConfig::default()
    };
    let cl_fit =
        FeOlsModel::fit(&y, x_mat.as_ref(), &[&firms, &years], &cl_cfg).expect("clustered feols");
    assert!(cl_fit.std_errors[0] > 0.0 && cl_fit.std_errors[1] > 0.0);

    let dk_cfg = FeOlsConfig {
        vcov: PanelVcovSpec::DriscollKraay {
            time_ids: years.clone(),
            lags: Some(2),
        },
        ..FeOlsConfig::default()
    };
    let dk_fit = FeOlsModel::fit(&y, x_mat.as_ref(), &[&firms, &years], &dk_cfg).expect("DK feols");
    assert!(dk_fit.std_errors[0] > 0.0);
    assert!(dk_fit.summary().to_string().contains("HDFE Panel OLS"));
}

#[test]
fn random_effects_swamy_arora_and_hausman_specification() {
    let mut rng = SoRng::seed(202);
    let n_ent = 40usize;
    let t_per = 6usize;
    let n = n_ent * t_per;

    // Case A: Random effect alpha_i independent of X (RE consistent & efficient).
    let mut entity_ids = Vec::with_capacity(n);
    let mut x_vals = Vec::with_capacity(n);
    let mut y_exog = Vec::with_capacity(n);
    let mut y_endog = Vec::with_capacity(n);

    for i in 0..n_ent {
        let alpha = 2.0 * rng.standard_normal();
        for _ in 0..t_per {
            let x = rng.standard_normal();
            let u = 0.8 * rng.standard_normal();
            entity_ids.push(i);
            x_vals.push(x);
            y_exog.push(1.0 + 1.5 * x + alpha + u);
            // Correlated random effect: alpha correlates strongly with x_endog_corr = x + 0.8*alpha.
            y_endog.push(1.0 + 1.5 * (x + 0.8 * alpha) + alpha + u);
        }
    }

    let x_re = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x_vals[i] });
    let x_fe = Mat::from_fn(n, 1, |i, _| x_vals[i]);

    let re_sa = RandomEffectsModel::fit(
        &y_exog,
        x_re.as_ref(),
        &entity_ids,
        &RandomEffectsConfig::default(),
    )
    .expect("RE Swamy-Arora");
    assert!((re_sa.coefficients[1] - 1.5).abs() < 0.15);
    assert!(re_sa.sigma_alpha2 > 1.5);
    assert!(re_sa.sigma_u2 > 0.3);
    assert!(re_sa.theta_mean > 0.5 && re_sa.theta_mean < 1.0);
    assert!((re_sa.theta_min - re_sa.theta_max).abs() < 1e-12); // balanced panel

    // Verify Wallace-Hussain and Nerlove variance components run and agree closely on slopes.
    for method in [ReVarianceMethod::WallaceHussain, ReVarianceMethod::Nerlove] {
        let cfg = RandomEffectsConfig {
            method,
            ..RandomEffectsConfig::default()
        };
        let fit = RandomEffectsModel::fit(&y_exog, x_re.as_ref(), &entity_ids, &cfg)
            .expect("RE alt method");
        assert!((fit.coefficients[1] - re_sa.coefficients[1]).abs() < 0.05);
    }

    // Hausman test under valid RE: should NOT reject.
    let fe_exog = FeOlsModel::fit(
        &y_exog,
        x_fe.as_ref(),
        &[&entity_ids],
        &FeOlsConfig::default(),
    )
    .expect("FE exog");
    let re_v1 = Mat::from_fn(1, 1, |_, _| re_sa.vcov[(1, 1)]);
    let h_valid = hausman_test(
        &fe_exog.coefficients,
        fe_exog.vcov.as_ref(),
        &[re_sa.coefficients[1]],
        re_v1.as_ref(),
    )
    .expect("Hausman valid");
    assert!(h_valid.p_value > 0.05, "valid RE p={}", h_valid.p_value);

    // Hausman test when alpha_i correlates with X: MUST strongly reject RE!
    let mut rng2 = SoRng::seed(202);
    let mut x_corr = Vec::with_capacity(n);
    for _ in 0..n_ent {
        let alpha = 2.0 * rng2.standard_normal();
        for _ in 0..t_per {
            let x = rng2.standard_normal();
            let _ = rng2.standard_normal();
            x_corr.push(x + 0.8 * alpha);
        }
    }
    let x_re_c = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x_corr[i] });
    let x_fe_c = Mat::from_fn(n, 1, |i, _| x_corr[i]);
    let re_bad = RandomEffectsModel::fit(
        &y_endog,
        x_re_c.as_ref(),
        &entity_ids,
        &RandomEffectsConfig::default(),
    )
    .expect("RE endog");
    let fe_bad = FeOlsModel::fit(
        &y_endog,
        x_fe_c.as_ref(),
        &[&entity_ids],
        &FeOlsConfig::default(),
    )
    .expect("FE endog");
    let re_bad_v1 = Mat::from_fn(1, 1, |_, _| re_bad.vcov[(1, 1)]);
    let h_bad = hausman_test(
        &fe_bad.coefficients,
        fe_bad.vcov.as_ref(),
        &[re_bad.coefficients[1]],
        re_bad_v1.as_ref(),
    )
    .expect("Hausman correlated");
    assert!(h_bad.p_value < 1e-4, "correlated RE p={}", h_bad.p_value);
}

#[test]
fn first_difference_between_pooled_and_pesaran_cd() {
    let mut rng = SoRng::seed(303);
    let n_ent = 25usize;
    let t_per = 10usize;
    let n = n_ent * t_per;

    let mut entity_ids = Vec::with_capacity(n);
    let mut time_ids = Vec::with_capacity(n);
    let mut x_vals = Vec::with_capacity(n);
    let mut y_vals = Vec::with_capacity(n);
    let mut res_indep = Vec::with_capacity(n);
    let mut res_dep = Vec::with_capacity(n);

    let common_factor: Vec<f64> = (0..t_per).map(|_| 1.5 * rng.standard_normal()).collect();

    for i in 0..n_ent {
        let alpha = 3.0 * rng.standard_normal();
        for (t, &ft) in common_factor.iter().enumerate() {
            let x = rng.standard_normal();
            let e = 0.5 * rng.standard_normal();
            entity_ids.push(i);
            time_ids.push(t);
            x_vals.push(x);
            y_vals.push(alpha + 2.0 * x + e);
            res_indep.push(e);
            res_dep.push(ft + 0.5 * e);
        }
    }

    let x_fd = Mat::from_fn(n, 1, |i, _| x_vals[i]);
    let fd = FirstDifferenceModel::fit(
        &y_vals,
        x_fd.as_ref(),
        &entity_ids,
        &time_ids,
        &PanelLinearConfig::default(),
    )
    .expect("FD fit");
    assert!((fd.coefficients[0] - 2.0).abs() < 0.12);

    let x_int = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x_vals[i] });
    let btw = BetweenModel::fit(
        &y_vals,
        x_int.as_ref(),
        &entity_ids,
        &PanelLinearConfig::default(),
    )
    .expect("Between fit");
    assert_eq!(btw.n_obs, n_ent);

    let pool = PooledOlsModel::fit(&y_vals, x_int.as_ref(), &PanelLinearConfig::default())
        .expect("Pooled");
    assert_eq!(pool.n_obs, n);

    let cd_indep = pesaran_cd_test(&res_indep, &entity_ids, &time_ids).expect("CD indep");
    assert!(
        cd_indep.statistic.abs() < 3.0,
        "CD indep={}",
        cd_indep.statistic
    );

    let cd_dep = pesaran_cd_test(&res_dep, &entity_ids, &time_ids).expect("CD dep");
    assert!(cd_dep.p_value < 1e-6, "CD dep p={}", cd_dep.p_value);
}

#[test]
fn dynamic_panel_arellano_bond_and_blundell_bond_recovery() {
    let mut rng = SoRng::seed(404);
    let n_ent = 140usize;
    let t_burn = 10usize;
    let t_obs = 7usize;
    let true_rho = 0.6_f64;
    let true_beta = 1.2_f64;

    let mut y = Vec::with_capacity(n_ent * t_obs);
    let mut x = Vec::with_capacity(n_ent * t_obs);
    let mut entity_ids = Vec::with_capacity(n_ent * t_obs);
    let mut time_ids = Vec::with_capacity(n_ent * t_obs);

    for i in 0..n_ent {
        let alpha = 1.0 + 0.8 * rng.standard_normal();
        let mut y_prev = alpha / (1.0 - true_rho);
        for t in 0..(t_burn + t_obs) {
            let xt = rng.standard_normal();
            let eps = 0.6 * rng.standard_normal();
            let yt = true_rho * y_prev + true_beta * xt + alpha + eps;
            if t >= t_burn {
                y.push(yt);
                x.push(xt);
                entity_ids.push(i);
                time_ids.push(t - t_burn);
            }
            y_prev = yt;
        }
    }

    let x_mat = Mat::from_fn(y.len(), 1, |i, _| x[i]);

    // Arellano-Bond 2-step Difference GMM with Windmeijer correction.
    let ab_cfg = DynamicPanelConfig {
        method: DynamicPanelMethod::Difference,
        two_step: true,
        windmeijer: true,
        collapse: false,
        ..DynamicPanelConfig::default()
    };
    let ab = DynamicPanelGmm::fit(&y, Some(x_mat.as_ref()), &entity_ids, &time_ids, &ab_cfg)
        .expect("Arellano-Bond fit");
    assert!(
        (ab.coefficients[0] - true_rho).abs() < 0.12,
        "AB rho={}",
        ab.coefficients[0]
    );
    assert!(
        (ab.coefficients[1] - true_beta).abs() < 0.12,
        "AB beta={}",
        ab.coefficients[1]
    );
    // Windmeijer variance should generally inflate naive 2-step SEs.
    assert!(ab.std_errors[0] >= ab.vcov_naive[(0, 0)].sqrt() * 0.99);
    let j = ab.hansen_j.as_ref().expect("Hansen J present");
    assert!(j.p_value > 0.05, "Hansen J p={}", j.p_value);
    let ar1 = ab.ar1_test.as_ref().expect("AR(1) present");
    assert!(ar1.statistic < -1.96, "AR(1) z={}", ar1.statistic);
    let ar2 = ab.ar2_test.as_ref().expect("AR(2) present");
    assert!(ar2.p_value > 0.05, "AR(2) p={}", ar2.p_value);

    // Blundell-Bond System GMM with collapsed instruments.
    let bb_cfg = DynamicPanelConfig {
        method: DynamicPanelMethod::System,
        two_step: true,
        windmeijer: true,
        collapse: true,
        ..DynamicPanelConfig::default()
    };
    let bb = DynamicPanelGmm::fit(&y, Some(x_mat.as_ref()), &entity_ids, &time_ids, &bb_cfg)
        .expect("Blundell-Bond fit");
    assert!(
        (bb.coefficients[0] - true_rho).abs() < 0.12,
        "BB rho={}",
        bb.coefficients[0]
    );
    assert!(
        (bb.coefficients[1] - true_beta).abs() < 0.12,
        "BB beta={}",
        bb.coefficients[1]
    );
}

// ============================================================================
// 2. Instrumental Variables (2SLS, LIML, Fuller, GMM, CUE, HDFE, Weak-IV AR)
// ============================================================================

#[test]
fn iv_estimators_diagnostics_and_formula_hdfe() {
    let mut rng = SoRng::seed(505);
    let n = 400usize;
    let true_beta_exog = 1.0;
    let true_beta_endog = 2.0;

    let mut y = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut endog = Vec::with_capacity(n);
    let mut z1 = Vec::with_capacity(n);
    let mut z2 = Vec::with_capacity(n);
    let mut fe = Vec::with_capacity(n);

    let fe_vals = [-1.5, -0.5, 0.2, 0.8, 1.4, -0.2, 0.5, 1.1];
    for i in 0..n {
        let g = i % fe_vals.len();
        let x1_i = rng.standard_normal();
        let z1_i = rng.standard_normal();
        let z2_i = rng.standard_normal();
        let u_i = rng.standard_normal();
        let v_i = 0.7 * u_i + 0.5 * rng.standard_normal();
        let end_i = 0.6 * z1_i + 0.5 * z2_i + 0.3 * x1_i + 0.4 * fe_vals[g] + v_i;
        let y_i = fe_vals[g] + true_beta_exog * x1_i + true_beta_endog * end_i + u_i;

        fe.push(g);
        x1.push(x1_i);
        endog.push(end_i);
        z1.push(z1_i);
        z2.push(z2_i);
        y.push(y_i);
    }

    let x_exog = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x1[i] });
    let x_endog = Mat::from_fn(n, 1, |i, _| endog[i]);
    let z_excl = Mat::from_fn(n, 2, |i, j| if j == 0 { z1[i] } else { z2[i] });

    for est in [
        IvEstimator::TwoSls,
        IvEstimator::Liml,
        IvEstimator::Fuller(1.0),
        IvEstimator::Gmm { steps: 2 },
        IvEstimator::Cue,
    ] {
        let cfg = IvConfig {
            estimator: est,
            vcov: PanelVcovSpec::HC1,
            ..IvConfig::default()
        };
        let fit = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg,
        )
        .expect("IV fit");
        assert!(
            (fit.coefficients[2] - true_beta_endog).abs() < 0.25,
            "{est:?} beta_endog={}",
            fit.coefficients[2]
        );
        assert!(fit.diagnostics.cragg_donald_f > 50.0);
        assert!(fit.diagnostics.kleibergen_paap_rk_f > 40.0);
        let ov = fit.diagnostics.overid_test.as_ref().expect("overid test");
        assert!(ov.p_value > 0.05, "{est:?} overid p={}", ov.p_value);
        assert!(
            fit.diagnostics.endogeneity_test.p_value < 1e-4,
            "{est:?} endog p={}",
            fit.diagnostics.endogeneity_test.p_value
        );
        let ar_ci = fit.diagnostics.anderson_rubin_ci.expect("bounded AR CI");
        assert!(ar_ci.contains(true_beta_endog));
    }

    // Just-identified LIML == 2SLS identically (kappa == 1.0).
    let z_just = Mat::from_fn(n, 1, |i, _| z1[i]);
    let fit_2sls_j = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog.as_ref(),
        z_just.as_ref(),
        &IvConfig::default(),
    )
    .expect("just-id 2SLS");
    let fit_liml_j = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog.as_ref(),
        z_just.as_ref(),
        &IvConfig {
            estimator: IvEstimator::Liml,
            ..IvConfig::default()
        },
    )
    .expect("just-id LIML");
    assert!((fit_liml_j.kappa.expect("kappa") - 1.0).abs() < 1e-10);
    for j in 0..3 {
        assert!((fit_liml_j.coefficients[j] - fit_2sls_j.coefficients[j]).abs() < 1e-9);
    }

    // HDFE IV via fit_formula vs direct IvModel::fit.
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y.clone())),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("endog", OwnedColumn::F64(endog.clone())),
        ("z1", OwnedColumn::F64(z1.clone())),
        ("z2", OwnedColumn::F64(z2.clone())),
        (
            "fe",
            OwnedColumn::I64(fe.iter().map(|&v| v as i64).collect()),
        ),
    ])
    .expect("IV table");
    let tview = table.as_view();
    let fit_form = IvModel::fit_formula(
        "y ~ x1 | fe | (endog ~ z1 + z2)",
        &tview,
        &IvConfig::default(),
    )
    .expect("IV fit_formula");
    let x1_only = Mat::from_fn(n, 1, |i, _| x1[i]);
    let fit_direct = IvModel::fit(
        &y,
        Some(x1_only.as_ref()),
        x_endog.as_ref(),
        z_excl.as_ref(),
        &IvConfig {
            fe_groups: Some(vec![fe]),
            ..IvConfig::default()
        },
    )
    .expect("IV direct HDFE");
    for j in 0..2 {
        assert!((fit_form.coefficients[j] - fit_direct.coefficients[j]).abs() < 1e-10);
    }
}

#[test]
fn iv_weak_instrument_anderson_rubin_detects_unbounded_set() {
    let mut rng = SoRng::seed(606);
    let n = 200usize;
    let mut y = Vec::with_capacity(n);
    let mut endog = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    for _ in 0..n {
        let zi = rng.standard_normal();
        let u = rng.standard_normal();
        // Pure noise instrument (zero relevance).
        let x = 0.001 * zi + 0.8 * u + 0.6 * rng.standard_normal();
        y.push(1.5 * x + u);
        endog.push(x);
        z.push(zi);
    }
    let x_exog = Mat::from_fn(n, 1, |_, _| 1.0);
    let x_endog = Mat::from_fn(n, 1, |i, _| endog[i]);
    let z_excl = Mat::from_fn(n, 1, |i, _| z[i]);
    let fit = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog.as_ref(),
        z_excl.as_ref(),
        &IvConfig::default(),
    )
    .expect("weak IV fit");
    assert!(fit.diagnostics.cragg_donald_f < 3.0);
    assert!(fit.diagnostics.anderson_rubin_ci_unbounded);
    assert!(fit.diagnostics.anderson_rubin_ci.is_none());
}

// ============================================================================
// 3. Systems (SUR, 3SLS, Fama–MacBeth + Shanken + GRS)
// ============================================================================

#[test]
fn sur_three_sls_and_fama_macbeth_shanken_grs() {
    let mut rng = SoRng::seed(707);
    let n = 250usize;

    // SUR with strongly correlated errors (rho = 0.85).
    let mut y1 = Vec::with_capacity(n);
    let mut y2 = Vec::with_capacity(n);
    let mut x1 = Mat::<f64>::zeros(n, 2);
    let mut x2 = Mat::<f64>::zeros(n, 2);
    for i in 0..n {
        let a = rng.standard_normal();
        let b = rng.standard_normal();
        let e1 = rng.standard_normal();
        let e2 = 0.85 * e1 + (1.0 - 0.85_f64 * 0.85).sqrt() * rng.standard_normal();
        x1[(i, 0)] = 1.0;
        x1[(i, 1)] = a;
        x2[(i, 0)] = 1.0;
        x2[(i, 1)] = b;
        y1.push(1.0 + 2.0 * a + e1);
        y2.push(-0.5 + 3.0 * b + e2);
    }
    let eqs = [
        SystemEquation::new("eq1", &y1, x1.as_ref()),
        SystemEquation::new("eq2", &y2, x2.as_ref()),
    ];
    let sur = SurModel::fit(
        &eqs,
        &SurConfig {
            iterated: true,
            ..SurConfig::default()
        },
    )
    .expect("SUR fit");
    assert!(sur.converged);
    assert!((sur.equations[0].coefficients[1] - 2.0).abs() < 0.15);
    assert!((sur.equations[1].coefficients[1] - 3.0).abs() < 0.15);
    assert!(sur.breusch_pagan_lm.p_value < 1e-6);
    // SUR slope SE must be strictly tighter than equation-by-equation OLS under strong rho = 0.85.
    let ols1 = OlsModel::fit(x1.as_ref(), &y1, None).expect("OLS eq1");
    assert!(sur.equations[0].std_errors[1] < ols1.std_errors[1]);

    // 3SLS simultaneous system.
    let mut z_sys = Mat::<f64>::zeros(n, 3);
    let mut end1 = Vec::with_capacity(n);
    let mut end2 = Vec::with_capacity(n);
    let mut y3_1 = Vec::with_capacity(n);
    let mut y3_2 = Vec::with_capacity(n);
    for i in 0..n {
        let z1 = rng.standard_normal();
        let z2 = rng.standard_normal();
        let u1 = rng.standard_normal();
        let u2 = 0.6 * u1 + 0.8 * rng.standard_normal();
        let e1 = 0.8 * z1 + 0.3 * z2 + 0.5 * u1 + 0.4 * rng.standard_normal();
        let e2 = 0.3 * z1 + 0.8 * z2 + 0.5 * u2 + 0.4 * rng.standard_normal();
        z_sys[(i, 0)] = 1.0;
        z_sys[(i, 1)] = z1;
        z_sys[(i, 2)] = z2;
        end1.push(e1);
        end2.push(e2);
        y3_1.push(1.0 + 1.8 * e1 + u1);
        y3_2.push(-0.5 + 2.2 * e2 + u2);
    }
    let x3_1 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { end1[i] });
    let x3_2 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { end2[i] });
    let eqs_3sls = [
        SystemEquation::new("s1", &y3_1, x3_1.as_ref()),
        SystemEquation::new("s2", &y3_2, x3_2.as_ref()),
    ];
    let tsls =
        ThreeSlsModel::fit(&eqs_3sls, z_sys.as_ref(), &SurConfig::default()).expect("3SLS fit");
    assert!((tsls.equations[0].coefficients[1] - 1.8).abs() < 0.25);
    assert!((tsls.equations[1].coefficients[1] - 2.2).abs() < 0.25);

    // Fama-MacBeth + Shanken + GRS on 1-factor CAPM.
    let t_len = 180usize;
    let n_assets = 12usize;
    let true_betas: Vec<f64> = (0..n_assets).map(|i| 0.5 + 0.12 * (i as f64)).collect();
    let true_lambda = 0.08_f64;
    let mut factors = Mat::<f64>::zeros(t_len, 1);
    let mut returns_capm = Mat::<f64>::zeros(t_len, n_assets);
    let mut returns_mispriced = Mat::<f64>::zeros(t_len, n_assets);
    let time_ids: Vec<usize> = (0..t_len).collect();

    for t in 0..t_len {
        let f_t = true_lambda + 0.05 * rng.standard_normal();
        factors[(t, 0)] = f_t;
        for (i, &bi) in true_betas.iter().enumerate() {
            let eps = 0.03 * rng.standard_normal();
            returns_capm[(t, i)] = bi * f_t + eps;
            let alpha_i = if i.is_multiple_of(2) { 0.02 } else { -0.02 };
            returns_mispriced[(t, i)] = alpha_i + bi * f_t + eps;
        }
    }

    let fm = FamaMacBeth::fit(
        returns_capm.as_ref(),
        factors.as_ref(),
        &time_ids,
        &FamaMacBethConfig {
            se_method: FamaMacBethSeMethod::Shanken,
            ..FamaMacBethConfig::default()
        },
    )
    .expect("FamaMacBeth fit");
    assert!((fm.risk_premia[1] - true_lambda).abs() < 0.03);
    assert!(fm.shanken_factor > 0.0);
    let grs_ok = fm.grs_test.as_ref().expect("GRS present");
    assert!(grs_ok.p_value > 0.05, "valid CAPM GRS p={}", grs_ok.p_value);

    let fm_bad = FamaMacBeth::fit(
        returns_mispriced.as_ref(),
        factors.as_ref(),
        &time_ids,
        &FamaMacBethConfig::default(),
    )
    .expect("FamaMacBeth mispriced");
    let grs_bad = fm_bad.grs_test.as_ref().expect("GRS mispriced");
    assert!(
        grs_bad.p_value < 1e-4,
        "mispriced GRS p={}",
        grs_bad.p_value
    );
}

// ============================================================================
// 4. Staggered DiD (Callaway–Sant'Anna, Sun–Abraham, Borusyak, EventStudy, HonestDiD)
// ============================================================================

#[test]
fn staggered_did_cs_sa_borusyak_event_study_and_honest_did() {
    let mut rng = SoRng::seed(808);
    let n_units = 90usize; // 30 cohort g=3, 30 cohort g=5, 30 never-treated
    let n_times = 7usize; // t = 0..6

    let mut y = Vec::with_capacity(n_units * n_times);
    let mut unit_id = Vec::with_capacity(n_units * n_times);
    let mut time_id = Vec::with_capacity(n_units * n_times);
    let mut first_treat = Vec::with_capacity(n_units * n_times);
    let mut cov_vals = Vec::with_capacity(n_units * n_times);

    for u in 0..n_units {
        let ft = if u < 30 {
            Some(3usize)
        } else if u < 60 {
            Some(5usize)
        } else {
            None
        };
        let x_u = rng.standard_normal() + if ft.is_some() { 0.4 } else { -0.4 };
        let alpha_u = 1.0 + 0.5 * x_u + 0.5 * rng.standard_normal();
        for t in 0..n_times {
            // Conditional parallel trends depending on x_u.
            let time_fe = 0.4 * (t as f64) + 0.3 * (t as f64) * x_u;
            let treat_eff = match ft {
                Some(3) if t >= 3 => 2.0,
                Some(5) if t >= 5 => 4.0,
                _ => 0.0,
            };
            let eps = 0.4 * rng.standard_normal();
            y.push(alpha_u + time_fe + treat_eff + eps);
            unit_id.push(u);
            time_id.push(t);
            first_treat.push(ft);
            cov_vals.push(x_u);
        }
    }

    let cov_mat = Mat::from_fn(y.len(), 1, |i, _| cov_vals[i]);

    // Callaway-Sant'Anna OR, IPW, and DoublyRobust with covariates.
    for method in [
        DidEstMethod::OutcomeRegression,
        DidEstMethod::IpWeighting,
        DidEstMethod::DoublyRobust,
    ] {
        let cfg = CallawaySantAnnaConfig {
            control_group: ControlGroup::NeverTreated,
            method,
            n_boot: 199,
            seed: 42,
            ..CallawaySantAnnaConfig::default()
        };
        let cs = CallawaySantAnna::fit(
            &y,
            &unit_id,
            &time_id,
            &first_treat,
            Some(cov_mat.as_ref()),
            &cfg,
        )
        .expect("Callaway-Sant'Anna fit");
        assert!(cs.crit_val >= 1.95);
        let grp = cs.aggregate(DidAggregation::Group).expect("Group agg");
        assert_eq!(grp.entries.len(), 2);
        assert!(
            (grp.entries[0].att - 2.0).abs() < 0.35,
            "{method:?} g=3 att={}",
            grp.entries[0].att
        );
        assert!(
            (grp.entries[1].att - 4.0).abs() < 0.35,
            "{method:?} g=5 att={}",
            grp.entries[1].att
        );
        let dyn_agg = cs.aggregate(DidAggregation::Dynamic).expect("Dynamic agg");
        assert!(!dyn_agg.entries.is_empty());
        let simple = cs.aggregate(DidAggregation::Simple).expect("Simple agg");
        assert!(simple.overall_att > 2.2 && simple.overall_att < 3.2);
        let cal = cs
            .aggregate(DidAggregation::Calendar)
            .expect("Calendar agg");
        assert!(!cal.entries.is_empty());
    }

    // Parallel trends without covariate trend for Sun-Abraham, Borusyak, and EventStudy.
    let mut y_pt = Vec::with_capacity(n_units * n_times);
    for u in 0..n_units {
        let ft = if u < 30 {
            Some(3usize)
        } else if u < 60 {
            Some(5usize)
        } else {
            None
        };
        let alpha_u = 0.1 * (u as f64);
        for t in 0..n_times {
            let time_fe = 0.5 * (t as f64);
            let eff = match ft {
                Some(3) if t >= 3 => 2.0,
                Some(5) if t >= 5 => 4.0,
                _ => 0.0,
            };
            let eps = 0.3 * rng.standard_normal();
            y_pt.push(alpha_u + time_fe + eff + eps);
        }
    }

    let sa = SunAbraham::fit(
        &y_pt,
        &unit_id,
        &time_id,
        &first_treat,
        &SunAbrahamConfig::default(),
    )
    .expect("SunAbraham fit");
    // Overall post-treatment average across e=0..3 blends g=3 (2.0) and g=5 (4.0).
    assert!(sa.overall_att > 2.0 && sa.overall_att < 3.2);
    if let Some(ref pt) = sa.pretrend_test {
        assert!(pt.p_value > 0.05, "SA pretrend p={}", pt.p_value);
    }

    let bjs = BorusyakImputation::fit(
        &y_pt,
        &unit_id,
        &time_id,
        &first_treat,
        &BorusyakConfig::default(),
    )
    .expect("BorusyakImputation fit");
    // True observation-weighted ATT: (30*4*2.0 + 30*2*4.0) / (30*4 + 30*2) = 480 / 180 = 2.6667.
    assert!(
        (bjs.overall_att - (8.0 / 3.0)).abs() < 0.25,
        "BJS overall_att={}",
        bjs.overall_att
    );
    assert!(bjs.overall_se > 0.0);
    assert_eq!(bjs.n_treated_unidentified, 0);

    let es = EventStudy::fit(
        &y_pt,
        &unit_id,
        &time_id,
        &first_treat,
        &EventStudyConfig::default(),
    )
    .expect("EventStudy fit");
    assert!(es.pretrend_test.is_some());

    // HonestDiD sensitivity bounds (RM & SD).
    let beta_hat = [0.05, -0.04, 1.5, 1.8]; // 2 pre, 2 post
    let vcov_es = Mat::from_fn(4, 4, |i, j| if i == j { 0.04 } else { 0.0 });
    let l_vec = [1.0, 0.0];

    let rm0 = HonestDidSensitivity::compute(
        &beta_hat,
        vcov_es.as_ref(),
        2,
        &l_vec,
        HonestDidMethod::RelativeMagnitudes { m_bar: 0.0 },
        0.05,
    )
    .expect("HonestDiD RM(0)");
    assert!((rm0.identified_set_lower - 1.5).abs() < 1e-10);
    assert!((rm0.identified_set_upper - 1.5).abs() < 1e-10);

    let rm1 = HonestDidSensitivity::compute(
        &beta_hat,
        vcov_es.as_ref(),
        2,
        &l_vec,
        HonestDidMethod::RelativeMagnitudes { m_bar: 1.0 },
        0.05,
    )
    .expect("HonestDiD RM(1)");
    assert!(rm1.identified_set_lower < rm0.identified_set_lower);
    assert!(rm1.identified_set_upper > rm0.identified_set_upper);
    assert!(rm1.breakdown_m.expect("RM breakdown") > 1.0);

    let sd = HonestDidSensitivity::compute(
        &beta_hat,
        vcov_es.as_ref(),
        2,
        &l_vec,
        HonestDidMethod::Smoothness { m: 0.1 },
        0.05,
    )
    .expect("HonestDiD SD(0.1)");
    assert!(sd.identified_set_upper >= sd.identified_set_lower);
    assert!(sd.breakdown_m.expect("SD breakdown") > 0.1);
}

// ============================================================================
// 5. Synthetic Control, SDID, and Augmented SCM
// ============================================================================

#[test]
fn synth_control_sdid_and_augmented_scm_recovery() {
    let mut rng = SoRng::seed(909);
    let n_units = 10usize;
    let t_pre = 12usize;
    let t_post = 6usize;
    let t_total = t_pre + t_post;

    // Donors follow diverse latent factor trajectories; unit 0 is 0.6 * unit 1 + 0.4 * unit 2 + ATT.
    let f1: Vec<f64> = (0..t_total)
        .map(|t| (0.3 * (t as f64)).sin() * 3.0)
        .collect();
    let f2: Vec<f64> = (0..t_total).map(|t| 0.25 * (t as f64)).collect();
    let mut y_panel = Mat::<f64>::zeros(n_units, t_total);

    for u in 1..n_units {
        let load1 = ((u as f64) - 4.0) * 0.5;
        let load2 = 1.0 + 0.3 * (u as f64);
        for t in 0..t_total {
            y_panel[(u, t)] = load1 * f1[t] + load2 * f2[t] + 0.05 * rng.standard_normal();
        }
    }
    let true_att = 3.5;
    for t in 0..t_total {
        let base = 0.6 * y_panel[(1, t)] + 0.4 * y_panel[(2, t)];
        y_panel[(0, t)] = base + if t >= t_pre { true_att } else { 0.0 };
    }

    let scm = SyntheticControl::fit(y_panel.as_ref(), 0, t_pre, &SynthConfig::default())
        .expect("SCM fit");
    assert!((scm.att - true_att).abs() < 0.05, "SCM att={}", scm.att);
    assert!(scm.pre_rmspe < 0.05);
    assert!((scm.weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
    assert!(scm.weights.iter().all(|&w| w >= -1e-12));
    assert!(
        scm.placebo_p_value.expect("placebo p") <= 0.15,
        "placebo p={:?}",
        scm.placebo_p_value
    );

    // SDID with 2 treated units (test Placebo, Jackknife, and Bootstrap SEs).
    let mut y_sdid = y_panel.clone();
    for t in 0..t_total {
        let base_9 = 0.5 * y_panel[(1, t)] + 0.5 * y_panel[(3, t)] + 2.0; // constant level shift!
        y_sdid[(9, t)] = base_9 + if t >= t_pre { true_att } else { 0.0 };
    }
    for se_method in [
        SdidSeMethod::Placebo,
        SdidSeMethod::Jackknife,
        SdidSeMethod::Bootstrap,
    ] {
        let cfg = SdidConfig {
            se_method,
            n_reps: 50,
            seed: 42,
            ..SdidConfig::default()
        };
        let sdid = SyntheticDid::fit(y_sdid.as_ref(), &[0, 9], t_pre, &cfg).expect("SDID fit");
        assert!(
            (sdid.att - true_att).abs() < 0.25,
            "SDID({se_method:?}) att={}",
            sdid.att
        );
        assert!((sdid.unit_weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        assert!((sdid.time_weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        assert!(sdid.std_error >= 0.0 && sdid.std_error.is_finite());
    }

    // Augmented SCM when treated unit lies outside the convex hull of donors (1.4*u1 - 0.4*u2).
    let mut y_hull = y_panel.clone();
    for t in 0..t_total {
        let base = 1.4 * y_panel[(1, t)] - 0.4 * y_panel[(2, t)];
        y_hull[(0, t)] = base + if t >= t_pre { true_att } else { 0.0 };
    }
    let ascm =
        AugmentedSynth::fit(y_hull.as_ref(), 0, t_pre, &AugSynthConfig::default()).expect("ASCM");
    assert!((ascm.ascm_weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert!(ascm.l2_imbalance_ascm < ascm.l2_imbalance_scm);
    assert!((ascm.att - true_att).abs() < 0.25, "ASCM att={}", ascm.att);
}

// ============================================================================
// 6. Regression Discontinuity (Sharp, Fuzzy, CCT Robust CI, Density Test)
// ============================================================================

#[test]
fn rdd_sharp_fuzzy_and_cjm_density_manipulation_test() {
    let mut rng = SoRng::seed(1010);
    let n = 800usize;
    let cutoff = 0.0_f64;
    let true_tau = 3.0_f64;

    let mut r_var = Vec::with_capacity(n);
    let mut y_sharp = Vec::with_capacity(n);
    let mut d_fuzzy = Vec::with_capacity(n);
    let mut y_fuzzy = Vec::with_capacity(n);

    for _ in 0..n {
        let x = rng.uniform(-2.0, 2.0).expect("uniform x");
        let eps = 0.6 * rng.standard_normal();
        let m_x = 1.0 + 0.8 * x + 0.4 * x * x;
        let above = if x >= cutoff { 1.0 } else { 0.0 };

        // Sharp outcome.
        y_sharp.push(m_x + true_tau * above + eps);

        // Fuzzy compliance: P(D=1 | x < 0) = 0.2, P(D=1 | x >= 0) = 0.7 => jump = 0.5, LATE = 4.0.
        let p_treat = if x >= cutoff { 0.7 } else { 0.2 };
        let d_i = if rng.next_f64() < p_treat { 1.0 } else { 0.0 };
        y_fuzzy.push(m_x + 4.0 * d_i + eps);

        r_var.push(x);
        d_fuzzy.push(d_i);
    }

    // Sharp RDD: local linear (p=1) and local quadratic (p=2), Triangular & Epanechnikov kernels.
    for (p, kernel) in [(1, RddKernel::Triangular), (2, RddKernel::Epanechnikov)] {
        let cfg = RddConfig {
            poly_order: p,
            kernel,
            ..RddConfig::default()
        };
        let fit = RddModel::fit(&y_sharp, &r_var, None, cutoff, &cfg).expect("Sharp RDD fit");
        assert!(
            (fit.tau_bias_corrected - true_tau).abs() < 0.45,
            "Sharp RDD(p={p}, {kernel:?}) tau_bc={}",
            fit.tau_bias_corrected
        );
        assert!(
            fit.ci_robust.contains(true_tau),
            "Sharp RDD robust CI {:?} missed {true_tau}",
            fit.ci_robust
        );
        assert!(fit.se_robust > 0.0 && fit.se_conventional > 0.0);
        assert!(
            fit.summary()
                .to_string()
                .contains("Regression Discontinuity")
        );
    }

    // Fuzzy RDD (LATE = 4.0, first-stage jump = 0.5).
    let fuzzy = RddModel::fit(
        &y_fuzzy,
        &r_var,
        Some(&d_fuzzy),
        cutoff,
        &RddConfig::default(),
    )
    .expect("Fuzzy RDD fit");
    assert!(fuzzy.is_fuzzy);
    let fs_jump = fuzzy.first_stage_jump.expect("first-stage jump");
    assert!((fs_jump - 0.5).abs() < 0.15, "fs_jump={fs_jump}");
    assert!(
        (fuzzy.tau_bias_corrected - 4.0).abs() < 0.8,
        "Fuzzy tau_bc={}",
        fuzzy.tau_bias_corrected
    );
    assert!(fuzzy.ci_robust.contains(4.0));

    // CJM (2020) density test: no manipulation (uniform on [-2, 2]).
    let dens_ok = rdd_density_test(&r_var, cutoff).expect("CJM smooth density");
    assert!(
        (dens_ok.density_left - 0.25).abs() < 0.12,
        "f_left={}",
        dens_ok.density_left
    );
    assert!(
        (dens_ok.density_right - 0.25).abs() < 0.12,
        "f_right={}",
        dens_ok.density_right
    );
    assert!(
        dens_ok.p_value > 0.05,
        "smooth density p={}",
        dens_ok.p_value
    );

    // CJM (2020) density test: clear sorting manipulation right of cutoff (3x density jump).
    let mut r_manip = Vec::with_capacity(1200);
    for _ in 0..300 {
        r_manip.push(rng.uniform(-2.0, 0.0).expect("left draw"));
    }
    for _ in 0..900 {
        r_manip.push(rng.uniform(0.0, 2.0).expect("right draw"));
    }
    let dens_bad = rdd_density_test(&r_manip, cutoff).expect("CJM manipulated density");
    assert!(dens_bad.density_right > dens_bad.density_left);
    assert!(
        dens_bad.p_value < 1e-3,
        "manipulated density p={}",
        dens_bad.p_value
    );
}
