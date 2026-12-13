#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use so_core::SoRng;
use so_linalg::Mat;
use so_survival::{
    AftConfig, AftFamily, AftModel, CoxConfig, CoxPhModel, KaplanMeier, LogRankWeight,
    ZphTransform, cox_zph_test, cox_zph_test_with_coef, logrank_test, logrank_trend_test,
};

#[test]
fn generalized_gamma_smooth_lognormal_limit_and_tail_stability() {
    let mut rng = SoRng::seed(111);
    let n = 180;
    let mut x = Mat::<f64>::zeros(n, 1);
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);

    // Log-Normal DGP (Prentice Generalized Gamma limit q -> 0) with right censoring.
    for i in 0..n {
        let xi = rng.standard_normal();
        x[(i, 0)] = xi;
        let log_t = 1.5 + 0.65 * xi + 0.5 * rng.standard_normal();
        let t_true = log_t.exp();
        let c_time = (2.4 + 0.6 * rng.standard_normal()).exp();
        if t_true <= c_time {
            durations.push(t_true);
            events.push(true);
        } else {
            durations.push(c_time);
            events.push(false);
        }
    }

    let cfg = AftConfig::default();
    let ln_fit = AftModel::fit(x.as_ref(), &durations, &events, AftFamily::LogNormal, &cfg)
        .expect("LogNormal AFT fit");
    let gg_fit = AftModel::fit(
        x.as_ref(),
        &durations,
        &events,
        AftFamily::GeneralizedGamma,
        &cfg,
    )
    .expect("GeneralizedGamma AFT fit near q=0");

    assert!(gg_fit.log_likelihood.is_finite());
    assert!(
        gg_fit.log_likelihood >= ln_fit.log_likelihood - 1e-3,
        "GG should nest LogNormal smoothly: gg_ll={}, ln_ll={}",
        gg_fit.log_likelihood,
        ln_fit.log_likelihood
    );
    let q_hat = gg_fit.shape.expect("GG shape q");
    assert!(q_hat.is_finite() && q_hat.abs() < 1.2, "q_hat={q_hat}");
    assert!((gg_fit.coefficients[0] - 0.65).abs() < 0.2);

    // Tail-stability check: Weibull-distributed times with wide dynamic range (tests q*z tail guard).
    let mut x_tail = Mat::<f64>::zeros(120, 1);
    let mut d_tail = Vec::with_capacity(120);
    let mut e_tail = Vec::with_capacity(120);
    for i in 0..120 {
        let xi = rng.standard_normal();
        x_tail[(i, 0)] = xi;
        let u = rng.standard_exponential();
        let scale = (0.8 + 0.7 * xi).exp();
        let t_val = scale * u.powf(0.6);
        let censor = if i.is_multiple_of(5) {
            t_val * 0.4
        } else {
            t_val * 10.0
        };
        if t_val <= censor {
            d_tail.push(t_val.max(1e-6));
            e_tail.push(true);
        } else {
            d_tail.push(censor.max(1e-6));
            e_tail.push(false);
        }
    }
    let gg_tail = AftModel::fit(
        x_tail.as_ref(),
        &d_tail,
        &e_tail,
        AftFamily::GeneralizedGamma,
        &cfg,
    )
    .expect("GeneralizedGamma tail-stability fit");
    assert!(gg_tail.log_likelihood.is_finite());
    assert!(gg_tail.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));
}

#[test]
fn cox_zph_test_with_coef_exact_parity_and_custom_coef() {
    let mut rng = SoRng::seed(222);
    let n = 120;
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);

    for i in 0..n {
        let x1 = rng.standard_normal();
        let x2 = rng.standard_normal();
        x[(i, 0)] = x1;
        x[(i, 1)] = x2;
        let rate = (0.6 * x1 - 0.5 * x2).exp();
        let t_true = rng.standard_exponential() / rate;
        let c_time = rng.standard_exponential() / 0.35;
        if t_true <= c_time {
            durations.push(t_true.max(1e-5));
            events.push(true);
        } else {
            durations.push(c_time.max(1e-5));
            events.push(false);
        }
    }

    let cfg = CoxConfig::default();
    let fit = CoxPhModel::fit(x.as_ref(), &durations, &events, &cfg).expect("Cox PH fit");

    for transform in [
        ZphTransform::KaplanMeier,
        ZphTransform::Rank,
        ZphTransform::Identity,
        ZphTransform::Log,
    ] {
        let zph_fit = cox_zph_test(&fit, transform).expect("cox_zph_test");
        let zph_coef = cox_zph_test_with_coef(
            x.as_ref(),
            &durations,
            &events,
            &fit.coefficients,
            &cfg,
            transform,
        )
        .expect("cox_zph_test_with_coef at MLE");

        assert!(
            (zph_fit.global_test.statistic - zph_coef.global_test.statistic).abs() < 1e-12,
            "global stat mismatch for {transform:?}"
        );
        assert!(
            (zph_fit.global_test.p_value - zph_coef.global_test.p_value).abs() < 1e-12,
            "global p-value mismatch for {transform:?}"
        );
        for (r1, r2) in zph_fit.covariates.iter().zip(zph_coef.covariates.iter()) {
            assert!((r1.rho - r2.rho).abs() < 1e-12);
            assert!((r1.chisq - r2.chisq).abs() < 1e-12);
            assert!((r1.p_value - r2.p_value).abs() < 1e-12);
        }
    }

    // Custom non-MLE coefficient vector must evaluate directly at that coef without refitting.
    let zph_mle = cox_zph_test(&fit, ZphTransform::KaplanMeier).expect("MLE zph");
    let zph_zero = cox_zph_test_with_coef(
        x.as_ref(),
        &durations,
        &events,
        &[0.0, 0.0],
        &cfg,
        ZphTransform::KaplanMeier,
    )
    .expect("custom zero coef zph");
    assert!(zph_zero.global_test.statistic.is_finite());
    assert!(
        (zph_zero.global_test.statistic - zph_mle.global_test.statistic).abs() > 1e-4,
        "custom coef should produce distinct Schoenfeld PH test"
    );
}

#[test]
fn logrank_trend_test_tarone_identities() {
    // 1. Two-group identity: Tarone 1-df trend chi-square equals 2-sample log-rank chi-square.
    let dur_a = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0];
    let ev_a = [true, true, false, true, true, false];
    let dur_b = [1.0, 2.0, 3.0, 5.0, 6.0, 9.0];
    let ev_b = [true, true, true, true, false, true];

    let lr2 = logrank_test(&dur_a, &ev_a, &dur_b, &ev_b).expect("2-sample logrank");
    let mut dur_all = Vec::new();
    dur_all.extend_from_slice(&dur_a);
    dur_all.extend_from_slice(&dur_b);
    let mut ev_all = Vec::new();
    ev_all.extend_from_slice(&ev_a);
    ev_all.extend_from_slice(&ev_b);
    let grp_all = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];

    let trend2 = logrank_trend_test(
        &dur_all,
        &ev_all,
        &grp_all,
        None,
        None,
        LogRankWeight::LogRank,
    )
    .expect("2-group trend test");
    assert!(
        (trend2.statistic - lr2.test.statistic).abs() < 1e-12,
        "2-group trend={} vs logrank={}",
        trend2.statistic,
        lr2.test.statistic
    );

    // 2. Three ordered dose groups with increasing hazard: trend strongly detected and affine-invariant.
    let mut rng = SoRng::seed(333);
    let rates = [0.4_f64, 1.0, 2.2];
    let mut d3 = Vec::new();
    let mut e3 = Vec::new();
    let mut g3 = Vec::new();
    for (gid, &rate) in rates.iter().enumerate() {
        for _ in 0..50 {
            let t = rng.standard_exponential() / rate;
            let c = rng.standard_exponential() / 0.25;
            if t <= c {
                d3.push(t);
                e3.push(true);
            } else {
                d3.push(c);
                e3.push(false);
            }
            g3.push(gid);
        }
    }

    let t_default = logrank_trend_test(&d3, &e3, &g3, None, None, LogRankWeight::LogRank)
        .expect("3-group default trend");
    let t_affine = logrank_trend_test(
        &d3,
        &e3,
        &g3,
        Some(&[10.0, 20.0, 30.0]),
        None,
        LogRankWeight::LogRank,
    )
    .expect("3-group affine trend");
    assert_eq!(t_default.df, Some(1.0));
    assert!(
        t_default.p_value < 1e-4,
        "expected strong ordered trend: {t_default}"
    );
    assert!(t_default.estimate.expect("signed z") > 0.0);
    assert!((t_default.statistic - t_affine.statistic).abs() < 1e-12);
}

#[test]
fn kaplan_meier_fit_methods_and_identities() {
    let durations = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0];
    let events = [
        true, true, false, true, true, false, true, true, false, true,
    ];

    let km = KaplanMeier::fit(&durations, &events, None, 0.05).expect("KM fit");
    assert!((km.survival_at(0.0) - 1.0).abs() < 1e-15);
    assert!((km.left_survival_at(1.0) - 1.0).abs() < 1e-15);
    assert!(km.survival_at(1.0) < 1.0);
    for &t in &[0.5, 2.0, 4.5, 8.0, 12.0] {
        let s = km.survival_at(t);
        let f = km.cumulative_density_at(t);
        assert!((s + f - 1.0).abs() < 1e-14);
    }

    let med = km.median_survival();
    assert!(med.estimate.is_some());
    assert_eq!(med.estimate, km.quantile(0.5));

    let rmst = km.rmst(8.0).expect("RMST");
    assert!(rmst.rmst > 0.0 && rmst.rmst <= 8.0);
    assert!(rmst.std_error > 0.0 && rmst.std_error.is_finite());
    assert!(rmst.conf_int.contains(rmst.rmst));

    let table = km.life_table();
    assert!(!table.is_empty());
}
