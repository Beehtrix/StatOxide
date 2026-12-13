#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use std::f64::consts::PI;

use so_core::{HacKernel, SoRng};
use so_linalg::Mat;
use so_tsa::{
    CointRegConfig, CointTrend, EtsConfig, EtsModel, EtsSpec, PoTestType, StateInit,
    StateSpaceSpec, StlConfig, UcConfig, UcLevel, UnobservedComponentsModel, andrews_bandwidth,
    bds_test, burg, circular_block_bootstrap, fit_ccr, fit_dols, fit_fmols, kalman_smoother,
    moving_block_bootstrap, phillips_ouliaris_test, simulation_smoother, stl_decompose,
    yule_walker,
};

#[test]
fn stl_uc_cycle_and_ets_wave3_fixes() {
    // 1. STL decomposition with robust outer weights and an isolated outlier.
    let n = 72;
    let period = 12;
    let mut y_stl = Vec::with_capacity(n);
    for t in 0..n {
        let trend = 10.0 + 0.15 * (t as f64);
        let seas = 2.5 * (2.0 * PI * (t as f64) / (period as f64)).sin();
        let spike = if t == 30 { 18.0 } else { 0.0 };
        y_stl.push(trend + seas + spike);
    }
    let stl = stl_decompose(&y_stl, &StlConfig::new(period)).expect("STL decompose");
    for t in 0..n {
        let recon = stl.trend[t] + stl.seasonal[t] + stl.resid[t];
        assert!((recon - y_stl[t]).abs() < 1e-10, "STL additive identity");
    }
    assert!(
        stl.weights[30] < 0.25,
        "isolated outlier should be strongly downweighted, got {}",
        stl.weights[30]
    );

    // 2. Unobserved Components with stationary trigonometric cycle initialization.
    let mut rng = SoRng::seed(11);
    let n_uc = 120;
    let mut y_uc = Vec::with_capacity(n_uc);
    let mut level = 5.0_f64;
    let mut psi = 0.0_f64;
    let mut psi_star = 0.0_f64;
    let rho = 0.88_f64;
    let lam = 0.45_f64;
    for _ in 0..n_uc {
        let psi_next = rho * (lam.cos() * psi + lam.sin() * psi_star) + 0.4 * rng.standard_normal();
        let psi_s_next =
            rho * (-lam.sin() * psi + lam.cos() * psi_star) + 0.4 * rng.standard_normal();
        psi = psi_next;
        psi_star = psi_s_next;
        level += 0.15 * rng.standard_normal();
        y_uc.push(level + psi + 0.25 * rng.standard_normal());
    }
    let uc_cfg = UcConfig {
        level: UcLevel::LocalLevel,
        seasonal: None,
        cycle: true,
        max_iter: 120,
    };
    let uc_fit = UnobservedComponentsModel::fit(&y_uc, &uc_cfg).expect("UC cycle fit");
    assert!(uc_fit.log_likelihood.is_finite());
    let (rho_hat, lam_hat) = uc_fit.cycle_params.expect("cycle params");
    assert!((0.0..1.0).contains(&rho_hat), "rho_hat={rho_hat}");
    assert!((0.0..PI).contains(&lam_hat), "lam_hat={lam_hat}");
    assert_eq!(uc_fit.cycle.as_ref().expect("smoothed cycle").len(), n_uc);

    // 3. ETS(A,A,N) and ETS(A,A,A) smooth box-constrained reparameterization.
    let mut y_ets = Vec::with_capacity(48);
    let seasonal_pattern = [-3.0, 1.0, 4.0, -2.0];
    for t in 0..48 {
        y_ets.push(20.0 + 0.6 * (t as f64) + seasonal_pattern[t % 4] + 0.2 * rng.standard_normal());
    }
    let ets_aan =
        EtsModel::fit(&y_ets, EtsSpec::aan(), &EtsConfig::default()).expect("ETS(A,A,N) fit");
    assert!((0.0..=1.0).contains(&ets_aan.alpha));
    let beta_aan = ets_aan.beta.expect("ETS(A,A,N) beta");
    assert!(beta_aan >= 0.0 && beta_aan <= ets_aan.alpha + 1e-9);
    assert!(ets_aan.log_likelihood.is_finite());

    let ets_aaa =
        EtsModel::fit(&y_ets, EtsSpec::aaa(4), &EtsConfig::default()).expect("ETS(A,A,A) fit");
    let beta_aaa = ets_aaa.beta.expect("ETS(A,A,A) beta");
    let gamma_aaa = ets_aaa.gamma.expect("ETS(A,A,A) gamma");
    assert!(beta_aaa >= 0.0 && beta_aaa <= ets_aaa.alpha + 1e-9);
    assert!(gamma_aaa >= 0.0 && gamma_aaa <= 1.0 - ets_aaa.alpha + 1e-9);
    assert!(ets_aaa.log_likelihood.is_finite());
}

#[test]
fn bds_test_iid_vs_nonlinear_chaotic_series() {
    let mut rng = SoRng::seed(22);
    let iid: Vec<f64> = (0..180).map(|_| rng.standard_normal()).collect();
    let res_iid = bds_test(&iid, 4, None, 1.5).expect("BDS on iid");
    assert_eq!(res_iid.dimensions, vec![2, 3, 4]);
    assert_eq!(res_iid.correlation_integrals.len(), 4);
    assert!(res_iid.statistics.iter().all(|v| v.is_finite()));
    assert!(
        res_iid.p_values[0] > 0.01,
        "iid false rejection: {res_iid:?}"
    );

    // Logistic map x_{t+1} = 4 x_t (1 - x_t): uncorrelated linearly, strongly dependent nonlinearly.
    let mut logistic = Vec::with_capacity(180);
    let mut cur = 0.2134567_f64;
    for _ in 0..180 {
        logistic.push(cur);
        cur = 4.0 * cur * (1.0 - cur);
    }
    let res_chaos = bds_test(&logistic, 3, None, 1.0).expect("BDS on logistic map");
    assert!(
        res_chaos.p_values[0] < 1e-4,
        "BDS should strongly reject chaotic dependence: {res_chaos:?}"
    );
}

#[test]
fn andrews_bandwidth_and_phillips_ouliaris_cointegration() {
    let mut rng = SoRng::seed(33);
    let n = 220;

    // Persistent AR(1) residuals should yield larger Andrews bandwidth than white noise.
    let mut ar1 = Mat::<f64>::zeros(n, 1);
    let mut wn = Mat::<f64>::zeros(n, 1);
    let mut prev = 0.0_f64;
    for t in 0..n {
        let e = rng.standard_normal();
        prev = 0.75 * prev + e;
        ar1[(t, 0)] = prev;
        wn[(t, 0)] = e;
    }
    for kernel in [
        HacKernel::Bartlett,
        HacKernel::Parzen,
        HacKernel::QuadraticSpectral,
    ] {
        let bw_ar1 = andrews_bandwidth(ar1.as_ref(), kernel).expect("Andrews BW AR1");
        let bw_wn = andrews_bandwidth(wn.as_ref(), kernel).expect("Andrews BW WN");
        assert!(bw_ar1.is_finite() && bw_ar1 > bw_wn && bw_ar1 < n as f64);
    }

    // Cointegrated pair: y_t = 1.5 + 2.0 x_t + u_t (stationary u_t).
    let mut x_coint = Mat::<f64>::zeros(n, 1);
    let mut y_coint = Vec::with_capacity(n);
    let mut rw_x = 0.0_f64;
    let mut u = 0.0_f64;
    for t in 0..n {
        rw_x += rng.standard_normal();
        u = 0.35 * u + 0.5 * rng.standard_normal();
        x_coint[(t, 0)] = rw_x;
        y_coint.push(1.5 + 2.0 * rw_x + u);
    }

    let po_zt = phillips_ouliaris_test(
        &y_coint,
        x_coint.as_ref(),
        CointTrend::Const,
        PoTestType::Zt,
        HacKernel::Bartlett,
        None,
    )
    .expect("PO Zt cointegrated");
    let po_za = phillips_ouliaris_test(
        &y_coint,
        x_coint.as_ref(),
        CointTrend::Const,
        PoTestType::Za,
        HacKernel::Bartlett,
        None,
    )
    .expect("PO Za cointegrated");
    assert!(po_zt.statistic < po_zt.critical_values.cv_5pct);
    assert!(po_zt.p_value < 0.05);
    assert!(po_za.statistic < po_za.critical_values.cv_5pct);
    assert!(po_za.p_value < 0.05);

    // Independent random walks: should not reject no-cointegration null.
    let mut y_spurious = Vec::with_capacity(n);
    let mut rw_y = 0.0_f64;
    for _ in 0..n {
        rw_y += rng.standard_normal();
        y_spurious.push(rw_y);
    }
    let po_spur = phillips_ouliaris_test(
        &y_spurious,
        x_coint.as_ref(),
        CointTrend::Const,
        PoTestType::Zt,
        HacKernel::Bartlett,
        None,
    )
    .expect("PO Zt spurious");
    assert!(po_spur.statistic > po_zt.statistic);
}

#[test]
fn dols_fmols_ccr_recover_cointegrating_vector() {
    let mut rng = SoRng::seed(44);
    let n = 260;
    let mut x = Mat::<f64>::zeros(n, 1);
    let mut y = Vec::with_capacity(n);
    let mut x_val = 0.0_f64;
    let mut u_val = 0.0_f64;
    for t in 0..n {
        let v = rng.standard_normal();
        let eta = rng.standard_normal();
        x_val += v;
        u_val = 0.45 * u_val + 0.55 * v + 0.6 * eta;
        x[(t, 0)] = x_val;
        y.push(3.0 + 2.5 * x_val + u_val);
    }

    let cfg_dols = CointRegConfig {
        trend: CointTrend::Const,
        kernel: HacKernel::Bartlett,
        lags: Some(2),
        leads: Some(2),
        ..CointRegConfig::default()
    };
    let cfg_np = CointRegConfig {
        trend: CointTrend::Const,
        kernel: HacKernel::QuadraticSpectral,
        ..CointRegConfig::default()
    };

    let dols = fit_dols(&y, x.as_ref(), &cfg_dols).expect("DOLS fit");
    let fmols = fit_fmols(&y, x.as_ref(), &cfg_np).expect("FMOLS fit");
    let ccr = fit_ccr(&y, x.as_ref(), &cfg_np).expect("CCR fit");

    for fit in [&dols, &fmols, &ccr] {
        assert_eq!(fit.coint_vector.len(), 1);
        assert_eq!(fit.det_coefficients.len(), 1);
        assert!(
            (fit.coint_vector[0] - 2.5).abs() < 0.25,
            "{} slope={}",
            fit.method,
            fit.coint_vector[0]
        );
        assert!(fit.long_run_variance > 0.0 && fit.long_run_variance.is_finite());
        assert!(fit.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));
        assert!(fit.r_squared > 0.90);
    }
    assert_eq!(dols.lags, Some(2));
    assert_eq!(dols.leads, Some(2));
}

#[test]
fn yule_walker_and_burg_recover_ar2() {
    let mut rng = SoRng::seed(55);
    let n = 1000;
    let mut y = vec![0.0_f64; n];
    for t in 2..n {
        y[t] = 2.0 + 0.7 * (y[t - 1] - 2.0) - 0.25 * (y[t - 2] - 2.0) + rng.standard_normal();
    }

    let yw_mle = yule_walker(&y, 2, false, true).expect("YW MLE");
    let yw_adj = yule_walker(&y, 2, true, true).expect("YW adjusted");
    let bg = burg(&y, 2, true).expect("Burg");

    for est in [&yw_mle, &yw_adj, &bg] {
        assert_eq!(est.order, 2);
        assert!((est.rho[0] - 0.7).abs() < 0.12, "rho[0]={}", est.rho[0]);
        assert!((est.rho[1] + 0.25).abs() < 0.12, "rho[1]={}", est.rho[1]);
        assert!((est.sigma - 1.0).abs() < 0.15, "sigma={}", est.sigma);
    }
    assert!(bg.pacf.iter().all(|&k| k.abs() < 1.0));
}

#[test]
fn simulation_smoother_and_block_bootstraps() {
    // Durbin-Koopman simulation smoother Monte Carlo mean should match exact Kalman smoother.
    let mut rng = SoRng::seed(66);
    let t_len = 40;
    let mut y_mat = Mat::<f64>::zeros(t_len, 1);
    let mut state = 0.0_f64;
    for t in 0..t_len {
        state = 0.85 * state + 0.5 * rng.standard_normal();
        y_mat[(t, 0)] = state + 0.6 * rng.standard_normal();
    }

    let z = Mat::from_fn(1, 1, |_, _| 1.0);
    let t_mat = Mat::from_fn(1, 1, |_, _| 0.85);
    let r = Mat::from_fn(1, 1, |_, _| 1.0);
    let q = Mat::from_fn(1, 1, |_, _| 0.25);
    let h = Mat::from_fn(1, 1, |_, _| 0.36);
    let spec = StateSpaceSpec::time_invariant(z, t_mat, r, q, h, StateInit::Stationary);

    let smooth = kalman_smoother(y_mat.as_ref(), &spec).expect("Kalman smoother");
    let n_draws = 300;
    let mut mc_mean = vec![0.0_f64; t_len];
    for _ in 0..n_draws {
        let draw = simulation_smoother(y_mat.as_ref(), &spec, &mut rng).expect("sim smoother");
        for (t, row) in draw.iter().enumerate() {
            mc_mean[t] += row[0] / (n_draws as f64);
        }
    }
    let max_err = mc_mean
        .iter()
        .zip(smooth.smoothed_states.iter())
        .map(|(&m, s)| (m - s[0]).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < 0.25,
        "simulation smoother mean drifted from Kalman smoother: max_err={max_err}"
    );

    // Circular Block Bootstrap (CBB) and Moving Block Bootstrap (MBB) invariants & reproducibility.
    let cbb_a = circular_block_bootstrap(50, 5, 20, 77).expect("CBB a");
    let cbb_b = circular_block_bootstrap(50, 5, 20, 77).expect("CBB b");
    assert_eq!(cbb_a, cbb_b);
    assert_eq!(cbb_a.len(), 20);
    assert!(
        cbb_a
            .iter()
            .all(|s| s.len() == 50 && s.iter().all(|&i| i < 50))
    );

    let mbb = moving_block_bootstrap(50, 5, 20, 77).expect("MBB");
    assert_eq!(mbb.len(), 20);
    for sample in &mbb {
        assert_eq!(sample.len(), 50);
        // Within each 5-element block, MBB indices advance consecutively by +1 without wrapping.
        for block in sample.as_chunks::<5>().0 {
            for w in block.windows(2) {
                assert_eq!(w[1], w[0] + 1);
            }
        }
    }
}
