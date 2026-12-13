#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use so_core::SoRng;
use so_linalg::{ColPivQrSolver, Mat, col_ref_from_slice};
use so_multivar::{
    BivariateCopula, BivariateCopulaFamily, EvtMethod, FactorAnalysis, FactorAnalysisConfig,
    FactorMethod, FactorRotation, FastIca, FastIcaConfig, GevFit, IcaAlgorithm, IcaFun,
    PlsRegression, SemConfig, SemModel, SemModelSpec, SparsePca,
};

fn generate_two_factor_data(n: usize, seed: u64) -> Mat<f64> {
    let mut rng = SoRng::seed(seed);
    let loadings: [[f64; 2]; 6] = [
        [0.85, 0.05],
        [0.80, 0.05],
        [0.78, 0.10],
        [0.05, 0.85],
        [0.10, 0.80],
        [0.05, 0.78],
    ];
    let mut x = Mat::<f64>::zeros(n, 6);
    for i in 0..n {
        let f1 = rng.standard_normal();
        let f2 = rng.standard_normal();
        for (j, l_row) in loadings.iter().enumerate() {
            let unique_sd = (1.0 - l_row[0] * l_row[0] - l_row[1] * l_row[1])
                .max(0.1)
                .sqrt();
            x[(i, j)] = l_row[0] * f1 + l_row[1] * f2 + unique_sd * rng.standard_normal();
        }
    }
    x
}

#[test]
fn factor_analysis_fit_with_config_honors_max_iter_and_tol() {
    let x = generate_two_factor_data(240, 101);

    for method in [FactorMethod::Ml, FactorMethod::Paf, FactorMethod::MinRes] {
        let cfg_one = FactorAnalysisConfig {
            n_factors: 2,
            method,
            rotation: FactorRotation::Varimax,
            max_iter: 1,
            tol: 1e-12,
        };
        let fa_one =
            FactorAnalysis::fit_with_config(x.as_ref(), &cfg_one).expect("FA with max_iter=1");
        assert!(
            fa_one.iterations <= 1,
            "{method:?} ignored max_iter=1 (ran {} iterations)",
            fa_one.iterations
        );

        let cfg_full = FactorAnalysisConfig {
            n_factors: 2,
            method,
            rotation: FactorRotation::Varimax,
            max_iter: 400,
            tol: 1e-9,
        };
        let fa_full =
            FactorAnalysis::fit_with_config(x.as_ref(), &cfg_full).expect("FA with full budget");
        assert!(fa_full.converged, "{method:?} did not converge");
        assert!(fa_full.communalities.iter().all(|&h| h > 0.3 && h < 1.0));
    }
}

#[test]
fn sparse_pca_fit_with_tol_honors_tolerance() {
    let x = generate_two_factor_data(160, 202);
    let loose = SparsePca::fit_with_tol(x.as_ref(), 2, 0.20, 200, 1e-1).expect("SparsePca loose");
    let tight = SparsePca::fit_with_tol(x.as_ref(), 2, 0.20, 200, 1e-9).expect("SparsePca tight");

    assert!(loose.iterations <= tight.iterations);
    assert!(tight.converged);
    for k in 0..2 {
        let norm_sq: f64 = (0..6).map(|i| tight.components[(i, k)].powi(2)).sum();
        assert!((norm_sq - 1.0).abs() < 1e-10);
    }
}

#[test]
fn pls_regression_nipals_univariate_multivariate_and_ols_limit() {
    let mut rng = SoRng::seed(303);
    let n = 80;
    let p = 4;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y2 = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            1.2 + 2.0 * x[(i, 0)] - 1.5 * x[(i, 1)] + 0.4 * x[(i, 2)] + 0.1 * rng.standard_normal()
        } else {
            -0.5 + 0.7 * x[(i, 1)] + 1.8 * x[(i, 3)] + 0.1 * rng.standard_normal()
        }
    });

    // PLS2 with 2 components: verify score orthogonality, transform parity, and linear coef identity.
    let pls2 = PlsRegression::fit(x.as_ref(), y2.as_ref(), 2, true, 500, 1e-12).expect("PLS2 fit");
    let t_proj = pls2.transform(x.as_ref()).expect("PLS2 transform");
    for j in 0..2 {
        for i in 0..n {
            assert!(
                (t_proj[(i, j)] - pls2.x_scores[(i, j)]).abs() < 1e-10,
                "transform(X) must match training x_scores"
            );
        }
    }
    let off_diag: f64 = (0..n)
        .map(|i| pls2.x_scores[(i, 0)] * pls2.x_scores[(i, 1)])
        .sum();
    assert!(
        off_diag.abs() < 1e-9,
        "PLS x_scores must be orthogonal, got dot={off_diag}"
    );

    let y_hat = pls2.predict(x.as_ref()).expect("PLS2 predict");
    for m in 0..2 {
        for i in 0..n {
            let mut lin = pls2.intercept[m];
            for j in 0..p {
                lin += x[(i, j)] * pls2.coef[(j, m)];
            }
            assert!((y_hat[(i, m)] - lin).abs() < 1e-11);
        }
    }

    // Full-rank PLS1 (n_components == p) must match exact OLS predictions to < 1e-10.
    let y1 = Mat::from_fn(n, 1, |i, _| y2[(i, 0)]);
    let pls_full =
        PlsRegression::fit(x.as_ref(), y1.as_ref(), p, false, 500, 1e-12).expect("PLS1 full");
    let pred_pls = pls_full.predict(x.as_ref()).expect("PLS1 predict");

    let x_aug = Mat::from_fn(n, p + 1, |i, j| if j == 0 { 1.0 } else { x[(i, j - 1)] });
    let y1_vec: Vec<f64> = (0..n).map(|i| y1[(i, 0)]).collect();
    let qr = ColPivQrSolver::factor(x_aug.as_ref(), None).expect("QR");
    let beta_ols = qr.solve_ls(col_ref_from_slice(&y1_vec)).expect("OLS solve");
    for i in 0..n {
        let mut pred_ols = beta_ols[0];
        for j in 0..p {
            pred_ols += x[(i, j)] * beta_ols[j + 1];
        }
        assert!(
            (pred_pls[(i, 0)] - pred_ols).abs() < 1e-9,
            "full-component PLS1 must equal OLS"
        );
    }
}

#[test]
fn fast_ica_parallel_and_deflation_recover_independent_sources() {
    let n = 400;
    let mut s_true = Mat::<f64>::zeros(n, 2);
    for t in 0..n {
        let tf = t as f64;
        // Two strongly non-Gaussian independent signals: sinusoid and sawtooth wave.
        s_true[(t, 0)] = (0.17 * tf).sin();
        s_true[(t, 1)] = 2.0 * ((0.071 * tf) - (0.071 * tf).floor()) - 1.0;
    }

    let mix = [[1.0_f64, 0.7], [0.4, 1.3]];
    let x = Mat::from_fn(n, 2, |t, j| {
        mix[j][0] * s_true[(t, 0)] + mix[j][1] * s_true[(t, 1)] + (j as f64) * 3.0
    });

    for (alg, fun) in [
        (IcaAlgorithm::Parallel, IcaFun::Logcosh),
        (IcaAlgorithm::Parallel, IcaFun::Exp),
        (IcaAlgorithm::Parallel, IcaFun::Cube),
        (IcaAlgorithm::Deflation, IcaFun::Logcosh),
    ] {
        let cfg = FastIcaConfig {
            n_components: Some(2),
            algorithm: alg,
            fun,
            max_iter: 400,
            tol: 1e-6,
            seed: 42,
            ..FastIcaConfig::default()
        };
        let ica = FastIca::fit(x.as_ref(), &cfg).expect("FastICA fit");
        assert!(ica.converged, "FastICA ({alg:?}, {fun:?}) did not converge");

        let s_hat = ica.transform(x.as_ref()).expect("FastICA transform");
        let x_rec = ica
            .inverse_transform(s_hat.as_ref())
            .expect("FastICA inverse_transform");
        for j in 0..2 {
            for t in 0..n {
                assert!(
                    (x_rec[(t, j)] - x[(t, j)]).abs() < 1e-10,
                    "FastICA exact reconstruction failed"
                );
            }
        }

        // Compute 2x2 absolute correlation matrix between true and recovered sources.
        let abs_corr = |col_a: usize, col_b: usize| -> f64 {
            let ma = (0..n).map(|t| s_true[(t, col_a)]).sum::<f64>() / (n as f64);
            let mb = (0..n).map(|t| s_hat[(t, col_b)]).sum::<f64>() / (n as f64);
            let mut cov = 0.0_f64;
            let mut va = 0.0_f64;
            let mut vb = 0.0_f64;
            for t in 0..n {
                let da = s_true[(t, col_a)] - ma;
                let db = s_hat[(t, col_b)] - mb;
                cov += da * db;
                va += da * da;
                vb += db * db;
            }
            (cov / (va * vb).sqrt()).abs()
        };
        let diag_match = abs_corr(0, 0).min(abs_corr(1, 1));
        let swap_match = abs_corr(0, 1).min(abs_corr(1, 0));
        let best_sep = diag_match.max(swap_match);
        assert!(
            best_sep > 0.95,
            "FastICA ({alg:?}, {fun:?}) source separation too weak: best_corr={best_sep}"
        );
    }
}

#[test]
fn bivariate_copula_sem_and_gev_profile_ci() {
    // 1. BivariateCopula Clayton sampling, Kendall tau, and MLE/itau estimation.
    let mut rng = SoRng::seed(404);
    let true_cop = BivariateCopula::Clayton { theta: 2.0 };
    assert!((true_cop.kendall_tau().expect("tau") - 0.5).abs() < 1e-12);
    let pairs = true_cop.sample(400, &mut rng).expect("copula sample");
    let u: Vec<f64> = pairs.iter().map(|&(a, _)| a).collect();
    let v: Vec<f64> = pairs.iter().map(|&(_, b)| b).collect();

    let fit_mle =
        BivariateCopula::fit_mle(BivariateCopulaFamily::Clayton, &u, &v).expect("Clayton MLE");
    let fit_itau =
        BivariateCopula::fit_itau(BivariateCopulaFamily::Clayton, &u, &v).expect("Clayton itau");
    match fit_mle {
        BivariateCopula::Clayton { theta } => {
            assert!((theta - 2.0).abs() < 0.5, "MLE theta={theta}");
        }
        other => assert!(
            matches!(other, BivariateCopula::Clayton { .. }),
            "expected Clayton copula, got {other:?}"
        ),
    }
    assert!(fit_itau.cdf(0.5, 0.5).expect("cdf").is_finite());

    // 2. SemModel 1-factor CFA with 4 observed indicators.
    let n_sem = 250;
    let mut data = Mat::<f64>::zeros(n_sem, 4);
    let lam = [1.0_f64, 0.9, 0.85, 0.8];
    for i in 0..n_sem {
        let f = rng.standard_normal();
        for (j, &lj) in lam.iter().enumerate() {
            data[(i, j)] = lj * f + 0.5 * rng.standard_normal();
        }
    }
    let spec = SemModelSpec::parse("f =~ x1 + x2 + x3 + x4").expect("SEM parse");
    let sem_fit = SemModel::fit(
        &spec,
        data.as_ref(),
        &["x1", "x2", "x3", "x4"],
        &SemConfig::default(),
    )
    .expect("SEM fit");
    assert!(sem_fit.converged);
    assert!(sem_fit.fit_indices.cfi > 0.95);
    assert!(sem_fit.fit_indices.rmsea < 0.12);

    // 3. GevFit + profile_return_level_ci on synthetic Gumbel-like block maxima.
    let mut maxima = Vec::with_capacity(150);
    for _ in 0..150 {
        let u_val = rng.next_f64().clamp(1e-6, 1.0 - 1e-6);
        // Gumbel(mu=10, sigma=2) quantile: mu - sigma * ln(-ln(u))
        maxima.push(10.0 - 2.0 * (-u_val.ln()).ln());
    }
    let gev = GevFit::fit(&maxima, EvtMethod::Mle).expect("GEV MLE fit");
    assert!(gev.converged);
    let rl_prof = gev
        .profile_return_level_ci(&maxima, 50.0, 0.05)
        .expect("GEV profile return level CI");
    assert!(rl_prof.ci_lower.is_finite() && rl_prof.ci_upper.is_finite());
    assert!(rl_prof.ci_lower < rl_prof.level && rl_prof.level < rl_prof.ci_upper);
}
