#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use std::f64::consts::PI;

use so_bayes::{
    ClosureLogDensity, CompiledBayesModel, LogDensity, ModelBuilder, NutsConfig, SmcConfig,
    SmcKernel, SmcTarget, ess_bulk, hierarchical_normal_model, psis_smooth_log_weights, r_hat,
    sample_nuts, sample_smc, summarize,
};
use so_core::SoRng;
use so_special::logsumexp;

#[test]
fn closure_log_density_and_log_density_trait_with_nuts() {
    // 2D bivariate Gaussian N(mu=[1.5, -2.0], Sigma=[[1.0, 0.5], [0.5, 1.0]]).
    // Sigma^{-1} = (4/3) * [[1, -0.5], [-0.5, 1]].
    let target = ClosureLogDensity::new(2, |z: &[f64], grad: &mut [f64]| {
        let d0 = z[0] - 1.5;
        let d1 = z[1] + 2.0;
        let prec_d0 = (4.0 / 3.0) * (d0 - 0.5 * d1);
        let prec_d1 = (4.0 / 3.0) * (-0.5 * d0 + d1);
        grad[0] = -prec_d0;
        grad[1] = -prec_d1;
        Ok(-0.5 * (d0 * prec_d0 + d1 * prec_d1))
    })
    .expect("construct ClosureLogDensity")
    .with_names(vec!["alpha".to_owned(), "beta".to_owned()])
    .expect("set names");

    assert_eq!(target.dim(), 2);
    let lp0 = target.logp(&[1.5, -2.0]).expect("logp at mode");
    assert!(lp0.abs() < 1e-14);

    let h = target.hessian(&[1.5, -2.0]).expect("Hessian at mode");
    assert!((h[(0, 0)] + 4.0 / 3.0).abs() < 1e-5);
    assert!((h[(0, 1)] - 2.0 / 3.0).abs() < 1e-5);

    let cfg = NutsConfig {
        n_chains: 2,
        n_warmup: 250,
        n_draws: 300,
        max_treedepth: 8,
        seed: 7,
        ..NutsConfig::default()
    };
    let idata = sample_nuts(&target, &cfg).expect("NUTS on ClosureLogDensity");
    let summ = summarize(&idata, 0.94).expect("posterior summary");
    assert_eq!(summ.params.len(), 2);
    assert!((summ.params[0].mean - 1.5).abs() < 0.25);
    assert!((summ.params[1].mean + 2.0).abs() < 0.25);
}

#[test]
fn compiled_bayes_model_and_smc_target_exact_marginal_likelihood() {
    // Conjugate Normal-Normal model:
    //   mu ~ N(0, tau0^2), y_i ~ N(mu, sigma^2), i = 1..n.
    let tau0 = 2.0_f64;
    let sigma = 1.0_f64;
    let y = [1.2, 0.8, 1.5, 1.1, 0.9, 1.4, 1.0, 1.3];

    let mut mb = ModelBuilder::new();
    let mu = mb.normal("mu", 0.0, tau0).expect("mu prior");
    mb.observe_normal("y", mu, sigma, &y).expect("y obs");
    let model: CompiledBayesModel = mb.compile().expect("compile model");

    // Verify both LogDensity and SmcTarget trait contracts on CompiledBayesModel.
    assert_eq!(LogDensity::dim(&model), 1);
    assert_eq!(SmcTarget::dim(&model), 1);
    let (lp, ll) = SmcTarget::eval_prior_and_lik(&model, &[1.0]).expect("prior and lik");
    assert!(lp.is_finite() && ll.is_finite());

    let smc_cfg = SmcConfig {
        n_chains: 2,
        n_particles: 250,
        ess_threshold: 0.5,
        n_rejuvenation_steps: 5,
        kernel: SmcKernel::RandomWalkMh,
        seed: 19,
        ..SmcConfig::default()
    };
    let smc = sample_smc(&model, &smc_cfg).expect("SMC sample");

    // Exact analytic log marginal likelihood for y ~ N(0, sigma^2 I_n + tau0^2 1 1^T):
    let n = y.len() as f64;
    let s2 = sigma * sigma;
    let t2 = tau0 * tau0;
    let sum_y: f64 = y.iter().sum();
    let sum_y2: f64 = y.iter().map(|&v| v * v).sum();
    let log_det = (n - 1.0) * s2.ln() + (s2 + n * t2).ln();
    let quad = sum_y2 / s2 - (t2 * sum_y * sum_y) / (s2 * (s2 + n * t2));
    let exact_log_z = -0.5 * (n * (2.0 * PI).ln() + log_det + quad);

    assert!(
        (smc.log_marginal_likelihood - exact_log_z).abs() < 0.25,
        "SMC logZ={} vs exact={exact_log_z}",
        smc.log_marginal_likelihood
    );
}

#[test]
fn psis_smooth_log_weights_tail_behavior() {
    let mut rng = SoRng::seed(99);
    // Well-behaved light-tailed log importance weights -> k_hat < 0.7 and normalized weights.
    let light_lw: Vec<f64> = (0..400).map(|_| 0.4 * rng.standard_normal()).collect();
    let (smooth_lw, k_light) = psis_smooth_log_weights(&light_lw, 1.0).expect("PSIS light");
    assert_eq!(smooth_lw.len(), light_lw.len());
    assert!(smooth_lw.iter().all(|v| v.is_finite()));
    assert!(k_light.is_finite() && k_light < 0.7, "k_light={k_light}");
    assert!(
        logsumexp(&smooth_lw).abs() < 1e-10,
        "smoothed log weights must normalize to 0 in log space"
    );

    // Heavy-tailed Pareto-like log importance weights -> elevated k_hat.
    let heavy_lw: Vec<f64> = (0..400).map(|_| 1.4 * rng.standard_exponential()).collect();
    let (smooth_heavy, k_heavy) = psis_smooth_log_weights(&heavy_lw, 1.0).expect("PSIS heavy");
    assert!(smooth_heavy.iter().all(|v| v.is_finite()));
    assert!(
        k_heavy > k_light,
        "heavy-tailed weights should have larger Pareto k: heavy={k_heavy}, light={k_light}"
    );
}

#[test]
fn eight_schools_noncentered_nuts_convergence() {
    // Canonical Rubin (1981) Eight Schools benchmark.
    let y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    let sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

    let model = hierarchical_normal_model(&y, &sigma, false).expect("Eight Schools non-centered");
    let cfg = NutsConfig {
        n_chains: 2,
        n_warmup: 300,
        n_draws: 300,
        target_accept: 0.90,
        max_treedepth: 8,
        seed: 42,
        ..NutsConfig::default()
    };

    let idata = sample_nuts(&model, &cfg).expect("Eight Schools NUTS");
    assert!(
        idata.total_divergences() <= 5,
        "too many divergences in non-centered Eight Schools: {}",
        idata.total_divergences()
    );

    let mu_chains = idata.param_chains("mu").expect("mu chains");
    let tau_chains = idata.param_chains("tau").expect("tau chains");
    let rhat_mu = r_hat(&mu_chains).expect("r_hat mu");
    let rhat_tau = r_hat(&tau_chains).expect("r_hat tau");
    let ess_mu = ess_bulk(&mu_chains).expect("ess mu");

    assert!(rhat_mu < 1.10, "rhat_mu={rhat_mu}");
    assert!(rhat_tau < 1.15, "rhat_tau={rhat_tau}");
    assert!(ess_mu > 50.0, "ess_mu={ess_mu}");

    let mu_flat = idata.param_flat("mu").expect("mu flat");
    let mu_mean = mu_flat.iter().sum::<f64>() / (mu_flat.len() as f64);
    assert!(
        (1.0..=12.0).contains(&mu_mean),
        "Eight Schools posterior mean mu out of expected range: {mu_mean}"
    );
}
