#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use so_causal::{
    CausalGraph, DmlApo, DmlApoConfig, DmlConfig, DmlPlr, DmlSensitivityConfig,
    IdentificationMethod, IdentificationResult, PlrScore, dml_sensitivity_bounds,
};
use so_core::SoRng;
use so_learners::{PenalizedLogitLearner, RidgeLearner};
use so_linalg::Mat;

#[test]
fn dml_plr_and_sensitivity_bounds_satisfy_chernozhukov_2022_properties() {
    let n = 320usize;
    let p = 4usize;
    let true_theta = 2.0_f64;
    let mut rng = SoRng::seed(2026);

    let mut x = Mat::<f64>::zeros(n, p);
    let mut d = Mat::<f64>::zeros(n, 1);
    let mut y = vec![0.0_f64; n];

    for i in 0..n {
        for j in 0..p {
            x[(i, j)] = rng.standard_normal();
        }
        let m_x = 0.6 * x[(i, 0)] - 0.5 * x[(i, 1)] + 0.3 * x[(i, 2)];
        let g_x = 1.2 * x[(i, 0)] + 0.8 * x[(i, 1)] - 0.4 * x[(i, 3)];
        let d_i = m_x + rng.standard_normal();
        d[(i, 0)] = d_i;
        y[i] = true_theta * d_i + g_x + 0.8 * rng.standard_normal();
    }

    let ml_l = RidgeLearner::default();
    let ml_m = RidgeLearner::default();
    let cfg = DmlConfig {
        n_folds: 4,
        n_rep: 1,
        seed: 77,
        ..DmlConfig::default()
    };

    let res = DmlPlr::fit(
        &y,
        d.as_ref(),
        x.as_ref(),
        &ml_l,
        &ml_m,
        PlrScore::PartiallingOut,
        &cfg,
    )
    .expect("DmlPlr::fit");

    assert!((res.estimate() - true_theta).abs() < 0.25);
    let elems = res
        .sensitivity_elements
        .as_ref()
        .expect("DmlPlr populates sensitivity_elements");
    assert_eq!(elems.len(), 1);

    let sens_cfg_small = DmlSensitivityConfig {
        cf_y: 0.03,
        cf_d: 0.03,
        rho: 1.0,
        alpha: 0.05,
        null_hypothesis: 0.0,
        clusters: None,
    };
    let sens_via_method = res
        .sensitivity_analysis(&sens_cfg_small)
        .expect("DmlResult::sensitivity_analysis");
    let sens_direct = dml_sensitivity_bounds(
        res.coef[0],
        &res.psi[0],
        &res.psi_a[0],
        &elems[0],
        &sens_cfg_small,
    )
    .expect("dml_sensitivity_bounds");

    assert_eq!(sens_via_method.len(), 1);
    let s1 = &sens_via_method[0];
    assert!((s1.theta_lower - sens_direct.theta_lower).abs() < 1e-13);
    assert!((s1.theta_upper - sens_direct.theta_upper).abs() < 1e-13);
    assert!((s1.rv - sens_direct.rv).abs() < 1e-13);
    assert!((s1.rva - sens_direct.rva).abs() < 1e-13);

    // Ordering and robustness invariants
    assert!(s1.ci_lower < s1.theta_lower);
    assert!(s1.theta_lower < s1.theta);
    assert!(s1.theta < s1.theta_upper);
    assert!(s1.theta_upper < s1.ci_upper);
    assert!(s1.rva > 0.0 && s1.rva <= s1.rv && s1.rv <= 1.0);
    assert!(s1.summary().contains("DoubleML Sensitivity Analysis"));

    // Stronger confounding widens bounds monotonically while preserving RV / RVa
    let sens_cfg_large = DmlSensitivityConfig {
        cf_y: 0.12,
        cf_d: 0.12,
        ..sens_cfg_small
    };
    let s2 = &res
        .sensitivity_analysis(&sens_cfg_large)
        .expect("sensitivity large")[0];
    assert!(s2.bias_bound > s1.bias_bound);
    assert!(s2.theta_lower < s1.theta_lower && s2.theta_upper > s1.theta_upper);
    assert!((s2.rv - s1.rv).abs() < 1e-13);
}

#[test]
fn dml_apo_multi_valued_treatments_contrasts_and_sensitivity() {
    let n = 450usize;
    let p = 3usize;
    let mut rng = SoRng::seed(1234);

    let mut x = Mat::<f64>::zeros(n, p);
    let mut d = vec![0usize; n];
    let mut y = vec![0.0_f64; n];

    // True APOs: E[Y(0)] = 1.0, E[Y(1)] = 3.0, E[Y(2)] = 6.0 (since E[X] = 0)
    let arm_means = [1.0_f64, 3.0, 6.0];
    for i in 0..n {
        for j in 0..p {
            x[(i, j)] = rng.standard_normal();
        }
        // Softmax assignment driven by X
        let l0 = 0.0_f64;
        let l1 = 0.4 * x[(i, 0)] - 0.3 * x[(i, 1)];
        let l2 = -0.3 * x[(i, 0)] + 0.4 * x[(i, 2)];
        let m = l0.max(l1).max(l2);
        let e0 = (l0 - m).exp();
        let e1 = (l1 - m).exp();
        let e2 = (l2 - m).exp();
        let sum = e0 + e1 + e2;
        let u = rng.next_f64();
        let arm = if u < e0 / sum {
            0
        } else if u < (e0 + e1) / sum {
            1
        } else {
            2
        };
        d[i] = arm;
        let base_x = 0.9 * x[(i, 0)] - 0.6 * x[(i, 1)] + 0.5 * x[(i, 2)];
        y[i] = arm_means[arm] + base_x + 0.7 * rng.standard_normal();
    }

    let ml_g = RidgeLearner::default();
    let ml_m = PenalizedLogitLearner::default();
    let cfg = DmlApoConfig {
        n_folds: 4,
        n_rep: 1,
        trimming_threshold: 0.02,
        normalize_ipw: false,
        alpha: 0.05,
        seed: 99,
        clusters: None,
    };

    let apo_all = DmlApo::fit_all(&y, &d, x.as_ref(), &[0, 1, 2], &ml_g, &ml_m, &cfg)
        .expect("DmlApo::fit_all");
    assert_eq!(apo_all.coef.len(), 3);
    for (k, &truth) in arm_means.iter().enumerate() {
        assert!(
            (apo_all.coef[k] - truth).abs() < 0.35,
            "arm {k}: got {}, expected {truth}",
            apo_all.coef[k]
        );
    }

    // Sensitivity analysis works on every coordinate of DmlApo::fit_all
    let sens = apo_all
        .sensitivity_analysis(&DmlSensitivityConfig::default())
        .expect("APO sensitivity");
    assert_eq!(sens.len(), 3);
    assert!(
        sens.iter()
            .all(|s| s.theta_lower < s.theta && s.theta < s.theta_upper)
    );

    // Single-arm fits + pairwise contrast vs joint fit_contrast
    let arm0 = DmlApo::fit(&y, &d, x.as_ref(), 0, &ml_g, &ml_m, &cfg).expect("arm 0");
    let arm2 = DmlApo::fit(&y, &d, x.as_ref(), 2, &ml_g, &ml_m, &cfg).expect("arm 2");
    let contrast_post = DmlApo::contrast(&arm2, &arm0, 0.05, None).expect("contrast");
    let contrast_joint =
        DmlApo::fit_contrast(&y, &d, x.as_ref(), 2, 0, &ml_g, &ml_m, &cfg).expect("fit_contrast");

    assert!((contrast_post.estimate() - 5.0).abs() < 0.45);
    assert!((contrast_joint.estimate() - 5.0).abs() < 0.45);
    assert!(contrast_joint.sensitivity_elements.is_some());
}

#[test]
fn causal_graph_surgery_d_separation_and_shpitser_pearl_id() {
    // 1. Confounded backdoor graph: Z -> X, Z -> Y, X -> Y
    let g_bd = CausalGraph::from_edges(&[("Z", "X"), ("Z", "Y"), ("X", "Y")], &[])
        .expect("backdoor graph");
    assert!(!g_bd.is_d_separated(&["Z"], &["X"], &[]).expect("dsep"));
    // Incoming mutilation G_{\bar{X}} deletes Z -> X, rendering Z d-separated from X
    let g_in = g_bd.mutilate_incoming(&["X"]).expect("mutilate_incoming");
    assert!(
        g_in.is_d_separated(&["Z"], &["X"], &[])
            .expect("dsep after surgery")
    );
    assert!(g_in.parents("X").expect("parents").is_empty());

    match g_bd.identify_causal_effect("X", "Y").expect("ID backdoor") {
        IdentificationResult::Identifiable {
            method,
            backdoor_sets,
            ..
        } => {
            assert_eq!(method, IdentificationMethod::Backdoor);
            assert!(backdoor_sets.iter().any(|s| s == &vec!["Z".to_owned()]));
        }
        IdentificationResult::NonIdentifiable { .. } => {
            panic!("backdoor graph must be identifiable")
        }
    }

    // 2. Pearl frontdoor graph: X -> M -> Y with latent confounding X <-> Y
    let g_fd =
        CausalGraph::from_edges(&[("X", "M"), ("M", "Y")], &[("X", "Y")]).expect("frontdoor graph");
    let g_out = g_fd.mutilate_outgoing(&["X"]).expect("mutilate_outgoing");
    assert!(g_out.children("X").expect("children").is_empty());
    assert!(
        !g_out
            .is_d_separated(&["X"], &["Y"], &[])
            .expect("bidirected remains"),
        "mutilate_outgoing preserves bidirected confounding X <-> Y"
    );
    match g_fd.identify_causal_effect("X", "Y").expect("ID frontdoor") {
        IdentificationResult::Identifiable {
            method,
            frontdoor_sets,
            ..
        } => {
            assert_eq!(method, IdentificationMethod::Frontdoor);
            assert!(frontdoor_sets.iter().any(|s| s == &vec!["M".to_owned()]));
        }
        IdentificationResult::NonIdentifiable { .. } => {
            panic!("frontdoor graph must be identifiable")
        }
    }

    // 3. Bow graph (X -> Y and X <-> Y): canonical non-identifiable hedge obstruction
    let g_bow = CausalGraph::from_dot("digraph { X -> Y; X <-> Y; }").expect("bow DOT");
    match g_bow.identify_causal_effect("X", "Y").expect("ID bow") {
        IdentificationResult::NonIdentifiable {
            hedge_f,
            hedge_f_prime,
            ..
        } => {
            assert!(!hedge_f.is_empty());
            assert!(!hedge_f_prime.is_empty());
        }
        IdentificationResult::Identifiable { .. } => {
            panic!("bow graph must be non-identifiable")
        }
    }
}
