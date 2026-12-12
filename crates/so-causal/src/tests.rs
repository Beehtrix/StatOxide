use so_core::{SoError, SoRng, VcovKind};
use so_learners::{GrfConfig, PenalizedLogitLearner, RandomForestRegressorFactory, RidgeLearner};
use so_linalg::{Mat, mat_from_row_major};
use so_reg::DebiasedLassoConfig;

use crate::{
    AipwConfig, AipwEstimator, CausalEstimand, CausalForestDml, CausalForestDmlConfig, CausalGraph,
    DmlConfig, DmlDid, DmlDidCs, DmlIivm, DmlIrm, DmlPliv, DmlPlr, DmlSsm, DrFinalKind, DrLearner,
    DrLearnerConfig, EValueScale, IdentificationMethod, IdentificationResult, IpwConfig,
    IpwEstimator, IrmScore, LinearDml, LinearDmlConfig, MatchingConfig, MatchingEstimator,
    MatchingMetric, MultiplierBootMethod, NonParamDml, NonParamDmlConfig, PlrScore, PolicyTree,
    ProbExpr, RLearner, SLearner, SparseLinearDml, SparseLinearDmlConfig, TLearner, TmleConfig,
    TmleEstimator, TmleResult, XLearner, blp_test, bootstrap_refuter, cinelli_hazlett_sensitivity,
    covariate_balance_smd, crump_overlap_mask, data_subset_refuter, dummy_outcome_refuter, e_value,
    gates_test, multiplier_bootstrap, placebo_treatment_refuter, random_common_cause_refuter,
    uplift_qini_autoc,
};

fn fast_logit() -> PenalizedLogitLearner {
    PenalizedLogitLearner {
        lambda: Some(0.02),
        alpha: 0.0,
        ..PenalizedLogitLearner::default()
    }
}

fn fast_ridge() -> RidgeLearner {
    RidgeLearner {
        lambda: Some(0.05),
        ..RidgeLearner::default()
    }
}

fn sigmoid_test(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn gen_binary_confounded_dgp(
    n: usize,
    p: usize,
    true_ate: f64,
    het_slope: f64,
    seed: u64,
) -> (Mat<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let mut x_data = Vec::with_capacity(n * p);
    for _ in 0..(n * p) {
        x_data.push(rng.standard_normal());
    }
    let x = mat_from_row_major(&x_data, n, p).expect("valid x");
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut prop_true = Vec::with_capacity(n);

    for i in 0..n {
        let x0 = x[(i, 0)];
        let x1 = if p > 1 { x[(i, 1)] } else { 0.0 };
        let e = sigmoid_test(0.7 * x0 - 0.5 * x1);
        let di = if rng.next_f64() < e { 1.0 } else { 0.0 };
        let tau_i = true_ate + het_slope * x0;
        let baseline = 1.0 + 1.5 * x0 - 0.8 * x1;
        let yi = baseline + tau_i * di + 0.5 * rng.standard_normal();
        d.push(di);
        y.push(yi);
        prop_true.push(e);
    }
    (x, d, y, prop_true)
}

// ============================================================================
// 1. SCM / ADMG, Bayes-Ball d-Separation & Complete Shpitser-Pearl ID
// ============================================================================

#[test]
fn scm_d_separation_chain_fork_collider_and_mbias() {
    // Chain: X -> M -> Y
    let chain = CausalGraph::from_edges(&[("X", "M"), ("M", "Y")], &[]).expect("chain");
    assert!(!chain.is_d_separated(&["X"], &["Y"], &[]).expect("dsep"));
    assert!(chain.is_d_separated(&["X"], &["Y"], &["M"]).expect("dsep"));

    // Fork: X <- C -> Y
    let fork = CausalGraph::from_edges(&[("C", "X"), ("C", "Y")], &[]).expect("fork");
    assert!(!fork.is_d_separated(&["X"], &["Y"], &[]).expect("dsep"));
    assert!(fork.is_d_separated(&["X"], &["Y"], &["C"]).expect("dsep"));

    // Collider: X -> C <- Y, C -> D
    let collider =
        CausalGraph::from_edges(&[("X", "C"), ("Y", "C"), ("C", "D")], &[]).expect("collider");
    assert!(collider.is_d_separated(&["X"], &["Y"], &[]).expect("dsep"));
    assert!(
        !collider
            .is_d_separated(&["X"], &["Y"], &["C"])
            .expect("dsep")
    );
    // Conditioning on descendant of collider opens the path!
    assert!(
        !collider
            .is_d_separated(&["X"], &["Y"], &["D"])
            .expect("dsep")
    );

    // ADMG M-bias with bidirected arcs: X <-> M <-> Y, X -> Y
    let mbias = CausalGraph::from_edges(&[("X", "Y")], &[("X", "M"), ("M", "Y")]).expect("mbias");
    let g_under = mbias.mutilate_outgoing(&["X"]).expect("mutilate");
    assert!(g_under.is_d_separated(&["X"], &["Y"], &[]).expect("dsep"));
    assert!(
        !g_under
            .is_d_separated(&["X"], &["Y"], &["M"])
            .expect("dsep")
    );
    assert!(mbias.is_valid_backdoor_set("X", "Y", &[]).expect("bd"));
    assert!(!mbias.is_valid_backdoor_set("X", "Y", &["M"]).expect("bd"));
    let bd_sets = mbias.find_backdoor_sets("X", "Y").expect("find bd");
    assert_eq!(bd_sets, vec![Vec::<String>::new()]);

    // Cycle & self-loop rejection
    let mut cyc = CausalGraph::new();
    cyc.add_directed("A", "B").expect("A->B");
    cyc.add_directed("B", "C").expect("B->C");
    assert!(matches!(
        cyc.add_directed("C", "A"),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        cyc.add_directed("A", "A"),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn scm_dot_parser_markov_blanket_iv_and_shpitser_pearl_id() {
    // 1. Backdoor graph via DOT parser
    let g_bd = CausalGraph::from_dot(
        "digraph { // confounder
            Z -> X;
            Z -> Y;
            X -> Y;
        }",
    )
    .expect("dot");
    assert_eq!(g_bd.len(), 3);
    assert_eq!(
        g_bd.find_backdoor_sets("X", "Y").expect("bd"),
        vec![vec!["Z"]]
    );
    let mb_x = g_bd.markov_blanket("X").expect("mb");
    assert!(mb_x.contains("Z") && mb_x.contains("Y") && !mb_x.contains("X"));
    match g_bd.identify_causal_effect("X", "Y").expect("id") {
        IdentificationResult::Identifiable {
            method,
            estimand,
            backdoor_sets,
            ..
        } => {
            assert_eq!(method, IdentificationMethod::Backdoor);
            assert_eq!(backdoor_sets, vec![vec!["Z"]]);
            assert!(estimand.to_string().contains("P(Y |"));
        }
        IdentificationResult::NonIdentifiable { .. } => panic!("backdoor should be identifiable"),
    }

    // 2. Classic Frontdoor: X -> M -> Y, X <-> Y
    let g_fd = CausalGraph::from_edges(&[("X", "M"), ("M", "Y")], &[("X", "Y")]).expect("fd");
    assert!(g_fd.find_backdoor_sets("X", "Y").expect("bd").is_empty());
    assert_eq!(
        g_fd.find_frontdoor_sets("X", "Y").expect("fd sets"),
        vec![vec!["M"]]
    );
    match g_fd.identify_causal_effect("X", "Y").expect("id") {
        IdentificationResult::Identifiable {
            method,
            estimand,
            frontdoor_sets,
            ..
        } => {
            assert_eq!(method, IdentificationMethod::Frontdoor);
            assert_eq!(frontdoor_sets, vec![vec!["M"]]);
            let rendered = estimand.to_string();
            assert!(rendered.contains("sum_{M}"));
            assert!(rendered.contains("P(M | X)"));
        }
        IdentificationResult::NonIdentifiable { .. } => panic!("frontdoor must be identifiable"),
    }

    // 3. Classic Napkin graph: W -> Z -> X -> Y, W <-> X, W <-> Y
    // Not identifiable by backdoor OR frontdoor, yet identifiable by general Shpitser-Pearl ID!
    let g_napkin = CausalGraph::from_edges(
        &[("W", "Z"), ("Z", "X"), ("X", "Y")],
        &[("W", "X"), ("W", "Y")],
    )
    .expect("napkin");
    assert!(
        g_napkin
            .find_backdoor_sets("X", "Y")
            .expect("bd")
            .is_empty()
    );
    assert!(
        g_napkin
            .find_frontdoor_sets("X", "Y")
            .expect("fd")
            .is_empty()
    );
    match g_napkin.identify_causal_effect("X", "Y").expect("id") {
        IdentificationResult::Identifiable {
            method, estimand, ..
        } => {
            assert_eq!(method, IdentificationMethod::GeneralId);
            assert!(matches!(estimand, ProbExpr::Fraction { .. }));
        }
        IdentificationResult::NonIdentifiable { .. } => panic!("napkin must be identifiable"),
    }

    // 4. Bow-arc graph: X -> Y, X <-> Y (classic non-identifiable hedge!)
    let g_bow = CausalGraph::from_dot("digraph { X -> Y; X <-> Y; }").expect("bow");
    match g_bow.identify_causal_effect("X", "Y").expect("id") {
        IdentificationResult::NonIdentifiable {
            hedge_f,
            hedge_f_prime,
            ..
        } => {
            assert_eq!(hedge_f, vec!["X", "Y"]);
            assert_eq!(hedge_f_prime, vec!["Y"]);
        }
        IdentificationResult::Identifiable { .. } => panic!("bow-arc must be non-identifiable"),
    }

    // 5. Instrumental Variable discovery: Z -> X -> Y, X <-> Y (and invalid Z2 -> Y)
    let g_iv = CausalGraph::from_edges(
        &[("Z", "X"), ("X", "Y"), ("Z2", "X"), ("Z2", "Y")],
        &[("X", "Y")],
    )
    .expect("iv");
    let ivs = g_iv
        .find_instrumental_variables("X", "Y", &[])
        .expect("find iv");
    assert_eq!(ivs, vec!["Z"]);

    // Serde roundtrip for CausalGraph & IdentificationResult
    let id_res = g_napkin.identify_causal_effect("X", "Y").expect("id");
    let json = serde_json::to_string(&id_res).expect("ser");
    let back: IdentificationResult = serde_json::from_str(&json).expect("de");
    assert_eq!(id_res, back);
}

// ============================================================================
// 2. DoWhy Refuters, E-Value & Cinelli-Hazlett Sensitivity Analysis
// ============================================================================

#[test]
fn refuters_validate_valid_estimator_and_flag_broken_estimator() {
    let (x, d, y, _) = gen_binary_confounded_dgp(240, 2, 2.0, 0.0, 101);
    let ridge = fast_ridge();
    let logit = fast_logit();

    let aipw_fn = |y_in: &[f64], t_in: &[f64], x_in: so_linalg::MatRef<'_, f64>| {
        let cfg = AipwConfig {
            n_folds: 3,
            seed: 7,
            ..AipwConfig::default()
        };
        Ok(AipwEstimator::fit(y_in, t_in, x_in, &ridge, &logit, &cfg)?.estimate)
    };

    let placebo = placebo_treatment_refuter(&y, &d, x.as_ref(), aipw_fn, 12, 0.05, 11).expect("p");
    assert!(placebo.refuted_estimate.abs() < 0.35);
    assert!(placebo.passed);

    let rcc = random_common_cause_refuter(&y, &d, x.as_ref(), aipw_fn, 8, 0.05, 12).expect("rcc");
    assert!((rcc.refuted_estimate - rcc.original_estimate).abs() < 0.15);
    assert!(rcc.passed);

    let subset =
        data_subset_refuter(&y, &d, x.as_ref(), aipw_fn, 0.8, 10, 0.05, 13).expect("subset");
    assert!((subset.refuted_estimate - subset.original_estimate).abs() < 0.25);
    assert!(subset.passed);

    let boot = bootstrap_refuter(&y, &d, x.as_ref(), aipw_fn, 10, 0.05, 14).expect("boot");
    assert!((boot.refuted_estimate - boot.original_estimate).abs() < 0.25);
    assert!(boot.passed);

    let dummy = dummy_outcome_refuter(&y, &d, x.as_ref(), aipw_fn, 10, 0.05, 15).expect("dummy");
    assert!(dummy.refuted_estimate.abs() < 0.4);
    assert!(dummy.passed);

    // Broken estimator ignoring treatment must FAIL placebo refuter!
    let broken_est = |_y: &[f64], _t: &[f64], _x: so_linalg::MatRef<'_, f64>| Ok(2.0);
    let broken_placebo =
        placebo_treatment_refuter(&y, &d, x.as_ref(), broken_est, 8, 0.05, 16).expect("broken");
    assert!(!broken_placebo.passed);
}

#[test]
fn e_value_and_cinelli_hazlett_exact_formulas() {
    // VanderWeele & Ding (2017): RR = 2.0 => E = 2 + sqrt(2) = 3.414213562373095
    let ev = e_value(2.0, Some(1.5), EValueScale::RiskRatio).expect("ev rr");
    assert!((ev.e_value_point - (2.0 + 2.0_f64.sqrt())).abs() < 1e-12);
    assert!((ev.e_value_ci.expect("ci") - (1.5 + (1.5 * 0.5_f64).sqrt())).abs() < 1e-12);

    // CI crossing null (RR = 2.0, lower CI = 0.8) => E_CI = 1.0
    let ev_null = e_value(2.0, Some(0.8), EValueScale::RiskRatio).expect("ev null");
    assert_eq!(ev_null.e_value_ci, Some(1.0));

    // Protective RR < 1 inverted cleanly: RR = 0.5 has identical E-value to RR = 2.0
    let ev_prot = e_value(0.5, None, EValueScale::RiskRatio).expect("ev prot");
    assert!((ev_prot.e_value_point - ev.e_value_point).abs() < 1e-12);

    // OR, HR, SMD scales
    let ev_or = e_value(4.0, None, EValueScale::OddsRatio).expect("ev or");
    assert!((ev_or.approx_rr - 2.0).abs() < 1e-12);
    assert!((ev_or.e_value_point - ev.e_value_point).abs() < 1e-12);
    let ev_hr = e_value(2.0, None, EValueScale::HazardRatio).expect("ev hr");
    assert!(ev_hr.e_value_point > 2.0);
    let ev_smd = e_value(0.5, Some(0.2), EValueScale::Smd).expect("ev smd");
    assert!((ev_smd.approx_rr - (0.91 * 0.5_f64).exp()).abs() < 1e-12);

    // Cinelli & Hazlett (2020): estimate = 2.0, se = 0.5, df = 100 => t = 4.0
    // partial R^2 = 16 / 116, f_q (q=1) = 4 / 10 = 0.4
    // RV_1 = 0.5 * (sqrt(0.4^4 + 4*0.4^2) - 0.4^2)
    let ch = cinelli_hazlett_sensitivity(2.0, 0.5, 100.0, 0.1, 0.1, 1.0, 0.05).expect("ch");
    assert!((ch.partial_r2_yd_x - 16.0 / 116.0).abs() < 1e-12);
    let expected_rv1 = 0.5 * ((0.4_f64.powi(4) + 4.0 * 0.4_f64.powi(2)).sqrt() - 0.4_f64.powi(2));
    assert!((ch.rv_q - expected_rv1).abs() < 1e-12);
    assert!(ch.rv_q_alpha > 0.0 && ch.rv_q_alpha < ch.rv_q);

    // At r2_dz = r2_yz_dx = RV_1, bias must equal estimate => adjusted_estimate == 0!
    let ch_zero =
        cinelli_hazlett_sensitivity(2.0, 0.5, 100.0, ch.rv_q, ch.rv_q, 1.0, 0.05).expect("ch0");
    assert!(ch_zero.adjusted_estimate.abs() < 1e-12);

    // Benchmarking confounder as strong as a covariate with r2_dxj = 0.05, r2_yxj_d = 0.08
    let bench = ch
        .benchmark_confounder(0.05, 0.08, 1.0, 1.0)
        .expect("bench");
    assert!((bench.r2_dz - 0.05 / 0.95).abs() < 1e-12);
    assert!(bench.r2_yz_dx > 0.08 / 0.92);
    assert!(bench.sensitivity.adjusted_estimate < ch.estimate);
}

// ============================================================================
// 3. Classical Estimators: Balance, Crump Overlap, Matching, IPW, AIPW, TMLE
// ============================================================================

#[test]
fn balance_overlap_matching_ipw_aipw_tmle_recover_ate_and_att() {
    let (x, d, y, prop_true) = gen_binary_confounded_dgp(360, 2, 2.5, 0.0, 202);
    let ridge = fast_ridge();
    let logit = fast_logit();

    // Unweighted SMD is substantially non-zero due to confounding; IPW weights balance it!
    let bal_raw = covariate_balance_smd(x.as_ref(), &d, None).expect("raw bal");
    assert!(bal_raw.max_abs_smd > 0.3);
    let ipw_w: Vec<f64> = d
        .iter()
        .zip(prop_true.iter())
        .map(|(&di, &e)| if di >= 0.5 { 1.0 / e } else { 1.0 / (1.0 - e) })
        .collect();
    let bal_w = covariate_balance_smd(x.as_ref(), &d, Some(&ipw_w)).expect("w bal");
    assert!(bal_w.max_abs_smd < bal_raw.max_abs_smd * 0.5);

    // Crump overlap mask (fixed and optimal)
    let mut extreme_prop = prop_true.clone();
    extreme_prop[0] = 0.002;
    extreme_prop[1] = 0.998;
    let fixed_mask = crump_overlap_mask(&extreme_prop, Some(0.05)).expect("fixed");
    assert!(!fixed_mask.mask[0] && !fixed_mask.mask[1]);
    assert!(fixed_mask.n_trimmed >= 2);
    let opt_mask = crump_overlap_mask(&extreme_prop, None).expect("crump opt");
    assert!(opt_mask.threshold > 0.0 && opt_mask.threshold < 0.25);
    assert!(!opt_mask.mask[0] && !opt_mask.mask[1]);

    // Abadie-Imbens bias-corrected Mahalanobis Matching (ATE & ATT)
    let m_ate = MatchingEstimator::fit(
        &y,
        &d,
        x.as_ref(),
        &MatchingConfig {
            estimand: CausalEstimand::Ate,
            metric: MatchingMetric::Mahalanobis,
            n_neighbors: 4,
            bias_adjustment: true,
            ..MatchingConfig::default()
        },
    )
    .expect("match ate");
    assert!((m_ate.estimate - 2.5).abs() < 0.25);
    assert!(m_ate.std_error > 0.0 && m_ate.conf_int.contains(2.5));

    let m_att = MatchingEstimator::fit(
        &y,
        &d,
        x.as_ref(),
        &MatchingConfig {
            estimand: CausalEstimand::Att,
            metric: MatchingMetric::StandardizedEuclidean,
            n_neighbors: 4,
            bias_adjustment: true,
            ..MatchingConfig::default()
        },
    )
    .expect("match att");
    assert!((m_att.estimate - 2.5).abs() < 0.30);

    // IPW (Stabilized Hajek & Horvitz-Thompson)
    let ipw_hajek = IpwEstimator::fit(
        &y,
        &d,
        x.as_ref(),
        &logit,
        &IpwConfig {
            stabilized: true,
            n_folds: 4,
            seed: 42,
            ..IpwConfig::default()
        },
    )
    .expect("ipw hajek");
    assert!((ipw_hajek.estimate - 2.5).abs() < 0.30);

    let ipw_ht = IpwEstimator::fit(
        &y,
        &d,
        x.as_ref(),
        &logit,
        &IpwConfig {
            stabilized: false,
            n_folds: 4,
            seed: 42,
            ..IpwConfig::default()
        },
    )
    .expect("ipw ht");
    assert!((ipw_ht.estimate - 2.5).abs() < 0.45);

    // AIPW (ATE & ATT)
    let aipw = AipwEstimator::fit(&y, &d, x.as_ref(), &ridge, &logit, &AipwConfig::default())
        .expect("aipw");
    assert!((aipw.estimate - 2.5).abs() < 0.20);
    assert!(aipw.conf_int.contains(2.5));

    // TMLE (ATE & ATT)
    let tmle = TmleEstimator::fit(&y, &d, x.as_ref(), &ridge, &logit, &TmleConfig::default())
        .expect("tmle");
    assert!(tmle.converged);
    assert!((tmle.estimate - 2.5).abs() < 0.20);
    assert!(tmle.conf_int.contains(2.5));

    let tmle_att = TmleEstimator::fit(
        &y,
        &d,
        x.as_ref(),
        &ridge,
        &logit,
        &TmleConfig {
            estimand: CausalEstimand::Att,
            ..TmleConfig::default()
        },
    )
    .expect("tmle att");
    assert!(tmle_att.converged);
    assert!((tmle_att.estimate - 2.5).abs() < 0.25);

    // Serde roundtrip for TmleResult
    let json = serde_json::to_string(&tmle).expect("ser");
    let back: TmleResult = serde_json::from_str(&json).expect("de");
    assert!((back.estimate - tmle.estimate).abs() < 1e-12);
}

// ============================================================================
// 4. Complete DoubleML Suite (All 6 Models + Repeated CF + Multiplier Bootstrap)
// ============================================================================

#[test]
fn doubleml_plr_single_multi_repeated_and_clustered() {
    let n = 360usize;
    let p = 4usize;
    let mut rng = SoRng::seed(301);
    let x_vec: Vec<f64> = (0..(n * p)).map(|_| rng.standard_normal()).collect();
    let x = mat_from_row_major(&x_vec, n, p).expect("x");

    let mut d_data = Vec::with_capacity(n * 2);
    let mut y = Vec::with_capacity(n);
    let mut clusters = Vec::with_capacity(n);
    for i in 0..n {
        let d1 = 0.8 * x[(i, 0)] - 0.4 * x[(i, 1)] + rng.standard_normal();
        let d2 = -0.5 * x[(i, 1)] + 0.6 * x[(i, 2)] + rng.standard_normal();
        let yi =
            1.5 * d1 - 2.0 * d2 + 1.2 * x[(i, 0)] + 0.9 * x[(i, 2)] + 0.6 * rng.standard_normal();
        d_data.push(d1);
        d_data.push(d2);
        y.push(yi);
        clusters.push(i / 12); // 30 clusters
    }
    let d_mat = mat_from_row_major(&d_data, n, 2).expect("d_mat");
    let d1_only: Vec<f64> = (0..n).map(|i| d_mat[(i, 0)]).collect();
    let y_single: Vec<f64> = (0..n)
        .map(|i| y[i] + 2.0 * d_mat[(i, 1)]) // remove d2 effect for single-treatment check
        .collect();

    let ridge = fast_ridge();

    // PartiallingOut + repeated cross-fitting (n_rep = 3)
    let cfg_rep = DmlConfig {
        n_folds: 4,
        n_rep: 3,
        seed: 77,
        ..DmlConfig::default()
    };
    let res_po = DmlPlr::fit_single(
        &y_single,
        &d1_only,
        x.as_ref(),
        &ridge,
        &ridge,
        PlrScore::PartiallingOut,
        &cfg_rep,
    )
    .expect("plr po");
    assert!((res_po.estimate() - 1.5).abs() < 0.15);
    assert_eq!(res_po.all_rep_coefs.len(), 3);
    assert!(res_po.conf_int[0].contains(1.5));

    // IvType score
    let res_iv = DmlPlr::fit_single(
        &y_single,
        &d1_only,
        x.as_ref(),
        &ridge,
        &ridge,
        PlrScore::IvType,
        &DmlConfig::default(),
    )
    .expect("plr iv");
    assert!((res_iv.estimate() - 1.5).abs() < 0.15);

    // Multi-treatment PLR (p_d = 2) with cluster-grouped cross-fitting + multiplier bootstrap!
    let cfg_cl = DmlConfig {
        n_folds: 5,
        n_rep: 1,
        clusters: Some(clusters),
        seed: 88,
        ..DmlConfig::default()
    };
    let res_multi = DmlPlr::fit(
        &y,
        d_mat.as_ref(),
        x.as_ref(),
        &ridge,
        &ridge,
        PlrScore::PartiallingOut,
        &cfg_cl,
    )
    .expect("plr multi");
    assert_eq!(res_multi.coef.len(), 2);
    assert!((res_multi.coef[0] - 1.5).abs() < 0.15);
    assert!((res_multi.coef[1] - (-2.0)).abs() < 0.15);

    // Simultaneous multiplier bootstrap across all 3 methods
    for method in [
        MultiplierBootMethod::Normal,
        MultiplierBootMethod::Rademacher,
        MultiplierBootMethod::Wild,
    ] {
        let mb = res_multi
            .multiplier_bootstrap(400, method, 0.05, 999)
            .expect("mb");
        assert!(mb.critical_value > 1.90);
        assert_eq!(mb.joint_conf_int.len(), 2);
        assert!(mb.joint_conf_int[0].width() >= res_multi.conf_int[0].width() * 0.85);
        assert!(mb.romano_wolf_p_values[0] < 0.01);
        assert!(mb.romano_wolf_p_values[1] < 0.01);
    }

    // Explicit 3-coordinate multiplier_bootstrap check: 1 strong signal + 2 nulls
    let mut rng_mb = SoRng::seed(123);
    let m_obs = 300usize;
    let psi_list: Vec<Vec<f64>> = (0..3)
        .map(|_| (0..m_obs).map(|_| rng_mb.standard_normal()).collect())
        .collect();
    let psi_a_list = vec![vec![-1.0; m_obs]; 3];
    let mb3 = multiplier_bootstrap(
        &[0.45, 0.02, -0.01],
        &psi_list,
        &psi_a_list,
        500,
        MultiplierBootMethod::Normal,
        0.05,
        55,
    )
    .expect("mb3");
    assert!(mb3.critical_value > 2.1); // > z_{0.975} = 1.96 for K = 3
    assert!(mb3.romano_wolf_p_values[0] < 0.01);
    assert!(mb3.romano_wolf_p_values[1] > 0.2);
    assert!(mb3.romano_wolf_p_values[2] > 0.2);
}

#[test]
fn doubleml_pliv_irm_iivm_did_didcs_and_ssm() {
    let ridge = fast_ridge();
    let logit = fast_logit();
    let cfg = DmlConfig {
        n_folds: 4,
        n_rep: 1,
        seed: 404,
        ..DmlConfig::default()
    };

    // 1. DmlPliv under strong unmeasured confounding U
    {
        let n = 400usize;
        let mut rng = SoRng::seed(410);
        let x_data: Vec<f64> = (0..(n * 3)).map(|_| rng.standard_normal()).collect();
        let x = mat_from_row_major(&x_data, n, 3).expect("x");
        let mut z = Vec::with_capacity(n);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let u = rng.standard_normal();
            let zi = 0.5 * x[(i, 0)] + rng.standard_normal();
            let di = 1.2 * zi + 0.6 * x[(i, 1)] + 1.5 * u + 0.4 * rng.standard_normal();
            let yi = 3.0 * di + 0.8 * x[(i, 0)] - 0.5 * x[(i, 2)]
                + 1.5 * u
                + 0.4 * rng.standard_normal();
            z.push(zi);
            d.push(di);
            y.push(yi);
        }
        let pliv =
            DmlPliv::fit(&y, &d, &z, x.as_ref(), &ridge, &ridge, &ridge, &cfg).expect("pliv");
        assert!((pliv.estimate() - 3.0).abs() < 0.20);
        assert!(pliv.conf_int[0].contains(3.0));
    }

    // 2. DmlIrm (ATE vs distinct ATTE under heterogeneous effect)
    {
        // tau(X) = 2.0 + 1.5 * X0, P(D=1|X) increasing in X0 => E[X0|D=1] > 0 => ATTE > ATE!
        let (x, d, y, _) = gen_binary_confounded_dgp(450, 2, 2.0, 1.5, 420);
        let irm_ate =
            DmlIrm::fit(&y, &d, x.as_ref(), &ridge, &logit, IrmScore::Ate, &cfg).expect("irm ate");
        let irm_atte = DmlIrm::fit(&y, &d, x.as_ref(), &ridge, &logit, IrmScore::Atte, &cfg)
            .expect("irm atte");
        assert!((irm_ate.estimate() - 2.0).abs() < 0.25);
        assert!(irm_atte.estimate() > irm_ate.estimate() + 0.25);
    }

    // 3. DmlIivm (binary Z, binary D, strong unmeasured confounding, true LATE = 2.5)
    {
        let n = 600usize;
        let mut rng = SoRng::seed(430);
        let x_data: Vec<f64> = (0..(n * 2)).map(|_| rng.standard_normal()).collect();
        let x = mat_from_row_major(&x_data, n, 2).expect("x");
        let mut z = Vec::with_capacity(n);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let u = rng.standard_normal();
            let pz = sigmoid_test(0.4 * x[(i, 0)]);
            let zi = if rng.next_f64() < pz { 1.0 } else { 0.0 };
            let di = if 2.0 * zi - 1.0 + 0.4 * x[(i, 1)] + 1.2 * u > 0.0 {
                1.0
            } else {
                0.0
            };
            let yi = 2.5 * di + 0.7 * x[(i, 0)] + 1.2 * u + 0.4 * rng.standard_normal();
            z.push(zi);
            d.push(di);
            y.push(yi);
        }
        let iivm =
            DmlIivm::fit(&y, &d, &z, x.as_ref(), &ridge, &logit, &logit, &cfg).expect("iivm");
        assert!((iivm.estimate() - 2.5).abs() < 0.35);
    }

    // 4. DmlDid (Panel DiD) & DmlDidCs (Repeated Cross-Section DiD), true ATT = 1.8
    {
        let n = 450usize;
        let mut rng = SoRng::seed(440);
        let x_data: Vec<f64> = (0..(n * 2)).map(|_| rng.standard_normal()).collect();
        let x = mat_from_row_major(&x_data, n, 2).expect("x");
        let mut d = Vec::with_capacity(n);
        let mut y0 = Vec::with_capacity(n);
        let mut y1 = Vec::with_capacity(n);
        for i in 0..n {
            let pd = sigmoid_test(0.5 * x[(i, 0)] - 0.3 * x[(i, 1)]);
            let di = if rng.next_f64() < pd { 1.0 } else { 0.0 };
            let fe = 2.0 * di + 1.0 * x[(i, 0)];
            let y0i = fe + 0.4 * rng.standard_normal();
            let trend = 0.5 + 0.9 * x[(i, 0)] - 0.4 * x[(i, 1)];
            let y1i = fe + trend + 1.8 * di + 0.4 * rng.standard_normal();
            d.push(di);
            y0.push(y0i);
            y1.push(y1i);
        }
        let did_norm =
            DmlDid::fit(&y0, &y1, &d, x.as_ref(), &ridge, &logit, true, &cfg).expect("did norm");
        let did_unnorm =
            DmlDid::fit(&y0, &y1, &d, x.as_ref(), &ridge, &logit, false, &cfg).expect("did unnorm");
        assert!((did_norm.estimate() - 1.8).abs() < 0.20);
        assert!((did_unnorm.estimate() - 1.8).abs() < 0.25);

        // Repeated cross-section version
        let n_cs = 600usize;
        let x_cs_data: Vec<f64> = (0..(n_cs * 2)).map(|_| rng.standard_normal()).collect();
        let x_cs = mat_from_row_major(&x_cs_data, n_cs, 2).expect("x_cs");
        let mut d_cs = Vec::with_capacity(n_cs);
        let mut t_cs = Vec::with_capacity(n_cs);
        let mut y_cs = Vec::with_capacity(n_cs);
        for i in 0..n_cs {
            let pd = sigmoid_test(0.4 * x_cs[(i, 0)]);
            let di = if rng.next_f64() < pd { 1.0 } else { 0.0 };
            let ti = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
            let yi = 1.0 * di
                + 0.8 * x_cs[(i, 0)]
                + ti * (0.5 + 0.9 * x_cs[(i, 0)] + 1.8 * di)
                + 0.4 * rng.standard_normal();
            d_cs.push(di);
            t_cs.push(ti);
            y_cs.push(yi);
        }
        let did_cs = DmlDidCs::fit(&y_cs, &d_cs, &t_cs, x_cs.as_ref(), &ridge, &logit, &cfg)
            .expect("did_cs");
        assert!((did_cs.estimate() - 1.8).abs() < 0.30);
    }

    // 5. DmlSsm (Sample Selection under MAR, true population ATE = 2.0)
    {
        let n = 500usize;
        let mut rng = SoRng::seed(450);
        let x_data: Vec<f64> = (0..(n * 2)).map(|_| rng.standard_normal()).collect();
        let x = mat_from_row_major(&x_data, n, 2).expect("x");
        let mut d = Vec::with_capacity(n);
        let mut s_sel = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let x0 = x[(i, 0)];
            let x1 = x[(i, 1)];
            let di = if rng.next_f64() < sigmoid_test(0.5 * x0) {
                1.0
            } else {
                0.0
            };
            // Selection depends strongly on x0 & treatment (MAR)
            let p_sel = sigmoid_test(0.8 + 0.7 * x0 - 0.5 * x1 + 0.4 * di);
            let si = if rng.next_f64() < p_sel { 1.0 } else { 0.0 };
            let y_true = 1.0 + 1.2 * x0 + (2.0 + 1.0 * x0) * di + 0.4 * rng.standard_normal();
            d.push(di);
            s_sel.push(si);
            y.push(if si >= 0.5 { y_true } else { 0.0 });
        }
        let ssm =
            DmlSsm::fit(&y, &d, &s_sel, x.as_ref(), &ridge, &logit, &logit, &cfg).expect("ssm");
        assert!((ssm.estimate() - 2.0).abs() < 0.30);
    }
}

// ============================================================================
// 5. EconML CATE Suite, Heterogeneity Tests (BLP/GATES/AUTOC) & PolicyTree
// ============================================================================

#[test]
fn econml_linear_sparse_nonparam_cf_dr_and_meta_learners() {
    let n = 400usize;
    let p_x = 3usize;
    let p_w = 2usize;
    let mut rng = SoRng::seed(501);
    let x_vec: Vec<f64> = (0..(n * p_x)).map(|_| rng.standard_normal()).collect();
    let w_vec: Vec<f64> = (0..(n * p_w)).map(|_| rng.standard_normal()).collect();
    let x = mat_from_row_major(&x_vec, n, p_x).expect("x");
    let w = mat_from_row_major(&w_vec, n, p_w).expect("w");

    let mut t = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let e = sigmoid_test(0.5 * x[(i, 0)] + 0.4 * w[(i, 0)]);
        let ti = if rng.next_f64() < e { 1.0 } else { 0.0 };
        // True CATE: tau(x) = 1.5 + 2.0 * x0 - 1.0 * x1
        let tau_i = 1.5 + 2.0 * x[(i, 0)] - 1.0 * x[(i, 1)];
        let base = 0.8 * x[(i, 0)] - 0.6 * w[(i, 0)] + 0.5 * w[(i, 1)];
        let yi = base + tau_i * ti + 0.4 * rng.standard_normal();
        t.push(ti);
        y.push(yi);
    }

    let x_test = mat_from_row_major(&[1.0, 0.0, 0.0, -1.0, 1.0, 0.0], 2, p_x).expect("x_test");
    let true_test = [3.5_f64, -1.5_f64];

    let ridge = fast_ridge();
    let logit = fast_logit();

    // 1. LinearDml with w_controls & exact CIs
    let lin = LinearDml::fit(
        &y,
        &t,
        x.as_ref(),
        Some(w.as_ref()),
        &ridge,
        &ridge,
        &LinearDmlConfig {
            n_folds: 4,
            vcov_kind: VcovKind::HC3,
            seed: 10,
            ..LinearDmlConfig::default()
        },
    )
    .expect("linear dml");
    assert!((lin.intercept - 1.5).abs() < 0.25);
    assert!((lin.coef[0] - 2.0).abs() < 0.25);
    assert!((lin.coef[1] - (-1.0)).abs() < 0.25);
    let pred_ci = lin.effect_interval(x_test.as_ref(), 0.05).expect("ci");
    assert!((pred_ci.estimates[0] - true_test[0]).abs() < 0.35);
    assert!((pred_ci.estimates[1] - true_test[1]).abs() < 0.35);
    assert!(pred_ci.std_errors[0] > 0.0);
    let (ate_est, ate_se, ate_ci) = lin.ate_interval(0.05).expect("ate ci");
    assert!((ate_est - 1.5).abs() < 0.35 && ate_se > 0.0 && ate_ci.contains(ate_est));

    // 2. SparseLinearDml (Debiased Lasso)
    let sparse = SparseLinearDml::fit(
        &y,
        &t,
        x.as_ref(),
        Some(w.as_ref()),
        &ridge,
        &ridge,
        &SparseLinearDmlConfig {
            n_folds: 3,
            debiased_config: DebiasedLassoConfig {
                fit_intercept: false,
                lambda_init: Some(0.02),
                lambda_nodewise: Some(0.05),
                n_folds: 3,
                seed: 11,
                alpha: 0.05,
            },
            seed: 11,
            ..SparseLinearDmlConfig::default()
        },
    )
    .expect("sparse dml");
    let sp_eff = sparse.effect(x_test.as_ref()).expect("sp eff");
    assert!((sp_eff[0] - true_test[0]).abs() < 0.55);
    assert!((sp_eff[1] - true_test[1]).abs() < 0.55);
    assert_eq!(
        sparse
            .effect_interval(x_test.as_ref(), 0.05)
            .expect("ci")
            .estimates
            .len(),
        2
    );

    // 3. NonParamDml
    let np_dml = NonParamDml::fit(
        &y,
        &t,
        x.as_ref(),
        Some(w.as_ref()),
        &ridge,
        &ridge,
        &ridge,
        &NonParamDmlConfig {
            n_folds: 4,
            seed: 12,
            ..NonParamDmlConfig::default()
        },
    )
    .expect("nonparam dml");
    let np_eff = np_dml.effect(x_test.as_ref()).expect("np eff");
    assert!((np_eff[0] - true_test[0]).abs() < 0.40);
    assert!((np_eff[1] - true_test[1]).abs() < 0.40);

    // 4. CausalForestDml (GRF Causal Forest)
    let cf_cfg = CausalForestDmlConfig {
        n_folds: 3,
        grf_config: GrfConfig {
            n_trees: 40,
            num_groups: 10,
            min_node_size: 5,
            max_depth: 6,
            seed: 13,
            ..GrfConfig::default()
        },
        seed: 13,
    };
    let cf = CausalForestDml::fit(
        &y,
        &t,
        x.as_ref(),
        Some(w.as_ref()),
        &ridge,
        &ridge,
        &cf_cfg,
    )
    .expect("cf dml");
    let cf_pred = cf.effect_interval(x_test.as_ref(), 0.05).expect("cf pred");
    assert!(cf_pred.estimates[0] > cf_pred.estimates[1] + 2.0);
    assert!(cf_pred.std_errors[0] > 0.0);

    // 5. DrLearner (Linear, Forest, NonParam)
    let dr_cfg = DrLearnerConfig {
        n_folds: 4,
        seed: 14,
        ..DrLearnerConfig::default()
    };
    let dr_lin = DrLearner::fit(
        &y,
        &t,
        x.as_ref(),
        Some(w.as_ref()),
        &ridge,
        &logit,
        DrFinalKind::Linear {
            fit_intercept: true,
            vcov_kind: VcovKind::HC3,
        },
        &dr_cfg,
    )
    .expect("dr lin");
    let dr_lin_pred = dr_lin
        .effect_interval(x_test.as_ref(), 0.05)
        .expect("dr ci");
    assert!((dr_lin_pred.estimates[0] - true_test[0]).abs() < 0.45);
    assert!((dr_lin_pred.estimates[1] - true_test[1]).abs() < 0.45);

    let dr_forest = DrLearner::fit(
        &y,
        &t,
        x.as_ref(),
        None,
        &ridge,
        &logit,
        DrFinalKind::Forest(GrfConfig {
            n_trees: 30,
            num_groups: 6,
            min_node_size: 6,
            max_depth: 5,
            seed: 15,
            ..GrfConfig::default()
        }),
        &dr_cfg,
    )
    .expect("dr forest");
    let dr_f_pred = dr_forest
        .effect_interval(x_test.as_ref(), 0.05)
        .expect("dr f ci");
    assert!(dr_f_pred.estimates[0] > dr_f_pred.estimates[1] + 1.5);

    let dr_np = DrLearner::fit(
        &y,
        &t,
        x.as_ref(),
        None,
        &ridge,
        &logit,
        DrFinalKind::NonParam(&ridge),
        &dr_cfg,
    )
    .expect("dr np");
    assert!(matches!(
        dr_np.effect_interval(x_test.as_ref(), 0.05),
        Err(SoError::UnsupportedOperation(_))
    ));

    // 6. Meta-Learners: S-Learner, T-Learner, X-Learner, R-Learner
    let rf = RandomForestRegressorFactory::new(so_learners::ForestConfig {
        n_trees: 30,
        max_depth: 6,
        min_samples_leaf: 5,
        seed: 20,
        ..so_learners::ForestConfig::default()
    });
    let s_lrn = SLearner::fit(&y, &t, x.as_ref(), &rf, 21).expect("s learner");
    let s_eff = s_lrn.effect(x_test.as_ref()).expect("s eff");
    assert!(s_eff[0] > s_eff[1] + 1.0);

    let t_lrn = TLearner::fit(&y, &t, x.as_ref(), &ridge, &ridge, 22).expect("t learner");
    let t_eff = t_lrn.effect(x_test.as_ref()).expect("t eff");
    assert!((t_eff[0] - true_test[0]).abs() < 0.45);
    assert!((t_eff[1] - true_test[1]).abs() < 0.45);

    let x_lrn = XLearner::fit(
        &y,
        &t,
        x.as_ref(),
        &ridge,
        &ridge,
        &ridge,
        &ridge,
        &logit,
        23,
    )
    .expect("x learner");
    let x_eff = x_lrn.effect(x_test.as_ref()).expect("x eff");
    assert!((x_eff[0] - true_test[0]).abs() < 0.45);
    assert!((x_eff[1] - true_test[1]).abs() < 0.45);

    let r_lrn =
        RLearner::fit(&y, &t, x.as_ref(), &ridge, &ridge, &ridge, 4, 24).expect("r learner");
    let r_eff = r_lrn.effect(x_test.as_ref()).expect("r eff");
    assert!((r_eff[0] - true_test[0]).abs() < 0.45);
    assert!((r_eff[1] - true_test[1]).abs() < 0.45);

    // 7. BLP, GATES, Uplift/Qini/AUTOC heterogeneity tests!
    let cate_in = lin.effect(x.as_ref()).expect("cate in");
    let blp = blp_test(&lin.y_tilde, &lin.t_tilde, &cate_in, 0.05).expect("blp");
    assert!((blp.ate_coef - 1.5).abs() < 0.35);
    assert!((blp.het_coef - 1.0).abs() < 0.35);
    assert!(blp.het_p_value < 0.001);

    let gates = gates_test(dr_lin.dr_scores(), &cate_in, 4, 0.05).expect("gates");
    assert_eq!(gates.group_ates.len(), 4);
    assert!(gates.group_ates[3] > gates.group_ates[0] + 2.5);
    assert!(gates.top_minus_bottom_p_value < 0.001);
    assert!(gates.omnibus_p_value < 0.001);

    let rate = uplift_qini_autoc(dr_lin.dr_scores(), &cate_in, 0.05).expect("rate");
    assert!(rate.autoc > 1.0);
    assert!(rate.autoc_p_value < 0.001);
    assert!(rate.qini_auc > 0.3);
    assert_eq!(rate.fractions.len(), n);
}

#[test]
fn policy_tree_exact_global_optimization_beats_always_and_never_treat() {
    // DGP where optimal policy is a depth-2 quadrant rule:
    // treat iff (x0 > 0 && x1 > 0) => +3.0, else -1.5!
    // Always-treat value ~ 0.25 * 3.0 + 0.75 * (-1.5) = -0.375; Never-treat = 0.0;
    // Optimal depth-2 PolicyTree value ~ 0.25 * 3.0 = +0.75!
    let n_train = 320usize;
    let n_eval = 240usize;
    let p = 3usize;
    let mut rng = SoRng::seed(606);

    let gen_set = |n: usize, r: &mut SoRng| -> (Mat<f64>, Vec<f64>) {
        let vals: Vec<f64> = (0..(n * p)).map(|_| r.standard_normal()).collect();
        let x = mat_from_row_major(&vals, n, p).expect("x");
        let dr: Vec<f64> = (0..n)
            .map(|i| {
                let signal = if x[(i, 0)] > 0.0 && x[(i, 1)] > 0.0 {
                    3.0
                } else {
                    -1.5
                };
                signal + 0.5 * r.standard_normal()
            })
            .collect();
        (x, dr)
    };

    let (x_tr, dr_tr) = gen_set(n_train, &mut rng);
    let (x_ev, dr_ev) = gen_set(n_eval, &mut rng);

    let tree_d1 = PolicyTree::fit(x_tr.as_ref(), &dr_tr, 1, 10).expect("d1");
    let tree_d2 = PolicyTree::fit(x_tr.as_ref(), &dr_tr, 2, 10).expect("d2");
    let tree_d3 = PolicyTree::fit(x_tr.as_ref(), &dr_tr, 3, 10).expect("d3");

    // In-sample monotonic global optimality: depth 3 >= depth 2 >= depth 1 >= max(0, always_treat)
    assert!(tree_d2.in_sample_value() >= tree_d1.in_sample_value() - 1e-12);
    assert!(tree_d3.in_sample_value() >= tree_d2.in_sample_value() - 1e-12);
    assert!(tree_d2.depth() <= 2);

    let eval_d2 = tree_d2
        .evaluate_policy(x_ev.as_ref(), &dr_ev, 0.05)
        .expect("eval d2");
    assert!(eval_d2.policy_value > 0.45);
    assert!(eval_d2.policy_value > eval_d2.always_treat_value + 0.5);
    assert!(eval_d2.policy_value > eval_d2.never_treat_value + 0.45);
    assert!(eval_d2.gain_over_always_treat_p_value < 0.001);
    assert!(eval_d2.gain_over_never_treat_p_value < 0.001);

    // Serde roundtrip for PolicyTree (tolerance-checked for 1-ULP decimal float serialization)
    let json = serde_json::to_string(&tree_d2).expect("ser");
    let back: PolicyTree = serde_json::from_str(&json).expect("de");
    assert_eq!(tree_d2.depth(), back.depth());
    assert_eq!(tree_d2.max_depth(), back.max_depth());
    assert_eq!(tree_d2.min_leaf_size(), back.min_leaf_size());
    assert!((tree_d2.in_sample_value() - back.in_sample_value()).abs() < 1e-13);
    assert!((tree_d2.always_treat_value() - back.always_treat_value()).abs() < 1e-13);
    assert_eq!(
        tree_d2.predict_action(x_ev.as_ref()).expect("orig pred"),
        back.predict_action(x_ev.as_ref()).expect("back pred")
    );
}
