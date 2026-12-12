//! Pure-Rust umbrella facade for the StatOxide statistical computing workspace.
//!
//! Re-exports the Wave 1 mathematical & statistical kernel crates (`core`, `special`,
//! `linalg`, `autodiff`, `optim`, `dist`, `formula`), Wave 2 core modeling domain
//! crates (`stats`, `reg`), and Wave 3 econometrics & time series domain crates
//! (`panel`, `tsa`) under feature-gated modules along with a curated [`prelude`]
//! of high-frequency traits, models, and tests.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub use so_core as core;
pub use so_core::{MissingPolicy, SoError, SoResult, VERSION};

#[cfg(feature = "special")]
pub use so_special as special;

#[cfg(feature = "linalg")]
pub use so_linalg as linalg;

#[cfg(feature = "autodiff")]
pub use so_autodiff as autodiff;

#[cfg(feature = "optim")]
pub use so_optim as optim;

#[cfg(feature = "dist")]
pub use so_dist as dist;

#[cfg(feature = "formula")]
pub use so_formula as formula;

#[cfg(feature = "stats")]
pub use so_stats as stats;

#[cfg(feature = "reg")]
pub use so_reg as reg;

#[cfg(feature = "panel")]
pub use so_panel as panel;

#[cfg(feature = "tsa")]
pub use so_tsa as tsa;

/// Curated prelude re-exporting high-frequency StatOxide kernel and domain types.
pub mod prelude {
    pub use so_core::{
        Alternative, CoefficientRow, ColumnView, ConfInt, FitDiagnostics, HacKernel,
        HypothesisTest, MissingPolicy, OwnedColumn, SoError, SoResult, SoRng, SummaryTable, Table,
        TableView, VERSION, VcovKind, Weights,
    };

    #[cfg(feature = "linalg")]
    pub use so_linalg::{
        CholeskySolver, Col, ColPivQrSolver, ColRef, HdfeDemeanOutput, HdfeResult, HdfeSpec,
        LuSolver, Mat, MatRef, SparseCsc, SvdSolver, SymEigSolver,
    };

    #[cfg(feature = "autodiff")]
    pub use so_autodiff::{CompiledGraph, Dual, EvalWorkspace, GraphBuilder, HyperDual, Var};

    #[cfg(feature = "optim")]
    pub use so_optim::{
        Bounds, CoordinateDescentConfig, DiffObjective, IpmConfig, LbfgsConfig, OptimConfig,
        OptimResult, OptimStatus, ScalarObjective, TwiceDiffObjective,
    };

    #[cfg(feature = "dist")]
    pub use so_dist::{
        Beta, Bijector, Binomial, ChiSquared, ContinuousDist, DiscreteDist, FisherF, Gamma,
        MultivariateDist, MultivariateNormal, Normal, Poisson, StudentT,
    };

    #[cfg(feature = "formula")]
    pub use so_formula::{
        BSplineBasis, ContrastKind, DesignMatrix, Formula, FormulaEncoding, NaturalSplineBasis,
        PolyState,
    };

    #[cfg(feature = "stats")]
    pub use so_stats::{
        AlphaSpending, BandwidthRule, BootstrapMethod, BootstrapResult, ConformalIntervals,
        CupedResult, DescribeSummary, Kde1d, KdeNd, KendallVariant, KernelKind, LeveneCenter,
        MultipleTestingMethod, MultipleTestingResult, PermutationKind, QuantileMethod, TieMethod,
        WilcoxonZeroMethod, adjust_pvalues, anova_oneway, bootstrap_ci, cqr_intervals,
        cupac_lin_ab_test, cuped_ab_test, describe, group_sequential_bounds, kendall_tau,
        kruskal_wallis, mann_whitney_u, msprt_normal, pearson_r, permutation_test, shapiro_wilk,
        spearman_r, split_conformal_regression, t_test_1samp, t_test_ind, t_test_rel, tukey_hsd,
        wilcoxon_signed_rank,
    };

    #[cfg(feature = "reg")]
    pub use so_reg::{
        ClusterSpec, DebiasedLasso, DebiasedLassoConfig, DebiasedLassoFit, DiscreteConfig,
        ElasticNetCvFit, ElasticNetModel, GamConfig, GamFit, GamModel, GeeConfig, GeeFit, GeeModel,
        GlmConfig, GlmFamily, GlmFit, GlmLink, GlmModel, GlmmConfig, GlmmFamily, GlmmFit,
        GlmmModel, GlsModel, GlsarModel, HeckmanTwoStep, HurdleModel, LinearFit, LmmConfig, LmmFit,
        LmmModel, LogitModel, MmEstimator, MultinomialLogit, NegBinModel, OlsModel, OrderedLink,
        OrderedModel, ProbitModel, QuantRegConfig, QuantRegFit, QuantRegModel, RidgeCvCriterion,
        RidgeModel, RlmConfig, RlmCovType, RlmFit, RlmModel, RobustNorm, SmoothingSpline,
        TobitModel, VcovRequest, WildBootstrapConfig, WlsModel, WorkingCorrelation,
        ZeroInflatedKind, ZeroInflatedModel, compute_cr2_vcov, compute_sandwich_vcov, lowess,
        theil_sen_1d, wild_cluster_bootstrap,
    };

    #[cfg(feature = "panel")]
    pub use so_panel::{
        AttGtCell, AugSynthConfig, AugSynthFit, AugmentedSynth, BetweenModel, BorusyakConfig,
        BorusyakFit, BorusyakImputation, CallawaySantAnna, CallawaySantAnnaConfig,
        CallawaySantAnnaFit, ControlGroup, DidAggEntry, DidAggregation, DidAggregationResult,
        DidEstMethod, DynamicPanelConfig, DynamicPanelGmm, DynamicPanelGmmFit, DynamicPanelMethod,
        EquationFit, EventStudy, EventStudyConfig, EventStudyFit, EventTimeEstimate, FamaMacBeth,
        FamaMacBethConfig, FamaMacBethFit, FamaMacBethSeMethod, FeOlsConfig, FeOlsFit, FeOlsModel,
        FirstDifferenceModel, HonestDidMethod, HonestDidResult, HonestDidSensitivity, IvConfig,
        IvDiagnostics, IvEstimator, IvFit, IvModel, PanelLinearConfig, PanelLinearFit,
        PanelVcovSpec, PooledOlsModel, RandomEffectsConfig, RandomEffectsFit, RandomEffectsModel,
        RddConfig, RddDensityTestResult, RddFit, RddKernel, RddModel, ReVarianceMethod, SdidConfig,
        SdidFit, SdidSeMethod, SunAbraham, SunAbrahamConfig, SunAbrahamFit, SurConfig, SurFit,
        SurModel, SynthConfig, SynthFit, SyntheticControl, SyntheticDid, SystemEquation,
        ThreeSlsFit, ThreeSlsModel, hausman_test, pesaran_cd_test, rdd_density_test,
    };

    #[cfg(feature = "tsa")]
    pub use so_tsa::{
        AcfResult, AdfResult, AdfTrend, ArchLmResult, ArimaConfig, ArimaFit, ArimaModel,
        ArimaOrder, AutoArima, AutoArimaConfig, AutoArimaCriterion, BnsJumpTestResult,
        CriticalValues, DccConfig, DccGarch, DccGarchFit, DecomposeKind, DecomposeResult,
        DfGlsResult, DfGlsTrend, DfmConfig, DfmFit, DynamicFactorModel, EngleGrangerResult,
        EtsConfig, EtsError, EtsFit, EtsModel, EtsSeasonal, EtsSpec, EtsTrend, ForecastResult,
        GarchConfig, GarchFit, GarchForecast, GarchModel, GrangerResult, HamiltonFilterResult,
        InnovationDist, IrfBootstrapConfig, IrfResult, JohansenDetOrder, JohansenResult,
        KalmanFilterResult, KalmanSmootherResult, KpssCriticalValues, KpssResult, KpssTrend,
        LagSelection, LocalProjections, LocalProjectionsResult, MarkovSwitchingConfig,
        MarkovSwitchingFit, MarkovSwitchingModel, McsConfig, McsResult, McsStat, MeanSpec,
        MstlConfig, MstlResult, PhillipsPerronResult, SeasonalOrder, SpaConfig, SpaResult,
        SpectralDensity, StateInit, StateSpaceForecast, StateSpaceSpec, StlConfig, SvarFit,
        SvarIdent, SvarModel, ThetaFit, ThetaModel, TimeMatrix, TimeVector, TrendCycleResult,
        UcConfig, UcFit, UcLevel, UnobservedComponentsModel, VarFit, VarForecast, VarLagScore,
        VarModel, VarOrderSelection, VarTrend, VarianceRatioResult, VecmFit, VecmModel,
        VolForecastMethod, VolSpec, ZaBreak, ZivotAndrewsResult, acf, adf_test, arch_lm_test,
        bipower_variation, bk_filter, bns_jump_test, box_pierce_test, ccf, cf_filter,
        circular_block_bootstrap, classical_decompose, df_gls_test, engle_granger_test,
        hamilton_filter, hp_filter, johansen_test, kalman_filter, kalman_smoother, kpss_test,
        ljung_box_test, model_confidence_set, moving_block_bootstrap, mstl_decompose, pacf,
        periodogram, phillips_perron_test, realized_kernel, realized_variance, select_var_order,
        simulation_smoother, spa_test, stationary_bootstrap, stl_decompose, variance_ratio_test,
        welch_psd, zivot_andrews_test,
    };
}

/// Return the StatOxide workspace version string.
#[must_use]
pub const fn version() -> &'static str {
    VERSION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_core_constant() {
        assert_eq!(version(), VERSION);
        assert!(!version().is_empty());
    }

    #[test]
    fn core_reexports_work_through_umbrella() {
        assert_eq!(MissingPolicy::default(), MissingPolicy::Propagate);
        assert!(core::validate_positive("alpha", 0.05).is_ok());
        let err: SoResult<()> = core::validate_probability("p", 1.5);
        assert!(matches!(err, Err(SoError::InvalidInput(_))));
    }

    #[cfg(all(
        feature = "special",
        feature = "linalg",
        feature = "dist",
        feature = "formula"
    ))]
    #[test]
    fn end_to_end_formula_qr_ols_and_student_t_inference() {
        use crate::prelude::*;

        // Synthetic linear model: y = 2.0 + 3.0 * x1 - 1.5 * x2 + 0.5 * I(group == "b") + eps
        let mut rng = SoRng::seed(42);
        let n = 40usize;
        let mut x1 = Vec::with_capacity(n);
        let mut x2 = Vec::with_capacity(n);
        let mut grp = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for i in 0..n {
            let v1 = (i as f64) * 0.1 - 2.0;
            let v2 = ((i * 7) % 11) as f64 * 0.25 - 1.0;
            let g = if i % 2 == 0 { "a" } else { "b" };
            let g_eff = if g == "b" { 0.5 } else { 0.0 };
            let noise = 0.05 * rng.standard_normal();
            x1.push(v1);
            x2.push(v2);
            grp.push(g);
            y.push(2.0 + 3.0 * v1 - 1.5 * v2 + g_eff + noise);
        }

        let table = Table::from_columns([
            ("y", OwnedColumn::F64(y)),
            ("x1", OwnedColumn::F64(x1)),
            ("x2", OwnedColumn::F64(x2)),
            ("grp", OwnedColumn::from_strings(&grp)),
        ])
        .expect("build table");

        let f = Formula::parse("y ~ x1 + x2 + grp").expect("parse formula");
        let dm = f
            .materialize(&table.as_view(), MissingPolicy::Raise)
            .expect("materialize formula");
        assert_eq!(dm.col_names, vec!["(Intercept)", "x1", "x2", "grp[T.b]"]);

        let qr = ColPivQrSolver::factor(dm.x.as_ref(), None).expect("qr factor");
        assert_eq!(qr.rank(), 4);
        let y_col = dm.y.as_ref().expect("response y");
        let beta = qr.solve_ls(y_col.as_ref()).expect("solve ls");
        let xtx_inv = qr.xtx_pinv().expect("xtx pinv");
        let hat = qr.hat_diag();
        let hat_sum: f64 = hat.iter().sum();
        assert!((hat_sum - 4.0).abs() < 1e-11);

        // Residual variance & Student-t p-values
        let df = (n - 4) as f64;
        let mut rss = 0.0_f64;
        for i in 0..n {
            let mut pred = 0.0_f64;
            for j in 0..4 {
                pred += dm.x[(i, j)] * beta[j];
            }
            let r = y_col[i] - pred;
            rss += r * r;
        }
        let s2 = rss / df;
        let t_dist = StudentT::new(df).expect("t dist");
        let se_x1 = (s2 * xtx_inv[(1, 1)]).sqrt();
        let t_stat_x1 = beta[1] / se_x1;
        let p_val_x1 = 2.0 * t_dist.sf(t_stat_x1.abs());

        assert!((beta[0] - 2.0).abs() < 0.05);
        assert!((beta[1] - 3.0).abs() < 0.02);
        assert!((beta[2] + 1.5).abs() < 0.05);
        assert!((beta[3] - 0.5).abs() < 0.05);
        assert!(p_val_x1 < 1e-15);
        assert!((special::norm_cdf(0.0) - 0.5).abs() < 1e-15);
    }

    #[cfg(all(feature = "autodiff", feature = "optim", feature = "dist"))]
    #[test]
    fn end_to_end_autodiff_lbfgs_normal_mle() {
        use crate::prelude::*;

        struct GraphNegLogLik {
            graph: CompiledGraph,
        }

        impl ScalarObjective for GraphNegLogLik {
            fn value(&self, x: &[f64]) -> SoResult<f64> {
                let mut ws = self.graph.new_workspace();
                self.graph.eval_value(x, &mut ws)
            }
        }

        impl DiffObjective for GraphNegLogLik {
            fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                let mut ws = self.graph.new_workspace();
                let (val, g) = self.graph.eval_value_and_grad(x, &mut ws)?;
                grad.copy_from_slice(g);
                Ok(val)
            }
        }

        let data = [1.8, 2.1, 2.4, 1.9, 2.3, 2.0, 2.2, 1.7];
        let sample_mean = data.iter().sum::<f64>() / (data.len() as f64);
        let sample_var =
            data.iter().map(|&v| (v - sample_mean).powi(2)).sum::<f64>() / (data.len() as f64);

        let mut gb = GraphBuilder::new();
        let mu = gb.param("mu");
        let log_sigma = gb.param("log_sigma");
        let sigma = gb.exp(log_sigma);
        let mut ll_terms = Vec::with_capacity(data.len());
        for &obs in &data {
            let xv = gb.constant(obs);
            ll_terms.push(dist::normal_logpdf_var(&mut gb, xv, mu, sigma));
        }
        let total_ll = gb.sum(&ll_terms);
        let neg_ll = gb.neg(total_ll);
        let graph = gb.compile(neg_ll).expect("compile graph");

        let obj = GraphNegLogLik { graph };
        let res = optim::minimize_lbfgs(&obj, &[0.0, 0.0], &LbfgsConfig::default()).expect("lbfgs");
        assert!(res.converged);
        assert!((res.x[0] - sample_mean).abs() < 1e-6);
        assert!((res.x[1].exp() - sample_var.sqrt()).abs() < 1e-6);
    }

    #[cfg(all(feature = "formula", feature = "linalg", feature = "optim"))]
    #[test]
    fn end_to_end_hdfe_fwl_quantile_and_elastic_net() {
        use crate::prelude::*;

        // Two-way FE Frisch-Waugh-Lovell exact slope recovery: y = 2.5 * x + alpha_i + gamma_t
        let table = Table::from_columns([
            (
                "y",
                OwnedColumn::F64(vec![
                    10.0 + 1.0 + 2.5 * 1.0,
                    10.0 + 3.0 + 2.5 * 2.0,
                    20.0 + 1.0 + 2.5 * 4.0,
                    20.0 + 3.0 + 2.5 * 1.0,
                    30.0 + 1.0 + 2.5 * 2.0,
                    30.0 + 3.0 + 2.5 * 5.0,
                ]),
            ),
            ("x", OwnedColumn::F64(vec![1.0, 2.0, 4.0, 1.0, 2.0, 5.0])),
            (
                "firm",
                OwnedColumn::from_strings(&["f1", "f1", "f2", "f2", "f3", "f3"]),
            ),
            (
                "year",
                OwnedColumn::from_strings(&["t1", "t2", "t1", "t2", "t1", "t2"]),
            ),
        ])
        .expect("build panel table");

        let dm = Formula::parse("y ~ x | firm + year")
            .expect("parse fe formula")
            .materialize(&table.as_view(), MissingPolicy::Raise)
            .expect("materialize fe");
        assert_eq!(dm.fe_groups.len(), 2);

        let fe_refs: Vec<&[usize]> = dm.fe_groups.iter().map(|(_, c)| c.as_slice()).collect();
        let y_vec: Vec<f64> = dm.y.as_ref().expect("y").iter().copied().collect();
        let x_vec: Vec<f64> = (0..dm.nrows()).map(|i| dm.x[(i, 0)]).collect();
        let hdfe = HdfeSpec::new(&fe_refs)
            .expect("hdfe spec")
            .demean_columns(&[&y_vec, &x_vec])
            .expect("hdfe demean");
        assert_eq!(hdfe.info.absorbed_dof, 4);

        let dy = &hdfe.demeaned[0];
        let dx = &hdfe.demeaned[1];
        let slope = linalg::dot(dx, dy).expect("dot") / linalg::dot(dx, dx).expect("dot");
        assert!((slope - 2.5).abs() < 1e-10);

        // Quantile regression LP & ElasticNet CD through umbrella
        let x_mat =
            linalg::mat_from_row_major(&[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0], 5, 2)
                .expect("x_mat");
        let y_q = [1.0, 3.0, 5.0, 7.0, 9.0];
        let qr_res = optim::solve_quantile_lp(x_mat.as_ref(), &y_q, 0.5, &IpmConfig::default())
            .expect("quantile lp");
        assert!(qr_res.converged);
        assert!((qr_res.coef[0] - 1.0).abs() < 1e-6);
        assert!((qr_res.coef[1] - 2.0).abs() < 1e-6);

        let en_x = linalg::mat_from_row_major(&[0.0, 1.0, 2.0, 3.0, 4.0], 5, 1).expect("en_x");
        let en_res = optim::solve_elastic_net_cd(
            en_x.as_ref(),
            &y_q,
            None,
            0.0,
            &CoordinateDescentConfig::default(),
        )
        .expect("elastic net");
        assert!(en_res.converged);
        assert!((en_res.intercept - 1.0).abs() < 1e-6);
        assert!((en_res.coef[0] - 2.0).abs() < 1e-6);
    }

    #[cfg(feature = "stats")]
    #[test]
    fn end_to_end_stats_umbrella_tests_experiments_and_conformal() {
        use crate::prelude::*;

        let mut rng = SoRng::seed(2026);
        let n = 80usize;
        let x: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let y: Vec<f64> = (0..n).map(|_| 0.8 + rng.standard_normal()).collect();

        let desc = describe(&x).expect("describe");
        assert_eq!(desc.count, n);

        let sw = shapiro_wilk(&x).expect("shapiro_wilk");
        assert!(sw.statistic > 0.9 && sw.p_value > 0.01);

        let tt = t_test_ind(&x, &y, false, Alternative::TwoSided).expect("t_test_ind");
        assert!(tt.p_value < 0.01);

        let mw = mann_whitney_u(&x, &y, Alternative::TwoSided, true).expect("mann_whitney_u");
        assert!(mw.p_value < 0.01);

        let adj = adjust_pvalues(
            &[0.001, 0.02, 0.04, 0.5],
            0.05,
            MultipleTestingMethod::BenjaminiHochberg,
        )
        .expect("adjust_pvalues");
        assert_eq!(adj.rejected, vec![true, true, false, false]);

        let x_ctrl: Vec<f64> = (0..60).map(|_| rng.standard_normal()).collect();
        let y_ctrl: Vec<f64> = x_ctrl
            .iter()
            .map(|&xi| 2.0 * xi + 0.3 * rng.standard_normal())
            .collect();
        let x_trt: Vec<f64> = (0..60).map(|_| rng.standard_normal()).collect();
        let y_trt: Vec<f64> = x_trt
            .iter()
            .map(|&xi| 0.5 + 2.0 * xi + 0.3 * rng.standard_normal())
            .collect();
        let cuped = cuped_ab_test(&y_ctrl, &x_ctrl, &y_trt, &x_trt, 0.05).expect("cuped_ab_test");
        assert!(cuped.variance_reduction_pct > 80.0);
        assert!((cuped.ate - 0.5).abs() < 0.25);

        let sc = split_conformal_regression(
            &[1.0, 2.0, 3.0, 4.0, 5.0],
            &[1.1, 1.9, 3.2, 3.8, 5.1],
            &[2.5, 4.5],
            0.2,
        )
        .expect("split_conformal");
        assert_eq!(sc.len(), 2);
        assert!(sc.mean_width() > 0.0);
    }

    #[cfg(all(feature = "reg", feature = "linalg", feature = "optim"))]
    #[test]
    fn end_to_end_reg_umbrella_ols_glm_quantreg_lmm_and_elastic_net() {
        use crate::prelude::*;

        // 1. Formula OLS + HC3 vcov
        let mut rng = SoRng::seed(12345);
        let n = 60usize;
        let x1: Vec<f64> = (0..n).map(|i| (i as f64) * 0.1 - 3.0).collect();
        let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let y: Vec<f64> = x1
            .iter()
            .zip(x2.iter())
            .map(|(&a, &b)| 1.5 + 2.0 * a - 0.7 * b + 0.2 * rng.standard_normal())
            .collect();
        let tbl = Table::from_columns([
            ("y", OwnedColumn::F64(y.clone())),
            ("x1", OwnedColumn::F64(x1.clone())),
            ("x2", OwnedColumn::F64(x2.clone())),
        ])
        .expect("table");

        let ols = OlsModel::fit_formula("y ~ x1 + x2", &tbl.as_view(), MissingPolicy::Raise)
            .expect("ols formula");
        assert!((ols.coefficients[0] - 1.5).abs() < 0.2);
        assert!((ols.coefficients[1] - 2.0).abs() < 0.1);
        assert!((ols.coefficients[2] + 0.7).abs() < 0.1);
        assert!(!ols.summary().to_markdown().is_empty());

        let x_mat = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => x1[i],
            _ => x2[i],
        });
        let ols_hc3 = ols
            .with_vcov(
                x_mat.as_ref(),
                &VcovRequest::new(VcovKind::HC3, ols.df_resid),
            )
            .expect("hc3");
        assert!(ols_hc3.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));

        // 2. Poisson GLM + AME
        let y_pois: Vec<f64> = x1
            .iter()
            .map(|&a| (0.5 + 0.3 * a).exp().round().max(0.0))
            .collect();
        let glm = GlmModel::fit(
            x_mat.as_ref(),
            &y_pois,
            &GlmConfig::new(GlmFamily::Poisson),
            None,
        )
        .expect("glm poisson");
        assert!(glm.converged);
        let ame = glm.average_marginal_effects(x_mat.as_ref()).expect("ame");
        assert_eq!(ame.effects.len(), 3);

        // 3. Quantile regression
        let qr = QuantRegModel::fit(x_mat.as_ref(), &y, 0.5, &QuantRegConfig::default(), None)
            .expect("quantreg");
        assert!(qr.converged);
        assert!((qr.coefficients[1] - 2.0).abs() < 0.2);

        // 4. Random-intercept LMM (REML)
        let n_groups = 12usize;
        let groups: Vec<usize> = (0..n).map(|i| i % n_groups).collect();
        let z_mat = Mat::from_fn(n, 1, |_, _| 1.0);
        let lmm = LmmModel::fit(
            x_mat.as_ref(),
            &y,
            z_mat.as_ref(),
            &groups,
            &LmmConfig::default(),
            None,
        )
        .expect("lmm");
        assert!(lmm.converged);
        assert_eq!(lmm.n_groups, n_groups);

        // 5. ElasticNet CV
        let x_feat = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
        let en = ElasticNetModel::fit_cv(
            x_feat.as_ref(),
            &y,
            None,
            5,
            42,
            &CoordinateDescentConfig::default(),
        )
        .expect("en cv");
        assert!(en.lambda_min >= 0.0);
    }

    #[cfg(all(feature = "panel", feature = "linalg"))]
    #[test]
    fn end_to_end_panel_umbrella_fe_iv_did_and_rdd() {
        use crate::prelude::*;

        let mut rng = SoRng::seed(31415);
        let n_entities = 20usize;
        let n_periods = 6usize;
        let n = n_entities * n_periods;
        let mut entity = Vec::with_capacity(n);
        let mut time = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for i in 0..n_entities {
            let alpha_i = (i as f64) * 0.4;
            for t in 0..n_periods {
                let gamma_t = (t as f64) * 0.25;
                let zi = rng.standard_normal();
                let u = 0.2 * rng.standard_normal();
                let xi = 0.8 * zi + 0.3 * u + 0.4 * rng.standard_normal();
                let yi = alpha_i + gamma_t + 2.5 * xi + u;
                entity.push(i);
                time.push(t);
                x.push(xi);
                z.push(zi);
                y.push(yi);
            }
        }

        // 1. Two-way FE OLS with entity-clustered SEs
        let x_mat = Mat::from_fn(n, 1, |i, _| x[i]);
        let fe_cfg = FeOlsConfig {
            vcov: PanelVcovSpec::OneWayCluster {
                clusters: entity.clone(),
                small_sample_correction: true,
            },
            ..FeOlsConfig::default()
        };
        let fe_fit =
            FeOlsModel::fit(&y, x_mat.as_ref(), &[&entity, &time], &fe_cfg).expect("fe fit");
        assert!((fe_fit.coefficients[0] - 2.5).abs() < 0.25);
        assert!(!fe_fit.summary().to_markdown().is_empty());

        // 2. Two-way FE 2SLS IV
        let z_mat = Mat::from_fn(n, 1, |i, _| z[i]);
        let iv_cfg = IvConfig {
            estimator: IvEstimator::TwoSls,
            fe_groups: Some(vec![entity.clone(), time.clone()]),
            ..IvConfig::default()
        };
        let iv_fit =
            IvModel::fit(&y, None, x_mat.as_ref(), z_mat.as_ref(), &iv_cfg).expect("iv fit");
        assert!((iv_fit.coefficients[0] - 2.5).abs() < 0.25);
        assert!(iv_fit.diagnostics.first_stage_f[0] > 20.0);

        // 3. Sharp RDD
        let n_rdd = 240usize;
        let r_var: Vec<f64> = (0..n_rdd)
            .map(|i| -1.0 + 2.0 * (i as f64 + 0.5) / (n_rdd as f64))
            .collect();
        let y_rdd: Vec<f64> = r_var
            .iter()
            .map(|&r| {
                1.0 + 0.8 * r + if r >= 0.0 { 2.0 } else { 0.0 } + 0.1 * rng.standard_normal()
            })
            .collect();
        let rdd = RddModel::fit(&y_rdd, &r_var, None, 0.0, &RddConfig::default()).expect("rdd");
        assert!((rdd.tau_conventional - 2.0).abs() < 0.25);
        assert!(rdd.se_robust > 0.0);
    }

    #[cfg(all(feature = "tsa", feature = "linalg"))]
    #[test]
    fn end_to_end_tsa_umbrella_arima_var_garch_and_decomp() {
        use crate::prelude::*;

        let mut rng = SoRng::seed(27182);
        let t_len = 240usize;
        let mut ar1 = vec![0.0_f64; t_len];
        for t in 1..t_len {
            ar1[t] = 0.65 * ar1[t - 1] + 0.5 * rng.standard_normal();
        }

        // 1. ACF, ADF & HP filter
        let ac = acf(&ar1, 5, false).expect("acf");
        assert!((ac.values[0] - 1.0).abs() < 1e-12);
        let adf = adf_test(&ar1, AdfTrend::Const, LagSelection::Fixed(1)).expect("adf");
        assert!(adf.statistic < -2.5);
        let hp = hp_filter(&ar1, 1600.0).expect("hp");
        assert_eq!(hp.trend.len(), t_len);

        // 2. ARIMA(1,0,0) Kalman MLE + forecast
        let arima = ArimaModel::fit(
            &ar1,
            ArimaOrder::new(1, 0, 0),
            SeasonalOrder::none(),
            None,
            &ArimaConfig::default(),
        )
        .expect("arima");
        assert!((arima.ar_coefs[0] - 0.65).abs() < 0.2);
        let fc = arima.forecast(5, None, 0.05).expect("arima forecast");
        assert_eq!(fc.mean.len(), 5);

        // 3. Bivariate VAR(1) + OIRF
        let mut y_var = Mat::<f64>::zeros(t_len, 2);
        for t in 1..t_len {
            y_var[(t, 0)] = 0.5 * y_var[(t - 1, 0)] + 0.3 * rng.standard_normal();
            y_var[(t, 1)] =
                0.35 * y_var[(t - 1, 0)] + 0.4 * y_var[(t - 1, 1)] + 0.3 * rng.standard_normal();
        }
        let vfit = VarModel::fit(y_var.as_ref(), 1, VarTrend::Const).expect("var");
        assert!(vfit.is_stable);
        let oirf = vfit.oirf(4, None).expect("oirf");
        assert_eq!(oirf.responses.len(), 5);

        // 4. GARCH(1,1)-Normal + analytic forecast
        let mut h = 0.05_f64;
        let mut ret = Vec::with_capacity(400);
        for _ in 0..400 {
            let eps = h.sqrt() * rng.standard_normal();
            ret.push(eps);
            h = 0.02 + 0.10 * eps * eps + 0.80 * h;
        }
        let gfit = GarchModel::fit(&ret, &GarchConfig::default()).expect("garch");
        assert!(gfit.log_likelihood.is_finite());
        let gfc = gfit
            .forecast(5, VolForecastMethod::Analytic)
            .expect("garch fc");
        assert_eq!(gfc.variance.len(), 5);
    }
}
