//! Pure-Rust umbrella facade for the StatOxide statistical computing workspace.
//!
//! Re-exports the Wave 1 mathematical & statistical kernel crates under feature-gated
//! modules (`core`, `special`, `linalg`, `autodiff`, `optim`, `dist`, `formula`) along
//! with a curated [`prelude`] of high-frequency traits and types.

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

/// Curated prelude re-exporting high-frequency StatOxide kernel traits and types.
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
}
