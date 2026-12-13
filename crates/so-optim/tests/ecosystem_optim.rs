#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use so_core::SoResult;
use so_linalg::{Mat, mat_from_row_major};
use so_optim::{
    Bounds, CoordinateDescentConfig, DiffObjective, IpmConfig, LbfgsConfig, LeastSquaresObjective,
    LevenbergMarquardtConfig, ScalarObjective, TrustRegionConfig, TwiceDiffObjective, brent_min,
    brent_root, minimize_lbfgs, minimize_lbfgs_b, minimize_levenberg_marquardt,
    minimize_trust_region_ncg, project_simplex, solve_elastic_net_cd, solve_lp, solve_qp,
};

struct Rosenbrock2D;

impl ScalarObjective for Rosenbrock2D {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let t1 = 1.0 - x[0];
        let t2 = x[1] - x[0] * x[0];
        Ok(t1 * t1 + 100.0 * t2 * t2)
    }
}

impl DiffObjective for Rosenbrock2D {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let t1 = 1.0 - x[0];
        let t2 = x[1] - x[0] * x[0];
        grad[0] = -2.0 * t1 - 400.0 * x[0] * t2;
        grad[1] = 200.0 * t2;
        Ok(t1 * t1 + 100.0 * t2 * t2)
    }
}

impl TwiceDiffObjective for Rosenbrock2D {
    fn hessian(&self, x: &[f64]) -> SoResult<Mat<f64>> {
        let h00 = 2.0 - 400.0 * x[1] + 1200.0 * x[0] * x[0];
        let h01 = -400.0 * x[0];
        let h11 = 200.0;
        mat_from_row_major(&[h00, h01, h01, h11], 2, 2)
    }
}

struct ExpDecayNls {
    t: Vec<f64>,
    y: Vec<f64>,
}

impl LeastSquaresObjective for ExpDecayNls {
    fn residual_len(&self) -> usize {
        self.t.len()
    }

    fn residuals(&self, x: &[f64], out: &mut [f64]) -> SoResult<()> {
        for (i, (&ti, &yi)) in self.t.iter().zip(self.y.iter()).enumerate() {
            out[i] = x[0] * (-x[1] * ti).exp() - yi;
        }
        Ok(())
    }
}

#[test]
fn root1d_lbfgs_lbfgs_b_trust_region_and_lm_converge_precisely() {
    // 1. 1D Brent root & minimization
    let root = brent_root(|x| x * x * x - 2.0, 1.0, 2.0, 1e-13, 100).expect("brent_root");
    assert!((root - 2.0_f64.cbrt()).abs() < 1e-12);
    let (xmin, fmin) =
        brent_min(|x| (x - 1.25) * (x - 1.25) + 0.5, -2.0, 4.0, 1e-12, 100).expect("brent_min");
    assert!((xmin - 1.25).abs() < 1e-10);
    assert!((fmin - 0.5).abs() < 1e-12);

    // 2. Unconstrained L-BFGS & Trust-Region Newton-CG on Rosenbrock
    let x0 = [-1.2, 1.0];
    let res_lbfgs = minimize_lbfgs(&Rosenbrock2D, &x0, &LbfgsConfig::default()).expect("L-BFGS");
    assert!(res_lbfgs.converged);
    assert!((res_lbfgs.x[0] - 1.0).abs() < 1e-6);
    assert!((res_lbfgs.x[1] - 1.0).abs() < 1e-6);

    let res_tr =
        minimize_trust_region_ncg(&Rosenbrock2D, &x0, &TrustRegionConfig::default()).expect("TR");
    assert!(res_tr.converged);
    assert!((res_tr.x[0] - 1.0).abs() < 1e-8);
    assert!((res_tr.x[1] - 1.0).abs() < 1e-8);

    // 3. Box-constrained L-BFGS-B hits active upper bound x[0] <= 0.5 -> x* = (0.5, 0.25)
    let bounds =
        Bounds::new(vec![(Some(-2.0), Some(0.5)), (Some(-2.0), Some(2.0))]).expect("valid Bounds");
    let res_box = minimize_lbfgs_b(
        &Rosenbrock2D,
        &[-0.5, 0.5],
        &bounds,
        &LbfgsConfig::default(),
    )
    .expect("L-BFGS-B");
    assert!(res_box.converged);
    assert!((res_box.x[0] - 0.5).abs() < 1e-6);
    assert!((res_box.x[1] - 0.25).abs() < 1e-6);

    // 4. Levenberg-Marquardt nonlinear least squares recovers exact exponential decay parameters
    let t: Vec<f64> = (0..20).map(|i| 0.2 * (i as f64)).collect();
    let y: Vec<f64> = t.iter().map(|&ti| 3.5 * (-0.75 * ti).exp()).collect();
    let nls = ExpDecayNls { t, y };
    let res_lm =
        minimize_levenberg_marquardt(&nls, &[1.0, 0.2], &LevenbergMarquardtConfig::default())
            .expect("LM");
    assert!(res_lm.converged);
    assert!((res_lm.x[0] - 3.5).abs() < 1e-8);
    assert!((res_lm.x[1] - 0.75).abs() < 1e-8);
}

#[test]
fn elastic_net_simplex_projection_and_ipm_lp_qp_satisfy_kkt() {
    // 1. Duchi simplex projection onto sum(x) = 1, x >= 0
    let proj = project_simplex(&[0.6, -0.4, 0.9, 0.2], 1.0).expect("simplex");
    assert!((proj.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    assert!(proj.iter().all(|&v| v >= 0.0));

    // 2. ElasticNet coordinate descent KKT satisfaction and sparse support recovery
    let n = 40usize;
    let p = 5usize;
    let mut x = Mat::<f64>::zeros(n, p);
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let t = (i as f64) * 0.25;
        x[(i, 0)] = t.sin();
        x[(i, 1)] = (1.7 * t).cos();
        x[(i, 2)] = (0.3 * t).sin();
        x[(i, 3)] = (2.9 * t).cos();
        x[(i, 4)] = (4.1 * t).sin();
        y[i] = 1.5 + 3.0 * x[(i, 0)] - 2.0 * x[(i, 1)];
    }
    let cd_cfg = CoordinateDescentConfig {
        alpha: 1.0,
        fit_intercept: true,
        tol: 1e-10,
        ..CoordinateDescentConfig::default()
    };
    let en = solve_elastic_net_cd(x.as_ref(), &y, None, 0.05, &cd_cfg).expect("ElasticNet CD");
    assert!(en.converged);
    assert!(en.max_kkt_violation < 1e-8);
    assert!(en.coef[0] > 2.5 && en.coef[1] < -1.5);
    assert!(en.coef[2].abs() < 0.2 && en.coef[3].abs() < 0.2 && en.coef[4].abs() < 0.2);

    // 3. Mehrotra IPM LP: min -2 x1 - 3 x2 s.t. x1 + x2 + s1 = 4, 2 x1 + x2 + s2 = 6, x >= 0
    // Optimal vertex: x1 = 0, x2 = 4, s1 = 0, s2 = 2, obj = -12
    let c_lp = [-2.0, -3.0, 0.0, 0.0];
    let a_lp = mat_from_row_major(&[1.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0, 1.0], 2, 4).expect("A_lp");
    let b_lp = [4.0, 6.0];
    let lp = solve_lp(&c_lp, a_lp.as_ref(), &b_lp, &IpmConfig::default()).expect("solve_lp");
    assert!(lp.converged);
    assert!((lp.objective + 12.0).abs() < 1e-8);
    assert!(lp.x[0].abs() < 1e-7 && (lp.x[1] - 4.0).abs() < 1e-7);

    // 4a. Mehrotra IPM Convex QP (weakly active boundary: s1* = z1* = 0 => x1 = O(sqrt(mu))):
    // min 0.5*(x1^2 + x2^2) - 2 x1 - 3 x2 s.t. x1 + x2 = 1, x >= 0
    // Analytic optimum: x1 = 0, x2 = 1, obj = 0.5 - 3 = -2.5
    let h_qp = mat_from_row_major(&[1.0, 0.0, 0.0, 1.0], 2, 2).expect("H_qp");
    let c_qp = [-2.0, -3.0];
    let a_eq = mat_from_row_major(&[1.0, 1.0], 1, 2).expect("A_eq");
    let b_eq = [1.0];
    let g_ineq = mat_from_row_major(&[-1.0, 0.0, 0.0, -1.0], 2, 2).expect("G_ineq");
    let h_ineq = [0.0, 0.0];
    let tight_ipm = IpmConfig {
        tol: 1e-13,
        ..IpmConfig::default()
    };
    let qp = solve_qp(
        h_qp.as_ref(),
        &c_qp,
        Some((a_eq.as_ref(), &b_eq)),
        Some((g_ineq.as_ref(), &h_ineq)),
        &tight_ipm,
    )
    .expect("solve_qp");
    assert!(qp.converged);
    assert!(
        qp.primal_residual <= 1e-13 && qp.dual_residual <= 1e-13 && qp.complementarity <= 1e-13
    );
    assert!(qp.x[0].abs() < 1e-6 && (qp.x[1] - 1.0).abs() < 1e-6);
    assert!((qp.objective + 2.5).abs() < 1e-7);

    // 4b. Strictly active boundary QP (z1* = 1 > 0 => O(tol) primal accuracy with default tol):
    // min 0.5*(x1^2 + x2^2) - x1 - 3 x2 s.t. x1 + x2 = 1, x >= 0 => x1 = 0, x2 = 1, obj = -2.5
    let qp_strict = solve_qp(
        h_qp.as_ref(),
        &[-1.0, -3.0],
        Some((a_eq.as_ref(), &b_eq)),
        Some((g_ineq.as_ref(), &h_ineq)),
        &IpmConfig::default(),
    )
    .expect("solve_qp strict");
    assert!(qp_strict.converged);
    assert!(qp_strict.x[0].abs() < 1e-9 && (qp_strict.x[1] - 1.0).abs() < 1e-9);
    assert!((qp_strict.objective + 2.5).abs() < 1e-9);
}
