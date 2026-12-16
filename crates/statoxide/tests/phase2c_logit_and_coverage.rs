//! Phase 2C end-to-end integration tests for Canonical Bernoulli Logit `UpstreamPullback`,
//! counterfactual standardization, generated-regressor Stage-2 OLS, external `UpstreamPullback`
//! consumers, and two-tier seeded Monte Carlo CR0 interval coverage across Phases 2A, 2B & 2C.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration tests unwrap validated deterministic fixtures and assert exact tolerances"
)]

#[cfg(all(
    feature = "infer",
    feature = "stats",
    feature = "reg",
    feature = "linalg",
    feature = "special"
))]
mod phase2c {
    use std::f64::consts::PI;
    use std::sync::Arc;

    use statoxide::core::{OwnedColumn, SoError, SoResult, SoRng, Table};
    use statoxide::infer::{
        Estimate, GeneratedColumn, InferenceRequest, InferenceStatus, InferenceVcov, Rows, Sample,
        StageIdentity, UpstreamPullback,
    };
    use statoxide::linalg::{Col, ColPivQrSolver, LuSolver, Mat};
    use statoxide::reg::{DesignColumn, LogitModel, OlsModel, WlsModel};
    use statoxide::special::{expit, gauss_hermite_nodes_weights, norm_cdf, softplus};
    use statoxide::stats::{mean_estimate, mean_generated, residual_mean_estimate};

    struct Dyadic48 {
        n: usize,
        unit_ids: Vec<i64>,
        clusters: Vec<i64>,
        t: Vec<f64>,
        x1: Vec<f64>,
        z: Vec<f64>,
        y_bin: Vec<f64>,
        y2: Vec<f64>,
        fit_idx: Vec<usize>,
        sub_idx: Vec<usize>,
        cf_idx: Vec<usize>,
        ols_idx: Vec<usize>,
    }

    impl Dyadic48 {
        fn build() -> Self {
            let n = 48usize;
            let unit_ids: Vec<i64> = (0..n).map(|i| 100 + 7 * (i as i64)).collect();
            let clusters: Vec<i64> = (0..n).map(|i| (i / 6) as i64).collect();
            let t: Vec<f64> = (0..n).map(|i| ((i * 5 + (i / 6)) % 2) as f64).collect();
            let x1: Vec<f64> = (0..n)
                .map(|i| (((i * 7 + 3) % 11) as f64 - 5.0) / 4.0)
                .collect();
            let z: Vec<f64> = (0..n)
                .map(|i| (((i * 13 + 1) % 9) as f64 - 4.0) / 4.0)
                .collect();
            let y_bin: Vec<f64> = (0..n)
                .map(|i| {
                    let latent = -0.35 + 1.10 * t[i] + 0.85 * x1[i] - 0.55 * z[i];
                    let innov = (((i * 19 + 7) % 13) as f64 - 6.0) / 4.0;
                    if latent + innov > 0.0 { 1.0 } else { 0.0 }
                })
                .collect();
            let y2: Vec<f64> = (0..n)
                .map(|i| {
                    let noise2 = (((i * 11 + 2) % 7) as f64 - 3.0) / 8.0;
                    1.25 + 1.75 * y_bin[i] - 0.50 * z[i] + 0.25 * x1[i] + noise2
                })
                .collect();

            let fit_idx: Vec<usize> = (0..n).filter(|&i| i % 7 != 2).collect();
            let sub_base: Vec<usize> = (0..n).filter(|&i| i % 3 != 1).collect();
            let mut sub_idx: Vec<usize> = sub_base.iter().step_by(2).copied().collect();
            sub_idx.extend(sub_base.iter().skip(1).step_by(2).rev().copied());
            let cf_base: Vec<usize> = (0..n).filter(|&i| i % 4 != 3).collect();
            let mut cf_idx: Vec<usize> = cf_base.iter().skip(1).step_by(2).copied().collect();
            cf_idx.extend(cf_base.iter().step_by(2).rev().copied());
            let ols_idx: Vec<usize> = (0..n).filter(|&i| i % 5 != 0).rev().collect();

            Self {
                n,
                unit_ids,
                clusters,
                t,
                x1,
                z,
                y_bin,
                y2,
                fit_idx,
                sub_idx,
                cf_idx,
                ols_idx,
            }
        }

        fn design(&self, idx: &[usize], t_override: Option<f64>, scales: [f64; 4]) -> Mat<f64> {
            Mat::from_fn(idx.len(), 4, |r, c| {
                let i = idx[r];
                let raw = match c {
                    0 => 1.0,
                    1 => t_override.unwrap_or(self.t[i]),
                    2 => self.x1[i],
                    _ => self.z[i],
                };
                raw * scales[c]
            })
        }
    }

    fn assert_rel_or_abs(actual: f64, expected: f64, rel: f64, abs: f64, label: &str) {
        let diff = (actual - expected).abs();
        let bound = abs.max(rel * expected.abs());
        assert!(
            diff <= bound,
            "{label}: actual={actual:.15}, expected={expected:.15}, diff={diff:.3e} > bound={bound:.3e}"
        );
    }

    /// Extract every root-order signed contribution component via public unit-basis polarization
    /// (`0.25 * (Var(diff + e_i) - Var(diff - e_i))`) and verify component-wise & L2 parity.
    fn extract_and_verify_components(
        all_rows: &Rows,
        est: &Estimate,
        expected: &[f64],
        tol: f64,
        label: &str,
    ) -> Vec<f64> {
        let n = expected.len();
        let ref_est =
            Estimate::from_contributions(all_rows, est.value(), expected, "ref_vec").unwrap();
        let diff = est.try_sub(&ref_est).unwrap();
        let diff_res = diff.infer(&InferenceRequest::new(InferenceVcov::Hc0));
        assert!(
            matches!(diff_res, Ok(_) | Err(SoError::NumericalInstability(_))),
            "{label}: unexpected diff.infer result: {diff_res:?}"
        );
        if let Ok(out) = diff_res {
            let l2_direct = out.std_error.unwrap();
            assert!(
                l2_direct <= tol * (n as f64).sqrt(),
                "{label}: direct L2 error {l2_direct:.3e}"
            );
        }

        let mut actual_c = Vec::with_capacity(n);
        let mut basis = vec![0.0_f64; n];
        let mut sq_sum = 0.0_f64;
        for i in 0..n {
            basis[i] = 1.0;
            let e_i = Estimate::from_contributions(all_rows, 0.0, &basis, "e_i").unwrap();
            basis[i] = 0.0;
            let v_plus = diff
                .try_add(&e_i)
                .unwrap()
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .std_error
                .unwrap()
                .powi(2);
            let v_minus = diff
                .try_sub(&e_i)
                .unwrap()
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .std_error
                .unwrap()
                .powi(2);
            let delta_i = 0.25 * (v_plus - v_minus);
            assert!(
                delta_i.abs() <= tol,
                "{label}[{i}]: |actual - expected| = {:.3e} > {tol:.1e}",
                delta_i.abs()
            );
            sq_sum += delta_i * delta_i;
            actual_c.push(expected[i] + delta_i);
        }
        assert!(
            sq_sum.sqrt() <= tol * (n as f64).sqrt(),
            "{label}: polarized L2 error {:.3e}",
            sq_sum.sqrt()
        );
        actual_c
    }

    /// Independent 10x10 non-symmetric stacked M-estimation LU oracle (using `LuSolver` only).
    fn stacked_lu_oracle(fx: &Dyadic48, beta_hat: &[f64]) -> ([f64; 8], Vec<[f64; 8]>) {
        let n = fx.n;
        let x_f = fx.design(&fx.fit_idx, None, [1.0; 4]);
        let x_sub = fx.design(&fx.sub_idx, None, [1.0; 4]);
        let x_cf1 = fx.design(&fx.cf_idx, Some(1.0), [1.0; 4]);
        let x_cf0 = fx.design(&fx.cf_idx, Some(0.0), [1.0; 4]);
        let x_ols = fx.design(&fx.ols_idx, None, [1.0; 4]);

        let mut bread = Mat::<f64>::zeros(10, 10);
        let mut scores = Mat::<f64>::zeros(10, n);

        // Block 0..4: Stage-1 Logit score & Fisher bread
        let mut mu_f = Vec::with_capacity(fx.fit_idx.len());
        for (r, &u) in fx.fit_idx.iter().enumerate() {
            let eta: f64 = (0..4).map(|c| x_f[(r, c)] * beta_hat[c]).sum();
            let p = expit(eta);
            mu_f.push(p);
            let w = p * (1.0 - p);
            let res = fx.y_bin[u] - p;
            for c1 in 0..4 {
                scores[(c1, u)] = x_f[(r, c1)] * res;
                for c2 in 0..4 {
                    bread[(c1, c2)] += w * x_f[(r, c1)] * x_f[(r, c2)];
                }
            }
        }

        // Row 4: Subsample mean m_sub
        let p_sub: Vec<f64> = (0..fx.sub_idx.len())
            .map(|r| expit((0..4).map(|c| x_sub[(r, c)] * beta_hat[c]).sum()))
            .collect();
        let m_sub = p_sub.iter().sum::<f64>() / (p_sub.len() as f64);
        bread[(4, 4)] = p_sub.len() as f64;
        for (r, &u) in fx.sub_idx.iter().enumerate() {
            let v = p_sub[r] * (1.0 - p_sub[r]);
            for c in 0..4 {
                bread[(4, c)] -= v * x_sub[(r, c)];
            }
            scores[(4, u)] = p_sub[r] - m_sub;
        }

        // Rows 5 & 6: Counterfactual means mu1, mu0
        let p1: Vec<f64> = (0..fx.cf_idx.len())
            .map(|r| expit((0..4).map(|c| x_cf1[(r, c)] * beta_hat[c]).sum()))
            .collect();
        let p0: Vec<f64> = (0..fx.cf_idx.len())
            .map(|r| expit((0..4).map(|c| x_cf0[(r, c)] * beta_hat[c]).sum()))
            .collect();
        let mu1 = p1.iter().sum::<f64>() / (p1.len() as f64);
        let mu0 = p0.iter().sum::<f64>() / (p0.len() as f64);
        bread[(5, 5)] = p1.len() as f64;
        bread[(6, 6)] = p0.len() as f64;
        for (r, &u) in fx.cf_idx.iter().enumerate() {
            let v1 = p1[r] * (1.0 - p1[r]);
            let v0 = p0[r] * (1.0 - p0[r]);
            for c in 0..4 {
                bread[(5, c)] -= v1 * x_cf1[(r, c)];
                bread[(6, c)] -= v0 * x_cf0[(r, c)];
            }
            scores[(5, u)] = p1[r] - mu1;
            scores[(6, u)] = p0[r] - mu0;
        }

        // Rows 7..10: Stage-2 OLS y2 ~ 1 + p_ols + z
        let m_ols = fx.ols_idx.len();
        let p_ols: Vec<f64> = (0..m_ols)
            .map(|r| expit((0..4).map(|c| x_ols[(r, c)] * beta_hat[c]).sum()))
            .collect();
        let w_ols = Mat::from_fn(m_ols, 3, |r, c| match c {
            0 => 1.0,
            1 => p_ols[r],
            _ => fx.z[fx.ols_idx[r]],
        });
        let y2_ols: Vec<f64> = fx.ols_idx.iter().map(|&u| fx.y2[u]).collect();
        let gamma = OlsModel::fit(w_ols.as_ref(), &y2_ols, None)
            .unwrap()
            .coefficients;
        for (r, &u) in fx.ols_idx.iter().enumerate() {
            let e = y2_ols[r] - (gamma[0] + gamma[1] * p_ols[r] + gamma[2] * fx.z[u]);
            let v = p_ols[r] * (1.0 - p_ols[r]);
            for a in 0..3 {
                scores[(7 + a, u)] = w_ols[(r, a)] * e;
                for b in 0..3 {
                    bread[(7 + a, 7 + b)] += w_ols[(r, a)] * w_ols[(r, b)];
                }
                for c in 0..4 {
                    let g_rc = v * x_ols[(r, c)];
                    bread[(7 + a, c)] += gamma[1] * w_ols[(r, a)] * g_rc;
                }
            }
            for c in 0..4 {
                let g_rc = v * x_ols[(r, c)];
                bread[(8, c)] -= e * g_rc;
            }
        }

        let lu = LuSolver::factor(bread.as_ref()).unwrap();
        let c_theta = lu.solve_mat(scores.as_ref()).unwrap(); // 10 x n

        let m_fit = mu_f.iter().sum::<f64>() / (mu_f.len() as f64);
        let mut c_train = vec![0.0_f64; n];
        for &u in &fx.fit_idx {
            c_train[u] = (fx.y_bin[u] - m_fit) / (fx.fit_idx.len() as f64);
        }

        let vals = [
            m_fit,
            m_sub,
            mu1,
            mu0,
            mu1 - mu0,
            mu1 / mu0,
            gamma[1],
            gamma[2],
        ];
        let mut contribs = vec![[0.0_f64; 8]; n];
        for u in 0..n {
            let c_m1 = c_theta[(5, u)];
            let c_m0 = c_theta[(6, u)];
            contribs[u] = [
                c_train[u],
                c_theta[(4, u)],
                c_m1,
                c_m0,
                c_m1 - c_m0,
                (mu0 * c_m1 - mu1 * c_m0) / (mu0 * mu0),
                c_theta[(8, u)],
                c_theta[(9, u)],
            ];
        }
        (vals, contribs)
    }

    /// Independent weighted Bernoulli Logit MLE (Newton-Raphson via `LuSolver`, zero shared solver code).
    fn weighted_logit_mle(x: &Mat<f64>, y: &[f64], w: &[f64]) -> Vec<f64> {
        let m = x.nrows();
        let p = x.ncols();
        let mut beta = vec![0.0_f64; p];
        let sgn: Vec<f64> = y.iter().map(|&yi| 2.0 * yi - 1.0).collect();
        for _ in 0..100 {
            let mut grad = vec![0.0_f64; p];
            let mut hess = Mat::<f64>::zeros(p, p);
            let mut nll = 0.0_f64;
            for i in 0..m {
                let eta: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
                let res = sgn[i] * expit(-sgn[i] * eta);
                let em = (-eta.abs()).exp();
                let v = em / ((1.0 + em) * (1.0 + em));
                nll += w[i] * softplus(-sgn[i] * eta);
                for j in 0..p {
                    grad[j] += w[i] * x[(i, j)] * res;
                    for k in 0..p {
                        hess[(j, k)] += w[i] * v * x[(i, j)] * x[(i, k)];
                    }
                }
            }
            if grad.iter().fold(0.0_f64, |a, &g| a.max(g.abs())) <= 1e-13 {
                break;
            }
            let lu = LuSolver::factor(hess.as_ref()).unwrap();
            let delta_col = lu.solve(Col::from_fn(p, |j| grad[j]).as_ref()).unwrap();
            let delta: Vec<f64> = (0..p).map(|j| delta_col[j]).collect();
            let slope: f64 = grad.iter().zip(delta.iter()).map(|(&g, &d)| g * d).sum();
            let mut step = 1.0_f64;
            for _ in 0..30 {
                let b_try: Vec<f64> = (0..p).map(|j| beta[j] + step * delta[j]).collect();
                let nll_try: f64 = (0..m)
                    .map(|i| {
                        let eta: f64 = (0..p).map(|j| x[(i, j)] * b_try[j]).sum();
                        w[i] * softplus(-sgn[i] * eta)
                    })
                    .sum();
                if nll_try <= nll - 1e-4 * step * slope + 1e-14 {
                    beta = b_try;
                    break;
                }
                step *= 0.5;
            }
        }
        beta
    }

    fn weighted_pipeline_refit(fx: &Dyadic48, weights: &[f64]) -> [f64; 8] {
        let wmean = |vals: &[f64], idx: &[usize]| -> f64 {
            let num: f64 = vals
                .iter()
                .zip(idx.iter())
                .map(|(&v, &u)| weights[u] * v)
                .sum();
            let den: f64 = idx.iter().map(|&u| weights[u]).sum();
            num / den
        };
        let x_f = fx.design(&fx.fit_idx, None, [1.0; 4]);
        let y_f: Vec<f64> = fx.fit_idx.iter().map(|&u| fx.y_bin[u]).collect();
        let w_f: Vec<f64> = fx.fit_idx.iter().map(|&u| weights[u]).collect();
        let beta = weighted_logit_mle(&x_f, &y_f, &w_f);

        let pred_vec = |mat: &Mat<f64>| -> Vec<f64> {
            (0..mat.nrows())
                .map(|r| expit((0..4).map(|c| mat[(r, c)] * beta[c]).sum()))
                .collect()
        };
        let m_fit = wmean(&pred_vec(&x_f), &fx.fit_idx);
        let m_sub = wmean(
            &pred_vec(&fx.design(&fx.sub_idx, None, [1.0; 4])),
            &fx.sub_idx,
        );
        let mu1 = wmean(
            &pred_vec(&fx.design(&fx.cf_idx, Some(1.0), [1.0; 4])),
            &fx.cf_idx,
        );
        let mu0 = wmean(
            &pred_vec(&fx.design(&fx.cf_idx, Some(0.0), [1.0; 4])),
            &fx.cf_idx,
        );

        let p_ols = pred_vec(&fx.design(&fx.ols_idx, None, [1.0; 4]));
        let w_mat = Mat::from_fn(fx.ols_idx.len(), 3, |r, c| match c {
            0 => 1.0,
            1 => p_ols[r],
            _ => fx.z[fx.ols_idx[r]],
        });
        let y2_ols: Vec<f64> = fx.ols_idx.iter().map(|&u| fx.y2[u]).collect();
        let w_ols: Vec<f64> = fx.ols_idx.iter().map(|&u| weights[u]).collect();
        let gamma = WlsModel::fit(w_mat.as_ref(), &y2_ols, &w_ols, None)
            .unwrap()
            .coefficients;

        [
            m_fit,
            m_sub,
            mu1,
            mu0,
            mu1 - mu0,
            mu1 / mu0,
            gamma[1],
            gamma[2],
        ]
    }

    #[test]
    fn phase2c_48_unit_eight_targets_384_components_lu_fd_invariance_and_formula() {
        let fx = Dyadic48::build();
        let sample = Sample::new(&fx.unit_ids, Some(&fx.clusters)).unwrap();
        let all_rows = sample.rows();
        let sel = |idx: &[usize]| {
            let ids: Vec<i64> = idx.iter().map(|&i| fx.unit_ids[i]).collect();
            sample.select(&ids).unwrap()
        };

        let fit_rows = sel(&fx.fit_idx);
        let sub_rows = sel(&fx.sub_idx);
        let cf_rows = sel(&fx.cf_idx);
        let ols_rows = sel(&fx.ols_idx);

        let x_fit = fx.design(&fx.fit_idx, None, [1.0; 4]);
        let y_fit: Vec<f64> = fx.fit_idx.iter().map(|&i| fx.y_bin[i]).collect();
        let stage = LogitModel::fit_stage(&fit_rows, x_fit.as_ref(), &y_fit, "logit_s1").unwrap();

        // Accessor contract checks
        assert!(stage.rows().same_selection(&fit_rows));
        assert_eq!(stage.n_features(), 4);
        assert_eq!(stage.label(), "logit_s1");
        let ref_beta = [
            -1.178_345_933_018_265,
            2.853_981_444_683_642,
            1.409_554_774_683_31,
            -0.727_646_901_829_361,
        ];
        for (j, (&got, &exp)) in stage.coefficients().iter().zip(ref_beta.iter()).enumerate() {
            assert_rel_or_abs(got, exp, 1e-12, 1e-12, &format!("beta[{j}]"));
        }

        let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
        let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

        // Check A: Training-sample score identity: mean_generated(p_F) == mean_estimate(y_F)
        let p_fit = stage.predict(&fit_rows, x_fit.as_ref()).unwrap();
        let train_mean_p = mean_generated(&p_fit).unwrap();
        let train_mean_y = mean_estimate(&fit_rows, &y_fit).unwrap();
        let train_resid_mean = residual_mean_estimate(&p_fit, &y_fit).unwrap();
        let train_frozen = mean_estimate(&fit_rows, p_fit.values()).unwrap();

        assert_rel_or_abs(
            train_mean_p.value(),
            train_mean_y.value(),
            1e-12,
            1e-12,
            "train score identity point",
        );
        for req in [hc0, cr0] {
            let p_out = train_mean_p.infer(&req).unwrap();
            let y_out = train_mean_y.infer(&req).unwrap();
            assert_rel_or_abs(
                p_out.std_error.unwrap(),
                y_out.std_error.unwrap(),
                1e-12,
                1e-12,
                "train score identity SE",
            );
            let r_out = train_resid_mean.infer(&req).unwrap();
            assert!(r_out.estimate.abs() <= 1e-12);
            assert!(r_out.std_error.unwrap() <= 1e-12);
        }
        // Negative control: freezing Stage-1 diverges loudly on training sample.
        assert!(
            (train_mean_p.infer(&hc0).unwrap().std_error.unwrap()
                - train_frozen.infer(&hc0).unwrap().std_error.unwrap())
            .abs()
                > 2e-2
        );

        // Check B: All 8 multi-branch targets
        let p_sub = stage
            .predict(&sub_rows, fx.design(&fx.sub_idx, None, [1.0; 4]).as_ref())
            .unwrap();
        let sub_mean_p = mean_generated(&p_sub).unwrap();

        let p_cf1 = stage
            .predict(
                &cf_rows,
                fx.design(&fx.cf_idx, Some(1.0), [1.0; 4]).as_ref(),
            )
            .unwrap();
        let p_cf0 = stage
            .predict(
                &cf_rows,
                fx.design(&fx.cf_idx, Some(0.0), [1.0; 4]).as_ref(),
            )
            .unwrap();
        let cf_mu1 = mean_generated(&p_cf1).unwrap();
        let cf_mu0 = mean_generated(&p_cf0).unwrap();
        let cf_ate_rd = cf_mu1.try_sub(&cf_mu0).unwrap();
        let cf_rr = cf_mu1.try_div(&cf_mu0).unwrap();

        let p_ols = stage
            .predict(&ols_rows, fx.design(&fx.ols_idx, None, [1.0; 4]).as_ref())
            .unwrap();
        let ones_ols = vec![1.0; fx.ols_idx.len()];
        let z_ols: Vec<f64> = fx.ols_idx.iter().map(|&i| fx.z[i]).collect();
        let y2_ols: Vec<f64> = fx.ols_idx.iter().map(|&i| fx.y2[i]).collect();
        let ols_gamma_p = OlsModel::estimate_columns(
            &ols_rows,
            &[
                DesignColumn::Fixed(&ones_ols),
                DesignColumn::Generated(&p_ols),
                DesignColumn::Fixed(&z_ols),
            ],
            &y2_ols,
            1,
            "ols_gamma_p",
        )
        .unwrap();
        let ols_gamma_z = OlsModel::estimate_columns(
            &ols_rows,
            &[
                DesignColumn::Fixed(&ones_ols),
                DesignColumn::Generated(&p_ols),
                DesignColumn::Fixed(&z_ols),
            ],
            &y2_ols,
            2,
            "ols_gamma_z",
        )
        .unwrap();

        // Shared-stage StageIdentity deduplication checks:
        assert_eq!(cf_ate_rd.leaves().len(), 3); // 1 shared LogitStage + mu1 + mu0
        assert_eq!(cf_rr.leaves().len(), 3);
        assert_eq!(cf_rr.infer(&cr0).unwrap().denominator_checks.len(), 1);
        assert_eq!(cf_ate_rd.try_add(&ols_gamma_p).unwrap().leaves().len(), 4);

        // Frozen-Stage-1 negative controls for all 8 targets
        let frz_sub = mean_estimate(&sub_rows, p_sub.values()).unwrap();
        let frz_mu1 = mean_estimate(&cf_rows, p_cf1.values()).unwrap();
        let frz_mu0 = mean_estimate(&cf_rows, p_cf0.values()).unwrap();
        let frz_ate = frz_mu1.try_sub(&frz_mu0).unwrap();
        let frz_rr = frz_mu1.try_div(&frz_mu0).unwrap();
        let frz_gp = OlsModel::estimate_columns(
            &ols_rows,
            &[
                DesignColumn::Fixed(&ones_ols),
                DesignColumn::Fixed(p_ols.values()),
                DesignColumn::Fixed(&z_ols),
            ],
            &y2_ols,
            1,
            "frz_gp",
        )
        .unwrap();
        let frz_gz = OlsModel::estimate_columns(
            &ols_rows,
            &[
                DesignColumn::Fixed(&ones_ols),
                DesignColumn::Fixed(p_ols.values()),
                DesignColumn::Fixed(&z_ols),
            ],
            &y2_ols,
            2,
            "frz_gz",
        )
        .unwrap();

        let targets: [(&str, &Estimate, &Estimate, f64, f64, f64); 8] = [
            (
                "train_mean_p",
                &train_mean_p,
                &train_frozen,
                0.536_585_365_853_66,
                0.077_877_563_537_71,
                0.052_065_095_745_49,
            ),
            (
                "sub_mean_p",
                &sub_mean_p,
                &frz_sub,
                0.529_752_624_054_19,
                0.084_329_587_327_98,
                0.060_742_812_397_30,
            ),
            (
                "cf_mu1",
                &cf_mu1,
                &frz_mu1,
                0.791_859_206_471_15,
                0.089_304_054_043_73,
                0.118_136_109_078_43,
            ),
            (
                "cf_mu0",
                &cf_mu0,
                &frz_mu0,
                0.294_381_525_518_10,
                0.090_894_478_286_33,
                0.089_816_133_402_11,
            ),
            (
                "cf_ate_rd",
                &cf_ate_rd,
                &frz_ate,
                0.497_477_680_953_05,
                0.119_710_969_175_09,
                0.177_703_768_756_22,
            ),
            (
                "cf_rr",
                &cf_rr,
                &frz_rr,
                2.689_907_952_197_45,
                0.850_097_720_109_62,
                1.063_570_888_915_79,
            ),
            (
                "ols_gamma_p",
                &ols_gamma_p,
                &frz_gp,
                2.440_101_141_218_28,
                0.223_119_584_297_09,
                0.272_830_420_160_49,
            ),
            (
                "ols_gamma_z",
                &ols_gamma_z,
                &frz_gz,
                -0.621_126_166_925_07,
                0.135_056_900_421_00,
                0.154_236_942_234_49,
            ),
        ];

        // Independent Oracle 1: 10x10 non-symmetric stacked LU
        let (lu_vals, lu_contribs) = stacked_lu_oracle(&fx, stage.coefficients());
        // Independent Oracle 2: 96 full-pipeline weighted central FD refits (h = 1e-5)
        let h_fd = 1e-5_f64;
        let mut fd_contribs = vec![[0.0_f64; 8]; fx.n];
        let mut wp = vec![1.0_f64; fx.n];
        let mut wm = vec![1.0_f64; fx.n];
        for i in 0..fx.n {
            wp[i] = 1.0 + h_fd;
            wm[i] = 1.0 - h_fd;
            let vp = weighted_pipeline_refit(&fx, &wp);
            let vm = weighted_pipeline_refit(&fx, &wm);
            for t_idx in 0..8 {
                fd_contribs[i][t_idx] = (vp[t_idx] - vm[t_idx]) / (2.0 * h_fd);
            }
            wp[i] = 1.0;
            wm[i] = 1.0;
        }

        let mut extracted_all = Vec::with_capacity(8);
        for (t_idx, &(name, est, frz, exp_pt, exp_hc0, exp_cr0)) in targets.iter().enumerate() {
            let hc_out = est.infer(&hc0).unwrap();
            let cr_out = est.infer(&cr0).unwrap();
            assert_eq!(hc_out.status, InferenceStatus::Ok, "{name} HC0 status");
            assert_eq!(cr_out.status, InferenceStatus::Ok, "{name} CR0 status");
            assert_rel_or_abs(hc_out.estimate, exp_pt, 1e-10, 1e-12, &format!("{name} pt"));
            assert_rel_or_abs(
                hc_out.estimate,
                lu_vals[t_idx],
                1e-12,
                1e-12,
                &format!("{name} pt vs LU"),
            );
            assert_rel_or_abs(
                hc_out.std_error.unwrap(),
                exp_hc0,
                1e-10,
                1e-12,
                &format!("{name} HC0 SE"),
            );
            assert_rel_or_abs(
                cr_out.std_error.unwrap(),
                exp_cr0,
                1e-10,
                1e-12,
                &format!("{name} CR0 SE"),
            );
            // Frozen negative control must diverge loudly on every target
            let frz_se = frz.infer(&hc0).unwrap().std_error.unwrap();
            assert!(
                (hc_out.std_error.unwrap() - frz_se).abs() > 1e-3,
                "{name}: frozen SE {frz_se} unexpectedly close to exact {}",
                hc_out.std_error.unwrap()
            );

            let exp_lu_vec: Vec<f64> = (0..fx.n).map(|u| lu_contribs[u][t_idx]).collect();
            let got_vec = extract_and_verify_components(&all_rows, est, &exp_lu_vec, 1e-10, name);
            for (u, &c_got) in got_vec.iter().enumerate() {
                let fd_diff = (c_got - fd_contribs[u][t_idx]).abs();
                assert!(
                    fd_diff <= 2e-9,
                    "{name}[{u}] vs 96-refit FD diff {fd_diff:.3e} > 2e-9"
                );
            }
            extracted_all.push(got_vec);
        }

        // Check C1: Simultaneous row permutations of F, E_sub, E_cf, A_ols -> <= 1e-13
        let permute = |v: &[usize], step: usize| -> Vec<usize> {
            let m = v.len();
            (0..m).map(|k| v[(k * step + 3) % m]).collect()
        };
        let f_shuf = permute(&fx.fit_idx, 5);
        let sub_shuf = permute(&fx.sub_idx, 3);
        let cf_shuf = permute(&fx.cf_idx, 7);
        let ols_shuf = permute(&fx.ols_idx, 5);
        let f_rows_s = sel(&f_shuf);
        let sub_rows_s = sel(&sub_shuf);
        let cf_rows_s = sel(&cf_shuf);
        let ols_rows_s = sel(&ols_shuf);
        let y_f_s: Vec<f64> = f_shuf.iter().map(|&i| fx.y_bin[i]).collect();
        let st_s = LogitModel::fit_stage(
            &f_rows_s,
            fx.design(&f_shuf, None, [1.0; 4]).as_ref(),
            &y_f_s,
            "logit_shuf",
        )
        .unwrap();
        let sub_s = mean_generated(
            &st_s
                .predict(&sub_rows_s, fx.design(&sub_shuf, None, [1.0; 4]).as_ref())
                .unwrap(),
        )
        .unwrap();
        let mu1_s = mean_generated(
            &st_s
                .predict(
                    &cf_rows_s,
                    fx.design(&cf_shuf, Some(1.0), [1.0; 4]).as_ref(),
                )
                .unwrap(),
        )
        .unwrap();
        let mu0_s = mean_generated(
            &st_s
                .predict(
                    &cf_rows_s,
                    fx.design(&cf_shuf, Some(0.0), [1.0; 4]).as_ref(),
                )
                .unwrap(),
        )
        .unwrap();
        let ate_s = mu1_s.try_sub(&mu0_s).unwrap();
        let rr_s = mu1_s.try_div(&mu0_s).unwrap();
        let p_ols_s = st_s
            .predict(&ols_rows_s, fx.design(&ols_shuf, None, [1.0; 4]).as_ref())
            .unwrap();
        let z_ols_s: Vec<f64> = ols_shuf.iter().map(|&i| fx.z[i]).collect();
        let y2_ols_s: Vec<f64> = ols_shuf.iter().map(|&i| fx.y2[i]).collect();
        let gp_s = OlsModel::estimate_columns(
            &ols_rows_s,
            &[
                DesignColumn::Fixed(&ones_ols),
                DesignColumn::Generated(&p_ols_s),
                DesignColumn::Fixed(&z_ols_s),
            ],
            &y2_ols_s,
            1,
            "gp_shuf",
        )
        .unwrap();
        for (name, orig, perm_est, ref_vec) in [
            ("perm_sub", &sub_mean_p, &sub_s, &extracted_all[1]),
            ("perm_ate", &cf_ate_rd, &ate_s, &extracted_all[4]),
            ("perm_rr", &cf_rr, &rr_s, &extracted_all[5]),
            ("perm_gp", &ols_gamma_p, &gp_s, &extracted_all[6]),
        ] {
            assert_rel_or_abs(perm_est.value(), orig.value(), 1e-13, 1e-13, name);
            for req in [hc0, cr0] {
                assert_rel_or_abs(
                    perm_est.infer(&req).unwrap().std_error.unwrap(),
                    orig.infer(&req).unwrap().std_error.unwrap(),
                    1e-13,
                    1e-13,
                    name,
                );
            }
            extract_and_verify_components(&all_rows, perm_est, ref_vec, 1e-13, name);
        }

        // Check C2: Extreme covariate rescaling diag(1, 1e6, 1e-6, 2^20) -> <= 1e-12
        let scales = [1.0, 1e6, 1e-6, 2.0_f64.powi(20)];
        let st_sc = LogitModel::fit_stage(
            &fit_rows,
            fx.design(&fx.fit_idx, None, scales).as_ref(),
            &y_fit,
            "logit_scaled",
        )
        .unwrap();
        let sub_sc = mean_generated(
            &st_sc
                .predict(&sub_rows, fx.design(&fx.sub_idx, None, scales).as_ref())
                .unwrap(),
        )
        .unwrap();
        let mu1_sc = mean_generated(
            &st_sc
                .predict(&cf_rows, fx.design(&fx.cf_idx, Some(1.0), scales).as_ref())
                .unwrap(),
        )
        .unwrap();
        let mu0_sc = mean_generated(
            &st_sc
                .predict(&cf_rows, fx.design(&fx.cf_idx, Some(0.0), scales).as_ref())
                .unwrap(),
        )
        .unwrap();
        let ate_sc = mu1_sc.try_sub(&mu0_sc).unwrap();
        let rr_sc = mu1_sc.try_div(&mu0_sc).unwrap();
        let p_ols_sc = st_sc
            .predict(&ols_rows, fx.design(&fx.ols_idx, None, scales).as_ref())
            .unwrap();
        let gp_sc = OlsModel::estimate_columns(
            &ols_rows,
            &[
                DesignColumn::Fixed(&ones_ols),
                DesignColumn::Generated(&p_ols_sc),
                DesignColumn::Fixed(&z_ols),
            ],
            &y2_ols,
            1,
            "gp_scaled",
        )
        .unwrap();
        for (name, orig, sc_est, ref_vec) in [
            ("scale_sub", &sub_mean_p, &sub_sc, &extracted_all[1]),
            ("scale_ate", &cf_ate_rd, &ate_sc, &extracted_all[4]),
            ("scale_rr", &cf_rr, &rr_sc, &extracted_all[5]),
            ("scale_gp", &ols_gamma_p, &gp_sc, &extracted_all[6]),
        ] {
            assert_rel_or_abs(sc_est.value(), orig.value(), 1e-12, 1e-12, name);
            for req in [hc0, cr0] {
                assert_rel_or_abs(
                    sc_est.infer(&req).unwrap().std_error.unwrap(),
                    orig.infer(&req).unwrap().std_error.unwrap(),
                    1e-12,
                    1e-12,
                    name,
                );
            }
            extract_and_verify_components(&all_rows, sc_est, ref_vec, 1e-12, name);
        }

        // Check D: `fit_stage_formula` + counterfactual `predict_table` (Bool/I64/F64 & no response col)
        let tbl_fit = Table::from_columns(vec![
            (
                "y".to_owned(),
                OwnedColumn::Bool(fx.fit_idx.iter().map(|&i| fx.y_bin[i] > 0.5).collect()),
            ),
            (
                "t".to_owned(),
                OwnedColumn::I64(fx.fit_idx.iter().map(|&i| fx.t[i] as i64).collect()),
            ),
            (
                "x1".to_owned(),
                OwnedColumn::F64(fx.fit_idx.iter().map(|&i| fx.x1[i]).collect()),
            ),
            (
                "z".to_owned(),
                OwnedColumn::F64(fx.fit_idx.iter().map(|&i| fx.z[i]).collect()),
            ),
        ])
        .unwrap();
        let st_form =
            LogitModel::fit_stage_formula(&fit_rows, &tbl_fit.as_view(), "y ~ t + x1 + z").unwrap();
        // Counterfactual evaluation tables intentionally omit `y` (predictor-only validation).
        let tbl_cf1 = Table::from_columns(vec![
            (
                "t".to_owned(),
                OwnedColumn::Bool(vec![true; fx.cf_idx.len()]),
            ),
            (
                "x1".to_owned(),
                OwnedColumn::F64(fx.cf_idx.iter().map(|&i| fx.x1[i]).collect()),
            ),
            (
                "z".to_owned(),
                OwnedColumn::F64(fx.cf_idx.iter().map(|&i| fx.z[i]).collect()),
            ),
        ])
        .unwrap();
        let tbl_cf0 = Table::from_columns(vec![
            (
                "t".to_owned(),
                OwnedColumn::Bool(vec![false; fx.cf_idx.len()]),
            ),
            (
                "x1".to_owned(),
                OwnedColumn::F64(fx.cf_idx.iter().map(|&i| fx.x1[i]).collect()),
            ),
            (
                "z".to_owned(),
                OwnedColumn::F64(fx.cf_idx.iter().map(|&i| fx.z[i]).collect()),
            ),
        ])
        .unwrap();
        let ate_form =
            mean_generated(&st_form.predict_table(&cf_rows, &tbl_cf1.as_view()).unwrap())
                .unwrap()
                .try_sub(
                    &mean_generated(&st_form.predict_table(&cf_rows, &tbl_cf0.as_view()).unwrap())
                        .unwrap(),
                )
                .unwrap();
        assert_rel_or_abs(
            ate_form.value(),
            cf_ate_rd.value(),
            1e-13,
            1e-13,
            "form ate pt",
        );
        assert_rel_or_abs(
            ate_form.infer(&cr0).unwrap().std_error.unwrap(),
            cf_ate_rd.infer(&cr0).unwrap().std_error.unwrap(),
            1e-13,
            1e-13,
            "form ate CR0",
        );
    }

    #[test]
    fn phase2c_failures_underflow_unstable_rr_and_external_nonlinear_pullback() {
        let fx = Dyadic48::build();
        let sample = Sample::new(&fx.unit_ids, Some(&fx.clusters)).unwrap();
        let other_sample = Sample::new(&fx.unit_ids, Some(&fx.clusters)).unwrap();
        let fit_rows = sample
            .select(
                &fx.fit_idx
                    .iter()
                    .map(|&i| fx.unit_ids[i])
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let x_fit = fx.design(&fx.fit_idx, None, [1.0; 4]);
        let y_fit: Vec<f64> = fx.fit_idx.iter().map(|&i| fx.y_bin[i]).collect();
        let stage = LogitModel::fit_stage(&fit_rows, x_fit.as_ref(), &y_fit, "s1").unwrap();

        // 1. Cross-root, dimension, non-finite, m <= p, predict_table on array stage, missing col
        assert!(matches!(
            stage.predict(
                &other_sample.rows(),
                fx.design(&(0..fx.n).collect::<Vec<_>>(), None, [1.0; 4])
                    .as_ref()
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            stage.predict(&fit_rows, Mat::<f64>::zeros(fit_rows.len(), 3).as_ref()),
            Err(SoError::DimensionMismatch { .. })
        ));
        let mut x_nan = x_fit.clone();
        x_nan[(0, 1)] = f64::NAN;
        assert!(matches!(
            stage.predict(&fit_rows, x_nan.as_ref()),
            Err(SoError::NonFiniteInput { .. })
        ));
        let tiny_rows = sample.select(&fx.unit_ids[..4]).unwrap();
        assert!(matches!(
            LogitModel::fit_stage(
                &tiny_rows,
                Mat::<f64>::identity(4, 4).as_ref(),
                &[0.0, 1.0, 0.0, 1.0],
                "m_le_p",
            ),
            Err(SoError::InsufficientObservations { .. })
        ));
        let tbl_min = Table::from_columns(vec![(
            "t".to_owned(),
            OwnedColumn::F64(vec![0.0; fit_rows.len()]),
        )])
        .unwrap();
        assert!(matches!(
            stage.predict_table(&fit_rows, &tbl_min.as_view()),
            Err(SoError::InvalidInput(_))
        ));

        // 2. Pullback logistic derivative underflow (`|eta_E| >= 800 => v_j == 0.0`):
        //    nonzero adjoint fails loudly with NumericalInstability; exact-zero adjoint succeeds.
        let mut x_huge = x_fit.clone();
        x_huge[(0, 2)] = 1000.0; // eta_0 > 1400 -> v_0 == 0.0 in f64
        let p_huge = stage.predict(&fit_rows, x_huge.as_ref()).unwrap();
        let mut adj_nz = vec![0.0; fit_rows.len()];
        adj_nz[0] = 1.0;
        assert!(matches!(
            p_huge.pullback(&adj_nz),
            Err(SoError::NumericalInstability(_))
        ));
        let mut adj_other = vec![0.0; fit_rows.len()];
        adj_other[1] = 1.0;
        assert!(p_huge.pullback(&adj_other).is_ok());

        // 3. `UnstableDenominator` precedence on shifted risk ratio under HC0 and CR0 (and `r - r`).
        let cf_rows = sample
            .select(
                &fx.cf_idx
                    .iter()
                    .map(|&i| fx.unit_ids[i])
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mu1 = mean_generated(
            &stage
                .predict(
                    &cf_rows,
                    fx.design(&fx.cf_idx, Some(1.0), [1.0; 4]).as_ref(),
                )
                .unwrap(),
        )
        .unwrap();
        let mu0 = mean_generated(
            &stage
                .predict(
                    &cf_rows,
                    fx.design(&fx.cf_idx, Some(0.0), [1.0; 4]).as_ref(),
                )
                .unwrap(),
        )
        .unwrap();
        let denom_near_zero = mu0.try_sub_const(mu0.value() - 0.01).unwrap();
        let rr_unstable = mu1.try_div(&denom_near_zero).unwrap();
        let cancel = rr_unstable.try_sub(&rr_unstable).unwrap();
        for vcov in [InferenceVcov::Hc0, InferenceVcov::Cr0] {
            let out = cancel.infer(&InferenceRequest::new(vcov)).unwrap();
            assert_eq!(out.status, InferenceStatus::UnstableDenominator);
            assert!(out.std_error.is_none());
            assert_eq!(out.denominator_checks.len(), 1);
            assert!(!out.denominator_checks[0].stable);
        }

        // 4. External custom nonlinear `UpstreamPullback` provider (exponential-link Poisson mean
        //    p_j = exp(x_j^T theta_hat) solving sum_{i in F} x_i (y_i - exp(x_i^T theta)) = 0)
        //    feeds BOTH `mean_generated` and `OlsModel::estimate_columns` with zero core edits!
        struct ExpLinkPullback {
            fit_rows: Rows,
            stage_id: StageIdentity,
            qr_wx: ColPivQrSolver,
            pearson_resid: Vec<f64>,
            x_eval: Mat<f64>,
            preds: Vec<f64>,
        }
        impl UpstreamPullback for ExpLinkPullback {
            fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
                let p = self.x_eval.ncols();
                let mut g = vec![0.0_f64; p];
                for (j, (&aj, &pj)) in adjoint.iter().zip(self.preds.iter()).enumerate() {
                    let av = aj * pj; // d/deta exp(eta) = exp(eta) = p_j
                    for (l, gl) in g.iter_mut().enumerate() {
                        *gl += av * self.x_eval[(j, l)];
                    }
                }
                let q_tilde = self.qr_wx.solve_x_xtx_inv_contrast(&g)?;
                let signed: Vec<f64> = q_tilde
                    .iter()
                    .zip(self.pearson_resid.iter())
                    .map(|(&q, &r)| q * r)
                    .collect();
                Estimate::from_upstream_pullback(
                    &self.fit_rows,
                    &self.stage_id,
                    &signed,
                    "ext:poisson_exp",
                )
            }
        }

        let fit_poisson = |x: &Mat<f64>, y: &[f64], w: &[f64]| -> Vec<f64> {
            let m = x.nrows();
            let p = x.ncols();
            let mut th = vec![0.0_f64; p];
            for _ in 0..40 {
                let mut grad = vec![0.0_f64; p];
                let mut hess = Mat::<f64>::zeros(p, p);
                for i in 0..m {
                    let eta: f64 = (0..p).map(|j| x[(i, j)] * th[j]).sum();
                    let mu = eta.exp();
                    let res = y[i] - mu;
                    for j in 0..p {
                        grad[j] += w[i] * x[(i, j)] * res;
                        for k in 0..p {
                            hess[(j, k)] += w[i] * mu * x[(i, j)] * x[(i, k)];
                        }
                    }
                }
                if grad.iter().fold(0.0_f64, |a, &v| a.max(v.abs())) < 1e-13 {
                    break;
                }
                let d = LuSolver::factor(hess.as_ref())
                    .unwrap()
                    .solve(Col::from_fn(p, |j| grad[j]).as_ref())
                    .unwrap();
                for j in 0..p {
                    th[j] += d[j];
                }
            }
            th
        };

        let y_cnt: Vec<f64> = fx
            .fit_idx
            .iter()
            .map(|&i| 1.0 + 2.0 * fx.y_bin[i])
            .collect();
        let w_ones = vec![1.0; fx.fit_idx.len()];
        let theta_hat = fit_poisson(&x_fit, &y_cnt, &w_ones);
        let wx_p = Mat::from_fn(fx.fit_idx.len(), 4, |i, j| {
            let eta: f64 = (0..4).map(|k| x_fit[(i, k)] * theta_hat[k]).sum();
            (0.5 * eta).exp() * x_fit[(i, j)]
        });
        let qr_p = ColPivQrSolver::factor(wx_p.as_ref(), None).unwrap();
        let pearson_p: Vec<f64> = (0..fx.fit_idx.len())
            .map(|i| {
                let eta: f64 = (0..4).map(|k| x_fit[(i, k)] * theta_hat[k]).sum();
                (y_cnt[i] - eta.exp()) / (0.5 * eta).exp()
            })
            .collect();
        let ext_stage_id = StageIdentity::new();

        let ols_rows = sample
            .select(
                &fx.ols_idx
                    .iter()
                    .map(|&i| fx.unit_ids[i])
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let x_ols = fx.design(&fx.ols_idx, None, [1.0; 4]);
        let preds_ext: Vec<f64> = (0..fx.ols_idx.len())
            .map(|r| {
                (0..4)
                    .map(|c| x_ols[(r, c)] * theta_hat[c])
                    .sum::<f64>()
                    .exp()
            })
            .collect();
        let ext_col = GeneratedColumn::new(
            ols_rows.clone(),
            preds_ext.clone(),
            "ext_exp",
            Arc::new(ExpLinkPullback {
                fit_rows: fit_rows.clone(),
                stage_id: ext_stage_id,
                qr_wx: qr_p,
                pearson_resid: pearson_p,
                x_eval: x_ols.clone(),
                preds: preds_ext,
            }),
        )
        .unwrap();

        let ext_mean = mean_generated(&ext_col).unwrap();
        let ones_ols = vec![1.0; fx.ols_idx.len()];
        let z_ols: Vec<f64> = fx.ols_idx.iter().map(|&i| fx.z[i]).collect();
        let y2_ols: Vec<f64> = fx.ols_idx.iter().map(|&i| fx.y2[i]).collect();
        let ext_ols = OlsModel::estimate_columns(
            &ols_rows,
            &[
                DesignColumn::Fixed(&ones_ols),
                DesignColumn::Generated(&ext_col),
                DesignColumn::Fixed(&z_ols),
            ],
            &y2_ols,
            1,
            "ext_ols",
        )
        .unwrap();
        let ext_ratio = ext_ols.try_div(&ext_mean).unwrap();
        assert_eq!(ext_ratio.leaves().len(), 3); // deduplicated external stage + ext_ols + ext_mean

        // Verify external nonlinear pullback HC0 SE against weighted central finite differences!
        let eval_ext_ratio = |w: &[f64]| -> f64 {
            let wf: Vec<f64> = fx.fit_idx.iter().map(|&u| w[u]).collect();
            let th = fit_poisson(&x_fit, &y_cnt, &wf);
            let p_e: Vec<f64> = (0..fx.ols_idx.len())
                .map(|r| (0..4).map(|c| x_ols[(r, c)] * th[c]).sum::<f64>().exp())
                .collect();
            let w_o: Vec<f64> = fx.ols_idx.iter().map(|&u| w[u]).collect();
            let m_num: f64 = p_e.iter().zip(w_o.iter()).map(|(&p, &wi)| wi * p).sum();
            let m_den: f64 = w_o.iter().sum();
            let mean_v = m_num / m_den;
            let w_mat = Mat::from_fn(fx.ols_idx.len(), 3, |r, c| match c {
                0 => 1.0,
                1 => p_e[r],
                _ => fx.z[fx.ols_idx[r]],
            });
            let g1 = WlsModel::fit(w_mat.as_ref(), &y2_ols, &w_o, None)
                .unwrap()
                .coefficients[1];
            g1 / mean_v
        };
        let h = 1e-5_f64;
        let mut fd_sq = 0.0_f64;
        let mut wp = vec![1.0_f64; fx.n];
        let mut wm = vec![1.0_f64; fx.n];
        for i in 0..fx.n {
            wp[i] = 1.0 + h;
            wm[i] = 1.0 - h;
            let d = (eval_ext_ratio(&wp) - eval_ext_ratio(&wm)) / (2.0 * h);
            fd_sq += d * d;
            wp[i] = 1.0;
            wm[i] = 1.0;
        }
        let ext_se_so = ext_ratio
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        assert_rel_or_abs(
            ext_se_so,
            fd_sq.sqrt(),
            1e-7,
            1e-9,
            "external exp-link ratio HC0 SE",
        );
    }

    /// 16-digit exact population (ATE*, RR*) for the Gaussian-copula clustered Bernoulli Logit DGP
    /// via 64-node Gauss-Hermite quadrature.
    fn exact_2c_population_ate_rr() -> (f64, f64) {
        let (nodes, weights) = gauss_hermite_nodes_weights(64);
        let sigma_s = (1.1_f64 * 1.1 + 0.8 * 0.8 - 1.1 * 0.8).sqrt(); // sqrt(0.97)
        let inv_sqrt_pi = 1.0 / PI.sqrt();
        let mut mu0 = 0.0_f64;
        let mut mu1 = 0.0_f64;
        for (&node, &w) in nodes.iter().zip(weights.iter()) {
            let prob = w * inv_sqrt_pi;
            let z_std = std::f64::consts::SQRT_2 * node;
            mu0 += prob * expit(-0.5 + sigma_s * z_std);
            mu1 += prob * expit(0.7 + sigma_s * z_std);
        }
        let ate = mu1 - mu0;
        let rr = mu1 / mu0;
        assert!(
            (ate - 0.244_241_535_788_858_2).abs() < 1e-13
                && (rr - 1.614_411_398_314_254_7).abs() < 1e-13,
            "Gauss-Hermite(64) population truth mismatch: mu0={mu0:.16}, mu1={mu1:.16}, ate={ate:.16}, rr={rr:.16}"
        );
        (ate, rr)
    }

    #[derive(Clone, Copy)]
    struct CoverageRow {
        name: &'static str,
        cr0: f64,
        cr0_cond: f64,
        unstable_cr0: usize,
        hc0: f64,
        frozen_cr0: f64,
    }

    fn run_mc_coverage_regime(g_clusters: usize, n_rep: usize) -> (usize, [CoverageRow; 5]) {
        const M_PER_CLUSTER: usize = 16;
        const N_WORKERS: usize = 4;
        const NAMES: [&str; 5] = ["2A_q", "2B_lift", "2C_ate", "2C_rr", "2C_gp"];

        let (ate_true, rr_true) = exact_2c_population_ate_rr();
        let truths = [0.25_f64, 0.08_f64, ate_true, rr_true, 2.0_f64];

        let n = g_clusters * M_PER_CLUSTER;
        let unit_ids: Vec<i64> = (0..n as i64).collect();
        let clusters: Vec<i64> = (0..n).map(|i| (i / M_PER_CLUSTER) as i64).collect();
        let sample = Sample::new(&unit_ids, Some(&clusters)).unwrap();

        let mut f_idx = Vec::new();
        let mut e_idx = Vec::new();
        let mut a_idx = Vec::new();
        let mut b_idx = Vec::new();
        let mut m_idx = Vec::new();
        let mut oos_shift = vec![0.0_f64; n];
        let mut gamma_2b_row = vec![0.40_f64; n];

        for i in 0..n {
            let c = i / M_PER_CLUSTER;
            let k = i % M_PER_CLUSTER;
            let reg1 = (c % 2) == 1;
            let in_f = (!reg1 && k < 14) || (reg1 && k < 6);
            let in_e = (!reg1 && k >= 12) || (reg1 && k >= 4);
            let in_a = (!reg1 && k < 12) || (reg1 && k < 4);
            let in_b = (!reg1 && (10..14).contains(&k)) || (reg1 && k >= 4);
            let in_m = k < 8;
            if in_f {
                f_idx.push(i);
            } else {
                oos_shift[i] = 1.0 / 3.0;
            }
            if in_e {
                e_idx.push(i);
            }
            if in_a {
                a_idx.push(i);
            } else {
                gamma_2b_row[i] = 0.40 + (0.20 * 16.0 / 14.0);
            }
            if in_b {
                b_idx.push(i);
            }
            if in_m {
                m_idx.push(i);
            }
        }
        b_idx.reverse();

        let sel = |idx: &[usize]| {
            let ids: Vec<i64> = idx.iter().map(|&i| unit_ids[i]).collect();
            sample.select(&ids).unwrap()
        };
        let f_rows = sel(&f_idx);
        let e_rows = sel(&e_idx);
        let a_rows = sel(&a_idx);
        let b_rows = sel(&b_idx);
        let m_rows = sel(&m_idx);
        let ones_a = vec![1.0_f64; a_idx.len()];
        let ones_b = vec![1.0_f64; b_idx.len()];

        let hc0_req = InferenceRequest::new(InferenceVcov::Hc0);
        let cr0_req = InferenceRequest::new(InferenceVcov::Cr0);
        let s05 = 0.5_f64.sqrt();
        let s65 = 0.65_f64.sqrt();
        let s35 = 0.35_f64.sqrt();

        let base_rng = SoRng::seed(2026_1216 + (g_clusters as u64) * 1009);

        #[derive(Default)]
        struct McWorkerTally {
            cov_cr0: [usize; 5],
            unstable_cr0: [usize; 5],
            cov_hc0: [usize; 5],
            cov_frz: [usize; 5],
            valid_2c: usize,
        }

        // Deterministic per-replication split streams executed across at most 4 workers
        // (order-independent, bit-reproducible regardless of thread scheduling).
        let partials: Vec<McWorkerTally> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(N_WORKERS);
            for worker in 0..N_WORKERS {
                let start = (worker * n_rep) / N_WORKERS;
                let end = ((worker + 1) * n_rep) / N_WORKERS;
                let base_rng_ref = &base_rng;
                let f_idx_ref = &f_idx;
                let e_idx_ref = &e_idx;
                let a_idx_ref = &a_idx;
                let b_idx_ref = &b_idx;
                let m_idx_ref = &m_idx;
                let f_rows_ref = &f_rows;
                let e_rows_ref = &e_rows;
                let a_rows_ref = &a_rows;
                let b_rows_ref = &b_rows;
                let m_rows_ref = &m_rows;
                let ones_a_ref = &ones_a;
                let ones_b_ref = &ones_b;
                let oos_shift_ref = &oos_shift;
                let gamma_2b_ref = &gamma_2b_row;

                handles.push(scope.spawn(move || {
                    let mut cov_cr0 = [0usize; 5];
                    let mut unstable_cr0 = [0usize; 5];
                    let mut cov_hc0 = [0usize; 5];
                    let mut cov_frz = [0usize; 5];
                    let mut valid_2c = 0usize;

                    let eval_cover =
                        |est: &Estimate, req: &InferenceRequest, truth: f64| -> (bool, bool) {
                            let out = est.infer(req).unwrap();
                            if out.status == InferenceStatus::UnstableDenominator {
                                return (false, true);
                            }
                            let Some(ci) = out.conf_int else {
                                return (false, false);
                            };
                            (truth >= ci.lower && truth <= ci.upper, false)
                        };

                    for rep in start..end {
                        let mut rng = base_rng_ref.split_stream(rep as u64);
                        let uc_x: Vec<f64> =
                            (0..g_clusters).map(|_| rng.standard_normal()).collect();
                        let uc_x2: Vec<f64> =
                            (0..g_clusters).map(|_| rng.standard_normal()).collect();
                        let uc_t: Vec<f64> =
                            (0..g_clusters).map(|_| rng.standard_normal()).collect();
                        let uc_d: Vec<f64> =
                            (0..g_clusters).map(|_| rng.standard_normal()).collect();
                        let uc_y0: Vec<f64> =
                            (0..g_clusters).map(|_| rng.standard_normal()).collect();
                        let uc_y1: Vec<f64> =
                            (0..g_clusters).map(|_| rng.standard_normal()).collect();

                        let mut x1 = Vec::with_capacity(n);
                        let mut z = Vec::with_capacity(n);
                        let mut x2 = Vec::with_capacity(n);
                        let mut t_bin = Vec::with_capacity(n);
                        let mut y_2a = Vec::with_capacity(n);
                        let mut d_2b = Vec::with_capacity(n);
                        let mut y_2b = Vec::with_capacity(n);
                        let mut y_bin = Vec::with_capacity(n);
                        let mut y2_2c = Vec::with_capacity(n);

                        for i in 0..n {
                            let c = i / M_PER_CLUSTER;
                            let x1_i = s05 * uc_x[c] + s05 * rng.standard_normal();
                            let z_i = s05 * uc_x[c] + s05 * rng.standard_normal();
                            let x2_i = s05 * uc_x2[c] + s05 * rng.standard_normal();
                            let vt_i = s05 * uc_t[c] + s05 * rng.standard_normal();
                            let t_i = if 0.6 * x1_i + 0.8 * vt_i > 0.0 {
                                1.0
                            } else {
                                0.0
                            };

                            let eps_2a = 0.75 * uc_y0[c]
                                + 0.35 * uc_y1[c] * x1_i
                                + 0.55 * rng.standard_normal();
                            y_2a.push(2.0 + 1.5 * t_i - 0.8 * x1_i + oos_shift_ref[i] + eps_2a);

                            let d_i = 2.5 + 1.2 * x1_i - 0.9 * x2_i
                                + 1.5 * uc_d[c]
                                + rng.standard_normal();
                            let eps_2b = 0.35 * uc_y0[c]
                                + 0.20 * uc_y1[c] * z_i
                                + 0.35 * rng.standard_normal();
                            d_2b.push(d_i);
                            y_2b.push(1.0 + gamma_2b_ref[i] * d_i + 0.3 * z_i + eps_2b);

                            let p_star = expit(-0.5 + 1.2 * t_i + 1.1 * x1_i - 0.8 * z_i);
                            let xi_cop = s65 * uc_y0[c] + s35 * rng.standard_normal();
                            let yb_i = if norm_cdf(xi_cop) < p_star { 1.0 } else { 0.0 };
                            y_bin.push(yb_i);
                            y2_2c.push(
                                1.0 + 2.0 * yb_i - 0.4 * z_i
                                    + 0.65 * uc_y0[c]
                                    + 0.55 * rng.standard_normal(),
                            );

                            x1.push(x1_i);
                            z.push(z_i);
                            x2.push(x2_i);
                            t_bin.push(t_i);
                        }

                        // ---- 2A: Subsample residual mean ----
                        let x2a_f = Mat::from_fn(f_idx_ref.len(), 3, |r, col| match col {
                            0 => 1.0,
                            1 => t_bin[f_idx_ref[r]],
                            _ => x1[f_idx_ref[r]],
                        });
                        let y2a_f: Vec<f64> = f_idx_ref.iter().map(|&i| y_2a[i]).collect();
                        let st_2a =
                            OlsModel::fit_stage(f_rows_ref, x2a_f.as_ref(), &y2a_f, "s2a").unwrap();
                        let x2a_e = Mat::from_fn(e_idx_ref.len(), 3, |r, col| match col {
                            0 => 1.0,
                            1 => t_bin[e_idx_ref[r]],
                            _ => x1[e_idx_ref[r]],
                        });
                        let y2a_e: Vec<f64> = e_idx_ref.iter().map(|&i| y_2a[i]).collect();
                        let p2a_e = st_2a.predict(e_rows_ref, x2a_e.as_ref()).unwrap();
                        let q_2a = residual_mean_estimate(&p2a_e, &y2a_e).unwrap();
                        let res_frz: Vec<f64> = y2a_e
                            .iter()
                            .zip(p2a_e.values().iter())
                            .map(|(&yi, &pi)| yi - pi)
                            .collect();
                        let q_2a_frz = mean_estimate(e_rows_ref, &res_frz).unwrap();
                        let (c0, u0) = eval_cover(&q_2a, &cr0_req, truths[0]);
                        cov_cr0[0] += usize::from(c0);
                        unstable_cr0[0] += usize::from(u0);
                        cov_hc0[0] += usize::from(eval_cover(&q_2a, &hc0_req, truths[0]).0);
                        cov_frz[0] += usize::from(eval_cover(&q_2a_frz, &cr0_req, truths[0]).0);

                        // ---- 2B: 3-branch generated-regressor lift ----
                        let build_x2b = |idx: &[usize]| {
                            Mat::from_fn(idx.len(), 3, |r, col| match col {
                                0 => 1.0,
                                1 => x1[idx[r]],
                                _ => x2[idx[r]],
                            })
                        };
                        let d2b_f: Vec<f64> = f_idx_ref.iter().map(|&i| d_2b[i]).collect();
                        let st_2b = OlsModel::fit_stage(
                            f_rows_ref,
                            build_x2b(f_idx_ref).as_ref(),
                            &d2b_f,
                            "s2b",
                        )
                        .unwrap();
                        let p2b_a = st_2b
                            .predict(a_rows_ref, build_x2b(a_idx_ref).as_ref())
                            .unwrap();
                        let p2b_b = st_2b
                            .predict(b_rows_ref, build_x2b(b_idx_ref).as_ref())
                            .unwrap();
                        let p2b_m = st_2b
                            .predict(m_rows_ref, build_x2b(m_idx_ref).as_ref())
                            .unwrap();
                        let z_a: Vec<f64> = a_idx_ref.iter().map(|&i| z[i]).collect();
                        let y2b_a: Vec<f64> = a_idx_ref.iter().map(|&i| y_2b[i]).collect();
                        let z_b: Vec<f64> = b_idx_ref.iter().map(|&i| z[i]).collect();
                        let y2b_b: Vec<f64> = b_idx_ref.iter().map(|&i| y_2b[i]).collect();

                        let est_a = OlsModel::estimate_columns(
                            a_rows_ref,
                            &[
                                DesignColumn::Fixed(ones_a_ref),
                                DesignColumn::Generated(&p2b_a),
                                DesignColumn::Fixed(&z_a),
                            ],
                            &y2b_a,
                            1,
                            "a",
                        )
                        .unwrap();
                        let est_b = OlsModel::estimate_columns(
                            b_rows_ref,
                            &[
                                DesignColumn::Fixed(ones_b_ref),
                                DesignColumn::Generated(&p2b_b),
                                DesignColumn::Fixed(&z_b),
                            ],
                            &y2b_b,
                            1,
                            "b",
                        )
                        .unwrap();
                        let est_m = mean_generated(&p2b_m).unwrap();
                        let lift = est_b.try_sub(&est_a).unwrap().try_div(&est_m).unwrap();

                        let frz_a = OlsModel::estimate_columns(
                            a_rows_ref,
                            &[
                                DesignColumn::Fixed(ones_a_ref),
                                DesignColumn::Fixed(p2b_a.values()),
                                DesignColumn::Fixed(&z_a),
                            ],
                            &y2b_a,
                            1,
                            "fa",
                        )
                        .unwrap();
                        let frz_b = OlsModel::estimate_columns(
                            b_rows_ref,
                            &[
                                DesignColumn::Fixed(ones_b_ref),
                                DesignColumn::Fixed(p2b_b.values()),
                                DesignColumn::Fixed(&z_b),
                            ],
                            &y2b_b,
                            1,
                            "fb",
                        )
                        .unwrap();
                        let frz_m = mean_estimate(m_rows_ref, p2b_m.values()).unwrap();
                        let lift_frz = frz_b.try_sub(&frz_a).unwrap().try_div(&frz_m).unwrap();
                        let (c1, u1) = eval_cover(&lift, &cr0_req, truths[1]);
                        cov_cr0[1] += usize::from(c1);
                        unstable_cr0[1] += usize::from(u1);
                        cov_hc0[1] += usize::from(eval_cover(&lift, &hc0_req, truths[1]).0);
                        cov_frz[1] += usize::from(eval_cover(&lift_frz, &cr0_req, truths[1]).0);

                        // ---- 2C: Clustered Bernoulli Logit ATE, RR & Logit->OLS ----
                        let build_x2c = |idx: &[usize], t_ov: Option<f64>| {
                            Mat::from_fn(idx.len(), 4, |r, col| match col {
                                0 => 1.0,
                                1 => t_ov.unwrap_or(t_bin[idx[r]]),
                                2 => x1[idx[r]],
                                _ => z[idx[r]],
                            })
                        };
                        let yb_f: Vec<f64> = f_idx_ref.iter().map(|&i| y_bin[i]).collect();
                        let Ok(st_2c) = LogitModel::fit_stage(
                            f_rows_ref,
                            build_x2c(f_idx_ref, None).as_ref(),
                            &yb_f,
                            "s2c",
                        ) else {
                            continue;
                        };
                        valid_2c += 1;

                        let p1 = st_2c
                            .predict(e_rows_ref, build_x2c(e_idx_ref, Some(1.0)).as_ref())
                            .unwrap();
                        let p0 = st_2c
                            .predict(e_rows_ref, build_x2c(e_idx_ref, Some(0.0)).as_ref())
                            .unwrap();
                        let mu1 = mean_generated(&p1).unwrap();
                        let mu0 = mean_generated(&p0).unwrap();
                        let ate = mu1.try_sub(&mu0).unwrap();
                        let rr = mu1.try_div(&mu0).unwrap();

                        let f_mu1 = mean_estimate(e_rows_ref, p1.values()).unwrap();
                        let f_mu0 = mean_estimate(e_rows_ref, p0.values()).unwrap();
                        let ate_frz = f_mu1.try_sub(&f_mu0).unwrap();
                        let rr_frz = f_mu1.try_div(&f_mu0).unwrap();

                        let (c2, u2) = eval_cover(&ate, &cr0_req, truths[2]);
                        cov_cr0[2] += usize::from(c2);
                        unstable_cr0[2] += usize::from(u2);
                        cov_hc0[2] += usize::from(eval_cover(&ate, &hc0_req, truths[2]).0);
                        cov_frz[2] += usize::from(eval_cover(&ate_frz, &cr0_req, truths[2]).0);

                        let (c3, u3) = eval_cover(&rr, &cr0_req, truths[3]);
                        cov_cr0[3] += usize::from(c3);
                        unstable_cr0[3] += usize::from(u3);
                        cov_hc0[3] += usize::from(eval_cover(&rr, &hc0_req, truths[3]).0);
                        cov_frz[3] += usize::from(eval_cover(&rr_frz, &cr0_req, truths[3]).0);

                        let p_b = st_2c
                            .predict(b_rows_ref, build_x2c(b_idx_ref, None).as_ref())
                            .unwrap();
                        let y2c_b: Vec<f64> = b_idx_ref.iter().map(|&i| y2_2c[i]).collect();
                        let gp = OlsModel::estimate_columns(
                            b_rows_ref,
                            &[
                                DesignColumn::Fixed(ones_b_ref),
                                DesignColumn::Generated(&p_b),
                                DesignColumn::Fixed(&z_b),
                            ],
                            &y2c_b,
                            1,
                            "gp",
                        )
                        .unwrap();
                        let gp_frz = OlsModel::estimate_columns(
                            b_rows_ref,
                            &[
                                DesignColumn::Fixed(ones_b_ref),
                                DesignColumn::Fixed(p_b.values()),
                                DesignColumn::Fixed(&z_b),
                            ],
                            &y2c_b,
                            1,
                            "gp_frz",
                        )
                        .unwrap();
                        let (c4, u4) = eval_cover(&gp, &cr0_req, truths[4]);
                        cov_cr0[4] += usize::from(c4);
                        unstable_cr0[4] += usize::from(u4);
                        cov_hc0[4] += usize::from(eval_cover(&gp, &hc0_req, truths[4]).0);
                        cov_frz[4] += usize::from(eval_cover(&gp_frz, &cr0_req, truths[4]).0);
                    }
                    McWorkerTally {
                        cov_cr0,
                        unstable_cr0,
                        cov_hc0,
                        cov_frz,
                        valid_2c,
                    }
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut cov_cr0 = [0usize; 5];
        let mut unstable_cr0 = [0usize; 5];
        let mut cov_hc0 = [0usize; 5];
        let mut cov_frz = [0usize; 5];
        let mut valid_2c = 0usize;
        for tally in partials {
            for k in 0..5 {
                cov_cr0[k] += tally.cov_cr0[k];
                unstable_cr0[k] += tally.unstable_cr0[k];
                cov_hc0[k] += tally.cov_hc0[k];
                cov_frz[k] += tally.cov_frz[k];
            }
            valid_2c += tally.valid_2c;
        }

        let rows = std::array::from_fn(|k| {
            let denom = if k >= 2 { valid_2c } else { n_rep };
            let ok_denom = denom.saturating_sub(unstable_cr0[k]).max(1);
            CoverageRow {
                name: NAMES[k],
                cr0: (cov_cr0[k] as f64) / (denom as f64),
                cr0_cond: (cov_cr0[k] as f64) / (ok_denom as f64),
                unstable_cr0: unstable_cr0[k],
                hc0: (cov_hc0[k] as f64) / (denom as f64),
                frozen_cr0: (cov_frz[k] as f64) / (denom as f64),
            }
        });
        (valid_2c, rows)
    }

    #[test]
    fn phase2c_monte_carlo_cr0_coverage_ci() {
        let n_rep = 250usize;
        let (valid_12, rows_12) = run_mc_coverage_regime(12, n_rep);
        let (valid_60, rows_60) = run_mc_coverage_regime(60, n_rep);
        assert!(
            valid_12 >= 245,
            "too few valid G=12 fits: {valid_12}/{n_rep}"
        );
        assert_eq!(valid_60, n_rep, "all G=60 fits must converge");

        for row in &rows_12 {
            assert!(
                (0.820..=0.945).contains(&row.cr0),
                "G=12 {} CR0 coverage {:.4} outside [0.820, 0.945]",
                row.name,
                row.cr0
            );
        }
        for row in &rows_60 {
            assert!(
                (0.900..=0.980).contains(&row.cr0),
                "G=60 {} CR0 coverage {:.4} outside [0.900, 0.980]",
                row.name,
                row.cr0
            );
            assert!(
                row.cr0 - row.hc0 >= 0.05,
                "G=60 {} CR0 ({:.4}) must exceed naive HC0 ({:.4}) by >= 0.05",
                row.name,
                row.cr0,
                row.hc0
            );
        }
        let mean_12: f64 = rows_12.iter().map(|r| r.cr0).sum::<f64>() / 5.0;
        let mean_60: f64 = rows_60.iter().map(|r| r.cr0).sum::<f64>() / 5.0;
        assert!(
            mean_60 > mean_12,
            "expected monotonic CR0 coverage improvement: mean_60={mean_60:.4} <= mean_12={mean_12:.4}"
        );
        assert!(
            rows_60[2].frozen_cr0 <= 0.20,
            "G=60 2C_ate frozen-S1 CR0 ({:.4}) must collapse <= 0.20",
            rows_60[2].frozen_cr0
        );
    }

    #[test]
    #[ignore = "extended R=2000 Monte Carlo CR0 coverage verification; run in --release -- --ignored --nocapture"]
    #[allow(
        clippy::print_stdout,
        reason = "ignored extended Monte Carlo harness reports full coverage table to stdout"
    )]
    fn phase2c_monte_carlo_cr0_coverage_extended_2000() {
        let n_rep = 2000usize;
        let regimes = [
            (12usize, 0.840_f64, 0.930_f64),
            (30, 0.900, 0.955),
            (60, 0.925, 0.965),
        ];
        let mut results = Vec::with_capacity(3);
        for &(g, lo, hi) in &regimes {
            let t0 = std::time::Instant::now();
            let (valid, rows) = run_mc_coverage_regime(g, n_rep);
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "\nG={g} (N={}, valid_2c={valid}/{n_rep}, wall={dt:.2}s):",
                g * 16
            );
            println!(
                "  {:<10} {:>12} {:>12} {:>10} {:>14} {:>16}",
                "Target",
                "CR0 95% Cov",
                "CR0 CondOk",
                "UnstDenom",
                "Naive HC0 Cov",
                "Frozen-S1 CR0"
            );
            for row in &rows {
                println!(
                    "  {:<10} {:>12.4} {:>12.4} {:>10} {:>14.4} {:>16.4}",
                    row.name, row.cr0, row.cr0_cond, row.unstable_cr0, row.hc0, row.frozen_cr0
                );
            }
            results.push((g, lo, hi, valid, rows));
        }
        for (g, lo, hi, _valid, rows) in results {
            for row in &rows {
                assert!(
                    (lo..=hi).contains(&row.cr0),
                    "G={g} {} CR0 {:.4} outside [{lo:.3}, {hi:.3}]",
                    row.name,
                    row.cr0
                );
                if g == 60 {
                    assert_eq!(
                        row.unstable_cr0, 0,
                        "G=60 {} should have zero UnstableDenominator rejections",
                        row.name
                    );
                    assert!(
                        row.hc0 <= 0.885,
                        "G=60 {} naive HC0 {:.4} must under-cover <= 0.885",
                        row.name,
                        row.hc0
                    );
                }
            }
            if g == 60 {
                assert!(
                    rows[2].frozen_cr0 <= 0.15,
                    "G=60 2C_ate frozen-S1 CR0 {:.4} > 0.15",
                    rows[2].frozen_cr0
                );
                assert!(
                    rows[3].frozen_cr0 <= 0.25,
                    "G=60 2C_rr frozen-S1 CR0 {:.4} > 0.25",
                    rows[3].frozen_cr0
                );
                assert!(
                    rows[4].frozen_cr0 <= 0.90,
                    "G=60 2C_gp frozen-S1 CR0 {:.4} > 0.90",
                    rows[4].frozen_cr0
                );
            }
        }
    }
}
