//! Phase 2 multi-stage first-order inference integration tests (2A and 2B) via the public
//! `statoxide` umbrella crate (`statoxide::infer`, `statoxide::stats`, `statoxide::reg`).

#![allow(
    clippy::unwrap_used,
    reason = "integration tests unwrap validated deterministic fixtures and assert exact tolerances"
)]

#[cfg(all(
    feature = "infer",
    feature = "stats",
    feature = "reg",
    feature = "linalg"
))]
mod phase2a {
    use std::sync::Arc;

    use statoxide::core::{OwnedColumn, SoError, SoResult, Table};
    use statoxide::infer::{
        Estimate, GeneratedColumn, InferenceRequest, InferenceStatus, InferenceVcov, Rows, Sample,
        StageIdentity, UpstreamPullback,
    };
    use statoxide::linalg::Mat;
    use statoxide::reg::OlsModel;
    use statoxide::stats::{mean_estimate, residual_mean_estimate, residual_mean_table};

    const IDS: [i64; 8] = [41, 9, 70, 18, 23, 88, 4, 55];
    const SITE: [i64; 8] = [8, 8, 2, 2, 7, 7, 3, 3];
    const T: [f64; 8] = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    const Y: [f64; 8] = [4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0];

    fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
        assert!(
            (actual - expected).abs() <= tol,
            "{label}: expected={expected:.15}, actual={actual:.15}, diff={:.3e} > {tol:.1e}",
            (actual - expected).abs()
        );
    }

    /// Verify every root-ordered signed contribution component `c[i]` via public HC0 difference
    /// against an exact reference vector (||c - expected||_2 <= tol implies max_i |c_i - expected_i| <= tol)
    /// plus per-unit polarization check.
    fn assert_components_match(
        all_rows: &Rows,
        est: &Estimate,
        expected: &[f64],
        tol: f64,
        label: &str,
    ) {
        let ref_est =
            Estimate::from_contributions(all_rows, est.value(), expected, "ref_exact").unwrap();
        let diff = est.try_sub(&ref_est).unwrap();
        let diff_hc0 = diff
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap();
        let l2_err = diff_hc0.std_error.unwrap();
        assert!(
            l2_err <= tol,
            "{label}: L2 component error {l2_err:.3e} > {tol:.1e}"
        );

        // Also check each individual root component via symmetric polarization on `diff`.
        let n = expected.len();
        let mut basis = vec![0.0_f64; n];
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
            let comp_err = 0.25 * (v_plus - v_minus);
            assert!(
                comp_err.abs() <= tol,
                "{label}[{i}]: component error {comp_err:.3e} > {tol:.1e}"
            );
        }
    }

    #[test]
    fn phase2a_eight_row_table_all_three_rows_exact_and_no_threshold() {
        let sample = Sample::new(&IDS, Some(&SITE)).unwrap();
        let all_rows = sample.rows();
        let x_full = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { T[i] });
        let full_tbl = Table::from_columns([
            ("id", OwnedColumn::I64(IDS.to_vec())),
            ("t", OwnedColumn::F64(T.to_vec())),
            ("y", OwnedColumn::F64(Y.to_vec())),
        ])
        .unwrap();
        all_rows
            .verify_table_ids(&full_tbl.as_view(), "id")
            .unwrap();

        let stage_arr = OlsModel::fit_stage(&all_rows, x_full.as_ref(), &Y, "stage1:arr").unwrap();
        let stage_form =
            OlsModel::fit_stage_formula(&all_rows, &full_tbl.as_view(), "y ~ t").unwrap();

        // Row 1: same units, same weights -> q = 0, all 8 c = 0, HC0 = 0, CR0 = 0, Degenerate.
        let pred_full_arr = stage_arr.predict(&all_rows, x_full.as_ref()).unwrap();
        let pred_full_form = stage_form
            .predict_table(&all_rows, &full_tbl.as_view())
            .unwrap();
        let q_full_arr = residual_mean_estimate(&pred_full_arr, &Y).unwrap();
        let q_full_form = residual_mean_table(&pred_full_form, &full_tbl.as_view(), "y").unwrap();

        for (tag, q_full) in [("array", &q_full_arr), ("formula", &q_full_form)] {
            assert_close(q_full.value(), 0.0, 1e-12, &format!("{tag} full q"));
            assert_components_match(
                &all_rows,
                q_full,
                &[0.0; 8],
                1e-12,
                &format!("{tag} full c"),
            );
            assert_eq!(q_full.support_len(), 8);
            assert_eq!(q_full.leaves().len(), 2);

            for vcov in [InferenceVcov::Hc0, InferenceVcov::Cr0] {
                let inf = q_full.infer(&InferenceRequest::new(vcov)).unwrap();
                assert_eq!(inf.status, InferenceStatus::Degenerate);
                assert_eq!(inf.estimate, 0.0);
                assert_eq!(inf.std_error, Some(0.0));
                assert!(inf.conf_int.is_none());
                assert!(inf.statistic.is_none());
                assert!(inf.p_value.is_none());

                let exp = q_full.explain(&InferenceRequest::new(vcov)).unwrap();
                assert_eq!(exp.leaves.len(), 2);
                assert_eq!(exp.n_root, 8);
                assert_eq!(exp.union_support_len, 8);
                assert_eq!(exp.union_active_clusters, Some(4));
                assert_eq!(exp.leaves[0].selected_count, 8);
                assert_eq!(exp.leaves[1].selected_count, 8);
            }
        }

        // Negative threshold guard: tiny non-cancelling eval perturbation (1e-13) MUST NOT be
        // zeroed out by any global small threshold (remains Ok with positive SE).
        let mut y_tiny_shift = Y;
        y_tiny_shift[0] += 1e-13;
        let q_tiny = residual_mean_estimate(&pred_full_arr, &y_tiny_shift).unwrap();
        let inf_tiny = q_tiny
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap();
        assert_eq!(inf_tiny.status, InferenceStatus::Ok);
        assert!(inf_tiny.std_error.unwrap() > 0.0);

        // Row 2: eval IDs `[18, 9, 70, 41]` -> q = -3/2, 8c = [0,-1,4,3,1,-1,-3,-3], HC0 = 23/32, CR0 = 43/32.
        let sub_idx = [3usize, 1, 2, 0];
        let sub_ids: Vec<i64> = sub_idx.iter().map(|&i| IDS[i]).collect();
        let sub_t: Vec<f64> = sub_idx.iter().map(|&i| T[i]).collect();
        let sub_y: Vec<f64> = sub_idx.iter().map(|&i| Y[i]).collect();
        let sub_rows = sample.select(&sub_ids).unwrap();
        let x_sub = Mat::from_fn(4, 2, |r, c| if c == 0 { 1.0 } else { sub_t[r] });
        let sub_tbl = Table::from_columns([
            ("id", OwnedColumn::I64(sub_ids.clone())),
            ("t", OwnedColumn::F64(sub_t.clone())),
            ("y", OwnedColumn::F64(sub_y.clone())),
        ])
        .unwrap();
        sub_rows.verify_table_ids(&sub_tbl.as_view(), "id").unwrap();

        let pred_sub_arr = stage_arr.predict(&sub_rows, x_sub.as_ref()).unwrap();
        let pred_sub_form = stage_form
            .predict_table(&sub_rows, &sub_tbl.as_view())
            .unwrap();
        let q_sub_arr = residual_mean_estimate(&pred_sub_arr, &sub_y).unwrap();
        let q_sub_form = residual_mean_table(&pred_sub_form, &sub_tbl.as_view(), "y").unwrap();

        let expected_c2: Vec<f64> = [0.0, -1.0, 4.0, 3.0, 1.0, -1.0, -3.0, -3.0]
            .iter()
            .map(|&v| v / 8.0)
            .collect();

        for (tag, q_sub) in [("array", &q_sub_arr), ("formula", &q_sub_form)] {
            assert_close(q_sub.value(), -1.5, 1e-12, &format!("{tag} sub q"));
            assert_components_match(
                &all_rows,
                q_sub,
                &expected_c2,
                1e-12,
                &format!("{tag} sub c"),
            );
            assert_eq!(q_sub.support_len(), 8); // F U E = all 8 units (last 4 are training-only!)
            assert_eq!(q_sub.leaves().len(), 2);

            let hc0 = q_sub
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap();
            let cr0 = q_sub
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap();
            assert_eq!(hc0.status, InferenceStatus::Ok);
            assert_eq!(cr0.status, InferenceStatus::Ok);
            assert_close(
                hc0.std_error.unwrap().powi(2),
                23.0 / 32.0,
                1e-12,
                &format!("{tag} sub HC0 var"),
            );
            assert_close(
                cr0.std_error.unwrap().powi(2),
                43.0 / 32.0,
                1e-12,
                &format!("{tag} sub CR0 var"),
            );

            let exp = q_sub
                .explain(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap();
            assert_eq!(exp.leaves.len(), 2);
            assert_eq!(exp.leaves[0].selected_count, 8);
            assert_eq!(exp.leaves[0].active_clusters, Some(4));
            assert_eq!(exp.leaves[1].selected_count, 4);
            assert_eq!(exp.leaves[1].active_clusters, Some(2));
        }

        // Row 3: negative control — deliberately freeze Stage 1 (treat residuals as fixed data).
        // Point estimate is IDENTICAL (-3/2), but 8c = [-3,-5,5,3,0,0,0,0], HC0 = 17/16, CR0 = 2.
        let frozen_resid: Vec<f64> = sub_y
            .iter()
            .zip(pred_sub_arr.values().iter())
            .map(|(&yi, &pi)| yi - pi)
            .collect();
        let q_frozen = mean_estimate(&sub_rows, &frozen_resid).unwrap();
        let expected_c3: Vec<f64> = [-3.0, -5.0, 5.0, 3.0, 0.0, 0.0, 0.0, 0.0]
            .iter()
            .map(|&v| v / 8.0)
            .collect();
        assert_close(
            q_frozen.value(),
            q_sub_arr.value(),
            1e-15,
            "frozen q == sub q",
        );
        assert_components_match(&all_rows, &q_frozen, &expected_c3, 1e-12, "frozen c");
        let hc0_frozen = q_frozen
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap()
            .powi(2);
        let cr0_frozen = q_frozen
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap()
            .std_error
            .unwrap()
            .powi(2);
        assert_close(hc0_frozen, 17.0 / 16.0, 1e-12, "frozen HC0 var");
        assert_close(cr0_frozen, 2.0, 1e-12, "frozen CR0 var");
        assert!((hc0_frozen - 23.0 / 32.0).abs() > 0.3);
        assert!((cr0_frozen - 43.0 / 32.0).abs() > 0.6);

        // Order permutation invariance: swapping evaluation row order preserves point, SE, and components.
        for perm in [[0usize, 1, 2, 3], [2, 0, 3, 1], [1, 3, 0, 2]] {
            let p_ids: Vec<i64> = perm.iter().map(|&i| IDS[i]).collect();
            let p_rows = sample.select(&p_ids).unwrap();
            let p_x = Mat::from_fn(4, 2, |r, c| if c == 0 { 1.0 } else { T[perm[r]] });
            let p_y: Vec<f64> = perm.iter().map(|&i| Y[i]).collect();
            let p_pred = stage_arr.predict(&p_rows, p_x.as_ref()).unwrap();
            let q_perm = residual_mean_estimate(&p_pred, &p_y).unwrap();
            assert_close(q_perm.value(), -1.5, 1e-12, "perm q");
            assert_components_match(&all_rows, &q_perm, &expected_c2, 1e-12, "perm c");
            assert_close(
                q_perm
                    .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                    .unwrap()
                    .std_error
                    .unwrap()
                    .powi(2),
                23.0 / 32.0,
                1e-12,
                "perm HC0",
            );
            assert_close(
                q_perm
                    .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                    .unwrap()
                    .std_error
                    .unwrap()
                    .powi(2),
                43.0 / 32.0,
                1e-12,
                "perm CR0",
            );
        }
    }

    #[test]
    fn phase2a_failures_roots_rank_missing_columns_and_single_cluster() {
        let sample = Sample::new(&IDS, Some(&SITE)).unwrap();
        let all_rows = sample.rows();
        let x_full = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { T[i] });
        let full_tbl = Table::from_columns([
            ("t", OwnedColumn::F64(T.to_vec())),
            ("y", OwnedColumn::F64(Y.to_vec())),
        ])
        .unwrap();
        let stage = OlsModel::fit_stage_formula(&all_rows, &full_tbl.as_view(), "y ~ t").unwrap();

        // 1. Different independent root with identical keys is rejected immediately.
        let other_sample = Sample::new(&IDS, Some(&SITE)).unwrap();
        assert!(matches!(
            stage.predict(&other_sample.rows(), x_full.as_ref()),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            stage.predict_table(&other_sample.rows(), &full_tbl.as_view()),
            Err(SoError::InvalidInput(_))
        ));

        // 2. Rank-deficient fitting set rejected with SingularMatrix.
        let x_rank1 = Mat::from_fn(8, 2, |_, _| 1.0);
        assert!(matches!(
            OlsModel::fit_stage(&all_rows, x_rank1.as_ref(), &Y, "rank1"),
            Err(SoError::SingularMatrix(_))
        ));
        let rank1_tbl = Table::from_columns([
            ("t", OwnedColumn::F64(vec![1.0; 8])),
            ("y", OwnedColumn::F64(Y.to_vec())),
        ])
        .unwrap();
        assert!(matches!(
            OlsModel::fit_stage_formula(&all_rows, &rank1_tbl.as_view(), "y ~ t"),
            Err(SoError::SingularMatrix(_))
        ));

        // 3. Missing columns checked at their respective use sites:
        //    - Missing predictor `t` fails in `predict_table` even if `y` exists.
        let tbl_missing_t = Table::from_columns([("y", OwnedColumn::F64(Y.to_vec()))]).unwrap();
        assert!(matches!(
            stage.predict_table(&all_rows, &tbl_missing_t.as_view()),
            Err(SoError::InvalidInput(_))
        ));
        //    - Present predictor `t` with missing response `y` SUCCEEDS in `predict_table`
        //      and fails specifically in `residual_mean_table`.
        let tbl_missing_y = Table::from_columns([("t", OwnedColumn::F64(T.to_vec()))]).unwrap();
        let pred_only_t = stage
            .predict_table(&all_rows, &tbl_missing_y.as_view())
            .expect("prediction only requires predictor columns");
        assert!(matches!(
            residual_mean_table(&pred_only_t, &tbl_missing_y.as_view(), "y"),
            Err(SoError::InvalidInput(_))
        ));
        //    - Non-finite response fails at residual evaluation time.
        let mut y_nan = Y.to_vec();
        y_nan[2] = f64::NAN;
        let tbl_nan_y = Table::from_columns([
            ("t", OwnedColumn::F64(T.to_vec())),
            ("y", OwnedColumn::F64(y_nan)),
        ])
        .unwrap();
        let pred_clean_t = stage
            .predict_table(&all_rows, &tbl_nan_y.as_view())
            .expect("predictor column is finite");
        assert!(matches!(
            residual_mean_table(&pred_clean_t, &tbl_nan_y.as_view(), "y"),
            Err(SoError::NonFiniteInput { .. })
        ));

        // 4. Single active cluster in evaluation leaf restricts CR0 ONLY; HC0 still succeeds!
        let one_cluster_rows = sample.select(&[41, 9]).unwrap(); // both in site 8
        let one_cluster_tbl = Table::from_columns([
            ("t", OwnedColumn::F64(vec![0.0, 1.0])),
            ("y", OwnedColumn::F64(vec![4.0, 5.0])),
        ])
        .unwrap();
        let pred_1c = stage
            .predict_table(&one_cluster_rows, &one_cluster_tbl.as_view())
            .unwrap();
        let q_1c = residual_mean_table(&pred_1c, &one_cluster_tbl.as_view(), "y").unwrap();
        let hc0_1c = q_1c
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap();
        assert_eq!(hc0_1c.status, InferenceStatus::Ok);
        assert!(hc0_1c.std_error.unwrap() > 0.0);
        assert!(matches!(
            q_1c.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            q_1c.explain(&InferenceRequest::new(InferenceVcov::Cr0)),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        // 5. Single active cluster in fitting leaf (4 units in cluster 0, eval spans clusters 0 & 1):
        //    HC0 succeeds, CR0 rejects with InsufficientObservations.
        let s_fit1 = Sample::new(&[1, 2, 3, 4, 5, 6], Some(&[0, 0, 0, 0, 1, 1])).unwrap();
        let fit_1c_rows = s_fit1.select(&[1, 2, 3, 4]).unwrap();
        let eval_2c_rows = s_fit1.select(&[3, 4, 5, 6]).unwrap();
        let x_f1 = Mat::from_fn(4, 2, |i, j| if j == 0 { 1.0 } else { (i % 2) as f64 });
        let y_f1 = [1.0, 3.0, 2.0, 6.0];
        let st_f1 = OlsModel::fit_stage(&fit_1c_rows, x_f1.as_ref(), &y_f1, "fit_1c").unwrap();
        let pred_f1 = st_f1.predict(&eval_2c_rows, x_f1.as_ref()).unwrap();
        let q_f1 = residual_mean_estimate(&pred_f1, &[2.0, 6.0, 4.0, 7.0]).unwrap();
        assert_eq!(
            q_f1.infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .status,
            InferenceStatus::Ok
        );
        assert!(matches!(
            q_f1.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        // 6. Defensive guard: an external misbehaving UpstreamPullback returning a nonzero point
        //    value or mismatched root is caught immediately by `GeneratedColumn::pullback`.
        struct BadNonZeroPullback {
            rows: Rows,
        }
        impl UpstreamPullback for BadNonZeroPullback {
            fn pullback(&self, _adjoint: &[f64]) -> SoResult<Estimate> {
                Estimate::from_contributions(&self.rows, 1.0, &[0.0; 8], "bad_nonzero")
            }
        }
        let bad_col = GeneratedColumn::new(
            all_rows.clone(),
            vec![0.0; 8],
            "bad",
            Arc::new(BadNonZeroPullback {
                rows: all_rows.clone(),
            }),
        )
        .unwrap();
        assert!(matches!(
            bad_col.pullback(&[0.125; 8]),
            Err(SoError::InvalidInput(_))
        ));

        struct BadRootPullback {
            other_rows: Rows,
            stage: StageIdentity,
        }
        impl UpstreamPullback for BadRootPullback {
            fn pullback(&self, _adjoint: &[f64]) -> SoResult<Estimate> {
                Estimate::from_upstream_pullback(&self.other_rows, &self.stage, &[0.0; 8], "bad_r")
            }
        }
        let bad_root_col = GeneratedColumn::new(
            all_rows,
            vec![0.0; 8],
            "bad_root",
            Arc::new(BadRootPullback {
                other_rows: other_sample.rows(),
                stage: StageIdentity::new(),
            }),
        )
        .unwrap();
        assert!(matches!(
            bad_root_col.pullback(&[0.125; 8]),
            Err(SoError::InvalidInput(_))
        ));
    }
}

#[cfg(all(
    feature = "infer",
    feature = "stats",
    feature = "reg",
    feature = "linalg"
))]
mod phase2b {
    use std::sync::Arc;

    use statoxide::core::{SoError, SoResult};
    use statoxide::infer::{
        Estimate, GeneratedColumn, InferenceRequest, InferenceStatus, InferenceVcov, Rows, Sample,
        StageIdentity, UpstreamPullback,
    };
    use statoxide::linalg::Mat;
    use statoxide::reg::{DesignColumn, OlsModel, WlsModel};
    use statoxide::stats::{mean_estimate, mean_generated, weighted_mean};

    const UNITS_CSV: &str = include_str!("fixtures/phase2b_units.csv");
    const TARGETS_CSV: &str = include_str!("fixtures/phase2b_targets.csv");

    /// Input-only unit table (strictly excludes `c_*` oracle columns).
    struct UnitInput {
        unit: i64,
        cluster: i64,
        x1: f64,
        x2: f64,
        d: f64,
        z: f64,
        y: f64,
        fit_order: i32,
        a_order: i32,
        b_order: i32,
        m_order: i32,
    }

    /// Oracle-only expected signed contributions (`c_*` from `units.csv`), never passed to models.
    struct ExpectedContribs {
        c_a: Vec<f64>,
        c_b: Vec<f64>,
        c_m: Vec<f64>,
        c_delta: Vec<f64>,
        c_lift: Vec<f64>,
    }

    struct TargetExpected {
        name: String,
        point: f64,
        hc0_se: f64,
        cr0_se: f64,
    }

    fn load_fixture() -> (Vec<UnitInput>, ExpectedContribs, Vec<TargetExpected>) {
        let mut inputs = Vec::with_capacity(96);
        let mut c_a = Vec::with_capacity(96);
        let mut c_b = Vec::with_capacity(96);
        let mut c_m = Vec::with_capacity(96);
        let mut c_delta = Vec::with_capacity(96);
        let mut c_lift = Vec::with_capacity(96);

        for line in UNITS_CSV.lines().skip(1) {
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols.len(), 16);
            inputs.push(UnitInput {
                unit: cols[0].parse().unwrap(),
                cluster: cols[1].parse().unwrap(),
                x1: cols[2].parse().unwrap(),
                x2: cols[3].parse().unwrap(),
                d: cols[4].parse().unwrap(),
                z: cols[5].parse().unwrap(),
                y: cols[6].parse().unwrap(),
                fit_order: cols[7].parse().unwrap(),
                a_order: cols[8].parse().unwrap(),
                b_order: cols[9].parse().unwrap(),
                m_order: cols[10].parse().unwrap(),
            });
            c_a.push(cols[11].parse().unwrap());
            c_b.push(cols[12].parse().unwrap());
            c_m.push(cols[13].parse().unwrap());
            c_delta.push(cols[14].parse().unwrap());
            c_lift.push(cols[15].parse().unwrap());
        }
        assert_eq!(inputs.len(), 96);

        let mut targets = Vec::with_capacity(5);
        for line in TARGETS_CSV.lines().skip(1) {
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols.len(), 4);
            targets.push(TargetExpected {
                name: cols[0].to_owned(),
                point: cols[1].parse().unwrap(),
                hc0_se: cols[2].parse().unwrap(),
                cr0_se: cols[3].parse().unwrap(),
            });
        }
        assert_eq!(targets.len(), 5);

        (
            inputs,
            ExpectedContribs {
                c_a,
                c_b,
                c_m,
                c_delta,
                c_lift,
            },
            targets,
        )
    }

    fn ordered_subset(inputs: &[UnitInput], order_fn: fn(&UnitInput) -> i32) -> Vec<usize> {
        let mut pairs: Vec<(i32, usize)> = inputs
            .iter()
            .enumerate()
            .filter_map(|(idx, u)| {
                let ord = order_fn(u);
                (ord >= 0).then_some((ord, idx))
            })
            .collect();
        pairs.sort_by_key(|&(ord, _)| ord);
        pairs.into_iter().map(|(_, idx)| idx).collect()
    }

    fn build_x(inputs: &[UnitInput], idx: &[usize]) -> Mat<f64> {
        Mat::from_fn(idx.len(), 3, |r, c| match c {
            0 => 1.0,
            1 => inputs[idx[r]].x1,
            _ => inputs[idx[r]].x2,
        })
    }

    fn assert_rel_or_abs(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
        let diff = (actual - expected).abs();
        let bound = (rel_tol * expected.abs()).max(abs_tol);
        assert!(
            diff <= bound,
            "{label}: actual={actual:.15}, expected={expected:.15}, diff={diff:.3e} > bound={bound:.3e}"
        );
    }

    /// Extract every root-order signed contribution component `c_i` strictly through the public
    /// `Estimate` API using unit-basis polarization (`0.25 * (Var(est + e_i) - Var(est - e_i))`)
    /// and verify L2 error against `expected`.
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
        // When `est` matches the exact oracle to ~1e-16 while carrying a truthful sub-ULP
        // Stage-2 scalar rounding bound (~5e-17), `diff.infer(HC0)` may legitimately trip
        // `so-infer`'s `1e-3 * SE` gate because `SE(diff) ~ 3e-16`. Verify direct L2 error when
        // above that guard and always verify exact component-wise + L2 parity via polarization.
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
        let mut delta_sq_sum = 0.0_f64;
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
            delta_sq_sum += delta_i * delta_i;
            actual_c.push(expected[i] + delta_i);
        }
        let l2_err = delta_sq_sum.sqrt();
        assert!(
            l2_err <= tol * (n as f64).sqrt(),
            "{label}: polarized L2 error {l2_err:.3e}"
        );
        actual_c
    }

    /// Independent full-pipeline weighted refit using `WlsModel::fit` + `weighted_mean` with
    /// zero derivative or pullback code. Returns `[a, b, m, delta, lift]`.
    fn independent_weighted_refit(
        inputs: &[UnitInput],
        fit_idx: &[usize],
        a_idx: &[usize],
        b_idx: &[usize],
        m_idx: &[usize],
        weights: &[f64],
    ) -> [f64; 5] {
        let x_fit = build_x(inputs, fit_idx);
        let d_fit: Vec<f64> = fit_idx.iter().map(|&i| inputs[i].d).collect();
        let w_fit: Vec<f64> = fit_idx.iter().map(|&i| weights[i]).collect();
        let beta = WlsModel::fit(x_fit.as_ref(), &d_fit, &w_fit, None)
            .unwrap()
            .coefficients;

        let pred_all: Vec<f64> = inputs
            .iter()
            .map(|u| beta[0] + beta[1] * u.x1 + beta[2] * u.x2)
            .collect();

        let fit_branch = |idx: &[usize]| -> f64 {
            let w_mat = Mat::from_fn(idx.len(), 3, |r, c| match c {
                0 => 1.0,
                1 => pred_all[idx[r]],
                _ => inputs[idx[r]].z,
            });
            let y_sub: Vec<f64> = idx.iter().map(|&i| inputs[i].y).collect();
            let wt_sub: Vec<f64> = idx.iter().map(|&i| weights[i]).collect();
            WlsModel::fit(w_mat.as_ref(), &y_sub, &wt_sub, None)
                .unwrap()
                .coefficients[1]
        };

        let a = fit_branch(a_idx);
        let b = fit_branch(b_idx);
        let p_m: Vec<f64> = m_idx.iter().map(|&i| pred_all[i]).collect();
        let w_m: Vec<f64> = m_idx.iter().map(|&i| weights[i]).collect();
        let m = weighted_mean(&p_m, &w_m).unwrap();
        let delta = b - a;
        let lift = delta / m;
        [a, b, m, delta, lift]
    }

    #[test]
    fn phase2b_three_branch_targets_480_components_192_refits_and_frozen_negative() {
        let (inputs, expected_c, expected_targets) = load_fixture();
        let n = inputs.len();
        let fit_idx = ordered_subset(&inputs, |u| u.fit_order);
        let a_idx = ordered_subset(&inputs, |u| u.a_order);
        let b_idx = ordered_subset(&inputs, |u| u.b_order);
        let m_idx = ordered_subset(&inputs, |u| u.m_order);

        // Verify B is deliberately reversed relative to root order.
        assert!(b_idx.windows(2).all(|w| w[0] > w[1]));

        let unit_ids: Vec<i64> = inputs.iter().map(|u| u.unit).collect();
        let clusters: Vec<i64> = inputs.iter().map(|u| u.cluster).collect();
        let sample = Sample::new(&unit_ids, Some(&clusters)).unwrap();
        let all_rows = sample.rows();

        let sel = |idx: &[usize]| {
            let ids: Vec<i64> = idx.iter().map(|&i| inputs[i].unit).collect();
            sample.select(&ids).unwrap()
        };
        let fit_rows = sel(&fit_idx);
        let a_rows = sel(&a_idx);
        let b_rows = sel(&b_idx);
        let m_rows = sel(&m_idx);

        let x_fit = build_x(&inputs, &fit_idx);
        let d_fit: Vec<f64> = fit_idx.iter().map(|&i| inputs[i].d).collect();
        let x_a = build_x(&inputs, &a_idx);
        let z_a: Vec<f64> = a_idx.iter().map(|&i| inputs[i].z).collect();
        let y_a: Vec<f64> = a_idx.iter().map(|&i| inputs[i].y).collect();
        let x_b = build_x(&inputs, &b_idx);
        let z_b: Vec<f64> = b_idx.iter().map(|&i| inputs[i].z).collect();
        let y_b: Vec<f64> = b_idx.iter().map(|&i| inputs[i].y).collect();
        let x_m = build_x(&inputs, &m_idx);
        let ones_a = vec![1.0; a_idx.len()];
        let ones_b = vec![1.0; b_idx.len()];

        // 1. Fit Stage 1 ONCE, predict on all three subsets (including out-of-sample rows).
        let stage1 = OlsModel::fit_stage(&fit_rows, x_fit.as_ref(), &d_fit, "stage1:d~X").unwrap();
        let p_a = stage1.predict(&a_rows, x_a.as_ref()).unwrap();
        let p_b = stage1.predict(&b_rows, x_b.as_ref()).unwrap();
        let p_m = stage1.predict(&m_rows, x_m.as_ref()).unwrap();

        // 2. Three downstream branches sharing Stage 1.
        let a = OlsModel::estimate_columns(
            &a_rows,
            &[
                DesignColumn::Fixed(&ones_a),
                DesignColumn::Generated(&p_a),
                DesignColumn::Fixed(&z_a),
            ],
            &y_a,
            1,
            "ols[p]:a",
        )
        .unwrap();
        let b = OlsModel::estimate_columns(
            &b_rows,
            &[
                DesignColumn::Fixed(&ones_b),
                DesignColumn::Generated(&p_b),
                DesignColumn::Fixed(&z_b),
            ],
            &y_b,
            1,
            "ols[p]:b",
        )
        .unwrap();
        let m = mean_generated(&p_m).unwrap();

        // 3. Combine delta = b - a, lift = delta / m.
        let delta = b.try_sub(&a).unwrap();
        let lift = delta.try_div(&m).unwrap();

        // Provenance deduplication: Stage 1 appears ONCE across all combined targets!
        assert_eq!(a.leaves().len(), 2);
        assert_eq!(b.leaves().len(), 2);
        assert_eq!(m.leaves().len(), 2);
        assert_eq!(delta.leaves().len(), 3);
        assert_eq!(lift.leaves().len(), 4);

        // Numerical acceptance against `targets.csv` and all 480 signed components in `units.csv`.
        let estimates = [&a, &b, &m, &delta, &lift];
        let expected_vecs: [&[f64]; 5] = [
            &expected_c.c_a,
            &expected_c.c_b,
            &expected_c.c_m,
            &expected_c.c_delta,
            &expected_c.c_lift,
        ];

        let mut actual_matrix = Vec::with_capacity(5);
        for ((est, tgt), &exp_vec) in estimates
            .iter()
            .zip(expected_targets.iter())
            .zip(expected_vecs.iter())
        {
            let hc0 = est
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap();
            let cr0 = est
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap();
            assert_eq!(hc0.status, InferenceStatus::Ok);
            assert_eq!(cr0.status, InferenceStatus::Ok);
            assert_rel_or_abs(
                hc0.estimate,
                tgt.point,
                1e-10,
                1e-12,
                &format!("{} point", tgt.name),
            );
            assert_rel_or_abs(
                hc0.std_error.unwrap(),
                tgt.hc0_se,
                1e-10,
                1e-12,
                &format!("{} HC0 SE", tgt.name),
            );
            assert_rel_or_abs(
                cr0.std_error.unwrap(),
                tgt.cr0_se,
                1e-10,
                1e-12,
                &format!("{} CR0 SE", tgt.name),
            );
            let actual_c = extract_and_verify_components(
                &all_rows,
                est,
                exp_vec,
                1e-10,
                &format!("c_{}", tgt.name),
            );
            actual_matrix.push(actual_c);
        }

        // Verify training-only rows (fit_order >= 0, a/b/m == -1) carry nonzero contributions!
        let train_only_indices: Vec<usize> = inputs
            .iter()
            .enumerate()
            .filter_map(|(i, u)| {
                (u.fit_order >= 0 && u.a_order < 0 && u.b_order < 0 && u.m_order < 0).then_some(i)
            })
            .collect();
        assert!(
            !train_only_indices.is_empty(),
            "fixture must include training-only rows"
        );
        for &ti in &train_only_indices {
            assert!(
                actual_matrix[4][ti].abs() > 1e-5,
                "training-only row {ti} (unit={}) must have nonzero lift contribution",
                inputs[ti].unit
            );
        }

        // 4. Independent 192-refit weighted central finite differences (h = 1e-4, tol = 2e-9).
        let ones_n = vec![1.0_f64; n];
        let pt_ref = independent_weighted_refit(&inputs, &fit_idx, &a_idx, &b_idx, &m_idx, &ones_n);
        for (k, tgt) in expected_targets.iter().enumerate() {
            assert_rel_or_abs(pt_ref[k], estimates[k].value(), 1e-12, 1e-12, &tgt.name);
        }

        let h = 1e-4_f64;
        let mut fd = vec![vec![0.0_f64; n]; 5];
        let mut w_plus = vec![1.0_f64; n];
        let mut w_minus = vec![1.0_f64; n];
        for i in 0..n {
            w_plus[i] = 1.0 + h;
            w_minus[i] = 1.0 - h;
            let fp = independent_weighted_refit(&inputs, &fit_idx, &a_idx, &b_idx, &m_idx, &w_plus);
            let fm =
                independent_weighted_refit(&inputs, &fit_idx, &a_idx, &b_idx, &m_idx, &w_minus);
            w_plus[i] = 1.0;
            w_minus[i] = 1.0;
            for k in 0..5 {
                let d_ki = (fp[k] - fm[k]) / (2.0 * h);
                fd[k][i] = d_ki;
                let err = (actual_matrix[k][i] - d_ki).abs();
                assert!(
                    err <= 2e-9,
                    "refit FD mismatch target {} row {}: actual={:.12e}, fd={:.12e}, err={err:.3e}",
                    expected_targets[k].name,
                    i,
                    actual_matrix[k][i],
                    d_ki
                );
            }
        }

        // Cluster sums summed BEFORE squaring match CR0 SE from `so-infer`!
        for k in 0..5 {
            let mut cluster_sums = [0.0_f64; 12];
            for i in 0..n {
                cluster_sums[inputs[i].cluster as usize] += fd[k][i];
            }
            let cr0_fd = cluster_sums.iter().map(|s| s * s).sum::<f64>().sqrt();
            let cr0_so = estimates[k]
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap()
                .std_error
                .unwrap();
            assert!(
                (cr0_so - cr0_fd).abs() <= 2e-8,
                "CR0 cluster-sum-then-square mismatch for {}: so={cr0_so}, fd={cr0_fd}",
                expected_targets[k].name
            );
        }

        // 5. Negative control: omitting upstream response (freezing Stage 1) MUST fail!
        let w_a_frozen = Mat::from_fn(a_idx.len(), 3, |r, c| match c {
            0 => 1.0,
            1 => p_a.values()[r],
            _ => z_a[r],
        });
        let w_b_frozen = Mat::from_fn(b_idx.len(), 3, |r, c| match c {
            0 => 1.0,
            1 => p_b.values()[r],
            _ => z_b[r],
        });
        let a_f = OlsModel::estimate(&a_rows, w_a_frozen.as_ref(), &y_a, 1).unwrap();
        let b_f = OlsModel::estimate(&b_rows, w_b_frozen.as_ref(), &y_b, 1).unwrap();
        let m_f = mean_estimate(&m_rows, p_m.values()).unwrap();
        let lift_frozen = b_f.try_sub(&a_f).unwrap().try_div(&m_f).unwrap();
        // Point value matches, but omitting upstream pullback causes L2 error > 1e-4 and wrong SE!
        assert!((lift_frozen.value() - lift.value()).abs() < 1e-14);
        let frozen_diff_l2 = lift
            .try_sub(&lift_frozen)
            .unwrap()
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        assert!(
            frozen_diff_l2 > 1e-3,
            "omitting upstream response must diverge loudly: L2 diff = {frozen_diff_l2:.3e}"
        );
        let frozen_hc0_se = lift_frozen
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        let true_hc0_se = lift
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        assert!((frozen_hc0_se - true_hc0_se).abs() > 5e-5);
    }

    #[test]
    fn phase2b_failure_semantics_unstable_denom_shuffling_rank_z_target_and_external_stage() {
        let (inputs, _, expected_targets) = load_fixture();
        let n = inputs.len();
        let fit_idx = ordered_subset(&inputs, |u| u.fit_order);
        let a_idx = ordered_subset(&inputs, |u| u.a_order);
        let b_idx = ordered_subset(&inputs, |u| u.b_order);
        let m_idx = ordered_subset(&inputs, |u| u.m_order);

        let unit_ids: Vec<i64> = inputs.iter().map(|u| u.unit).collect();
        let clusters: Vec<i64> = inputs.iter().map(|u| u.cluster).collect();
        let sample = Sample::new(&unit_ids, Some(&clusters)).unwrap();

        let sel = |idx: &[usize]| {
            let ids: Vec<i64> = idx.iter().map(|&i| inputs[i].unit).collect();
            sample.select(&ids).unwrap()
        };
        let fit_rows = sel(&fit_idx);
        let a_rows = sel(&a_idx);
        let b_rows = sel(&b_idx);
        let m_rows = sel(&m_idx);

        let x_fit = build_x(&inputs, &fit_idx);
        let d_fit: Vec<f64> = fit_idx.iter().map(|&i| inputs[i].d).collect();
        let x_a = build_x(&inputs, &a_idx);
        let z_a: Vec<f64> = a_idx.iter().map(|&i| inputs[i].z).collect();
        let y_a: Vec<f64> = a_idx.iter().map(|&i| inputs[i].y).collect();
        let x_b = build_x(&inputs, &b_idx);
        let z_b: Vec<f64> = b_idx.iter().map(|&i| inputs[i].z).collect();
        let y_b: Vec<f64> = b_idx.iter().map(|&i| inputs[i].y).collect();
        let x_m = build_x(&inputs, &m_idx);
        let ones_a = vec![1.0; a_idx.len()];
        let ones_b = vec![1.0; b_idx.len()];

        let stage1 = OlsModel::fit_stage(&fit_rows, x_fit.as_ref(), &d_fit, "stage1:d~X").unwrap();
        let p_a = stage1.predict(&a_rows, x_a.as_ref()).unwrap();
        let p_b = stage1.predict(&b_rows, x_b.as_ref()).unwrap();
        let p_m = stage1.predict(&m_rows, x_m.as_ref()).unwrap();

        let a = OlsModel::estimate_columns(
            &a_rows,
            &[
                DesignColumn::Fixed(&ones_a),
                DesignColumn::Generated(&p_a),
                DesignColumn::Fixed(&z_a),
            ],
            &y_a,
            1,
            "ols[p]:a",
        )
        .unwrap();
        let b = OlsModel::estimate_columns(
            &b_rows,
            &[
                DesignColumn::Fixed(&ones_b),
                DesignColumn::Generated(&p_b),
                DesignColumn::Fixed(&z_b),
            ],
            &y_b,
            1,
            "ols[p]:b",
        )
        .unwrap();
        let m = mean_generated(&p_m).unwrap();
        let delta = b.try_sub(&a).unwrap();

        // 1. `r = delta / (m - 3)`: `r - r` MUST report `UnstableDenominator` first on BOTH HC0 & CR0 at 95%,
        //    preserving denominator identity (`m - 3` distinct from `m`) and all 4 deduplicated leaves!
        let weak = m.try_sub_const(3.0).unwrap();
        assert!(!m.same_identity(&weak));
        let r = delta.try_div(&weak).unwrap();
        let cancel = r.try_sub(&r).unwrap();
        assert_eq!(cancel.value(), 0.0);
        assert_eq!(cancel.leaves().len(), 4);

        for vcov in [InferenceVcov::Hc0, InferenceVcov::Cr0] {
            let inf = cancel.infer(&InferenceRequest::new(vcov)).unwrap();
            assert_eq!(inf.status, InferenceStatus::UnstableDenominator);
            assert_eq!(inf.estimate, 0.0);
            assert!(inf.std_error.is_none());
            assert!(inf.conf_int.is_none());
            assert!(inf.statistic.is_none());
            assert!(inf.p_value.is_none());
            assert_eq!(inf.denominator_checks.len(), 1);
            assert!(!inf.denominator_checks[0].stable);
            assert!(inf.denominator_checks[0].label.contains("3"));

            let exp = cancel.explain(&InferenceRequest::new(vcov)).unwrap();
            assert_eq!(exp.leaves.len(), 4);
            assert_eq!(exp.leaves[0].label, "stage1:d~X");
            assert_eq!(exp.denominator_checks.len(), 1);
            assert!(!exp.denominator_checks[0].stable);
        }

        // Combining `lift + r` retains BOTH denominators (m stable, m - 3 unstable) without conflating them!
        let lift = delta.try_div(&m).unwrap();
        let both = lift.try_add(&r).unwrap();
        let both_inf = both
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap();
        assert_eq!(both_inf.status, InferenceStatus::UnstableDenominator);
        assert_eq!(both_inf.denominator_checks.len(), 2);
        assert_eq!(
            both_inf
                .denominator_checks
                .iter()
                .filter(|c| c.stable)
                .count(),
            1
        );

        // 2. Shuffled row order invariance across ALL 4 stages (`fit`, `a`, `b`, `m` reversed).
        let fit_rev: Vec<usize> = fit_idx.iter().copied().rev().collect();
        let a_rev: Vec<usize> = a_idx.iter().copied().rev().collect();
        let b_rev: Vec<usize> = b_idx.iter().copied().rev().collect();
        let m_rev: Vec<usize> = m_idx.iter().copied().rev().collect();

        let st_rev = OlsModel::fit_stage(
            &sel(&fit_rev),
            build_x(&inputs, &fit_rev).as_ref(),
            &fit_rev.iter().map(|&i| inputs[i].d).collect::<Vec<_>>(),
            "stage1:rev",
        )
        .unwrap();
        let p_a_rev = st_rev
            .predict(&sel(&a_rev), build_x(&inputs, &a_rev).as_ref())
            .unwrap();
        let p_b_rev = st_rev
            .predict(&sel(&b_rev), build_x(&inputs, &b_rev).as_ref())
            .unwrap();
        let p_m_rev = st_rev
            .predict(&sel(&m_rev), build_x(&inputs, &m_rev).as_ref())
            .unwrap();
        let a_rev_est = OlsModel::estimate_columns(
            &sel(&a_rev),
            &[
                DesignColumn::Fixed(&ones_a),
                DesignColumn::Generated(&p_a_rev),
                DesignColumn::Fixed(&a_rev.iter().map(|&i| inputs[i].z).collect::<Vec<_>>()),
            ],
            &a_rev.iter().map(|&i| inputs[i].y).collect::<Vec<_>>(),
            1,
            "a_rev",
        )
        .unwrap();
        let b_rev_est = OlsModel::estimate_columns(
            &sel(&b_rev),
            &[
                DesignColumn::Fixed(&ones_b),
                DesignColumn::Generated(&p_b_rev),
                DesignColumn::Fixed(&b_rev.iter().map(|&i| inputs[i].z).collect::<Vec<_>>()),
            ],
            &b_rev.iter().map(|&i| inputs[i].y).collect::<Vec<_>>(),
            1,
            "b_rev",
        )
        .unwrap();
        let m_rev_est = mean_generated(&p_m_rev).unwrap();
        let lift_rev = b_rev_est
            .try_sub(&a_rev_est)
            .unwrap()
            .try_div(&m_rev_est)
            .unwrap();
        assert_rel_or_abs(
            lift_rev.value(),
            expected_targets[4].point,
            1e-10,
            1e-12,
            "rev lift point",
        );
        for (vcov, exp_se) in [
            (InferenceVcov::Hc0, expected_targets[4].hc0_se),
            (InferenceVcov::Cr0, expected_targets[4].cr0_se),
        ] {
            let se = lift_rev
                .infer(&InferenceRequest::new(vcov))
                .unwrap()
                .std_error
                .unwrap();
            assert_rel_or_abs(se, exp_se, 1e-10, 1e-12, "rev lift SE");
        }

        // 3. Row-order mismatch & cross-root & rank-deficient Stage-2 failures.
        assert!(matches!(
            OlsModel::estimate_columns(
                &a_rows,
                &[
                    DesignColumn::Fixed(&ones_a),
                    DesignColumn::Generated(&p_a_rev), // same subset A, REVERSED order!
                    DesignColumn::Fixed(&z_a),
                ],
                &y_a,
                1,
                "bad_order",
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            OlsModel::estimate_columns(
                &a_rows,
                &[
                    DesignColumn::Fixed(&ones_a),
                    DesignColumn::Generated(&p_a),
                    DesignColumn::Fixed(p_a.values()), // rank-deficient W: col 2 == col 1!
                ],
                &y_a,
                1,
                "rank_deficient_stage2",
            ),
            Err(SoError::SingularMatrix(_))
        ));

        // 4. Non-generated target column `z` (column_index = 2) ALSO propagates Stage-1 uncertainty
        //    accurately via general `h_k = e_k^T (W^T W)^{-1} e_2` (verified against weighted FD).
        let gamma_z = OlsModel::estimate_columns(
            &a_rows,
            &[
                DesignColumn::Fixed(&ones_a),
                DesignColumn::Generated(&p_a),
                DesignColumn::Fixed(&z_a),
            ],
            &y_a,
            2,
            "ols[z]:a",
        )
        .unwrap();
        let eval_z = |weights: &[f64]| -> f64 {
            let wf: Vec<f64> = fit_idx.iter().map(|&i| weights[i]).collect();
            let beta = WlsModel::fit(x_fit.as_ref(), &d_fit, &wf, None)
                .unwrap()
                .coefficients;
            let w_mat = Mat::from_fn(a_idx.len(), 3, |r, c| match c {
                0 => 1.0,
                1 => {
                    let u = &inputs[a_idx[r]];
                    beta[0] + beta[1] * u.x1 + beta[2] * u.x2
                }
                _ => inputs[a_idx[r]].z,
            });
            let wa: Vec<f64> = a_idx.iter().map(|&i| weights[i]).collect();
            WlsModel::fit(w_mat.as_ref(), &y_a, &wa, None)
                .unwrap()
                .coefficients[2]
        };
        let h = 1e-4_f64;
        let mut fd_z = vec![0.0_f64; n];
        let mut wp = vec![1.0_f64; n];
        let mut wm = vec![1.0_f64; n];
        for i in 0..n {
            wp[i] = 1.0 + h;
            wm[i] = 1.0 - h;
            fd_z[i] = (eval_z(&wp) - eval_z(&wm)) / (2.0 * h);
            wp[i] = 1.0;
            wm[i] = 1.0;
        }
        let hc0_z_fd = fd_z.iter().map(|v| v * v).sum::<f64>().sqrt();
        let hc0_z_so = gamma_z
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        assert!((hc0_z_so - hc0_z_fd).abs() <= 2e-8);

        // 4b. Near-collinear Stage-2 design forcing ColPivQR fallback (verifies `solve_xtx_inv_bilinear`
        //     end-to-end against independent weighted refits on a 12-row subset with cond ~ 1e6).
        let qr_idx: Vec<usize> = a_idx[..10].to_vec(); // 10 < 4 * 3 -> forces ColPivQR fallback!
        let qr_rows = sel(&qr_idx);
        let x_qr = build_x(&inputs, &qr_idx);
        let p_qr = stage1.predict(&qr_rows, x_qr.as_ref()).unwrap();
        let ones_qr = vec![1.0; qr_idx.len()];
        let z_qr: Vec<f64> = qr_idx.iter().map(|&i| inputs[i].z).collect();
        let y_qr: Vec<f64> = qr_idx.iter().map(|&i| inputs[i].y).collect();
        let est_qr = OlsModel::estimate_columns(
            &qr_rows,
            &[
                DesignColumn::Fixed(&ones_qr),
                DesignColumn::Generated(&p_qr),
                DesignColumn::Fixed(&z_qr),
            ],
            &y_qr,
            1,
            "ols_qr[p]",
        )
        .unwrap();
        let eval_qr = |weights: &[f64]| -> f64 {
            let wf: Vec<f64> = fit_idx.iter().map(|&i| weights[i]).collect();
            let beta = WlsModel::fit(x_fit.as_ref(), &d_fit, &wf, None)
                .unwrap()
                .coefficients;
            let w_mat = Mat::from_fn(qr_idx.len(), 3, |r, c| match c {
                0 => 1.0,
                1 => {
                    let u = &inputs[qr_idx[r]];
                    beta[0] + beta[1] * u.x1 + beta[2] * u.x2
                }
                _ => inputs[qr_idx[r]].z,
            });
            let wq: Vec<f64> = qr_idx.iter().map(|&i| weights[i]).collect();
            WlsModel::fit(w_mat.as_ref(), &y_qr, &wq, None)
                .unwrap()
                .coefficients[1]
        };
        let mut fd_qr = vec![0.0_f64; n];
        for i in 0..n {
            wp[i] = 1.0 + h;
            wm[i] = 1.0 - h;
            fd_qr[i] = (eval_qr(&wp) - eval_qr(&wm)) / (2.0 * h);
            wp[i] = 1.0;
            wm[i] = 1.0;
        }
        let hc0_qr_fd = fd_qr.iter().map(|v| v * v).sum::<f64>().sqrt();
        let hc0_qr_so = est_qr
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        assert!(
            (hc0_qr_so - hc0_qr_fd).abs() <= 5e-8,
            "QR Stage-2 HC0 SE mismatch: so={hc0_qr_so}, fd={hc0_qr_fd}"
        );

        // 5. Structural single-cluster CR0 restriction on Stage 2 propagates into `delta`/`lift`:
        //    Add a cluster-1 indicator (active in subset A since `i % 12 == 1 => i % 4 != 0`)
        //    to Stage 2 targeting that indicator -> HC0 Ok, CR0 rejected!
        let d_c1: Vec<f64> = a_idx
            .iter()
            .map(|&i| if inputs[i].cluster == 1 { 1.0 } else { 0.0 })
            .collect();
        let c1_est = OlsModel::estimate_columns(
            &a_rows,
            &[
                DesignColumn::Fixed(&ones_a),
                DesignColumn::Generated(&p_a),
                DesignColumn::Fixed(&z_a),
                DesignColumn::Fixed(&d_c1),
            ],
            &y_a,
            3,
            "ols[c1]:a",
        )
        .unwrap();
        let combo_restricted = b.try_sub(&c1_est).unwrap();
        assert_eq!(
            combo_restricted
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .status,
            InferenceStatus::Ok
        );
        assert!(matches!(
            combo_restricted.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        //    Also test Stage-1 structural single-cluster CR0 restriction propagating through
        //    a shared upstream stage (cluster 0 has `i % 12 == 0 => i % 3 == 0`, active in both F and M).
        let x_fit_c0 = Mat::from_fn(fit_idx.len(), 4, |r, c| match c {
            0 => 1.0,
            1 => inputs[fit_idx[r]].x1,
            2 => inputs[fit_idx[r]].x2,
            _ => {
                if inputs[fit_idx[r]].cluster == 0 {
                    1.0
                } else {
                    0.0
                }
            }
        });
        let st_c0 =
            OlsModel::fit_stage(&fit_rows, x_fit_c0.as_ref(), &d_fit, "stage1:with_c0").unwrap();
        let x_m_c0 = Mat::from_fn(m_idx.len(), 4, |r, c| match c {
            0 => 1.0,
            1 => inputs[m_idx[r]].x1,
            2 => inputs[m_idx[r]].x2,
            _ => {
                if inputs[m_idx[r]].cluster == 0 {
                    1.0
                } else {
                    0.0
                }
            }
        });
        let p_m_c0 = st_c0.predict(&m_rows, x_m_c0.as_ref()).unwrap();
        let m_c0 = mean_generated(&p_m_c0).unwrap();
        assert_eq!(
            m_c0.infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .status,
            InferenceStatus::Ok
        );
        assert!(matches!(
            m_c0.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        // 6. External custom `UpstreamPullback` provider feeds directly into BOTH `so-reg`
        //    generated-regressor OLS AND `so-stats` `mean_generated` without modifying core!
        struct ScaledMeanPredictor {
            fit_rows: Rows,
            stage_id: StageIdentity,
            fit_signed: Vec<f64>,
            eval_scale: Vec<f64>,
        }
        impl UpstreamPullback for ScaledMeanPredictor {
            fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
                let g: f64 = adjoint
                    .iter()
                    .zip(self.eval_scale.iter())
                    .map(|(&a, &s)| a * s)
                    .sum();
                let signed: Vec<f64> = self.fit_signed.iter().map(|&c| g * c).collect();
                Estimate::from_upstream_pullback(
                    &self.fit_rows,
                    &self.stage_id,
                    &signed,
                    "external:scaled_mean",
                )
            }
        }
        let d_mean = d_fit.iter().sum::<f64>() / (d_fit.len() as f64);
        let d_signed: Vec<f64> = d_fit
            .iter()
            .map(|&v| (v - d_mean) / (d_fit.len() as f64))
            .collect();
        let ext_stage_id = StageIdentity::new();
        let eval_scale_a: Vec<f64> = a_idx.iter().map(|&i| 1.0 + 0.5 * inputs[i].x1).collect();
        let eval_vals_a: Vec<f64> = eval_scale_a.iter().map(|&s| s * d_mean).collect();
        let ext_pred_a = GeneratedColumn::new(
            a_rows.clone(),
            eval_vals_a,
            "ext_p",
            Arc::new(ScaledMeanPredictor {
                fit_rows: fit_rows.clone(),
                stage_id: ext_stage_id.clone(),
                fit_signed: d_signed.clone(),
                eval_scale: eval_scale_a,
            }),
        )
        .unwrap();
        let eval_scale_m: Vec<f64> = m_idx.iter().map(|&i| 1.0 + 0.5 * inputs[i].x1).collect();
        let eval_vals_m: Vec<f64> = eval_scale_m.iter().map(|&s| s * d_mean).collect();
        let ext_pred_m = GeneratedColumn::new(
            m_rows,
            eval_vals_m,
            "ext_p",
            Arc::new(ScaledMeanPredictor {
                fit_rows,
                stage_id: ext_stage_id,
                fit_signed: d_signed,
                eval_scale: eval_scale_m,
            }),
        )
        .unwrap();

        let ext_ols = OlsModel::estimate_columns(
            &a_rows,
            &[
                DesignColumn::Fixed(&ones_a),
                DesignColumn::Generated(&ext_pred_a),
                DesignColumn::Fixed(&z_a),
            ],
            &y_a,
            1,
            "ext_ols",
        )
        .unwrap();
        let ext_m = mean_generated(&ext_pred_m).unwrap();
        let ext_ratio = ext_ols.try_div(&ext_m).unwrap();
        // Shared external upstream stage deduplicated to 1 upstream + 2 downstream = 3 leaves!
        assert_eq!(ext_ratio.leaves().len(), 3);
        assert_eq!(
            ext_ratio
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap()
                .status,
            InferenceStatus::Ok
        );
    }

    #[test]
    fn phase2_two_part_large_offset_stage1_preserves_exact_residuals_and_guards_stage2() {
        use statoxide::stats::{mean_estimate, residual_mean_estimate};

        let b53 = 2.0_f64.powi(53); // ulp(2^53) == 2.0
        let y4 = [b53, b53 + 2.0, b53, b53 + 2.0];
        // 4 clusters `[0, 1, 2, 3]` give 2 clusters in each arm of `t = [0, 0, 1, 1]` and
        // 2 clusters in subset `[1, 3]`, so both HC0 and CR0 are estimable.
        let s4 = Sample::new(&[1, 2, 3, 4], Some(&[0, 1, 2, 3])).unwrap();
        let rows4 = s4.rows();
        let sub_rows = s4.select(&[1, 3]).unwrap();
        let y_sub = [b53, b53];
        let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
        let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

        // Check BOTH InterceptOnly (`[1]`) and BinaryTreatment (`[1, t]` with exact response shift).
        let x_int = Mat::from_fn(4, 1, |_, _| 1.0);
        let x_bin = Mat::from_fn(4, 2, |i, j| if j == 0 || i >= 2 { 1.0 } else { 0.0 });
        let x_int_sub = Mat::from_fn(2, 1, |_, _| 1.0);
        let x_bin_sub = Mat::from_fn(2, 2, |i, j| if j == 0 || i == 1 { 1.0 } else { 0.0 });

        for (name, x_full, x_sub) in [
            ("intercept_only", &x_int, &x_int_sub),
            ("binary_treatment", &x_bin, &x_bin_sub),
        ] {
            let stage = OlsModel::fit_stage(&rows4, x_full.as_ref(), &y4, name).unwrap();
            let pred_full = stage.predict(&rows4, x_full.as_ref()).unwrap();
            assert_eq!(
                pred_full.values_lo(),
                Some(&[1.0, 1.0, 1.0, 1.0][..]),
                "{name}: expected +1.0 low limb"
            );

            // 1. Full-sample residual mean is exact 0.0 with Degenerate SE = 0.0.
            let res_full = residual_mean_estimate(&pred_full, &y4).unwrap();
            for req in [hc0, cr0] {
                let out = res_full.infer(&req).unwrap();
                assert_eq!(out.estimate, 0.0, "{name} full residual estimate");
                assert_eq!(out.std_error, Some(0.0), "{name} full residual SE");
                assert_eq!(
                    out.status,
                    InferenceStatus::Degenerate,
                    "{name} full status"
                );
            }

            // 2. Subset [1, 3] (y = [2^53, 2^53]) has exact residual mean = -1.0, HC0 SE = 0.5, z = -2.0.
            let pred_sub = stage.predict(&sub_rows, x_sub.as_ref()).unwrap();
            let res_sub = residual_mean_estimate(&pred_sub, &y_sub).unwrap();
            let out_sub = res_sub.infer(&hc0).unwrap();
            assert_eq!(out_sub.status, InferenceStatus::Ok, "{name} sub status");
            assert_rel_or_abs(out_sub.estimate, -1.0, 1e-14, 1e-14, "sub residual mean");
            assert_rel_or_abs(out_sub.std_error.unwrap(), 0.5, 1e-14, 1e-14, "sub HC0 SE");
            assert_rel_or_abs(out_sub.statistic.unwrap(), -2.0, 1e-14, 1e-14, "sub z");
            assert_rel_or_abs(
                out_sub.p_value.unwrap(),
                0.045_500_263_896_358_39,
                1e-12,
                1e-12,
                "sub p-value",
            );

            // 3. `mean_generated` preserves two-part center `(2^53, +1.0)` matching `mean_estimate`.
            let mg = mean_generated(&pred_full).unwrap();
            let m_direct = mean_estimate(&rows4, &y4).unwrap();
            let mg_out = mg.infer(&hc0.with_null(b53)).unwrap();
            let direct_out = m_direct.infer(&hc0.with_null(b53)).unwrap();
            assert_eq!(mg_out.status, InferenceStatus::Ok);
            assert_rel_or_abs(
                mg_out.statistic.unwrap(),
                direct_out.statistic.unwrap(),
                1e-13,
                1e-13,
                "two-part mean_generated z",
            );
            assert!(
                mg_out
                    .diagnostics
                    .iter()
                    .any(|d| d.contains("two-part center")),
                "{name}: expected two-part center diagnostic"
            );
        }

        // 4. General Cholesky/QR path with `select_exact_response_shift` preserves two-part residuals.
        let s6 = Sample::new(&[1, 2, 3, 4, 5, 6], Some(&[0, 0, 1, 1, 2, 2])).unwrap();
        let rows6 = s6.rows();
        let x6 = Mat::from_fn(6, 3, |i, j| match j {
            0 => 1.0,
            1 => [-1.0, -1.0, 0.0, 0.0, 1.0, 1.0][i],
            _ => [1.0, 1.0, -2.0, -2.0, 1.0, 1.0][i],
        });
        let y6 = [b53, b53 + 2.0, b53, b53 + 2.0, b53, b53 + 2.0];
        let st6 = OlsModel::fit_stage(&rows6, x6.as_ref(), &y6, "shifted_p3").unwrap();
        let p6 = st6.predict(&rows6, x6.as_ref()).unwrap();
        let r6 = residual_mean_estimate(&p6, &y6).unwrap();
        let r6_out = r6.infer(&hc0).unwrap();
        assert!(r6_out.estimate.abs() <= 1e-12);

        // 5. Stage-2 generated-regressor OLS rejects large-offset quantized generated predictors
        //    loudly when whitened perturbation exceeds 1e-10, while passing benign sub-ULP `values_lo`
        //    and propagating scalar error bounds into `infer`.
        struct ZeroPullback {
            rows: Rows,
            stage: StageIdentity,
        }
        impl UpstreamPullback for ZeroPullback {
            fn pullback(&self, _adjoint: &[f64]) -> SoResult<Estimate> {
                Estimate::from_upstream_pullback(
                    &self.rows,
                    &self.stage,
                    &vec![0.0; self.rows.len()],
                    "zero_pb",
                )
            }
        }
        let pb4: Arc<dyn UpstreamPullback> = Arc::new(ZeroPullback {
            rows: rows4.clone(),
            stage: StageIdentity::new(),
        });
        // Quantized large-offset predictor at 2^44 (ulp = 2^-8 ~ 3.91e-3): `W = [1, p_hi]` is
        // full-rank in QR, while `p_lo = [0, -1.5e-3, 0, -1.5e-3]` stays in the low limb and
        // produces whitened perturbation eta_1 ~ 1.06e-3 > 1e-3 -> rejected directly!
        let b44 = 2.0_f64.powi(44);
        let p_quant = GeneratedColumn::new_two_part(
            rows4.clone(),
            vec![b44, b44 + 2.0, b44, b44 + 2.0],
            Some(vec![0.0, -1.5e-3, 0.0, -1.5e-3]),
            0.0,
            "quantized_p",
            Arc::clone(&pb4),
        )
        .unwrap();
        assert!(p_quant.values_lo().is_some());
        let ones4 = [1.0; 4];
        let y_stage2 = [1.0, 3.0, 1.5, 3.5];
        assert!(matches!(
            OlsModel::estimate_columns(
                &rows4,
                &[
                    DesignColumn::Fixed(&ones4),
                    DesignColumn::Generated(&p_quant)
                ],
                &y_stage2,
                1,
                "stage2_quantized_p",
            ),
            Err(SoError::NumericalInstability(_))
        ));

        // Cumulative multi-generated-column whitened perturbation `eta_total = eta_1 + eta_2 > 1e-3`
        // (even when each individual column has `eta_k ~ 6e-4 < 1e-3`) is rejected directly.
        let p_half1 = GeneratedColumn::new_two_part(
            rows4.clone(),
            vec![b44, b44 + 2.0, b44, b44 + 2.0],
            Some(vec![0.0, -8.5e-4, 0.0, -8.5e-4]),
            0.0,
            "half1",
            Arc::clone(&pb4),
        )
        .unwrap();
        let p_half2 = GeneratedColumn::new_two_part(
            rows4.clone(),
            vec![b44, b44, b44 + 2.0, b44 + 2.0],
            Some(vec![0.0, 0.0, -8.5e-4, -8.5e-4]),
            0.0,
            "half2",
            Arc::clone(&pb4),
        )
        .unwrap();
        assert!(matches!(
            OlsModel::estimate_columns(
                &rows4,
                &[
                    DesignColumn::Fixed(&ones4),
                    DesignColumn::Generated(&p_half1),
                    DesignColumn::Generated(&p_half2),
                ],
                &y_stage2,
                1,
                "stage2_cumulative_eta",
            ),
            Err(SoError::NumericalInstability(_))
        ));

        // Moderate offset `2^40` (`eta_1 ~ 7.07e-5 <= 1e-3`): passes whitened design check and
        // propagates its nonlinear-inflated scalar bound into `so-infer`'s `1e-3 * SE` gate.
        let b40 = 2.0_f64.powi(40);
        let p_b40 = GeneratedColumn::new_two_part(
            rows4.clone(),
            vec![b40, b40 + 2.0, b40, b40 + 2.0],
            Some(vec![0.0, -1e-4, 0.0, -1e-4]),
            0.0,
            "b40_p",
            Arc::clone(&pb4),
        )
        .unwrap();
        let est_b40_tight = OlsModel::estimate_columns(
            &rows4,
            &[DesignColumn::Fixed(&ones4), DesignColumn::Generated(&p_b40)],
            &[1.0, 3.0 + 1e-6, 1.0, 3.0 - 1e-6],
            1,
            "stage2_b40_tight",
        )
        .unwrap();
        assert!(matches!(
            est_b40_tight.infer(&hc0),
            Err(SoError::NumericalInstability(_))
        ));

        // Benign sub-ULP `values_lo ~ 1e-17` on normal-scale predictor succeeds cleanly,
        // whereas excessive scalar `err_bound` relative to tiny SE is rejected by `infer`.
        let p_benign = GeneratedColumn::new_two_part(
            rows4.clone(),
            vec![0.0, 1.0, 2.0, 3.0],
            Some(vec![1e-17, -1e-17, 1e-17, -1e-17]),
            0.0,
            "benign_lo",
            Arc::clone(&pb4),
        )
        .unwrap();
        let est_benign = OlsModel::estimate_columns(
            &rows4,
            &[
                DesignColumn::Fixed(&ones4),
                DesignColumn::Generated(&p_benign),
            ],
            &y_stage2,
            1,
            "stage2_benign",
        )
        .unwrap();
        assert_eq!(est_benign.infer(&hc0).unwrap().status, InferenceStatus::Ok);

        // Tightly fitted outcome (tiny SE ~ 1e-14) with `err_bound = 1e-13`: passes whitened
        // design guard (`eta_1 ~ 1e-13 <= 1e-3`) and triggers `so-infer`'s `1e-3 * SE` gate!
        let p_err = GeneratedColumn::new_two_part(
            rows4.clone(),
            vec![0.0, 1.0, 2.0, 3.0],
            None,
            1e-13,
            "tiny_err",
            pb4,
        )
        .unwrap();
        let y_tight = [1.0, 2.0 + 1e-14, 3.0 - 1e-14, 4.0];
        let est_tight = OlsModel::estimate_columns(
            &rows4,
            &[DesignColumn::Fixed(&ones4), DesignColumn::Generated(&p_err)],
            &y_tight,
            1,
            "stage2_tight_err",
        )
        .unwrap();
        assert!(matches!(
            est_tight.infer(&hc0),
            Err(SoError::NumericalInstability(_))
        ));

        // 6. Exact single-f64 Stage-1 predictions (`values_lo == None`) still preserve two-part
        //    residual subtraction in `residual_mean_estimate` via error-free `two_sum(yi, -pi)`.
        let y_neg_b53 = [-b53; 4];
        let st_neg = OlsModel::fit_stage(&rows4, x_int.as_ref(), &y_neg_b53, "neg_b53").unwrap();
        let pred_neg = st_neg.predict(&rows4, x_int.as_ref()).unwrap();
        assert!(pred_neg.values_lo().is_none());
        let res_neg = residual_mean_estimate(&pred_neg, &[0.5, 0.75, 0.5, 0.75]).unwrap();
        let out_neg = res_neg.infer(&hc0.with_null(b53)).unwrap();
        assert_eq!(out_neg.status, InferenceStatus::Ok);
        assert_rel_or_abs(
            out_neg.std_error.unwrap(),
            0.0625,
            1e-14,
            1e-14,
            "two_sum SE",
        );
        assert_rel_or_abs(out_neg.statistic.unwrap(), 10.0, 1e-13, 1e-13, "two_sum z");

        // 7. Unshifted exact binary-fraction Stage 1 (`coeffs = [-0.25, 1.0]`) evaluated on
        //    disparate-scale covariates `X_E` retains two-part predictions in `OlsStage::predict`.
        let y_mixed = [-0.25, -0.25, 0.75, 0.75];
        let st_mixed = OlsModel::fit_stage(&rows4, x_bin.as_ref(), &y_mixed, "mixed_bin").unwrap();
        let x_eval_big = Mat::from_fn(4, 2, |i, j| {
            if j == 0 {
                if i % 2 == 0 { 1.0 } else { 2.0 }
            } else {
                b53
            }
        });
        let pred_big = st_mixed.predict(&rows4, x_eval_big.as_ref()).unwrap();
        assert_eq!(pred_big.values_lo(), Some(&[-0.25, -0.5, -0.25, -0.5][..]));
        let mg_big = mean_generated(&pred_big)
            .unwrap()
            .infer(&hc0.with_null(b53))
            .unwrap();
        assert_eq!(mg_big.status, InferenceStatus::Ok);
        assert_rel_or_abs(
            mg_big.std_error.unwrap(),
            0.0625,
            1e-14,
            1e-14,
            "mixed mg SE",
        );
        assert_rel_or_abs(mg_big.statistic.unwrap(), -6.0, 1e-13, 1e-13, "mixed mg z");
        let rm_big = residual_mean_estimate(&pred_big, &[b53; 4])
            .unwrap()
            .infer(&hc0)
            .unwrap();
        assert_eq!(rm_big.status, InferenceStatus::Ok);
        assert_rel_or_abs(rm_big.estimate, 0.375, 1e-14, 1e-14, "mixed rm pt");
        assert_rel_or_abs(
            rm_big.std_error.unwrap(),
            0.0625,
            1e-14,
            1e-14,
            "mixed rm SE",
        );
        assert_rel_or_abs(rm_big.statistic.unwrap(), 6.0, 1e-13, 1e-13, "mixed rm z");
    }

    #[test]
    fn phase2_extreme_scale_underflow_fails_loudly_instead_of_dropping_stage1_variance() {
        // 6-unit Stage-1 (`X1 = [1, x1, x2]`) + Stage-2 (`W = [1, p]`) with gamma_1 = 0:
        // At S = 1.0, Stage-1 uncertainty raises HC0 SE from 0.578648 (naive) to 0.911136 (exact).
        // At S = 1e165, `h_1` underflows to 0.0 in f64; StatOxide must fail loudly with
        // `NumericalInstability` instead of silently dropping 100% of Stage-1 variance.
        let s6 = Sample::new(&[1, 2, 3, 4, 5, 6], Some(&[0, 0, 1, 1, 2, 2])).unwrap();
        let rows6 = s6.rows();
        let x1 = [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0];
        let x2 = [1.0, -1.0, 0.0, 1.0, 0.0, -1.0];
        let x_stage1 = Mat::from_fn(6, 3, |i, j| match j {
            0 => 1.0,
            1 => x1[i],
            _ => x2[i],
        });
        // Exact residuals via orthogonal projections onto X1 and [1, p_unit]:
        let p_unit: [f64; 6] = std::array::from_fn(|i| 1.0 + 1.5 * x1[i] - 0.8 * x2[i]);
        let raw_r1 = [1.0, -0.5, 0.8, -1.2, 0.7, -0.3];
        let r1 = OlsModel::fit(x_stage1.as_ref(), &raw_r1, None)
            .unwrap()
            .residuals;
        let w_unit = Mat::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { p_unit[i] });
        let raw_e2 = [0.5, -1.1, 0.9, -0.4, -0.6, 0.8];
        let e2 = OlsModel::fit(w_unit.as_ref(), &raw_e2, None)
            .unwrap()
            .residuals;
        let d_unit: Vec<f64> = (0..6).map(|i| p_unit[i] + 15.0 * r1[i]).collect();
        let y_unit: Vec<f64> = (0..6).map(|i| 3.0 + 5.0 * e2[i]).collect();
        let ones6 = [1.0; 6];

        // Unit scale S = 1.0 matches exact multi-stage HC0 SE (~0.911136, vs naive 0.578648).
        let st_unit = OlsModel::fit_stage(&rows6, x_stage1.as_ref(), &d_unit, "s1_unit").unwrap();
        let p_u = st_unit.predict(&rows6, x_stage1.as_ref()).unwrap();
        let est_unit = OlsModel::estimate_columns(
            &rows6,
            &[DesignColumn::Fixed(&ones6), DesignColumn::Generated(&p_u)],
            &y_unit,
            1,
            "s2_unit",
        )
        .unwrap();
        let est_naive = OlsModel::estimate_columns(
            &rows6,
            &[
                DesignColumn::Fixed(&ones6),
                DesignColumn::Fixed(p_u.values()),
            ],
            &y_unit,
            1,
            "s2_naive",
        )
        .unwrap();
        let se_unit = est_unit
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        let se_naive = est_naive
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        assert!(
            (se_unit - 0.911_136).abs() < 1e-4 && (se_naive - 0.578_648).abs() < 1e-4,
            "unit-scale HC0 SE mismatch: exact={se_unit}, naive={se_naive}"
        );

        // Extreme scale S = 1e165 with matching-scale intercept column keeps W full-rank in
        // ColPivQrSolver while causing `h_1` to underflow to 0.0; must fail loudly with
        // NumericalInstability instead of silently dropping Stage-1 variance.
        let scale = 1e165_f64;
        let d_big: Vec<f64> = d_unit.iter().map(|&v| v * scale).collect();
        let y_big: Vec<f64> = y_unit.iter().map(|&v| v * scale).collect();
        let scaled_ones6 = [scale; 6];
        let st_big = OlsModel::fit_stage(&rows6, x_stage1.as_ref(), &d_big, "s1_big").unwrap();
        let p_big = st_big.predict(&rows6, x_stage1.as_ref()).unwrap();
        assert!(matches!(
            OlsModel::estimate_columns(
                &rows6,
                &[
                    DesignColumn::Fixed(&scaled_ones6),
                    DesignColumn::Generated(&p_big),
                ],
                &y_big,
                1,
                "s2_big",
            ),
            Err(SoError::NumericalInstability(_))
        ));

        // Direct pullback nonzero adjoint product underflow (1e-200 * 1e-200 == 0.0) fails loudly.
        let x_tiny = Mat::from_fn(6, 3, |_, _| 1e-200_f64);
        let p_tiny = st_unit.predict(&rows6, x_tiny.as_ref()).unwrap();
        assert!(matches!(
            p_tiny.pullback(&[1e-200; 6]),
            Err(SoError::NumericalInstability(_))
        ));
    }

    #[test]
    fn phase2_stage1_reparameterization_invariance_end_to_end() {
        use statoxide::stats::residual_mean_estimate;

        let ids: [i64; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let clusters: [i64; 10] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
        let t: [f64; 10] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let d0: [f64; 10] = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let y: [f64; 10] = [3.1, 4.9, 1.2, 2.8, 2.0, 3.6, 5.4, 7.1, 6.2, 8.3];

        let sample = Sample::new(&ids, Some(&clusters)).unwrap();
        let full = sample.rows();
        let eval_rows = sample.select(&ids[2..]).unwrap();
        let x_a = Mat::from_fn(10, 3, |i, j| match j {
            0 => 1.0,
            1 => t[i],
            _ => d0[i],
        });
        let x_b = Mat::from_fn(10, 3, |i, j| match j {
            0 => 1.0,
            1 => t[i],
            _ => 1.0 - d0[i],
        });
        let st_a = OlsModel::fit_stage(&full, x_a.as_ref(), &y, "reparam_a").unwrap();
        let st_b = OlsModel::fit_stage(&full, x_b.as_ref(), &y, "reparam_b").unwrap();

        let p_a = st_a
            .predict(
                &eval_rows,
                Mat::from_fn(8, 3, |r, c| x_a[(r + 2, c)]).as_ref(),
            )
            .unwrap();
        let p_b = st_b
            .predict(
                &eval_rows,
                Mat::from_fn(8, 3, |r, c| x_b[(r + 2, c)]).as_ref(),
            )
            .unwrap();
        let res_a = residual_mean_estimate(&p_a, &y[2..]).unwrap();
        let res_b = residual_mean_estimate(&p_b, &y[2..]).unwrap();

        let cr0 = InferenceRequest::new(InferenceVcov::Cr0);
        let out_a = res_a.infer(&cr0).unwrap();
        let out_b = res_b.infer(&cr0).unwrap();
        assert_eq!(out_a.status, InferenceStatus::Ok);
        assert_eq!(out_b.status, InferenceStatus::Ok);
        assert_rel_or_abs(out_a.estimate, out_b.estimate, 1e-13, 1e-13, "reparam pt");
        assert_rel_or_abs(
            out_a.std_error.unwrap(),
            out_b.std_error.unwrap(),
            1e-13,
            1e-13,
            "reparam CR0 SE",
        );
    }
}

#[cfg(all(
    feature = "infer",
    feature = "stats",
    feature = "reg",
    feature = "linalg"
))]
mod phase2e_prelude {
    use std::sync::Arc;

    use statoxide::prelude::*;

    struct PreludeZeroPullback {
        rows: Rows,
        stage_id: StageIdentity,
    }

    impl UpstreamPullback for PreludeZeroPullback {
        fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
            let signed = vec![0.0; self.rows.len().min(adjoint.len()).max(self.rows.len())];
            Estimate::from_upstream_pullback(&self.rows, &self.stage_id, &signed, "prelude_ext")
        }
    }

    #[test]
    fn phase2e_prelude_reexports_and_stage_helpers_smoke() {
        let ids: [i64; 8] = [41, 9, 70, 18, 23, 88, 4, 55];
        let site: [i64; 8] = [8, 8, 2, 2, 7, 7, 3, 3];
        let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let x1 = [-1.5, -0.5, 0.5, 1.5, -1.0, 0.0, 1.0, 2.0];
        let y_lin = [4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0];
        let y_bin = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0];

        let sample = Sample::new(&ids, Some(&site)).unwrap();
        let rows = sample.rows();
        let table = Table::from_columns([
            ("id", OwnedColumn::I64(ids.to_vec())),
            ("site", OwnedColumn::I64(site.to_vec())),
            ("t", OwnedColumn::F64(t.to_vec())),
            ("x1", OwnedColumn::F64(x1.to_vec())),
            ("y_lin", OwnedColumn::F64(y_lin.to_vec())),
            ("y_bin", OwnedColumn::F64(y_bin.to_vec())),
        ])
        .unwrap();

        // 1. OlsStage formula & array constructors + same_stage + predictor_columns
        let ols_f: OlsStage =
            OlsModel::fit_stage_formula(&rows, &table.as_view(), "y_lin ~ t + x1").unwrap();
        let ols_f_clone = ols_f.clone();
        let ols_f_refit =
            OlsModel::fit_stage_formula(&rows, &table.as_view(), "y_lin ~ t + x1").unwrap();
        assert!(ols_f.same_stage(&ols_f_clone));
        assert!(!ols_f.same_stage(&ols_f_refit));
        assert_eq!(ols_f.predictor_columns(), Some(vec!["t", "x1"]));

        let x_mat = Mat::from_fn(8, 3, |i, j| match j {
            0 => 1.0,
            1 => t[i],
            _ => x1[i],
        });
        let ols_xy: OlsStage =
            OlsModel::fit_stage(&rows, x_mat.as_ref(), &y_lin, "ols_xy").unwrap();
        assert!(ols_xy.same_stage(&ols_xy.clone()));
        assert!(!ols_xy.same_stage(&ols_f));
        assert_eq!(ols_xy.predictor_columns(), None);

        // 2. LogitStage formula & array constructors + same_stage + predictor_columns
        let logit_f: LogitStage =
            LogitModel::fit_stage_formula(&rows, &table.as_view(), "y_bin ~ t + x1").unwrap();
        let logit_f_clone = logit_f.clone();
        let logit_f_refit =
            LogitModel::fit_stage_formula(&rows, &table.as_view(), "y_bin ~ t + x1").unwrap();
        assert!(logit_f.same_stage(&logit_f_clone));
        assert!(!logit_f.same_stage(&logit_f_refit));
        assert_eq!(logit_f.predictor_columns(), Some(vec!["t", "x1"]));

        let logit_xy: LogitStage =
            LogitModel::fit_stage(&rows, x_mat.as_ref(), &y_bin, "logit_xy").unwrap();
        assert_eq!(logit_xy.predictor_columns(), None);

        // 3. GeneratedColumn, mean_generated, residual_mean_estimate, residual_mean_table, DesignColumn
        let pred_ols: GeneratedColumn = ols_f.predict_table(&rows, &table.as_view()).unwrap();
        let pred_logit: GeneratedColumn = logit_f.predict_table(&rows, &table.as_view()).unwrap();
        let m_ols = mean_generated(&pred_ols).unwrap();
        let r_ols_vec = residual_mean_estimate(&pred_ols, &y_lin).unwrap();
        let r_ols_tbl = residual_mean_table(&pred_ols, &table.as_view(), "y_lin").unwrap();
        assert!((r_ols_vec.value() - r_ols_tbl.value()).abs() <= 1e-15);

        let ones = [1.0; 8];
        let s2 = OlsModel::estimate_columns(
            &rows,
            &[
                DesignColumn::Fixed(&ones),
                DesignColumn::Generated(&pred_logit),
            ],
            &y_lin,
            1,
            "s2_prelude",
        )
        .unwrap();
        let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
        assert_eq!(m_ols.infer(&hc0).unwrap().status, InferenceStatus::Ok);
        assert_eq!(s2.infer(&hc0).unwrap().status, InferenceStatus::Ok);

        // 4. StageIdentity & UpstreamPullback directly from prelude
        let sid = StageIdentity::new();
        assert!(sid.same_stage(&sid.clone()));
        let ext_col = GeneratedColumn::new(
            rows.clone(),
            y_lin.to_vec(),
            "ext_zero",
            Arc::new(PreludeZeroPullback {
                rows: rows.clone(),
                stage_id: sid,
            }),
        )
        .unwrap();
        assert_eq!(
            mean_generated(&ext_col)
                .unwrap()
                .infer(&hc0)
                .unwrap()
                .status,
            InferenceStatus::Ok
        );

        // 5. Lossy i64 (> ±2^53) columns rejected loudly in fit_stage_formula and predict_table
        //    (while exact ±2^53 integer values remain accepted).
        let exact_lim: i64 = 1_i64 << 53;
        let lossy_pos: i64 = exact_lim + 1;
        let lossy_neg: i64 = -exact_lim - 1;

        let tbl_exact_i64 = Table::from_columns([
            ("id", OwnedColumn::I64(ids.to_vec())),
            (
                "x_exact",
                OwnedColumn::I64(vec![exact_lim, -exact_lim, 0, 1, 2, -2, 3, -3]),
            ),
            ("y_bin", OwnedColumn::F64(y_bin.to_vec())),
            ("y_lin", OwnedColumn::F64(y_lin.to_vec())),
        ])
        .unwrap();
        assert!(
            OlsModel::fit_stage_formula(&rows, &tbl_exact_i64.as_view(), "y_lin ~ x_exact").is_ok()
        );

        let tbl_lossy_x = Table::from_columns([
            ("id", OwnedColumn::I64(ids.to_vec())),
            ("t", OwnedColumn::F64(t.to_vec())),
            ("x1", OwnedColumn::I64(vec![lossy_pos, 0, 1, 2, 3, 4, 5, 6])),
            ("y_lin", OwnedColumn::F64(y_lin.to_vec())),
            ("y_bin", OwnedColumn::F64(y_bin.to_vec())),
        ])
        .unwrap();
        assert!(matches!(
            OlsModel::fit_stage_formula(&rows, &tbl_lossy_x.as_view(), "y_lin ~ t + x1"),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            LogitModel::fit_stage_formula(&rows, &tbl_lossy_x.as_view(), "y_bin ~ t + x1"),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            ols_f.predict_table(&rows, &tbl_lossy_x.as_view()),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            logit_f.predict_table(&rows, &tbl_lossy_x.as_view()),
            Err(SoError::InvalidInput(_))
        ));

        let tbl_lossy_y = Table::from_columns([
            ("id", OwnedColumn::I64(ids.to_vec())),
            ("t", OwnedColumn::F64(t.to_vec())),
            ("x1", OwnedColumn::F64(x1.to_vec())),
            (
                "y_lossy",
                OwnedColumn::I64(vec![lossy_neg, 1, 2, 3, 4, 5, 6, 7]),
            ),
        ])
        .unwrap();
        assert!(matches!(
            OlsModel::fit_stage_formula(&rows, &tbl_lossy_y.as_view(), "y_lossy ~ t + x1"),
            Err(SoError::InvalidInput(_))
        ));
    }
}
