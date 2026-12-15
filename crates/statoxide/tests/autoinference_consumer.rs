//! Pure-public Rust consumer integration tests for StatOxide AutoInference (Step 3).
//!
//! Uses only the public `statoxide` umbrella facade (`statoxide::prelude::*`) with zero
//! private or internal crate access.

#![allow(
    clippy::unwrap_used,
    reason = "integration tests unwrap validated synthetic fixtures and check exact assertions"
)]

#[cfg(feature = "infer")]
#[test]
fn infer_only_feature_exposes_protocol_without_domain_crates() {
    use statoxide::prelude::*;

    let sample = Sample::new(&[10, 20, 30, 40], Some(&[1, 1, 2, 2])).unwrap();
    let rows = sample.rows();
    let a = Estimate::from_contributions(&rows, 2.0, &[0.5, -0.5, 0.25, -0.25], "a").unwrap();
    let b = Estimate::from_contributions(&rows, 5.0, &[0.25, -0.25, 0.5, -0.5], "b").unwrap();
    let diff = b.try_sub(&a).unwrap();

    // Drop source handles before inference.
    drop((a, b, rows, sample));

    let hc0 = diff
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    assert_eq!(hc0.status, InferenceStatus::Ok);
    assert!((hc0.estimate - 3.0).abs() < 1e-15);
    // diff contributions: [-0.25, 0.25, 0.25, -0.25] => HC0 var = 4 * 0.0625 = 0.25.
    assert!((hc0.std_error.unwrap() - 0.5).abs() < 1e-14);

    // Cluster sums: [0, 0] => exact cancellation -> Degenerate.
    let cr0 = diff
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_eq!(cr0.status, InferenceStatus::Degenerate);
    assert_eq!(cr0.std_error, Some(0.0));
}

#[cfg(all(feature = "infer", feature = "stats", feature = "reg"))]
mod full_producers {
    use statoxide::prelude::*;

    fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
        assert!(
            (actual - expected).abs() <= tol,
            "{label}: expected {expected:.15}, got {actual:.15} (abs diff {:.3e} > {tol:.1e})",
            (actual - expected).abs()
        );
    }

    fn variance_of(est: &Estimate, vcov: InferenceVcov) -> f64 {
        let out = est.infer(&InferenceRequest::new(vcov)).unwrap();
        assert_eq!(out.status, InferenceStatus::Ok);
        let se = out.std_error.unwrap();
        se * se
    }

    fn cov_via_polarization(a: &Estimate, b: &Estimate, vcov: InferenceVcov) -> f64 {
        let sum = a.try_add(b).unwrap();
        0.5 * (variance_of(&sum, vcov) - variance_of(a, vcov) - variance_of(b, vcov))
    }

    struct EightRowFixture {
        ids: [i64; 8],
        site: [i64; 8],
        t: [f64; 8],
        y7: [f64; 8],
        late: [f64; 8],
        y30: [f64; 8],
    }

    fn build_eight_row_fixture() -> EightRowFixture {
        let ids = [41, 9, 70, 18, 23, 88, 4, 55];
        let site = [8, 8, 2, 2, 7, 7, 3, 3];
        let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let y7 = [4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0];
        let late = [2.0, 4.0, 6.0, 5.0, 4.0, 9.0, 4.0, 6.0];
        let mut y30 = [0.0; 8];
        for i in 0..8 {
            y30[i] = y7[i] + late[i];
        }
        EightRowFixture {
            ids,
            site,
            t,
            y7,
            late,
            y30,
        }
    }

    #[test]
    fn eight_row_shared_sample_demo_real_producers_and_source_drop() {
        let (lift, delta, direct_late, m_ctrl, m_trt) = {
            let EightRowFixture {
                ids,
                site,
                t,
                y7,
                late,
                y30,
            } = build_eight_row_fixture();
            let table = Table::from_columns([
                ("id", OwnedColumn::I64(ids.to_vec())),
                ("t", OwnedColumn::F64(t.to_vec())),
                ("y7", OwnedColumn::F64(y7.to_vec())),
                ("y30", OwnedColumn::F64(y30.to_vec())),
                ("late", OwnedColumn::F64(late.to_vec())),
            ])
            .unwrap();
            let view = table.as_view();

            let sample = Sample::new(&ids, Some(&site)).unwrap();
            let rows = sample.rows();
            rows.verify_table_ids(&view, "id").unwrap();

            let a = OlsModel::estimate_formula(&rows, &view, "y7 ~ t", "t").unwrap();
            let b = OlsModel::estimate_formula(&rows, &view, "y30 ~ t", "t").unwrap();
            let direct_late = OlsModel::estimate_formula(&rows, &view, "late ~ t", "t").unwrap();

            let ctrl_mask: Vec<bool> = t.iter().map(|&ti| ti == 0.0).collect();
            let trt_mask: Vec<bool> = t.iter().map(|&ti| ti == 1.0).collect();
            let ctrl_rows = rows.filter(&ctrl_mask).unwrap();
            let trt_rows = rows.filter(&trt_mask).unwrap();
            let late_ctrl: Vec<f64> = late
                .iter()
                .zip(ctrl_mask.iter())
                .filter_map(|(&v, &keep)| keep.then_some(v))
                .collect();
            let late_trt: Vec<f64> = late
                .iter()
                .zip(trt_mask.iter())
                .filter_map(|(&v, &keep)| keep.then_some(v))
                .collect();

            let m_ctrl = mean_estimate(&ctrl_rows, &late_ctrl).unwrap();
            let m_trt = mean_estimate(&trt_rows, &late_trt).unwrap();

            assert_close(a.value(), 2.0, 1e-12, "a");
            assert_close(b.value(), 4.0, 1e-12, "b");
            assert_close(m_ctrl.value(), 4.0, 1e-12, "m_ctrl");

            // Check full 3x3 joint covariance matrix for (a, b, m) under HC0 and CR0.
            assert_close(
                variance_of(&a, InferenceVcov::Hc0),
                46.0 / 16.0,
                1e-12,
                "V_hc0(a)",
            );
            assert_close(
                variance_of(&b, InferenceVcov::Hc0),
                106.0 / 16.0,
                1e-12,
                "V_hc0(b)",
            );
            assert_close(
                variance_of(&m_ctrl, InferenceVcov::Hc0),
                8.0 / 16.0,
                1e-12,
                "V_hc0(m)",
            );
            assert_close(
                cov_via_polarization(&a, &b, InferenceVcov::Hc0),
                65.0 / 16.0,
                1e-12,
                "Cov_hc0(a,b)",
            );
            assert_close(
                cov_via_polarization(&a, &m_ctrl, InferenceVcov::Hc0),
                -8.0 / 16.0,
                1e-12,
                "Cov_hc0(a,m)",
            );
            assert_close(
                cov_via_polarization(&b, &m_ctrl, InferenceVcov::Hc0),
                -16.0 / 16.0,
                1e-12,
                "Cov_hc0(b,m)",
            );

            assert_close(
                variance_of(&a, InferenceVcov::Cr0),
                6.0 / 16.0,
                1e-12,
                "V_cr0(a)",
            );
            assert_close(
                variance_of(&b, InferenceVcov::Cr0),
                42.0 / 16.0,
                1e-12,
                "V_cr0(b)",
            );
            assert_close(
                variance_of(&m_ctrl, InferenceVcov::Cr0),
                8.0 / 16.0,
                1e-12,
                "V_cr0(m)",
            );
            assert_close(
                cov_via_polarization(&a, &b, InferenceVcov::Cr0),
                15.0 / 16.0,
                1e-12,
                "Cov_cr0(a,b)",
            );
            assert_close(
                cov_via_polarization(&a, &m_ctrl, InferenceVcov::Cr0),
                0.0,
                1e-12,
                "Cov_cr0(a,m)",
            );
            assert_close(
                cov_via_polarization(&b, &m_ctrl, InferenceVcov::Cr0),
                -6.0 / 16.0,
                1e-12,
                "Cov_cr0(b,m)",
            );

            let delta = b.try_sub(&a).unwrap();
            let lift = delta.try_div(&m_ctrl).unwrap();
            // `table`, `sample`, `rows`, `a`, `b` are all dropped on scope exit.
            (lift, delta, direct_late, m_ctrl, m_trt)
        };

        // Repeated inference and explanation after dropping all source objects (zero refitting).
        let lift_hc0 = lift
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap();
        let lift_cr0 = lift
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap();
        let audit_cr0 = lift
            .explain(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap();

        assert_eq!(lift_hc0.status, InferenceStatus::Ok);
        assert_eq!(lift_cr0.status, InferenceStatus::Ok);
        assert_close(lift_hc0.estimate, 0.5, 1e-12, "lift point HC0");
        assert_close(lift_cr0.estimate, 0.5, 1e-12, "lift point CR0");
        assert_close(
            lift_hc0.std_error.unwrap().powi(2),
            1.0 / 8.0,
            1e-12,
            "lift HC0 var",
        );
        assert_close(
            lift_cr0.std_error.unwrap().powi(2),
            13.0 / 128.0,
            1e-12,
            "lift CR0 var",
        );

        assert_eq!(audit_cr0.n_root, 8);
        assert_eq!(audit_cr0.union_support_len, 8);
        assert_eq!(audit_cr0.union_active_clusters, Some(4));
        assert_eq!(audit_cr0.leaves.len(), 3);
        assert_eq!(audit_cr0.denominator_checks.len(), 1);
        assert!(audit_cr0.denominator_checks[0].stable);

        // Delta matches direct `late ~ t` fit identically on both designs.
        assert_close(delta.value(), direct_late.value(), 1e-12, "delta vs direct");
        assert_close(
            variance_of(&delta, InferenceVcov::Hc0),
            11.0 / 8.0,
            1e-12,
            "delta HC0",
        );
        assert_close(
            variance_of(&delta, InferenceVcov::Cr0),
            9.0 / 8.0,
            1e-12,
            "delta CR0",
        );
        assert_close(
            variance_of(&direct_late, InferenceVcov::Hc0),
            11.0 / 8.0,
            1e-12,
            "direct HC0",
        );
        assert_close(
            variance_of(&direct_late, InferenceVcov::Cr0),
            9.0 / 8.0,
            1e-12,
            "direct CR0",
        );

        // Disjoint control and treated `late` means have covariance 0 (HC0) and 1/8 (CR0).
        assert_close(
            cov_via_polarization(&m_ctrl, &m_trt, InferenceVcov::Hc0),
            0.0,
            1e-12,
            "disjoint HC0 cov",
        );
        assert_close(
            cov_via_polarization(&m_ctrl, &m_trt, InferenceVcov::Cr0),
            1.0 / 8.0,
            1e-12,
            "disjoint CR0 cov",
        );
    }

    #[test]
    fn partial_overlap_shuffled_select_filter_formula_and_id_guard() {
        let EightRowFixture {
            ids,
            site,
            t,
            y7,
            y30,
            ..
        } = build_eight_row_fixture();
        let sample = Sample::new(&ids, Some(&site)).unwrap();

        // Subset A: first 6 rows `[41, 9, 70, 18, 23, 88]`, fit `y7 ~ t`.
        let rows_a = sample.select(&ids[..6]).unwrap();
        let tbl_a = Table::from_columns([
            ("id", OwnedColumn::I64(ids[..6].to_vec())),
            ("t", OwnedColumn::F64(t[..6].to_vec())),
            ("y7", OwnedColumn::F64(y7[..6].to_vec())),
        ])
        .unwrap();
        rows_a.verify_table_ids(&tbl_a.as_view(), "id").unwrap();
        let u = OlsModel::estimate_formula(&rows_a, &tbl_a.as_view(), "y7 ~ t", "t").unwrap();

        // Subset B: select 7 shuffled rows including row 0 (id=41), then filter out row 0
        // so the remaining 6 rows are a non-trivial permutation of the last 6 root rows
        // `[55, 70, 88, 4, 18, 23]`.
        let perm7_root_idx = [7usize, 2, 0, 5, 6, 3, 4];
        let perm7_ids: Vec<i64> = perm7_root_idx.iter().map(|&i| ids[i]).collect();
        let rows_b7 = sample.select(&perm7_ids).unwrap();
        let keep_mask = [true, true, false, true, true, true, true];
        let rows_b = rows_b7.filter(&keep_mask).unwrap();

        let kept_root_idx: Vec<usize> = perm7_root_idx
            .iter()
            .zip(keep_mask.iter())
            .filter_map(|(&idx, &keep)| keep.then_some(idx))
            .collect();
        let b_ids: Vec<i64> = kept_root_idx.iter().map(|&i| ids[i]).collect();
        let b_t: Vec<f64> = kept_root_idx.iter().map(|&i| t[i]).collect();
        let b_y7: Vec<f64> = kept_root_idx.iter().map(|&i| y7[i]).collect();
        let b_y30: Vec<f64> = kept_root_idx.iter().map(|&i| y30[i]).collect();

        let tbl_b = Table::from_columns([
            ("id", OwnedColumn::I64(b_ids.clone())),
            ("t", OwnedColumn::F64(b_t)),
            ("y7", OwnedColumn::F64(b_y7)),
            ("y30", OwnedColumn::F64(b_y30)),
        ])
        .unwrap();
        rows_b.verify_table_ids(&tbl_b.as_view(), "id").unwrap();

        // Wrong ID ordering must fail immediately at verify_table_ids.
        let mut wrong_ids = b_ids;
        wrong_ids.swap(0, 1);
        let tbl_wrong = Table::from_columns([("id", OwnedColumn::I64(wrong_ids))]).unwrap();
        assert!(matches!(
            rows_b.verify_table_ids(&tbl_wrong.as_view(), "id"),
            Err(SoError::InvalidInput(_))
        ));

        let v = OlsModel::estimate_formula(&rows_b, &tbl_b.as_view(), "y30 ~ t + y7", "t").unwrap();
        let diff = v.try_sub(&u).unwrap();

        assert_close(u.value(), 2.0, 1e-12, "u");
        assert_close(v.value(), 221.0 / 114.0, 1e-12, "v");
        assert_close(diff.value(), -7.0 / 114.0, 1e-12, "v - u");

        assert_close(
            variance_of(&u, InferenceVcov::Hc0),
            22.0 / 9.0,
            1e-12,
            "V_hc0(u)",
        );
        assert_close(
            variance_of(&u, InferenceVcov::Cr0),
            2.0 / 3.0,
            1e-12,
            "V_cr0(u)",
        );
        assert_close(
            variance_of(&v, InferenceVcov::Hc0),
            61_932_271.0 / 28_149_336.0,
            1e-12,
            "V_hc0(v)",
        );
        assert_close(
            variance_of(&v, InferenceVcov::Cr0),
            83_914_903.0 / 28_149_336.0,
            1e-12,
            "V_cr0(v)",
        );
        assert_close(
            cov_via_polarization(&u, &v, InferenceVcov::Hc0),
            11_653.0 / 19_494.0,
            1e-12,
            "Cov_hc0(u,v)",
        );
        assert_close(
            cov_via_polarization(&u, &v, InferenceVcov::Cr0),
            20_761.0 / 19_494.0,
            1e-12,
            "Cov_cr0(u,v)",
        );
        assert_close(
            variance_of(&diff, InferenceVcov::Hc0),
            97_087_895.0 / 28_149_336.0,
            1e-12,
            "V_hc0(v-u)",
        );
        assert_close(
            variance_of(&diff, InferenceVcov::Cr0),
            42_723_359.0 / 28_149_336.0,
            1e-12,
            "V_cr0(v-u)",
        );
    }

    #[test]
    fn single_cluster_arm_and_irrelevant_column_drop_via_umbrella() {
        let ids = [1, 2, 3, 4, 5, 6, 7, 8];
        let clusters = [0, 0, 1, 1, 2, 2, 3, 3];
        let t = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let y = [1.0, 3.0, 3.0, 5.0, 5.0, 7.0, 7.0, 9.0];
        let tbl = Table::from_columns([
            ("id", OwnedColumn::I64(ids.to_vec())),
            ("t", OwnedColumn::F64(t.to_vec())),
            ("y", OwnedColumn::F64(y.to_vec())),
        ])
        .unwrap();
        let sample = Sample::new(&ids, Some(&clusters)).unwrap();
        let rows = sample.rows();

        // 1. Two-mean difference and OLS slope agree on point=4, HC0 var=10/9, and BOTH reject CR0.
        let ctrl_rows = rows
            .filter(&[true, true, false, false, false, false, false, false])
            .unwrap();
        let trt_rows = rows
            .filter(&[false, false, true, true, true, true, true, true])
            .unwrap();
        let mean_diff = mean_estimate(&trt_rows, &y[2..])
            .unwrap()
            .try_sub(&mean_estimate(&ctrl_rows, &y[..2]).unwrap())
            .unwrap();
        let ols_slope = OlsModel::estimate_formula(&rows, &tbl.as_view(), "y ~ t", "t").unwrap();

        for (name, est) in [("mean_diff", &mean_diff), ("ols_slope", &ols_slope)] {
            assert_close(est.value(), 4.0, 1e-12, name);
            assert_close(
                variance_of(est, InferenceVcov::Hc0),
                10.0 / 9.0,
                1e-12,
                name,
            );
            assert!(
                matches!(
                    est.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
                    Err(SoError::InsufficientObservations { .. })
                ),
                "{name} must reject CR0 when control arm has 1 cluster"
            );
        }

        // 2. Dropping cluster 0 loses rank only on irrelevant control column `d0`:
        //    clusters 1 & 2 identify control without `d0`, clusters 3 & 4 identify treated,
        //    so target slope `t` remains estimable after dropping any single cluster while `d0` rejects CR0.
        let s10 = Sample::new(
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            Some(&[0, 0, 1, 1, 2, 2, 3, 3, 4, 4]),
        )
        .unwrap();
        let rows10 = s10.rows();
        let t_bal = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let d0 = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let y_bal = [2.0, 4.0, 1.0, 5.0, 3.0, 5.0, 6.0, 8.0, 7.0, 11.0];
        let tbl_bal = Table::from_columns([
            ("y", OwnedColumn::F64(y_bal.to_vec())),
            ("t", OwnedColumn::F64(t_bal.to_vec())),
            ("d0", OwnedColumn::F64(d0.to_vec())),
        ])
        .unwrap();
        let t_est =
            OlsModel::estimate_formula(&rows10, &tbl_bal.as_view(), "y ~ t + d0", "t").unwrap();
        let d0_est =
            OlsModel::estimate_formula(&rows10, &tbl_bal.as_view(), "y ~ t + d0", "d0").unwrap();
        assert_eq!(
            t_est
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap()
                .status,
            InferenceStatus::Ok
        );
        assert_eq!(
            d0_est
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .status,
            InferenceStatus::Ok
        );
        assert!(matches!(
            d0_est.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
            Err(SoError::InsufficientObservations { .. })
        ));
    }

    #[test]
    fn external_public_consumer_ratio_composed_with_ols_and_design_level_switches() {
        // Part A: Well-separated denominator direct-contribution ratio `mean(x) / mean(y)`
        // constructed via `Estimate::from_contributions` alone, composed with built-in OLS,
        // and compared against `(mean_estimate(x) / mean_estimate(y)) - ols` on HC0 and CR0.
        let EightRowFixture {
            ids,
            site,
            t,
            y7,
            late,
            y30,
        } = build_eight_row_fixture();
        let sample = Sample::new(&ids, Some(&site)).unwrap();
        let rows = sample.rows();
        let tbl = Table::from_columns([
            ("y7", OwnedColumn::F64(y7.to_vec())),
            ("y30", OwnedColumn::F64(y30.to_vec())),
            ("t", OwnedColumn::F64(t.to_vec())),
        ])
        .unwrap();
        let ols_b = OlsModel::estimate_formula(&rows, &tbl.as_view(), "y30 ~ t", "t").unwrap();

        let n = y7.len() as f64;
        let x_bar = late.iter().sum::<f64>() / n;
        let y_bar = y7.iter().sum::<f64>() / n;
        let r_hat = x_bar / y_bar;
        let direct_c: Vec<f64> = late
            .iter()
            .zip(y7.iter())
            .map(|(&xi, &yi)| (xi - r_hat * yi) / (n * y_bar))
            .collect();
        let custom_ratio =
            Estimate::from_contributions(&rows, r_hat, &direct_c, "custom_ratio").unwrap();
        let native_ratio = mean_estimate(&rows, &late)
            .unwrap()
            .try_div(&mean_estimate(&rows, &y7).unwrap())
            .unwrap();

        let custom_contrast = custom_ratio.try_sub(&ols_b).unwrap();
        let native_contrast = native_ratio.try_sub(&ols_b).unwrap();
        assert_close(
            custom_contrast.value(),
            native_contrast.value(),
            1e-13,
            "custom vs native ratio - ols",
        );
        for vcov in [InferenceVcov::Hc0, InferenceVcov::Cr0] {
            let c_inf = custom_contrast.infer(&InferenceRequest::new(vcov)).unwrap();
            let n_inf = native_contrast.infer(&InferenceRequest::new(vcov)).unwrap();
            assert_eq!(c_inf.status, InferenceStatus::Ok);
            assert_eq!(n_inf.status, InferenceStatus::Ok);
            assert_close(
                c_inf.std_error.unwrap(),
                n_inf.std_error.unwrap(),
                1e-12,
                "custom vs native SE",
            );
        }

        // Part B: Step 3 design & confidence-level switching table (`step3.md` Section 1).
        // 4 rows, clusters [0, 0, 1, 1], x = [1.25; 4], y = [2.25, 2.25, 0.25, 0.25].
        // Point r = 1.0, y_bar = 1.25, HC0 SE(y_bar) = 0.5, CR0 SE(y_bar) = sqrt(0.5).
        let s4 = Sample::new(&[1, 2, 3, 4], Some(&[0, 0, 1, 1])).unwrap();
        let r4 = s4.rows();
        let x4 = [1.25, 1.25, 1.25, 1.25];
        let y4 = [2.25, 2.25, 0.25, 0.25];
        let w4 = [0.0, 1.0, 0.0, 1.0];
        let z4 = [1.0, 3.0, 2.0, 5.0];
        let tbl4 = Table::from_columns([
            ("z", OwnedColumn::F64(z4.to_vec())),
            ("w", OwnedColumn::F64(w4.to_vec())),
        ])
        .unwrap();
        let ols4 = OlsModel::estimate_formula(&r4, &tbl4.as_view(), "z ~ w", "w").unwrap();

        // External consumer decomposes its ratio into two leaves composed via `try_div`,
        // inheriting automatic denominator stability checks across all designs & levels.
        let ext_x =
            Estimate::from_contributions(&r4, 1.25, &[0.0, 0.0, 0.0, 0.0], "ext_x").unwrap();
        let ext_y =
            Estimate::from_contributions(&r4, 1.25, &[0.25, 0.25, -0.25, -0.25], "ext_y").unwrap();
        let ext_ratio = ext_x.try_div(&ext_y).unwrap();
        let ext_minus_ols = ext_ratio.try_sub(&ols4).unwrap();
        let ext_cancelled = ext_ratio.try_sub(&ext_ratio).unwrap();

        let native4 = mean_estimate(&r4, &x4)
            .unwrap()
            .try_div(&mean_estimate(&r4, &y4).unwrap())
            .unwrap();
        // Direct final-contribution leaf without denominator metadata (reference contrast only).
        let direct4 =
            Estimate::from_contributions(&r4, 1.0, &[-0.2, -0.2, 0.2, 0.2], "direct_ratio")
                .unwrap();

        let req_hc0_05 = InferenceRequest::new(InferenceVcov::Hc0);
        let req_cr0_05 = InferenceRequest::new(InferenceVcov::Cr0);
        let req_hc0_01 = InferenceRequest::new(InferenceVcov::Hc0).with_alpha(0.01);

        // HC0 alpha=0.05: denominator SE=0.5, z*0.5 = 0.98 < 1.25 -> Ok.
        assert_eq!(
            native4.infer(&req_hc0_05).unwrap().status,
            InferenceStatus::Ok
        );
        assert_eq!(
            ext_ratio.infer(&req_hc0_05).unwrap().status,
            InferenceStatus::Ok
        );
        assert_eq!(
            ext_minus_ols.infer(&req_hc0_05).unwrap().status,
            InferenceStatus::Ok
        );
        assert_eq!(
            ext_cancelled.infer(&req_hc0_05).unwrap().status,
            InferenceStatus::Degenerate
        );
        assert_eq!(
            direct4.infer(&req_hc0_05).unwrap().status,
            InferenceStatus::Ok
        );

        // CR0 alpha=0.05: denominator SE=sqrt(0.5)=0.7071, z*SE = 1.386 >= 1.25 -> UnstableDenominator.
        assert_eq!(
            native4.infer(&req_cr0_05).unwrap().status,
            InferenceStatus::UnstableDenominator
        );
        assert_eq!(
            ext_ratio.infer(&req_cr0_05).unwrap().status,
            InferenceStatus::UnstableDenominator
        );
        assert_eq!(
            ext_minus_ols.infer(&req_cr0_05).unwrap().status,
            InferenceStatus::UnstableDenominator
        );
        // Unstable denominator takes precedence over exact cancellation.
        assert_eq!(
            ext_cancelled.infer(&req_cr0_05).unwrap().status,
            InferenceStatus::UnstableDenominator
        );
        assert_eq!(
            direct4.infer(&req_cr0_05).unwrap().status,
            InferenceStatus::Ok
        );

        // HC0 alpha=0.01: denominator SE=0.5, z_{0.005}*0.5 = 1.288 >= 1.25 -> UnstableDenominator.
        assert_eq!(
            native4.infer(&req_hc0_01).unwrap().status,
            InferenceStatus::UnstableDenominator
        );
        assert_eq!(
            ext_ratio.infer(&req_hc0_01).unwrap().status,
            InferenceStatus::UnstableDenominator
        );
        assert_eq!(
            ext_minus_ols.infer(&req_hc0_01).unwrap().status,
            InferenceStatus::UnstableDenominator
        );
        assert_eq!(
            ext_cancelled.infer(&req_hc0_01).unwrap().status,
            InferenceStatus::UnstableDenominator
        );
        assert_eq!(
            direct4.infer(&req_hc0_01).unwrap().status,
            InferenceStatus::Ok
        );
    }

    #[test]
    fn large_deterministic_ten_thousand_row_multi_leaf_consistency() {
        let mut rng = SoRng::seed(42);
        let n = 10_000usize;
        let ids: Vec<i64> = (1..=n as i64).collect();
        let sites: Vec<i64> = (0..n).map(|i| (i % 100) as i64).collect();
        let mut t = Vec::with_capacity(n);
        let mut y7 = Vec::with_capacity(n);
        let mut y30 = Vec::with_capacity(n);
        let mut late = Vec::with_capacity(n);
        let mut ctrl_mask = Vec::with_capacity(n);
        let mut late_ctrl = Vec::with_capacity(n / 2);

        for i in 0..n {
            let ti = if i % 2 == 0 { 0.0 } else { 1.0 };
            let site_eff = ((i % 100) as f64 - 49.5) * 0.05;
            let base = (3.0 + 0.8 * rng.standard_normal()).exp() + site_eff;
            let y7_i = base + ti;
            let late_i = (2.0 + 0.6 * rng.standard_normal()).exp() + 0.5 * ti;
            let y30_i = y7_i + late_i;
            t.push(ti);
            y7.push(y7_i);
            y30.push(y30_i);
            late.push(late_i);
            let is_ctrl = ti == 0.0;
            ctrl_mask.push(is_ctrl);
            if is_ctrl {
                late_ctrl.push(late_i);
            }
        }

        let table = Table::from_columns([
            ("id", OwnedColumn::I64(ids.clone())),
            ("t", OwnedColumn::F64(t)),
            ("y7", OwnedColumn::F64(y7)),
            ("y30", OwnedColumn::F64(y30)),
            ("late", OwnedColumn::F64(late)),
        ])
        .unwrap();
        let view = table.as_view();
        let sample = Sample::new(&ids, Some(&sites)).unwrap();
        let rows = sample.rows();

        let a = OlsModel::estimate_formula(&rows, &view, "y7 ~ t", "t").unwrap();
        let b = OlsModel::estimate_formula(&rows, &view, "y30 ~ t", "t").unwrap();
        let direct_d = OlsModel::estimate_formula(&rows, &view, "late ~ t", "t").unwrap();
        let ctrl_rows = rows.filter(&ctrl_mask).unwrap();
        let m = mean_estimate(&ctrl_rows, &late_ctrl).unwrap();

        let delta = b.try_sub(&a).unwrap();
        let lift = delta.try_div(&m).unwrap();
        let lift_direct = direct_d.try_div(&m).unwrap();

        for vcov in [InferenceVcov::Hc0, InferenceVcov::Cr0] {
            let d_inf = delta.infer(&InferenceRequest::new(vcov)).unwrap();
            let dir_inf = direct_d.infer(&InferenceRequest::new(vcov)).unwrap();
            assert_close(
                d_inf.estimate,
                dir_inf.estimate,
                1e-12,
                "delta vs direct est",
            );
            assert_close(
                d_inf.std_error.unwrap(),
                dir_inf.std_error.unwrap(),
                1e-12,
                "delta vs direct SE",
            );

            let l_inf = lift.infer(&InferenceRequest::new(vcov)).unwrap();
            let ld_inf = lift_direct.infer(&InferenceRequest::new(vcov)).unwrap();
            assert_close(l_inf.estimate, ld_inf.estimate, 1e-12, "lift vs direct est");
            assert_close(
                l_inf.std_error.unwrap(),
                ld_inf.std_error.unwrap(),
                1e-12,
                "lift vs direct SE",
            );
        }

        // Joint HC0 SE of `b - a` is substantially smaller than naive independent sqrt(SE_a^2 + SE_b^2)
        // because y30 shares y7 on every unit.
        let se_a = a
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        let se_b = b
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        let se_delta = delta
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        let naive_indep_se = se_a.hypot(se_b);
        assert!(
            se_delta < 0.3 * naive_indep_se,
            "expected shared-sample cancellation: se_delta={se_delta}, naive={naive_indep_se}"
        );
    }
}

#[cfg(all(
    feature = "infer",
    feature = "stats",
    feature = "reg",
    feature = "linalg"
))]
#[test]
fn shuffled_select_filter_formula_matches_manual_array_ols_exactly() {
    use statoxide::prelude::*;

    let ids = [41, 9, 70, 18, 23, 88, 4, 55];
    let site = [8, 8, 2, 2, 7, 7, 3, 3];
    let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let y7 = [4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0];
    let y30 = [6.0, 9.0, 14.0, 14.0, 10.0, 19.0, 14.0, 18.0];
    let sample = Sample::new(&ids, Some(&site)).unwrap();

    // Shuffled select -> filter leaving 6 rows in arbitrary order.
    let perm7 = [7usize, 2, 0, 5, 6, 3, 4];
    let perm7_ids: Vec<i64> = perm7.iter().map(|&i| ids[i]).collect();
    let keep = [true, true, false, true, true, true, true];
    let rows = sample.select(&perm7_ids).unwrap().filter(&keep).unwrap();

    let kept_idx: Vec<usize> = perm7
        .iter()
        .zip(keep.iter())
        .filter_map(|(&i, &k)| k.then_some(i))
        .collect();
    let k_ids: Vec<i64> = kept_idx.iter().map(|&i| ids[i]).collect();
    let k_t: Vec<f64> = kept_idx.iter().map(|&i| t[i]).collect();
    let k_y7: Vec<f64> = kept_idx.iter().map(|&i| y7[i]).collect();
    let k_y30: Vec<f64> = kept_idx.iter().map(|&i| y30[i]).collect();

    let tbl = Table::from_columns([
        ("id", OwnedColumn::I64(k_ids)),
        ("t", OwnedColumn::F64(k_t.clone())),
        ("y7", OwnedColumn::F64(k_y7.clone())),
        ("y30", OwnedColumn::F64(k_y30.clone())),
    ])
    .unwrap();
    rows.verify_table_ids(&tbl.as_view(), "id").unwrap();

    let from_formula =
        OlsModel::estimate_formula(&rows, &tbl.as_view(), "y30 ~ t + y7", "t").unwrap();
    let x_mat = Mat::from_fn(kept_idx.len(), 3, |i, j| match j {
        0 => 1.0,
        1 => k_t[i],
        _ => k_y7[i],
    });
    let from_array = OlsModel::estimate(&rows, x_mat.as_ref(), &k_y30, 1).unwrap();

    assert!((from_formula.value() - from_array.value()).abs() < 1e-14);
    for vcov in [InferenceVcov::Hc0, InferenceVcov::Cr0] {
        let f_se = from_formula
            .infer(&InferenceRequest::new(vcov))
            .unwrap()
            .std_error
            .unwrap();
        let a_se = from_array
            .infer(&InferenceRequest::new(vcov))
            .unwrap()
            .std_error
            .unwrap();
        assert!((f_se - a_se).abs() < 1e-14);
    }
}

#[cfg(all(
    feature = "infer",
    feature = "stats",
    feature = "reg",
    feature = "linalg"
))]
#[test]
fn real_producers_match_central_case_weight_perturbations_on_both_fixtures() {
    use statoxide::prelude::*;

    let ids = [41, 9, 70, 18, 23, 88, 4, 55];
    let site = [8, 8, 2, 2, 7, 7, 3, 3];
    let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let y7 = [4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0];
    let late = [2.0, 4.0, 6.0, 5.0, 4.0, 9.0, 4.0, 6.0];
    let y30: Vec<f64> = y7.iter().zip(late.iter()).map(|(a, b)| a + b).collect();
    let eps = 1e-5_f64;

    let sample = Sample::new(&ids, Some(&site)).unwrap();
    let rows = sample.rows();
    let x_full = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { t[i] });

    // 1. Fixture 1: lift = (b - a) / m via real OLS + mean producers.
    let a = OlsModel::estimate(&rows, x_full.as_ref(), &y7, 1).unwrap();
    let b = OlsModel::estimate(&rows, x_full.as_ref(), &y30, 1).unwrap();
    let ctrl_rows = rows
        .filter(&[true, false, true, false, true, false, true, false])
        .unwrap();
    let late_ctrl = [late[0], late[2], late[4], late[6]];
    let m = mean_estimate(&ctrl_rows, &late_ctrl).unwrap();
    let lift = b.try_sub(&a).unwrap().try_div(&m).unwrap();

    let eval_lift = |w: &[f64; 8]| -> f64 {
        let a_w = WlsModel::fit(x_full.as_ref(), &y7, w, None)
            .unwrap()
            .coefficients[1];
        let b_w = WlsModel::fit(x_full.as_ref(), &y30, w, None)
            .unwrap()
            .coefficients[1];
        let wc = [w[0], w[2], w[4], w[6]];
        let m_w = statoxide::stats::weighted_mean(&late_ctrl, &wc).unwrap();
        (b_w - a_w) / m_w
    };

    let mut d_lift = [0.0_f64; 8];
    for k in 0..8 {
        let mut wp = [1.0; 8];
        let mut wm = [1.0; 8];
        wp[k] = 1.0 + eps;
        wm[k] = 1.0 - eps;
        d_lift[k] = (eval_lift(&wp) - eval_lift(&wm)) / (2.0 * eps);
    }
    let hc0_num = d_lift.iter().map(|&d| d * d).sum::<f64>().sqrt();
    let cr0_num = (0..4)
        .map(|g| {
            let s = d_lift[2 * g] + d_lift[2 * g + 1];
            s * s
        })
        .sum::<f64>()
        .sqrt();

    let lift_hc0 = lift
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap()
        .std_error
        .unwrap();
    let lift_cr0 = lift
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap()
        .std_error
        .unwrap();
    assert!((lift_hc0 - hc0_num).abs() < 1e-7);
    assert!((lift_cr0 - cr0_num).abs() < 1e-7);
    // Component-wise L2 signed-contribution check (catches whole-vector sign flips too).
    let lift_fd = Estimate::from_contributions(&rows, lift.value(), &d_lift, "lift_fd").unwrap();
    let lift_l2_err = lift
        .try_sub(&lift_fd)
        .unwrap()
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap()
        .std_error
        .unwrap();
    assert!(
        lift_l2_err < 1e-7,
        "component-wise lift L2 error = {lift_l2_err}"
    );
    let d_lift_neg: [f64; 8] = d_lift.map(|v| -v);
    let lift_fd_neg =
        Estimate::from_contributions(&rows, lift.value(), &d_lift_neg, "lift_fd_neg").unwrap();
    let lift_neg_l2 = lift
        .try_sub(&lift_fd_neg)
        .unwrap()
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap()
        .std_error
        .unwrap();
    assert!(lift_neg_l2 > 0.5, "negated lift L2 error = {lift_neg_l2}");

    // 2. Fixture 2: partial-overlap different-design contrast `v - u`.
    let rows_u = sample.select(&ids[..6]).unwrap();
    let rows_v = sample.select(&ids[2..]).unwrap();
    let x_u = Mat::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { t[i] });
    let x_v = Mat::from_fn(6, 3, |i, j| match j {
        0 => 1.0,
        1 => t[i + 2],
        _ => y7[i + 2],
    });
    let u = OlsModel::estimate(&rows_u, x_u.as_ref(), &y7[..6], 1).unwrap();
    let v = OlsModel::estimate(&rows_v, x_v.as_ref(), &y30[2..], 1).unwrap();
    let diff = v.try_sub(&u).unwrap();

    let eval_diff = |w: &[f64; 8]| -> f64 {
        let u_w = WlsModel::fit(x_u.as_ref(), &y7[..6], &w[..6], None)
            .unwrap()
            .coefficients[1];
        let v_w = WlsModel::fit(x_v.as_ref(), &y30[2..], &w[2..], None)
            .unwrap()
            .coefficients[1];
        v_w - u_w
    };

    let mut d_diff = [0.0_f64; 8];
    for k in 0..8 {
        let mut wp = [1.0; 8];
        let mut wm = [1.0; 8];
        wp[k] = 1.0 + eps;
        wm[k] = 1.0 - eps;
        d_diff[k] = (eval_diff(&wp) - eval_diff(&wm)) / (2.0 * eps);
    }
    let diff_hc0_num = d_diff.iter().map(|&d| d * d).sum::<f64>().sqrt();
    let diff_cr0_num = (0..4)
        .map(|g| {
            let s = d_diff[2 * g] + d_diff[2 * g + 1];
            s * s
        })
        .sum::<f64>()
        .sqrt();

    let diff_hc0 = diff
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap()
        .std_error
        .unwrap();
    let diff_cr0 = diff
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap()
        .std_error
        .unwrap();
    assert!((diff_hc0 - diff_hc0_num).abs() < 1e-7);
    assert!((diff_cr0 - diff_cr0_num).abs() < 1e-7);
    // Component-wise L2 signed-contribution check (catches whole-vector sign flips too).
    let diff_fd = Estimate::from_contributions(&rows, diff.value(), &d_diff, "diff_fd").unwrap();
    let diff_l2_err = diff
        .try_sub(&diff_fd)
        .unwrap()
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap()
        .std_error
        .unwrap();
    assert!(
        diff_l2_err < 1e-7,
        "component-wise diff L2 error = {diff_l2_err}"
    );
    let d_diff_neg: [f64; 8] = d_diff.map(|v| -v);
    let diff_fd_neg =
        Estimate::from_contributions(&rows, diff.value(), &d_diff_neg, "diff_fd_neg").unwrap();
    let diff_neg_l2 = diff
        .try_sub(&diff_fd_neg)
        .unwrap()
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap()
        .std_error
        .unwrap();
    assert!(diff_neg_l2 > 0.5, "negated diff L2 error = {diff_neg_l2}");

    // Deliberately flipped sign (`v + u` instead of `v - u`) must fail the joint SE check.
    let flipped = v.try_add(&u).unwrap();
    let flipped_hc0 = flipped
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap()
        .std_error
        .unwrap();
    assert!((flipped_hc0 - diff_hc0_num).abs() > 0.5);
}

#[cfg(all(
    feature = "infer",
    feature = "stats",
    feature = "reg",
    feature = "linalg"
))]
#[test]
fn stress_unbalanced_clusters_extreme_scales_qr_fallback_and_no_refit_reuse() {
    use statoxide::core::SoRng;
    use statoxide::infer::{InferenceRequest, InferenceStatus, InferenceVcov, Sample};
    use statoxide::linalg::Mat;
    use statoxide::reg::OlsModel;
    use statoxide::stats::mean_estimate;

    // 1. Unbalanced clusters (including singletons), shuffled partial overlap, N = 20_000.
    let n = 20_000usize;
    let mut rng = SoRng::seed(202605);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) * 7 + 13).collect();
    let mut clusters = Vec::with_capacity(n);
    let mut g_id = 0i64;
    while clusters.len() < n {
        // Mix singletons (size 1) with clusters up to size 37.
        let sz = match g_id % 6 {
            0 => 1,
            1 => 2,
            2 => 5,
            3 => 13,
            4 => 23,
            _ => 37,
        };
        for _ in 0..sz {
            if clusters.len() == n {
                break;
            }
            clusters.push(g_id * 11 - 500);
        }
        g_id += 1;
    }
    let sample = Sample::new(&ids, Some(&clusters)).unwrap();
    let mut perm_a: Vec<usize> = (0..n).filter(|i| i % 5 != 0).collect(); // 80%
    let mut perm_b: Vec<usize> = (0..n).filter(|i| i % 5 != 1).collect(); // 80%, 60% overlap
    rng.shuffle(&mut perm_a);
    rng.shuffle(&mut perm_b);

    let t: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let y7: Vec<f64> = (0..n)
        .map(|i| 10.0 + 1.5 * t[i] + 0.4 * x2[i] + rng.standard_normal())
        .collect();
    let late: Vec<f64> = (0..n)
        .map(|i| 4.0 + 0.6 * t[i] + 0.2 * x2[i] + 0.5 * rng.standard_normal())
        .collect();
    let y30: Vec<f64> = y7.iter().zip(late.iter()).map(|(&a, &b)| a + b).collect();

    // Construct `lift = (b - a) / m` from two OLS estimates and a control mean, then drop all
    // source matrices, vectors, and row selections before repeated inference and explain queries.
    // Internal solver-call instrumentation proving zero hidden refits lives in
    // `so_reg::tests::autoinference_solver_counts_prove_zero_refits_on_infer_and_explain`.
    let lift = {
        let rows_a = sample
            .select(&perm_a.iter().map(|&i| ids[i]).collect::<Vec<_>>())
            .unwrap();
        let rows_b = sample
            .select(&perm_b.iter().map(|&i| ids[i]).collect::<Vec<_>>())
            .unwrap();
        let xa = Mat::from_fn(perm_a.len(), 3, |r, c| match c {
            0 => 1.0,
            1 => t[perm_a[r]],
            _ => x2[perm_a[r]],
        });
        let ya: Vec<f64> = perm_a.iter().map(|&i| y7[i]).collect();
        let a = OlsModel::estimate(&rows_a, xa.as_ref(), &ya, 1).unwrap();

        let xb = Mat::from_fn(perm_b.len(), 3, |r, c| match c {
            0 => 1.0,
            1 => t[perm_b[r]],
            _ => x2[perm_b[r]],
        });
        let yb: Vec<f64> = perm_b.iter().map(|&i| y30[i]).collect();
        let b = OlsModel::estimate(&rows_b, xb.as_ref(), &yb, 1).unwrap();

        let ctrl_mask: Vec<bool> = perm_b.iter().map(|&i| t[i] == 0.0).collect();
        let ctrl_rows = rows_b.filter(&ctrl_mask).unwrap();
        let ctrl_late: Vec<f64> = perm_b
            .iter()
            .zip(ctrl_mask.iter())
            .filter_map(|(&i, &keep)| keep.then_some(late[i]))
            .collect();
        let m = mean_estimate(&ctrl_rows, &ctrl_late).unwrap();
        b.try_sub(&a).unwrap().try_div(&m).unwrap()
    };
    // Source matrices, vectors, and row selections are dropped here.

    let hc0 = lift
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    let cr0 = lift
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    let cr0_alt = lift
        .infer(
            &InferenceRequest::new(InferenceVcov::Cr0)
                .with_alpha(0.01)
                .with_null(0.1),
        )
        .unwrap();
    let exp_hc0 = lift
        .explain(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    let exp_cr0 = lift
        .explain(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_eq!(hc0.status, InferenceStatus::Ok);
    assert_eq!(cr0.status, InferenceStatus::Ok);
    assert_eq!(cr0_alt.status, InferenceStatus::Ok);
    assert!(hc0.std_error.unwrap().is_finite() && hc0.std_error.unwrap() > 0.0);
    assert!(cr0.std_error.unwrap().is_finite() && cr0.std_error.unwrap() > 0.0);
    assert_eq!(exp_hc0.leaves.len(), 3);
    assert_eq!(exp_cr0.n_root, n);
    assert_eq!(exp_cr0.union_support_len, n); // 80% + 80% missing i%5==0 vs i%5==1 covers 100%
    assert!(exp_cr0.union_active_clusters.unwrap() > 1000);

    // 2. Extreme scale invariance (1e100 & 1e-100) + near-collinear QR fallback (cond ~ 1e9).
    let s8 = Sample::new(&[1, 2, 3, 4, 5, 6, 7, 8], Some(&[0, 0, 1, 1, 2, 2, 3, 3])).unwrap();
    let r8 = s8.rows();
    let x_near = Mat::from_fn(8, 3, |i, j| match j {
        0 => 1.0,
        1 => (i as f64) - 3.5,
        _ => ((i as f64) - 3.5) + 1e-9 * ((i % 3) as f64 - 1.0),
    });
    let y_base = [1.0, 2.5, 1.8, 4.2, 5.1, 6.0, 7.2, 8.9];
    let e_base = OlsModel::estimate(&r8, x_near.as_ref(), &y_base, 1).unwrap();
    let se_base = e_base
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap()
        .std_error
        .unwrap();
    assert!(se_base.is_finite() && se_base > 0.0);

    // Power-of-two scaling is rounding-free even at cond(X) ~ 1e9 (QR fallback).
    for scale in [2.0_f64.powi(330), 2.0_f64.powi(-330)] {
        let y_scaled: Vec<f64> = y_base.iter().map(|&v| v * scale).collect();
        let e_scaled = OlsModel::estimate(&r8, x_near.as_ref(), &y_scaled, 1).unwrap();
        let se_scaled = e_scaled
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap()
            .std_error
            .unwrap();
        let rel_err = (se_scaled - scale * se_base).abs() / (scale * se_base);
        assert!(rel_err < 1e-14, "pow2 scale={scale:e}: rel_err={rel_err:e}");
    }

    // Decimal extreme scaling on a well-conditioned design preserves SE to < 1e-13 relative.
    let x_well = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { (i as f64) - 3.5 });
    let se_well = OlsModel::estimate(&r8, x_well.as_ref(), &y_base, 1)
        .unwrap()
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap()
        .std_error
        .unwrap();
    for scale in [1e100_f64, 1e-100_f64] {
        let y_scaled: Vec<f64> = y_base.iter().map(|&v| v * scale).collect();
        let se_scaled = OlsModel::estimate(&r8, x_well.as_ref(), &y_scaled, 1)
            .unwrap()
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap()
            .std_error
            .unwrap();
        let rel_err = (se_scaled - scale * se_well).abs() / (scale * se_well);
        assert!(rel_err < 1e-13, "well scale={scale:e}: rel_err={rel_err:e}");
    }
}
