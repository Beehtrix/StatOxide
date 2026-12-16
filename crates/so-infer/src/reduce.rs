//! Internal raw HC0 and one-way CR0 variance/SE reductions over signed contributions.

use so_core::{SoError, SoResult};
use so_linalg::{group_sum_slice_coded_into, l2_norm};

use crate::estimate::{Cr0RestrictionKind, EstimateInner};
use crate::infer::InferenceVcov;

/// Reusable $O(G)$ scratch buffers for one-way CR0 cluster aggregation.
#[derive(Debug, Default)]
pub(crate) struct ClusterScratch {
    sums: Vec<f64>,
    comp: Vec<f64>,
}

/// Compute the overflow- and underflow-checked Euclidean norm $\|x\|_2$ of `terms`.
///
/// Distinguishes confirmed exact zeros (all entries equal to `0.0`) from numerical
/// underflow (at least one nonzero entry whose norm collapses to `0.0`).
pub(crate) fn scaled_se_checked(terms: &[f64]) -> SoResult<f64> {
    let any_nonzero = terms.iter().any(|&x| x != 0.0);
    let se = l2_norm(terms);
    if !se.is_finite() {
        return Err(SoError::NumericalInstability(
            "standard error overflowed to a non-finite value".to_owned(),
        ));
    }
    if se == 0.0 && any_nonzero {
        return Err(SoError::NumericalInstability(
            "standard error underflowed to zero despite nonzero contributions".to_owned(),
        ));
    }
    Ok(se)
}

/// Validate that `inner` has at least one statistical leaf and satisfies all design
/// requirements for `vcov`. Returns the number of active clusters on the union support
/// when root cluster labels exist.
pub(crate) fn validate_design_inner(
    inner: &EstimateInner,
    vcov: InferenceVcov,
) -> SoResult<Option<usize>> {
    if inner.leaves().is_empty() {
        return Err(SoError::InvalidInput(
            "inference requires an estimate with at least one statistical leaf".to_owned(),
        ));
    }

    let union_clusters = inner.active_clusters();
    if vcov == InferenceVcov::Cr0 {
        if inner.sample().clusters().is_none() {
            return Err(SoError::InvalidInput(
                "CR0 variance requires cluster labels on the root Sample".to_owned(),
            ));
        }

        let mut first_uncertainty: Option<(&str, &str)> = None;
        for leaf_record in inner.leaves() {
            let leaf = leaf_record.info();
            if let Some(ref restriction) = leaf.cr0_restriction {
                match restriction.kind {
                    Cr0RestrictionKind::InsufficientIndependentClusters { effective_clusters } => {
                        return Err(SoError::InsufficientObservations {
                            context: format!(
                                "CR0 rejected for participating leaf `{}`: {}",
                                leaf.label, restriction.reason
                            ),
                            required: 2,
                            actual: effective_clusters,
                        });
                    }
                    Cr0RestrictionKind::NumericalUncertainty => {
                        if first_uncertainty.is_none() {
                            first_uncertainty =
                                Some((leaf.label.as_str(), restriction.reason.as_str()));
                        }
                    }
                }
            }
            let leaf_clusters = leaf.active_clusters.unwrap_or(0);
            if leaf_clusters < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!(
                        "CR0 requires at least 2 active clusters for participating leaf `{}`",
                        leaf.label
                    ),
                    required: 2,
                    actual: leaf_clusters,
                });
            }
        }

        let active = union_clusters.unwrap_or(0);
        if active < 2 {
            return Err(SoError::InsufficientObservations {
                context: "CR0 requires at least 2 active clusters on active support".to_owned(),
                required: 2,
                actual: active,
            });
        }

        if let Some((leaf_label, reason)) = first_uncertainty {
            return Err(SoError::NumericalInstability(format!(
                "CR0 rejected for participating leaf `{leaf_label}`: {reason}"
            )));
        }
    }

    Ok(union_clusters)
}

/// Compute the raw HC0 or one-way CR0 standard error of `inner` using reusable scratch.
///
/// Assumes [`validate_design_inner`] has already been checked for `inner` (or its parent
/// expression containing all leaves of `inner`).
pub(crate) fn reduce_se_inner(
    inner: &EstimateInner,
    vcov: InferenceVcov,
    scratch: &mut ClusterScratch,
) -> SoResult<f64> {
    match vcov {
        InferenceVcov::Hc0 => scaled_se_checked(inner.contributions()),
        InferenceVcov::Cr0 => {
            let Some(clusters) = inner.sample().clusters() else {
                return Err(SoError::InvalidInput(
                    "CR0 variance requires cluster labels on the root Sample".to_owned(),
                ));
            };
            let g = clusters.n_clusters;
            if scratch.sums.len() != g {
                scratch.sums.resize(g, 0.0);
                scratch.comp.resize(g, 0.0);
            }
            group_sum_slice_coded_into(
                inner.contributions(),
                &clusters.codes,
                &mut scratch.sums,
                &mut scratch.comp,
            )?;
            scaled_se_checked(&scratch.sums)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimate::Estimate;
    use crate::sample::Sample;

    const TOL: f64 = 1e-12;

    const IDS: [i64; 8] = [41, 9, 70, 18, 23, 88, 4, 55];
    const SITE: [i64; 8] = [8, 8, 2, 2, 7, 7, 3, 3];
    const CA: [f64; 8] = [0.75, -1.0, -0.25, 0.0, 0.25, 0.25, -0.75, 0.75];
    const CB: [f64; 8] = [1.25, -1.5, -0.75, -0.25, 0.25, 1.0, -0.75, 0.75];
    const CTRL_IDS_REV: [i64; 4] = [4, 23, 70, 41];
    const CM_REV: [f64; 4] = [0.0, 0.0, 0.5, -0.5];
    const TRT_IDS: [i64; 4] = [9, 18, 88, 55];
    const CM_TRT: [f64; 4] = [-0.5, -0.25, 0.75, 0.0];

    fn raw_se(est: &Estimate, vcov: InferenceVcov) -> SoResult<f64> {
        let _ = validate_design_inner(&est.inner, vcov)?;
        let mut scratch = ClusterScratch::default();
        reduce_se_inner(&est.inner, vcov, &mut scratch)
    }

    fn checked_var_from_se(se: f64) -> SoResult<f64> {
        let var = se * se;
        if !var.is_finite() {
            return Err(SoError::NumericalInstability(
                "variance overflowed to non-finite value".to_owned(),
            ));
        }
        if se > 0.0 && var == 0.0 {
            return Err(SoError::NumericalInstability(
                "variance underflowed to zero despite positive standard error".to_owned(),
            ));
        }
        Ok(var)
    }

    fn raw_hc0_var(est: &Estimate) -> SoResult<f64> {
        checked_var_from_se(raw_se(est, InferenceVcov::Hc0)?)
    }

    fn raw_cr0_var(est: &Estimate) -> SoResult<f64> {
        checked_var_from_se(raw_se(est, InferenceVcov::Cr0)?)
    }

    fn assert_close(actual: f64, expected: f64, name: &str) {
        assert!(
            (actual - expected).abs() <= TOL,
            "{name}: actual={actual:.17e}, expected={expected:.17e}, diff={:.3e}",
            (actual - expected).abs()
        );
    }

    #[test]
    fn shared_sample_difference() {
        let sample = Sample::new(&IDS, Some(&SITE)).unwrap();
        let all_rows = sample.rows();
        let ctrl_rows_rev = sample.select(&CTRL_IDS_REV).unwrap();
        let trt_rows = sample.select(&TRT_IDS).unwrap();

        let a = Estimate::from_contributions(&all_rows, 2.0, &CA, "ols:y7~t:t").unwrap();
        let b = Estimate::from_contributions(&all_rows, 4.0, &CB, "ols:y30~t:t").unwrap();
        let m =
            Estimate::from_contributions(&ctrl_rows_rev, 4.0, &CM_REV, "mean:late|ctrl").unwrap();
        let m_trt = Estimate::from_contributions(&trt_rows, 6.0, &CM_TRT, "mean:late|trt").unwrap();

        assert_eq!(m.support_len(), 4);
        for idx in [0, 2, 4, 6] {
            assert!(m.support().contains(idx));
        }
        for idx in [1, 3, 5, 7] {
            assert!(!m.support().contains(idx));
        }
        assert_eq!(
            m.contributions(),
            &[-0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
        );

        let diff = b.try_sub(&a).unwrap();
        assert_close(diff.value(), 2.0, "b - a value");
        assert_eq!(
            diff.contributions(),
            &[0.5, -0.5, -0.5, -0.25, 0.0, 0.75, 0.0, 0.0]
        );

        let var_hc0_diff = raw_hc0_var(&diff).unwrap();
        let var_cr0_diff = raw_cr0_var(&diff).unwrap();
        assert_close(var_hc0_diff, 11.0 / 8.0, "HC0 Var(b - a)");
        assert_close(var_cr0_diff, 9.0 / 8.0, "CR0 Var(b - a)");

        let var_hc0_a = raw_hc0_var(&a).unwrap();
        let var_hc0_b = raw_hc0_var(&b).unwrap();
        let var_hc0_m = raw_hc0_var(&m).unwrap();
        assert_close(var_hc0_a, 46.0 / 16.0, "HC0 Var(a)");
        assert_close(var_hc0_b, 106.0 / 16.0, "HC0 Var(b)");
        assert_close(var_hc0_m, 8.0 / 16.0, "HC0 Var(m)");
        let naive_indep_hc0 = var_hc0_a + var_hc0_b;
        assert_close(naive_indep_hc0, 19.0 / 2.0, "naive marginal sum");
        assert!((var_hc0_diff - naive_indep_hc0).abs() > 8.0);

        let cov_hc0_ab = 0.5 * (var_hc0_a + var_hc0_b - var_hc0_diff);
        let cov_hc0_am =
            0.5 * (var_hc0_a + var_hc0_m - raw_hc0_var(&a.try_sub(&m).unwrap()).unwrap());
        let cov_hc0_bm =
            0.5 * (var_hc0_b + var_hc0_m - raw_hc0_var(&b.try_sub(&m).unwrap()).unwrap());
        assert_close(cov_hc0_ab, 65.0 / 16.0, "HC0 Cov(a, b)");
        assert_close(cov_hc0_am, -8.0 / 16.0, "HC0 Cov(a, m)");
        assert_close(cov_hc0_bm, -16.0 / 16.0, "HC0 Cov(b, m)");

        let var_cr0_a = raw_cr0_var(&a).unwrap();
        let var_cr0_b = raw_cr0_var(&b).unwrap();
        let var_cr0_m = raw_cr0_var(&m).unwrap();
        assert_close(var_cr0_a, 6.0 / 16.0, "CR0 Var(a)");
        assert_close(var_cr0_b, 42.0 / 16.0, "CR0 Var(b)");
        assert_close(var_cr0_m, 8.0 / 16.0, "CR0 Var(m)");
        let cov_cr0_ab = 0.5 * (var_cr0_a + var_cr0_b - var_cr0_diff);
        let cov_cr0_am =
            0.5 * (var_cr0_a + var_cr0_m - raw_cr0_var(&a.try_sub(&m).unwrap()).unwrap());
        let cov_cr0_bm =
            0.5 * (var_cr0_b + var_cr0_m - raw_cr0_var(&b.try_sub(&m).unwrap()).unwrap());
        assert_close(cov_cr0_ab, 15.0 / 16.0, "CR0 Cov(a, b)");
        assert_close(cov_cr0_am, 0.0, "CR0 Cov(a, m)");
        assert_close(cov_cr0_bm, -6.0 / 16.0, "CR0 Cov(b, m)");

        let late_diff = m_trt.try_sub(&m).unwrap();
        let cov_hc0_disjoint =
            0.5 * (raw_hc0_var(&m_trt).unwrap() + var_hc0_m - raw_hc0_var(&late_diff).unwrap());
        let cov_cr0_disjoint =
            0.5 * (raw_cr0_var(&m_trt).unwrap() + var_cr0_m - raw_cr0_var(&late_diff).unwrap());
        assert_close(cov_hc0_disjoint, 0.0, "HC0 Cov(disjoint means)");
        assert_close(cov_cr0_disjoint, 1.0 / 8.0, "CR0 Cov(disjoint means)");
        assert_close(
            raw_hc0_var(&late_diff).unwrap(),
            11.0 / 8.0,
            "HC0 Var(m_trt - m)",
        );
        assert_close(
            raw_cr0_var(&late_diff).unwrap(),
            9.0 / 8.0,
            "CR0 Var(m_trt - m)",
        );
    }

    #[test]
    fn partial_overlap_permuted() {
        let sample = Sample::new(&IDS, Some(&SITE)).unwrap();
        let u_ids = [41, 9, 70, 18, 23, 88];
        let u_signed = [2.0 / 3.0, -1.0, -2.0 / 3.0, 1.0 / 3.0, 0.0, 2.0 / 3.0];

        let v_ids_shuffled = [88, 55, 70, 4, 18, 23];
        let v_signed_shuffled = [
            1335.0 / 1444.0,
            -27.0 / 1444.0,
            -4.0 / 9.0,
            1640.0 / 3249.0,
            -341.0 / 361.0,
            -70.0 / 3249.0,
        ];
        let v_ids_root = [70, 18, 23, 88, 4, 55];
        let v_signed_root = [
            -4.0 / 9.0,
            -341.0 / 361.0,
            -70.0 / 3249.0,
            1335.0 / 1444.0,
            1640.0 / 3249.0,
            -27.0 / 1444.0,
        ];

        let u =
            Estimate::from_contributions(&sample.select(&u_ids).unwrap(), 2.0, &u_signed, "u:y7~t")
                .unwrap();
        let v_shuf = Estimate::from_contributions(
            &sample.select(&v_ids_shuffled).unwrap(),
            221.0 / 114.0,
            &v_signed_shuffled,
            "v:y30~t+y7",
        )
        .unwrap();
        let v_root = Estimate::from_contributions(
            &sample.select(&v_ids_root).unwrap(),
            221.0 / 114.0,
            &v_signed_root,
            "v:y30~t+y7",
        )
        .unwrap();

        assert_eq!(v_shuf.contributions(), v_root.contributions());
        assert_eq!(
            raw_se(&v_shuf, InferenceVcov::Hc0).unwrap().to_bits(),
            raw_se(&v_root, InferenceVcov::Hc0).unwrap().to_bits()
        );
        assert_eq!(
            raw_se(&v_shuf, InferenceVcov::Cr0).unwrap().to_bits(),
            raw_se(&v_root, InferenceVcov::Cr0).unwrap().to_bits()
        );

        let diff = v_shuf.try_sub(&u).unwrap();
        assert_close(diff.value(), 221.0 / 114.0 - 2.0, "v - u value");

        let var_hc0_u = raw_hc0_var(&u).unwrap();
        let var_hc0_v = raw_hc0_var(&v_shuf).unwrap();
        let var_hc0_diff = raw_hc0_var(&diff).unwrap();
        let cov_hc0_uv = 0.5 * (var_hc0_u + var_hc0_v - var_hc0_diff);
        assert_close(var_hc0_u, 22.0 / 9.0, "HC0 Var(u)");
        assert_close(var_hc0_v, 61_932_271.0 / 28_149_336.0, "HC0 Var(v)");
        assert_close(cov_hc0_uv, 11_653.0 / 19_494.0, "HC0 Cov(u, v)");
        assert_close(var_hc0_diff, 97_087_895.0 / 28_149_336.0, "HC0 Var(v - u)");

        let var_cr0_u = raw_cr0_var(&u).unwrap();
        let var_cr0_v = raw_cr0_var(&v_shuf).unwrap();
        let var_cr0_diff = raw_cr0_var(&diff).unwrap();
        let cov_cr0_uv = 0.5 * (var_cr0_u + var_cr0_v - var_cr0_diff);
        assert_close(var_cr0_u, 2.0 / 3.0, "CR0 Var(u)");
        assert_close(var_cr0_v, 83_914_903.0 / 28_149_336.0, "CR0 Var(v)");
        assert_close(cov_cr0_uv, 20_761.0 / 19_494.0, "CR0 Cov(u, v)");
        assert_close(var_cr0_diff, 42_723_359.0 / 28_149_336.0, "CR0 Var(v - u)");
    }

    #[test]
    fn severe_multi_tier_cancellation_cr0_preserves_exact_se() {
        // Review P1 counterexample: A = 2^120, B = 2^60, two clusters of 5 rows each.
        let a = 2.0_f64.powi(120);
        let b = 2.0_f64.powi(60);
        let ids: [i64; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let clusters: [i64; 10] = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
        let sample = Sample::new(&ids, Some(&clusters)).unwrap();

        for (unit, expected_se) in [
            (1.0_f64, 2.0_f64.sqrt()),
            (129.0_f64, 129.0 * 2.0_f64.sqrt()),
        ] {
            let buried = [a, b, unit, -b, -a, -a, -b, -unit, b, a];
            let trailing = [a, b, -b, -a, unit, -a, -b, b, a, -unit];

            for contrib in [buried, trailing] {
                let est =
                    Estimate::from_contributions(&sample.rows(), 5.0, &contrib, "cancel_test")
                        .unwrap();
                let se = raw_se(&est, InferenceVcov::Cr0).unwrap();
                assert!(
                    (se - expected_se).abs() < 1e-14 * expected_se.max(1.0),
                    "unit={unit}: se={se:.17e}, expected={expected_se:.17e}"
                );
                assert_eq!(est.leaves().next().unwrap().centering_residual, 0.0);
            }
        }

        // True exact cancellation still gives exact 0.0.
        let true_zero = [a, b, -b, -a, 0.0, -a, -b, b, a, 0.0];
        let est_z =
            Estimate::from_contributions(&sample.rows(), 0.0, &true_zero, "true_zero").unwrap();
        assert_eq!(raw_se(&est_z, InferenceVcov::Cr0).unwrap(), 0.0);
    }

    #[test]
    fn numerical_stability_scaling_underflow_and_compensated_clusters() {
        let s = Sample::new(&[1, 2], None).unwrap();

        let huge = Estimate::from_contributions(&s.rows(), 1.0, &[1e200, -1e200], "huge").unwrap();
        let se_huge = raw_se(&huge, InferenceVcov::Hc0).unwrap();
        assert!((se_huge / (2.0_f64.sqrt() * 1e200) - 1.0).abs() < 1e-14);
        assert!(matches!(
            raw_hc0_var(&huge),
            Err(SoError::NumericalInstability(_))
        ));

        for scale in [1e-200_f64, 1e-320_f64] {
            let tiny =
                Estimate::from_contributions(&s.rows(), 0.0, &[scale, -scale], "tiny").unwrap();
            let se_tiny = raw_se(&tiny, InferenceVcov::Hc0).unwrap();
            assert!(se_tiny > 0.0);
            assert!((se_tiny / (2.0_f64.sqrt() * scale) - 1.0).abs() < 1e-3);
            assert!(matches!(
                raw_hc0_var(&tiny),
                Err(SoError::NumericalInstability(_))
            ));
        }

        // Overflowing centering sum rejected at construction.
        assert!(matches!(
            Estimate::from_contributions(&s.rows(), 0.0, &[1e308, 1e308], "overflow_sum"),
            Err(SoError::NumericalInstability(_))
        ));

        // Centered pair whose norm exceeds f64::MAX flags SE overflow.
        let ovf = Estimate::from_contributions(&s.rows(), 0.0, &[1.5e308, -1.5e308], "overflow_se")
            .unwrap();
        assert!(matches!(
            raw_se(&ovf, InferenceVcov::Hc0),
            Err(SoError::NumericalInstability(_))
        ));

        // Representable norm right at f64::MAX succeeds cleanly without spurious overflow.
        let bx = 1.447_252_578_929_594e308_f64;
        let by = 1.066_377_315_921_873_6e308_f64;
        let s_bnd = Sample::new(&[1, 2, 3, 4], None).unwrap();
        // Use 2-row centered-in-sign pair [bx, -by] whose sum is finite (bx - by > 0) and
        // whose L2 norm is exactly f64::MAX.
        let bnd_rows = s_bnd.select(&[1, 2]).unwrap();
        let bnd = Estimate::from_contributions(&bnd_rows, 0.0, &[bx, -by], "boundary_max").unwrap();
        assert_eq!(raw_se(&bnd, InferenceVcov::Hc0).unwrap(), f64::MAX);
    }
}
