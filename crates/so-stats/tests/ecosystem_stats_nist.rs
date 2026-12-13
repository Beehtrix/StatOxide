#![allow(
    unused_crate_dependencies,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test targets do not use every crate dependency and unwrap validated fixtures"
)]

use so_core::{Alternative, SoRng};
use so_linalg::{Mat, mat_from_row_major};
use so_stats::{
    AdDistribution, BandwidthRule, DiffEntropyMethod, KappaWeights, KdeNd, LillieforsDist,
    MetaMethod, PropCiMethod, anderson_darling_test, anderson_ksamp, anova_oneway,
    ansari_bradley_test, boxcox_llf, boxcox_transform, bws_test, chatterjee_xi, cochran_q,
    cohens_kappa, describe, differential_entropy, dunnett_test, epps_singleton_2samp, fleiss_kappa,
    fligner_killeen_test, jackknife, lilliefors_test, mean, meta_analysis, mood_median_test,
    mood_scale_test, odds_ratio_2x2, proportion_confint, proportions_ztest, relative_risk_2x2,
    runs_test, shannon_entropy, sign_test, somers_d, std_dev, tost_ind, yeojohnson_llf,
    yeojohnson_transform,
};

fn assert_rel_close(got: f64, expected: f64, rtol: f64, label: &str) {
    assert!(
        got.is_finite(),
        "{label}: got non-finite value {got} (expected {expected})"
    );
    let denom = expected.abs().max(1e-15);
    let rel = (got - expected).abs() / denom;
    assert!(
        rel <= rtol,
        "{label}: got={got:.15e}, expected={expected:.15e}, rel_err={rel:.3e} > rtol={rtol:.3e}"
    );
}

fn assert_abs_close(got: f64, expected: f64, atol: f64, label: &str) {
    assert!(
        got.is_finite(),
        "{label}: got non-finite value {got} (expected {expected})"
    );
    let diff = (got - expected).abs();
    assert!(
        diff <= atol,
        "{label}: got={got:.15e}, expected={expected:.15e}, diff={diff:.3e} > atol={atol:.3e}"
    );
}

fn generate_nist_smls(base: f64, pairs_per_group: usize) -> Vec<Vec<f64>> {
    let mut groups = Vec::with_capacity(9);
    for g in 0..9 {
        let (c, lo, hi) = if g == 0 {
            (base + 0.4, base + 0.3, base + 0.5)
        } else if g % 2 == 1 {
            (base + 0.3, base + 0.2, base + 0.4)
        } else {
            (base + 0.5, base + 0.4, base + 0.6)
        };
        let mut vals = Vec::with_capacity(1 + 2 * pairs_per_group);
        vals.push(c);
        for _ in 0..pairs_per_group {
            vals.push(lo);
            vals.push(hi);
        }
        groups.push(vals);
    }
    groups
}

#[test]
fn nist_strd_univariate_michelso_and_numacc1_to_4() {
    // Official NIST StRD Michelso (Michelson 1879 speed of light, 100 obs).
    let michelso = [
        299.85, 299.74, 299.90, 300.07, 299.93, 299.85, 299.95, 299.98, 299.98, 299.88, 300.00,
        299.98, 299.93, 299.65, 299.76, 299.81, 300.00, 300.00, 299.96, 299.96, 299.96, 299.94,
        299.96, 299.94, 299.88, 299.80, 299.85, 299.88, 299.90, 299.84, 299.83, 299.79, 299.81,
        299.88, 299.88, 299.83, 299.80, 299.79, 299.76, 299.80, 299.88, 299.88, 299.88, 299.86,
        299.72, 299.72, 299.62, 299.86, 299.97, 299.95, 299.88, 299.91, 299.85, 299.87, 299.84,
        299.84, 299.85, 299.84, 299.84, 299.84, 299.89, 299.81, 299.81, 299.82, 299.80, 299.77,
        299.76, 299.74, 299.75, 299.76, 299.91, 299.92, 299.89, 299.86, 299.88, 299.72, 299.84,
        299.85, 299.85, 299.78, 299.89, 299.84, 299.78, 299.81, 299.76, 299.81, 299.79, 299.81,
        299.82, 299.85, 299.87, 299.87, 299.81, 299.74, 299.81, 299.94, 299.95, 299.80, 299.81,
        299.87,
    ];
    let d_m = describe(&michelso).unwrap();
    assert_eq!(d_m.count, 100);
    assert_rel_close(d_m.mean, 299.852_400_000_000, 1e-13, "Michelso mean");
    assert_rel_close(d_m.std, 0.079_010_547_819_051_8, 1e-13, "Michelso std");

    // NumAcc1: exact large-offset 3-point series.
    let numacc1 = [10_000_002.0, 10_000_001.0, 10_000_003.0];
    assert_rel_close(mean(&numacc1).unwrap(), 10_000_002.0, 1e-15, "NumAcc1 mean");
    assert_rel_close(std_dev(&numacc1, 1).unwrap(), 1.0, 1e-15, "NumAcc1 std");

    // NumAcc2..NumAcc4: 1001-point cancellation benchmarks with 0, 10^6, and 10^7 offsets.
    let mut numacc2 = Vec::with_capacity(1001);
    let mut numacc3 = Vec::with_capacity(1001);
    let mut numacc4 = Vec::with_capacity(1001);
    numacc2.push(1.2);
    numacc3.push(1_000_000.2);
    numacc4.push(10_000_000.2);
    for _ in 0..500 {
        numacc2.extend_from_slice(&[1.1, 1.3]);
        numacc3.extend_from_slice(&[1_000_000.1, 1_000_000.3]);
        numacc4.extend_from_slice(&[10_000_000.1, 10_000_000.3]);
    }

    let d2 = describe(&numacc2).unwrap();
    assert_rel_close(d2.mean, 1.2, 1e-14, "NumAcc2 mean");
    assert_rel_close(d2.std, 0.1, 1e-14, "NumAcc2 std");

    let d3 = describe(&numacc3).unwrap();
    assert_rel_close(d3.mean, 1_000_000.2, 1e-14, "NumAcc3 mean");
    assert_rel_close(d3.std, 0.1, 1e-9, "NumAcc3 std");

    let d4 = describe(&numacc4).unwrap();
    assert_rel_close(d4.mean, 10_000_000.2, 1e-14, "NumAcc4 mean");
    assert_rel_close(d4.std, 0.1, 1e-8, "NumAcc4 std");
}

#[test]
fn nist_strd_anova_atmwtag_sirstv_smls01_and_smls07_to_09() {
    // Official NIST StRD AtmWtAg (2 groups x 24 obs, certified F = 15.9467335677930).
    let atmwtag_0 = [
        107.868_156_8,
        107.868_146_5,
        107.868_157_2,
        107.868_178_5,
        107.868_144_6,
        107.868_190_3,
        107.868_152_6,
        107.868_149_4,
        107.868_161_6,
        107.868_158_7,
        107.868_151_9,
        107.868_148_6,
        107.868_141_9,
        107.868_156_9,
        107.868_150_8,
        107.868_167_2,
        107.868_138_5,
        107.868_151_8,
        107.868_166_2,
        107.868_142_4,
        107.868_136_0,
        107.868_133_3,
        107.868_161_0,
        107.868_147_7,
    ];
    let atmwtag_1 = [
        107.868_107_9,
        107.868_134_4,
        107.868_151_3,
        107.868_119_7,
        107.868_160_4,
        107.868_138_5,
        107.868_164_2,
        107.868_136_5,
        107.868_115_1,
        107.868_108_2,
        107.868_151_7,
        107.868_144_8,
        107.868_119_8,
        107.868_148_2,
        107.868_133_4,
        107.868_160_9,
        107.868_110_1,
        107.868_151_2,
        107.868_146_9,
        107.868_136_0,
        107.868_125_4,
        107.868_126_1,
        107.868_145_0,
        107.868_136_8,
    ];
    let f_atm = anova_oneway(&[&atmwtag_0, &atmwtag_1]).unwrap();
    assert_rel_close(f_atm.statistic, 15.946_733_567_793, 1e-8, "AtmWtAg F");

    // Official NIST StRD SiRstv (5 groups x 5 obs, certified F = 1.18046237440255).
    let sirstv: [[f64; 5]; 5] = [
        [196.305_2, 196.124_0, 196.189_0, 196.256_9, 196.340_3],
        [196.304_2, 196.382_5, 196.166_9, 196.325_7, 196.042_2],
        [196.130_3, 196.200_5, 196.288_9, 196.034_3, 196.181_1],
        [196.279_5, 196.174_8, 196.149_4, 196.148_5, 195.988_5],
        [196.211_9, 196.105_1, 196.185_0, 196.005_2, 196.209_0],
    ];
    let sir_refs: Vec<&[f64]> = sirstv.iter().map(|g| g.as_slice()).collect();
    let f_sir = anova_oneway(&sir_refs).unwrap();
    assert_rel_close(f_sir.statistic, 1.180_462_374_402_55, 1e-9, "SiRstv F");

    // Official NIST StRD SmLs01 (base=1, certified F=21) and SmLs07..09 (1e12-offset, certified F=21, 201, 2001).
    let cases = [
        ("SmLs01", 1.0_f64, 10usize, 21.0_f64, 1e-11),
        ("SmLs07", 1e12_f64, 10usize, 21.0_f64, 1e-4),
        ("SmLs08", 1e12_f64, 100usize, 201.0_f64, 1e-4),
        ("SmLs09", 1e12_f64, 1000usize, 2001.0_f64, 1e-4),
    ];
    for (name, base, m, cert_f, rtol) in cases {
        let grps = generate_nist_smls(base, m);
        let refs: Vec<&[f64]> = grps.iter().map(Vec::as_slice).collect();
        let res = anova_oneway(&refs).unwrap();
        assert_rel_close(res.statistic, cert_f, rtol, name);
    }
}

#[test]
fn tier_b_power_transforms_boxcox_and_yeojohnson() {
    let x_pos = [1.2, 2.5, 3.1, 4.8, 6.4, 9.2, 12.7, 18.5, 25.0, 41.3];
    let bc = boxcox_transform(&x_pos, None, Some(0.05)).unwrap();
    assert_abs_close(bc.lambda, 0.047_592_284_459_477, 1e-5, "boxcox lambda");
    assert_rel_close(
        bc.max_log_likelihood,
        -20.766_727_813_746_7,
        1e-7,
        "boxcox llf",
    );
    let llf_check = boxcox_llf(&x_pos, bc.lambda).unwrap();
    assert_abs_close(llf_check, bc.max_log_likelihood, 1e-12, "boxcox_llf match");
    let ci = bc.conf_int.unwrap();
    assert_abs_close(ci.lower, -0.568_565_093_529_447, 1e-4, "boxcox ci lower");
    assert_abs_close(ci.upper, 0.682_986_097_124_801, 1e-4, "boxcox ci upper");

    // Fixed lambda = 0 equals ln(x).
    let bc0 = boxcox_transform(&x_pos, Some(0.0), None).unwrap();
    for (&got, &xi) in bc0.transformed.iter().zip(x_pos.iter()) {
        assert_abs_close(got, xi.ln(), 1e-14, "boxcox lambda=0");
    }

    // Yeo-Johnson on signed data matches scipy.stats.yeojohnson.
    let x_mix = [-3.2, -1.5, -0.4, 0.0, 0.7, 1.9, 3.5, 6.8, 12.1, 24.0];
    let yj = yeojohnson_transform(&x_mix, None).unwrap();
    assert_abs_close(yj.lambda, 0.465_129_100_177_795, 1e-5, "yeojohnson lambda");
    assert_rel_close(
        yj.max_log_likelihood,
        -16.655_605_302_486_6,
        1e-7,
        "yeojohnson llf",
    );
    assert_abs_close(
        yeojohnson_llf(&x_mix, yj.lambda).unwrap(),
        yj.max_log_likelihood,
        1e-12,
        "yeojohnson_llf match",
    );
}

#[test]
fn tier_b_entropy_agreement_and_meta_analysis() {
    // 1. Shannon entropy & KL divergence.
    assert_rel_close(
        shannon_entropy(&[0.2, 0.3, 0.5], None, None).unwrap(),
        1.029_653_014_064_57,
        1e-13,
        "shannon H(p)",
    );
    assert_rel_close(
        shannon_entropy(&[0.2, 0.3, 0.5], Some(&[0.25, 0.25, 0.5]), None).unwrap(),
        0.010_067_756_775_344_4,
        1e-12,
        "KL divergence",
    );
    assert_abs_close(
        shannon_entropy(&[0.5, 0.5], None, Some(2.0)).unwrap(),
        1.0,
        1e-15,
        "base-2 entropy",
    );

    // 2. Differential entropy (all 4 SciPy methods).
    let x_de = [
        -1.8, -1.2, -0.9, -0.5, -0.2, 0.0, 0.15, 0.4, 0.7, 1.0, 1.35, 1.9,
    ];
    assert_rel_close(
        differential_entropy(&x_de, DiffEntropyMethod::Vasicek, None, None).unwrap(),
        1.156_561_144_537_59,
        1e-12,
        "Vasicek",
    );
    assert_rel_close(
        differential_entropy(&x_de, DiffEntropyMethod::VanEs, None, None).unwrap(),
        1.472_902_855_757_47,
        1e-12,
        "VanEs",
    );
    assert_rel_close(
        differential_entropy(&x_de, DiffEntropyMethod::Ebrahimi, None, None).unwrap(),
        1.370_050_118_781_27,
        1e-12,
        "Ebrahimi",
    );
    assert_rel_close(
        differential_entropy(&x_de, DiffEntropyMethod::Correa, None, None).unwrap(),
        1.246_268_241_173_41,
        1e-12,
        "Correa",
    );

    // 3. Cohen's kappa (unweighted, linear, quadratic) + Fleiss' kappa.
    let ktbl =
        mat_from_row_major(&[20.0, 5.0, 0.0, 10.0, 15.0, 5.0, 0.0, 5.0, 25.0], 3, 3).unwrap();
    let ku = cohens_kappa(ktbl.as_ref(), KappaWeights::Unweighted).unwrap();
    assert_rel_close(ku.kappa, 0.559_585_492_228, 1e-10, "cohen unweighted kappa");
    assert_rel_close(
        ku.std_error,
        0.073_254_783_762,
        1e-10,
        "cohen unweighted se",
    );
    assert_rel_close(
        ku.std_error_null,
        0.076_224_560_434,
        1e-10,
        "cohen unweighted se0",
    );

    let kl = cohens_kappa(ktbl.as_ref(), KappaWeights::Linear).unwrap();
    assert_rel_close(kl.kappa, 0.671_814_671_815, 1e-10, "cohen linear kappa");
    assert_rel_close(kl.std_error, 0.058_441_408_911, 1e-10, "cohen linear se");

    let kq = cohens_kappa(ktbl.as_ref(), KappaWeights::Quadratic).unwrap();
    assert_rel_close(kq.kappa, 0.782_608_695_652, 1e-10, "cohen quad kappa");
    assert_rel_close(kq.std_error, 0.042_195_349_511, 1e-10, "cohen quad se");

    #[rustfmt::skip]
    let ftbl = mat_from_row_major(
        &[
            0.0, 0.0, 0.0, 0.0, 14.0,
            0.0, 2.0, 6.0, 4.0, 2.0,
            0.0, 0.0, 3.0, 5.0, 6.0,
            0.0, 3.0, 9.0, 2.0, 0.0,
            2.0, 2.0, 8.0, 1.0, 1.0,
            7.0, 7.0, 0.0, 0.0, 0.0,
            3.0, 2.0, 6.0, 3.0, 0.0,
            2.0, 5.0, 3.0, 2.0, 2.0,
            6.0, 5.0, 2.0, 1.0, 0.0,
            0.0, 2.0, 2.0, 3.0, 7.0,
        ],
        10,
        5,
    )
    .unwrap();
    let fl = fleiss_kappa(ftbl.as_ref()).unwrap();
    assert_rel_close(fl.kappa, 0.209_930_704_421_955, 1e-12, "fleiss kappa");
    assert!(fl.p_value < 1e-5);

    // 4. Meta-analysis (Fixed, DerSimonian-Laird, Paule-Mandel, REML).
    let eff = [0.2, 0.5, 0.8, 0.3, 1.1, 0.6];
    let var = [0.04, 0.05, 0.08, 0.03, 0.09, 0.06];
    let m_fe = meta_analysis(&eff, &var, MetaMethod::Fixed, 0.05).unwrap();
    assert_rel_close(m_fe.effect, 0.482_435_597_2, 1e-8, "meta FE effect");
    assert_rel_close(m_fe.q_stat, 8.838_407_494_1, 1e-8, "meta Q");
    assert_eq!(m_fe.tau2, 0.0);

    let m_dl = meta_analysis(&eff, &var, MetaMethod::DerSimonianLaird, 0.05).unwrap();
    assert_rel_close(m_dl.effect, 0.523_609_437_8, 1e-8, "meta DL effect");
    assert_rel_close(m_dl.std_error, 0.125_092_804_0, 1e-8, "meta DL se");
    assert_rel_close(m_dl.tau2, 0.040_024_420_0, 1e-7, "meta DL tau2");

    let m_pm = meta_analysis(&eff, &var, MetaMethod::PauleMandel, 0.05).unwrap();
    assert_rel_close(m_pm.effect, 0.526_797_111_5, 1e-8, "meta PM effect");
    assert_rel_close(m_pm.std_error, 0.128_961_480_9, 1e-8, "meta PM se");
    assert_rel_close(m_pm.tau2, 0.045_675_938_1, 1e-7, "meta PM tau2");

    let m_reml = meta_analysis(&eff, &var, MetaMethod::Reml, 0.05).unwrap();
    assert!(m_reml.tau2 > 0.02 && m_reml.tau2 < 0.10);
    assert!(m_reml.effect > 0.48 && m_reml.effect < 0.58);
    assert!((m_reml.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn tier_b_extended_tests_scale_gof_dunnett_association_contingency_prop_tost() {
    let a_x = [1.1, 2.3, 3.7, 4.2, 5.9, 6.4, 7.1, 8.8];
    let a_y = [3.5, 3.8, 4.1, 4.5, 4.9, 5.2, 5.4, 5.6];

    // Ansari-Bradley & Mood scale tests.
    let ab = ansari_bradley_test(&a_x, &a_y, Alternative::TwoSided).unwrap();
    assert_abs_close(ab.statistic, 24.0, 1e-12, "ansari stat");
    assert_rel_close(
        ab.p_value,
        0.011_810_411_810_411_81,
        1e-10,
        "ansari exact p",
    );

    let md = mood_scale_test(&a_x, &a_y, Alternative::TwoSided).unwrap();
    assert_rel_close(md.statistic, 2.562_250_192_783_712, 1e-12, "mood z");
    assert_rel_close(md.p_value, 0.010_399_637_135_874_37, 1e-11, "mood p");

    // Epps-Singleton & BWS permutation test.
    let es = epps_singleton_2samp(&a_x, &a_y, None).unwrap();
    assert_rel_close(es.statistic, 8.389_747_774_694_928, 1e-10, "epps stat");
    assert_rel_close(es.p_value, 0.078_300_480_537_905_81, 1e-9, "epps p");

    let bws_a = bws_test(&a_x, &a_y, Alternative::TwoSided, Some(999), 42).unwrap();
    let bws_b = bws_test(&a_x, &a_y, Alternative::TwoSided, Some(999), 42).unwrap();
    assert_eq!(bws_a.p_value.to_bits(), bws_b.p_value.to_bits());
    assert!(bws_a.statistic > 0.0 && bws_a.p_value > 0.0 && bws_a.p_value <= 1.0);

    // k-sample Anderson-Darling.
    let ak = anderson_ksamp(&[&a_x, &a_y], true).unwrap();
    assert_rel_close(
        ak.statistic,
        0.615_062_977_673_560,
        1e-10,
        "anderson_ksamp stat",
    );
    assert_rel_close(ak.p_value, 0.184_333_487_705_360, 1e-5, "anderson_ksamp p");

    // Multi-distribution Anderson-Darling & Lilliefors.
    let x_pos = [1.2, 2.5, 3.1, 4.8, 6.4, 9.2, 12.7, 18.5, 25.0, 41.3];
    let x_de = [
        -1.8, -1.2, -0.9, -0.5, -0.2, 0.0, 0.15, 0.4, 0.7, 1.0, 1.35, 1.9,
    ];
    assert_rel_close(
        anderson_darling_test(&x_pos, AdDistribution::Exponential)
            .unwrap()
            .statistic,
        0.140_680_352_484_441,
        1e-10,
        "AD exponential",
    );
    assert_rel_close(
        anderson_darling_test(&x_de, AdDistribution::Logistic)
            .unwrap()
            .statistic,
        0.095_037_241_265_658,
        1e-5,
        "AD logistic",
    );
    assert_rel_close(
        anderson_darling_test(&x_de, AdDistribution::GumbelRight)
            .unwrap()
            .statistic,
        0.201_446_955_029_679,
        1e-6,
        "AD gumbel_r",
    );
    assert_rel_close(
        anderson_darling_test(&x_de, AdDistribution::GumbelLeft)
            .unwrap()
            .statistic,
        0.169_390_568_477_121,
        1e-6,
        "AD gumbel_l",
    );
    assert!(
        anderson_darling_test(&x_de, AdDistribution::Normal)
            .unwrap()
            .p_value
            > 0.5
    );

    let lf_n = lilliefors_test(&x_de, LillieforsDist::Normal).unwrap();
    assert_rel_close(
        lf_n.statistic,
        0.066_798_599_934_144,
        1e-11,
        "Lilliefors norm D",
    );
    assert!(lf_n.p_value > 0.5);
    let lf_e = lilliefors_test(&x_pos, LillieforsDist::Exponential).unwrap();
    assert_rel_close(
        lf_e.statistic,
        0.098_558_055_980_467,
        1e-11,
        "Lilliefors exp D",
    );
    assert!(lf_e.p_value > 0.5);

    // Dunnett many-to-one test.
    let ctrl = [1.0, 1.2, 0.9, 1.1, 1.05, 0.95];
    let trt1 = [1.1, 1.0, 1.15, 0.95, 1.05, 1.1];
    let trt2 = [3.5, 3.7, 3.4, 3.6, 3.8, 3.5];
    let dun = dunnett_test(&[&trt1, &trt2], &ctrl, Alternative::TwoSided).unwrap();
    assert_eq!(dun.statistics.len(), 2);
    assert!(dun.p_values[0] > 0.5);
    assert!(dun.p_values[1] < 1e-8);

    // Somers' D & Chatterjee's xi.
    let sd = somers_d(
        &[0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0],
        &[1.0, 1.0, 2.0, 2.0, 3.0, 2.0, 4.0, 4.0],
        Alternative::TwoSided,
    )
    .unwrap();
    assert_rel_close(sd.statistic, 0.72, 1e-13, "somers_d");
    assert_rel_close(sd.p_value, 2.034_554_614_544_42e-7, 1e-11, "somers_d p");

    let xi = chatterjee_xi(
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        &[0.0, 0.84, 0.91, 0.14, -0.76, -0.96, -0.28, 0.66, 0.99, 0.41],
    )
    .unwrap();
    assert_rel_close(xi.statistic, 0.212_121_212_121_212, 1e-12, "chatterjee xi");
    assert_rel_close(xi.p_value, 0.149_799_619_184_637, 1e-10, "chatterjee p");

    // 2x2 Odds Ratio & Relative Risk.
    let or = odds_ratio_2x2([[10, 5], [3, 12]], 0.05).unwrap();
    assert_rel_close(or.odds_ratio, 8.0, 1e-14, "odds ratio");
    assert!(or.conf_int.contains(or.odds_ratio) && or.p_value < 0.02);

    let rr = relative_risk_2x2(10, 15, 3, 15, 0.05).unwrap();
    assert_rel_close(rr.relative_risk, 10.0 / 3.0, 1e-14, "relative risk");
    assert_rel_close(rr.conf_int.lower, 1.139_348_169_908_76, 1e-12, "rr ci lo");
    assert_rel_close(rr.conf_int.upper, 9.752_164_794_367_41, 1e-12, "rr ci hi");

    // Proportion CIs (all 5 methods) & proportion z-test.
    let ci_w = proportion_confint(45, 100, 0.05, PropCiMethod::Wilson).unwrap();
    assert_rel_close(ci_w.lower, 0.356_145_379_795_120, 1e-11, "wilson lo");
    assert_rel_close(ci_w.upper, 0.547_553_970_025_579, 1e-11, "wilson hi");

    let ci_b = proportion_confint(45, 100, 0.05, PropCiMethod::Beta).unwrap();
    assert_rel_close(ci_b.lower, 0.350_320_229_239_672, 1e-10, "beta lo");
    assert_rel_close(ci_b.upper, 0.552_719_811_226_064, 1e-10, "beta hi");

    let ci_j = proportion_confint(45, 100, 0.05, PropCiMethod::Jeffreys).unwrap();
    assert_rel_close(ci_j.lower, 0.355_076_941_894_331, 1e-10, "jeffreys lo");
    assert_rel_close(ci_j.upper, 0.547_771_007_959_965, 1e-10, "jeffreys hi");

    let ci_ac = proportion_confint(45, 100, 0.05, PropCiMethod::AgrestiCoull).unwrap();
    assert_rel_close(ci_ac.lower, 0.356_128_168_262_040, 1e-11, "ac lo");
    assert_rel_close(ci_ac.upper, 0.547_571_181_558_659, 1e-11, "ac hi");

    let ci_n = proportion_confint(45, 100, 0.05, PropCiMethod::Normal).unwrap();
    assert!(ci_n.contains(0.45));

    let pz = proportions_ztest(&[45, 30], &[100, 100], None, Alternative::TwoSided).unwrap();
    assert_rel_close(pz.statistic, 2.190_890_230_020_66, 1e-12, "prop ztest z");
    assert_rel_close(pz.p_value, 0.028_459_736_916_311, 1e-12, "prop ztest p");

    // Two-sample TOST equivalence test.
    let tost = tost_ind(&a_x, &a_y, -2.0, 2.0, false).unwrap();
    assert_rel_close(tost.p_value, 0.056_325_936_209_405, 1e-11, "tost p");
    assert_rel_close(
        tost.lower_test.statistic,
        2.432_436_418_781_97,
        1e-11,
        "tost t_low",
    );
    assert_rel_close(
        tost.upper_test.statistic,
        -1.775_021_170_462_52,
        1e-11,
        "tost t_high",
    );
}

#[test]
fn rust_only_stats_apis_fligner_mood_median_cochran_runs_sign_kdend_jackknife() {
    let g1 = [1.0, 1.2, 0.9, 1.1, 1.3, 0.8];
    let g2 = [1.05, 0.95, 1.15, 0.85, 1.0, 1.1];
    let g3 = [4.0, 4.5, 3.8, 4.2, 4.1, 3.9];

    let fk = fligner_killeen_test(&[&g1, &g2, &g3]).unwrap();
    assert!(fk.statistic.is_finite() && fk.p_value > 0.05);

    let mm = mood_median_test(&[&g1, &g2, &g3]).unwrap();
    assert!(mm.statistic > 0.0 && mm.p_value < 0.05);

    // Cochran's Q on 12 subjects x 3 binary treatments (treatment 2 succeeds far more often).
    #[rustfmt::skip]
    let bin_mat = mat_from_row_major(
        &[
            0.0, 0.0, 1.0,
            0.0, 0.0, 1.0,
            0.0, 1.0, 1.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, 1.0,
            1.0, 0.0, 1.0,
            0.0, 0.0, 1.0,
            0.0, 1.0, 1.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, 1.0,
            1.0, 1.0, 1.0,
        ],
        12,
        3,
    )
    .unwrap();
    let cq = cochran_q(bin_mat.as_ref()).unwrap();
    assert!(cq.statistic > 10.0 && cq.p_value < 0.01);

    // Wald-Wolfowitz runs test detects monotone trend.
    let mono: Vec<f64> = (1..=20).map(|i| i as f64).collect();
    let rt = runs_test(&mono).unwrap();
    assert!(rt.p_value < 1e-3);

    // Exact sign test.
    let pos_vals = [1.2, 2.3, 0.8, 1.9, 3.1, 2.5, 0.4, 1.7, 2.0, 1.5];
    let st = sign_test(&pos_vals, 0.0, Alternative::Greater).unwrap();
    assert_rel_close(st.p_value, 1.0 / 1024.0, 1e-12, "sign test 10/10");

    // Multivariate KdeNd density evaluation.
    let mut rng = SoRng::seed(2026);
    let data_2d = Mat::from_fn(80, 2, |_, _| rng.standard_normal());
    let kde = KdeNd::fit(data_2d.as_ref(), BandwidthRule::Scott).unwrap();
    assert_eq!(kde.dim(), 2);
    let p_origin = kde.pdf(&[0.0, 0.0]).unwrap();
    let p_far = kde.pdf(&[5.0, 5.0]).unwrap();
    assert!(p_origin > p_far && p_origin > 0.05);
    let evals = kde
        .pdf_mat(
            mat_from_row_major(&[0.0, 0.0, 5.0, 5.0], 2, 2)
                .unwrap()
                .as_ref(),
        )
        .unwrap();
    assert_abs_close(evals[0], p_origin, 1e-14, "KdeNd pdf_mat[0]");

    // Jackknife of the sample mean reproduces exact analytical SE = s / sqrt(n) and zero bias.
    let sample = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
    let jk = jackknife(&sample, |s| mean(s).unwrap()).unwrap();
    let exact_se = std_dev(&sample, 1).unwrap() / (sample.len() as f64).sqrt();
    assert_abs_close(jk.bias, 0.0, 1e-14, "jackknife mean bias");
    assert_rel_close(jk.std_error, exact_se, 1e-13, "jackknife mean se");
}
