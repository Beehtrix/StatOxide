#![allow(
    unused_crate_dependencies,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test targets do not use every crate dependency and unwrap validated fixtures"
)]

use std::f64::consts::PI;

use so_core::{SoRng, VcovKind};
use so_linalg::{Mat, mat_from_row_major};
use so_reg::{
    BetaLink, BetaRegConfig, BetaRegModel, DiscreteConfig, GamConfig, GamModel, GlmConfig,
    GlmFamily, GlmLink, GlmModel, HurdleKind, HurdleModel, KernelReg, KernelRegKind, LmmConfig,
    LmmModel, MultinomialLogit, OlsModel, RecursiveLs, RestrictedLsModel, RollingOls, SmoothKernel,
    anova_lm_nested, chow_test, covratio, delta_method, dfbetas, goldfeld_quandt_test,
    internally_studentized_residuals, likelihood_ratio_test,
};
use so_special::expit;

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

const NIST_PONTIUS: [(f64, f64); 40] = [
    (0.110_19, 150_000.0),
    (0.110_52, 150_000.0),
    (0.219_56, 300_000.0),
    (0.220_18, 300_000.0),
    (0.329_49, 450_000.0),
    (0.329_39, 450_000.0),
    (0.438_99, 600_000.0),
    (0.438_86, 600_000.0),
    (0.548_03, 750_000.0),
    (0.547_98, 750_000.0),
    (0.656_94, 900_000.0),
    (0.657_39, 900_000.0),
    (0.765_62, 1_050_000.0),
    (0.765_96, 1_050_000.0),
    (0.874_87, 1_200_000.0),
    (0.874_74, 1_200_000.0),
    (0.982_92, 1_350_000.0),
    (0.983_00, 1_350_000.0),
    (1.091_46, 1_500_000.0),
    (1.091_50, 1_500_000.0),
    (1.200_01, 1_650_000.0),
    (1.200_04, 1_650_000.0),
    (1.308_22, 1_800_000.0),
    (1.308_18, 1_800_000.0),
    (1.415_99, 1_950_000.0),
    (1.416_13, 1_950_000.0),
    (1.523_99, 2_100_000.0),
    (1.524_08, 2_100_000.0),
    (1.631_94, 2_250_000.0),
    (1.631_59, 2_250_000.0),
    (1.739_47, 2_400_000.0),
    (1.739_65, 2_400_000.0),
    (1.846_46, 2_550_000.0),
    (1.846_96, 2_550_000.0),
    (1.953_92, 2_700_000.0),
    (1.954_45, 2_700_000.0),
    (2.061_28, 2_850_000.0),
    (2.061_77, 2_850_000.0),
    (2.168_44, 3_000_000.0),
    (2.168_29, 3_000_000.0),
];

const NIST_FILIP: [(f64, f64); 82] = [
    (0.8116, -6.860_120_914),
    (0.9072, -4.324_130_045),
    (0.9052, -4.358_625_055),
    (0.9039, -4.358_426_747),
    (0.8053, -6.955_852_379),
    (0.8377, -6.661_145_254),
    (0.8667, -6.355_462_942),
    (0.8809, -6.118_102_026),
    (0.7975, -7.115_148_017),
    (0.8162, -6.815_308_569),
    (0.8515, -6.519_993_057),
    (0.8766, -6.204_119_983),
    (0.8885, -5.853_871_964),
    (0.8859, -6.109_523_091),
    (0.8959, -5.798_329_820),
    (0.8913, -5.482_672_118),
    (0.8959, -5.171_791_386),
    (0.8971, -4.851_705_903),
    (0.9021, -4.517_126_416),
    (0.9090, -4.143_573_228),
    (0.9139, -3.709_075_441),
    (0.9199, -3.499_489_089),
    (0.8692, -6.300_769_497),
    (0.8872, -5.953_504_836),
    (0.8900, -5.642_065_153),
    (0.8910, -5.031_376_979),
    (0.8977, -4.680_685_696),
    (0.9035, -4.329_846_955),
    (0.9078, -3.928_486_195),
    (0.7675, -8.567_351_340),
    (0.7705, -8.363_211_311),
    (0.7713, -8.107_682_739),
    (0.7736, -7.823_908_741),
    (0.7775, -7.522_878_745),
    (0.7841, -7.218_819_279),
    (0.7971, -6.920_818_754),
    (0.8329, -6.628_932_138),
    (0.8641, -6.323_946_875),
    (0.8804, -5.991_399_828),
    (0.7668, -8.781_464_495),
    (0.7633, -8.663_140_179),
    (0.7678, -8.473_531_488),
    (0.7697, -8.247_337_057),
    (0.7700, -7.971_428_747),
    (0.7749, -7.676_129_393),
    (0.7796, -7.352_812_702),
    (0.7897, -7.072_065_318),
    (0.8131, -6.774_174_009),
    (0.8498, -6.478_861_916),
    (0.8741, -6.159_517_513),
    (0.8061, -6.835_647_144),
    (0.8460, -6.531_652_670),
    (0.8751, -6.224_098_421),
    (0.8856, -5.910_094_889),
    (0.8919, -5.598_599_459),
    (0.8934, -5.290_645_224),
    (0.8940, -4.974_284_616),
    (0.8957, -4.644_548_480),
    (0.9047, -4.290_560_426),
    (0.9129, -3.885_055_584),
    (0.9209, -3.408_378_962),
    (0.9219, -3.132_002_490),
    (0.7739, -8.726_767_166),
    (0.7681, -8.666_955_970),
    (0.7665, -8.511_026_475),
    (0.7703, -8.165_388_579),
    (0.7702, -7.886_056_648),
    (0.7761, -7.588_043_762),
    (0.7809, -7.283_412_422),
    (0.7961, -6.995_678_626),
    (0.8253, -6.691_862_621),
    (0.8602, -6.392_544_977),
    (0.8809, -6.067_374_056),
    (0.8301, -6.684_029_655),
    (0.8664, -6.378_719_832),
    (0.8834, -6.065_855_188),
    (0.8898, -5.752_272_167),
    (0.8964, -5.132_414_673),
    (0.8963, -4.811_352_704),
    (0.9074, -4.098_269_308),
    (0.9119, -3.661_742_770),
    (0.9228, -3.264_401_100),
];

#[test]
fn nist_strd_linregress_norris_pontius_noint_wampler_and_filip() {
    // 1. Norris (36 obs).
    let y_nor = [
        0.1, 338.8, 118.1, 888.0, 9.2, 228.1, 668.5, 998.5, 449.1, 778.9, 559.2, 0.3, 0.1, 778.1,
        668.8, 339.3, 448.9, 10.8, 557.7, 228.3, 998.0, 888.8, 119.6, 0.3, 0.6, 557.6, 339.3,
        888.0, 998.5, 778.9, 10.2, 117.6, 228.9, 668.4, 449.2, 0.2,
    ];
    let x_nor = [
        0.2, 337.4, 118.2, 884.6, 10.1, 226.5, 666.3, 996.3, 448.6, 777.0, 558.2, 0.4, 0.6, 775.5,
        666.9, 338.0, 447.5, 11.6, 556.0, 228.1, 995.8, 887.6, 120.2, 0.3, 0.3, 556.8, 339.1,
        887.2, 999.0, 779.0, 11.1, 118.3, 229.2, 669.1, 448.9, 0.5,
    ];
    let mat_nor = Mat::from_fn(36, 2, |i, j| if j == 0 { 1.0 } else { x_nor[i] });
    let fit_nor = OlsModel::fit(mat_nor.as_ref(), &y_nor, None).unwrap();
    assert_rel_close(
        fit_nor.coefficients[0],
        -0.262_323_073_774_029,
        1e-11,
        "Norris b0",
    );
    assert_rel_close(
        fit_nor.coefficients[1],
        1.002_116_818_020_45,
        1e-11,
        "Norris b1",
    );
    assert_rel_close(
        fit_nor.std_errors[0],
        0.232_818_234_301_152,
        1e-11,
        "Norris se0",
    );
    assert_rel_close(
        fit_nor.std_errors[1],
        0.429_796_848_199_937e-3,
        1e-11,
        "Norris se1",
    );
    assert_rel_close(fit_nor.sigma, 0.884_796_396_144_373, 1e-11, "Norris sigma");
    assert_rel_close(fit_nor.r_squared, 0.999_993_745_883_712, 1e-12, "Norris R2");

    // 2. Pontius (quadratic load-cell calibration, 40 obs).
    let y_p: Vec<f64> = NIST_PONTIUS.iter().map(|&(y, _)| y).collect();
    let x_p = Mat::from_fn(40, 3, |i, j| {
        let xv = NIST_PONTIUS[i].1;
        match j {
            0 => 1.0,
            1 => xv,
            _ => xv * xv,
        }
    });
    let fit_p = OlsModel::fit(x_p.as_ref(), &y_p, None).unwrap();
    let cert_p_b = [
        0.673_565_789_473_684e-3,
        0.732_059_160_401_003e-6,
        -0.316_081_871_345_029e-14,
    ];
    let cert_p_se = [
        0.107_938_612_033_077e-3,
        0.157_817_399_981_659e-9,
        0.486_652_849_992_036e-16,
    ];
    for j in 0..3 {
        assert_rel_close(fit_p.coefficients[j], cert_p_b[j], 1e-11, "Pontius beta");
        assert_rel_close(fit_p.std_errors[j], cert_p_se[j], 1e-11, "Pontius SE");
    }
    assert_rel_close(fit_p.rss, 0.155_761_768_796_992e-5, 1e-10, "Pontius RSS");
    assert_rel_close(fit_p.r_squared, 0.999_999_900_178_537, 1e-12, "Pontius R2");

    // 3. NoInt1 & NoInt2 (regression through the origin).
    let x_ni1 = Mat::from_fn(11, 1, |i, _| (60 + i) as f64);
    let y_ni1: Vec<f64> = (130..=140).map(|v| v as f64).collect();
    let f_ni1 = OlsModel::fit(x_ni1.as_ref(), &y_ni1, None).unwrap();
    assert_rel_close(
        f_ni1.coefficients[0],
        2.074_380_165_289_26,
        1e-13,
        "NoInt1 b",
    );
    assert_rel_close(
        f_ni1.std_errors[0],
        0.165_289_256_198_347e-1,
        1e-13,
        "NoInt1 se",
    );
    assert_rel_close(f_ni1.rss, 127.272_727_272_727, 1e-12, "NoInt1 rss");
    assert_rel_close(f_ni1.r_squared, 0.999_365_492_298_663, 1e-13, "NoInt1 r2");

    let x_ni2 = Mat::from_fn(3, 1, |i, _| [4.0, 5.0, 6.0][i]);
    let f_ni2 = OlsModel::fit(x_ni2.as_ref(), &[3.0, 4.0, 4.0], None).unwrap();
    assert_rel_close(
        f_ni2.coefficients[0],
        0.727_272_727_272_727,
        1e-13,
        "NoInt2 b",
    );
    assert_rel_close(
        f_ni2.std_errors[0],
        0.420_827_318_078_432e-1,
        1e-13,
        "NoInt2 se",
    );
    assert_rel_close(f_ni2.rss, 0.272_727_272_727_273, 1e-12, "NoInt2 rss");
    assert_rel_close(f_ni2.r_squared, 0.993_348_115_299_335, 1e-13, "NoInt2 r2");

    // 4. Wampler1 & Wampler3 (ill-conditioned degree-5 polynomials).
    let wampler_delta = [
        759.0, -2048.0, 2048.0, -2048.0, 2523.0, -2048.0, 2048.0, -2048.0, 1838.0, -2048.0, 2048.0,
        -2048.0, 1838.0, -2048.0, 2048.0, -2048.0, 2523.0, -2048.0, 2048.0, -2048.0, 759.0,
    ];
    let x_w = Mat::from_fn(21, 6, |i, j| (i as f64).powi(j as i32));
    let y_w1: Vec<f64> = (0..21)
        .map(|i| {
            let x = i as f64;
            1.0 + x + x.powi(2) + x.powi(3) + x.powi(4) + x.powi(5)
        })
        .collect();
    let y_w3: Vec<f64> = y_w1
        .iter()
        .zip(wampler_delta.iter())
        .map(|(&y, &d)| y + d)
        .collect();

    let f_w1 = OlsModel::fit(x_w.as_ref(), &y_w1, None).unwrap();
    for &coef in f_w1.coefficients.iter().take(6) {
        assert_rel_close(coef, 1.0, 1e-8, "Wampler1 beta");
    }
    assert!(f_w1.rss < 1e-15);

    let f_w3 = OlsModel::fit(x_w.as_ref(), &y_w3, None).unwrap();
    for &coef in f_w3.coefficients.iter().take(6) {
        assert_rel_close(coef, 1.0, 1e-8, "Wampler3 beta");
    }
    assert_rel_close(f_w3.rss, 83_554_268.0, 1e-10, "Wampler3 rss");
    assert_rel_close(f_w3.r_squared, 0.999_995_559_017_761, 1e-10, "Wampler3 r2");

    // 5. Filip (degree-10 extreme ill-conditioning, kappa ~ 3.4e15).
    let y_f: Vec<f64> = NIST_FILIP.iter().map(|&(y, _)| y).collect();
    let x_f = Mat::from_fn(82, 11, |i, j| NIST_FILIP[i].1.powi(j as i32));
    let cert_f_beta = [
        -1_467.489_614_229_80,
        -2_772.179_591_933_42,
        -2_316.371_081_608_93,
        -1_127.973_940_983_72,
        -354.478_233_703_349,
        -75.124_201_739_375_7,
        -10.875_318_035_534_3,
        -1.062_214_985_889_47,
        -0.670_191_154_593_408e-1,
        -0.246_781_078_275_479e-2,
        -0.402_962_525_080_404e-4,
    ];
    let f_fil = OlsModel::fit(x_f.as_ref(), &y_f, None).unwrap();
    assert_eq!(f_fil.rank, 11);
    for j in 0..11 {
        assert_rel_close(f_fil.coefficients[j], cert_f_beta[j], 1e-6, "Filip beta");
    }
    assert_rel_close(f_fil.rss, 0.795_851_382_172_941e-3, 1e-6, "Filip rss");
    assert_rel_close(f_fil.r_squared, 0.996_727_416_185_620, 1e-9, "Filip r2");
}

#[test]
fn wave2_bugfixes_lmm_q2_gam_poisson_gamma_mnlogit_unscaled_glm_clustered() {
    let mut rng = SoRng::seed(2026);

    // Fix 1: LmmModel q=2 random-intercept + random-slope with correlated random effects.
    let g_cnt = 20usize;
    let m_obs = 8usize;
    let n_lmm = g_cnt * m_obs;
    let mut groups = Vec::with_capacity(n_lmm);
    let x_lmm = Mat::from_fn(n_lmm, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            ((i % m_obs) as f64) - 3.5
        }
    });
    let mut y_lmm = Vec::with_capacity(n_lmm);
    for g in 0..g_cnt {
        let u0 = rng.standard_normal();
        let u1 = rng.standard_normal();
        let b0 = 1.6 * u0;
        let b1 = 0.35 * u0 + 0.55 * u1;
        for t in 0..m_obs {
            let row = g * m_obs + t;
            groups.push(g);
            let xv = x_lmm[(row, 1)];
            y_lmm.push(3.0 + 1.2 * xv + b0 + b1 * xv + 0.4 * rng.standard_normal());
        }
    }
    let lmm = LmmModel::fit(
        x_lmm.as_ref(),
        &y_lmm,
        x_lmm.as_ref(),
        &groups,
        &LmmConfig::default(),
        None,
    )
    .unwrap();
    assert!(lmm.converged);
    assert_eq!(lmm.random_cov.nrows(), 2);
    assert!(lmm.random_cov[(0, 0)] > 0.5 && lmm.random_cov[(1, 1)] > 0.05);
    assert!((lmm.beta[0] - 3.0).abs() < 1.2 && (lmm.beta[1] - 1.2).abs() < 0.5);

    // Fix 2: GamModel with Poisson & Gamma families (sum-to-zero Householder projection).
    let n_gam = 100usize;
    let x_g: Vec<f64> = (0..n_gam)
        .map(|i| (i as f64) * 2.0 * PI / (n_gam as f64))
        .collect();
    let y_pois: Vec<f64> = x_g
        .iter()
        .map(|&xi| {
            let rate = (1.0 + 0.6 * xi.sin()).exp();
            // Deterministic Poisson draw via Knuth algorithm.
            let lim = (-rate).exp();
            let mut cnt = 0usize;
            let mut prod = rng.next_f64();
            while prod > lim && cnt < 200 {
                cnt += 1;
                prod *= rng.next_f64();
            }
            cnt as f64
        })
        .collect();
    let gam_p = GamModel::fit(&[&x_g], &y_pois, GlmFamily::Poisson, &GamConfig::default()).unwrap();
    assert!(gam_p.converged);
    let pred_p = gam_p.predict(&[&[0.5 * PI, 1.5 * PI]]).unwrap();
    assert!(pred_p[0] > pred_p[1] * 1.5);

    let y_gamma: Vec<f64> = x_g
        .iter()
        .map(|&xi| (0.8 + 0.5 * xi.cos() + 0.1 * rng.standard_normal()).exp())
        .collect();
    let gam_g = GamModel::fit(&[&x_g], &y_gamma, GlmFamily::Gamma, &GamConfig::default()).unwrap();
    assert!(gam_g.converged);
    let pred_g = gam_g.predict(&[&[0.0, PI]]).unwrap();
    assert!(pred_g[0] > pred_g[1] * 1.5);

    // Fix 3: MultinomialLogit on poorly scaled predictors (1e4 scale mismatch).
    let n_mn = 240usize;
    let x_mn = Mat::from_fn(n_mn, 3, |_, j| match j {
        0 => 1.0,
        1 => 10_000.0 + 500.0 * rng.standard_normal(),
        _ => 1e-3 * rng.standard_normal(),
    });
    let mut y_mn = Vec::with_capacity(n_mn);
    for i in 0..n_mn {
        let z1 = (x_mn[(i, 1)] - 10_000.0) / 500.0;
        let z2 = x_mn[(i, 2)] * 1_000.0;
        let l1 = 0.2 + 1.4 * z1 - 0.8 * z2;
        let l2 = -0.3 - 1.1 * z1 + 1.0 * z2;
        let m = 0.0_f64.max(l1).max(l2);
        let den = (-m).exp() + (l1 - m).exp() + (l2 - m).exp();
        let p0 = (-m).exp() / den;
        let p1 = (l1 - m).exp() / den;
        let u = rng.next_f64();
        y_mn.push(if u < p0 {
            0
        } else if u < p0 + p1 {
            1
        } else {
            2
        });
    }
    let mnl = MultinomialLogit::fit(x_mn.as_ref(), &y_mn, 3, &DiscreteConfig::default()).unwrap();
    assert!(mnl.converged);
    assert!(mnl.coefficients[(0, 1)] > 0.0 && mnl.coefficients[(1, 1)] < 0.0);
    assert!(mnl.coefficients[(0, 2)] < 0.0 && mnl.coefficients[(1, 2)] > 0.0);

    // Fix 4: GlmModel with one-way clustered covariance via GlmConfig::with_one_way_clusters.
    let glm_hom = GlmModel::fit(
        x_lmm.as_ref(),
        &y_lmm,
        &GlmConfig::new(GlmFamily::Gaussian).with_link(GlmLink::Identity),
        None,
    )
    .unwrap();
    let glm_cl = GlmModel::fit(
        x_lmm.as_ref(),
        &y_lmm,
        &GlmConfig::new(GlmFamily::Gaussian)
            .with_vcov_kind(VcovKind::Clustered {
                groups: g_cnt,
                small_sample_correction: true,
            })
            .with_one_way_clusters(groups.clone()),
        None,
    )
    .unwrap();
    // Strong group random intercept inflates clustered SE dramatically over homoskedastic SE.
    assert!(glm_cl.std_errors[0] > glm_hom.std_errors[0] * 1.5);
    assert!(glm_cl.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));
}

#[test]
fn tier_b_betareg_anova_lm_nested_predict_intervals_dfbetas_covratio_rstandard() {
    let mut rng = SoRng::seed(31415);

    // 1. BetaRegModel across Logit, Probit, and Cloglog links.
    let n_b = 180usize;
    let x_b = Mat::from_fn(
        n_b,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let mut y_b = Vec::with_capacity(n_b);
    for i in 0..n_b {
        let mu = expit(-0.3 + 0.9 * x_b[(i, 1)]);
        // Generate smooth Beta-like draws around mu with precision phi ~ 15 via logit-normal.
        let eta_draw = (mu / (1.0 - mu)).ln() + 0.45 * rng.standard_normal();
        y_b.push(expit(eta_draw).clamp(1e-4, 1.0 - 1e-4));
    }

    let br_logit = BetaRegModel::fit(x_b.as_ref(), &y_b, &BetaRegConfig::default(), None).unwrap();
    assert!(br_logit.converged);
    assert!((br_logit.coefficients[0] - (-0.3)).abs() < 0.25);
    assert!((br_logit.coefficients[1] - 0.9).abs() < 0.25);
    assert!(br_logit.phi > 5.0 && br_logit.phi_se > 0.0);
    assert!(br_logit.pseudo_r2 > 0.4 && br_logit.log_likelihood.is_finite());
    assert!(
        br_logit
            .summary()
            .to_string()
            .contains("Beta Regression Results")
    );

    let preds = br_logit
        .predict_mean(
            mat_from_row_major(&[1.0, -1.0, 1.0, 1.0], 2, 2)
                .unwrap()
                .as_ref(),
        )
        .unwrap();
    assert!(preds[0] > 0.0 && preds[0] < preds[1] && preds[1] < 1.0);

    let br_probit = BetaRegModel::fit(
        x_b.as_ref(),
        &y_b,
        &BetaRegConfig::default().with_link(BetaLink::Probit),
        None,
    )
    .unwrap();
    let br_cloglog = BetaRegModel::fit(
        x_b.as_ref(),
        &y_b,
        &BetaRegConfig::default().with_link(BetaLink::Cloglog),
        None,
    )
    .unwrap();
    assert!(br_probit.converged && br_probit.coefficients[1] > 0.3);
    assert!(br_cloglog.converged && br_cloglog.coefficients[1] > 0.3);

    // 2. anova_lm_nested, predict_with_intervals, dfbetas, covratio, internally_studentized_residuals.
    let n = 50usize;
    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x3: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 + 2.0 * x1[i] - 1.2 * x2[i] + 0.5 * rng.standard_normal())
        .collect();

    let x_m0 = Mat::from_fn(n, 1, |_, _| 1.0);
    let x_m1 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x1[i] });
    let x_m2 = Mat::from_fn(n, 4, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        2 => x2[i],
        _ => x3[i],
    });
    let m0 = OlsModel::fit(x_m0.as_ref(), &y, None).unwrap();
    let m1 = OlsModel::fit(x_m1.as_ref(), &y, None).unwrap();
    let m2 = OlsModel::fit(x_m2.as_ref(), &y, None).unwrap();

    let aov = anova_lm_nested(&[&m0, &m1, &m2]).unwrap();
    assert_eq!(aov.rows.len(), 3);
    assert!(aov.rows[0].f_statistic.is_none());
    assert!(aov.rows[1].f_statistic.unwrap() > 20.0 && aov.rows[1].p_value.unwrap() < 1e-5);
    assert!(aov.rows[2].f_statistic.unwrap() > 10.0 && aov.rows[2].p_value.unwrap() < 1e-4);

    // Two-model ANOVA F matches overall model F when comparing intercept-only vs full model.
    let aov_full = anova_lm_nested(&[&m0, &m2]).unwrap();
    assert_rel_close(
        aov_full.rows[1].f_statistic.unwrap(),
        m2.f_statistic,
        1e-11,
        "anova_lm_nested vs overall F",
    );

    // predict_with_intervals: PI strictly wider than CI, mean equals predict().
    let x_new = mat_from_row_major(&[1.0, 0.0, 0.0, 0.0, 1.0, 2.5, -1.5, 0.5], 2, 4).unwrap();
    let pred_iv = m2.predict_with_intervals(x_new.as_ref(), 0.05).unwrap();
    let pred_pt = m2.predict(x_new.as_ref()).unwrap();
    for i in 0..2 {
        assert_abs_close(
            pred_iv.mean[i],
            pred_pt[i],
            1e-14,
            "predict_with_intervals mean",
        );
        assert!(pred_iv.se_obs[i] > pred_iv.se_mean[i]);
        assert!(pred_iv.pi_lower[i] < pred_iv.ci_lower[i]);
        assert!(pred_iv.ci_lower[i] < pred_iv.mean[i]);
        assert!(pred_iv.mean[i] < pred_iv.ci_upper[i]);
        assert!(pred_iv.ci_upper[i] < pred_iv.pi_upper[i]);
    }
    // Extrapolation point has larger mean SE than origin.
    assert!(pred_iv.se_mean[1] > pred_iv.se_mean[0]);

    // dfbetas, covratio, internally_studentized_residuals exact algebraic identities.
    let r_int = internally_studentized_residuals(&m2).unwrap();
    let dfb = dfbetas(x_m2.as_ref(), &m2).unwrap();
    let covr = covratio(&m2).unwrap();
    assert_eq!(r_int.len(), n);
    assert_eq!(dfb.nrows(), n);
    assert_eq!(dfb.ncols(), 4);
    assert_eq!(covr.len(), n);
    // Exact identity: sum_i (r_int[i]^2 * (1 - h_ii)) == df_resid.
    let weighted_r2: f64 = r_int
        .iter()
        .zip(m2.hat_diag.iter())
        .map(|(&ri, &hi)| ri * ri * (1.0 - hi))
        .sum();
    assert_rel_close(weighted_r2, m2.df_resid, 1e-12, "rstandard weighted sum");
    // Exact leave-one-out check for row 0 against explicit refit without observation 0!
    let x_drop0 = Mat::from_fn(n - 1, 4, |i, j| x_m2[(i + 1, j)]);
    let m2_drop0 = OlsModel::fit(x_drop0.as_ref(), &y[1..], None).unwrap();
    let s_del0 = m2_drop0.sigma;
    for j in 0..4 {
        let b_jj_sqrt = (m2.vcov[(j, j)] / (m2.sigma * m2.sigma)).sqrt();
        let exact_dfb0 = (m2.coefficients[j] - m2_drop0.coefficients[j]) / (s_del0 * b_jj_sqrt);
        assert_abs_close(dfb[(0, j)], exact_dfb0, 1e-11, "dfbetas row 0 vs LOO refit");
    }
    assert!(covr.iter().all(|&v| v > 0.0 && v.is_finite()));
}

#[test]
fn rust_only_reg_apis_hurdle_kernel_rls_rolling_recursive_diagnostics_delta() {
    let mut rng = SoRng::seed(9876);
    let n = 120usize;
    let x = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            (i as f64) / (n as f64) * 4.0 - 2.0
        }
    });

    // 1. HurdleModel (Poisson count).
    let mut y_h = Vec::with_capacity(n);
    for i in 0..n {
        if rng.next_f64() < 0.35 {
            y_h.push(0.0);
        } else {
            let rate = (0.8 + 0.5 * x[(i, 1)]).exp();
            let lim = (-rate).exp();
            let mut cnt = 1usize;
            let mut prod = rng.next_f64();
            while prod > lim && cnt < 100 {
                cnt += 1;
                prod *= rng.next_f64();
            }
            y_h.push(cnt as f64);
        }
    }
    let x_inf = Mat::from_fn(n, 1, |_, _| 1.0);
    let hurdle = HurdleModel::fit(
        x.as_ref(),
        x_inf.as_ref(),
        &y_h,
        HurdleKind::Poisson,
        &DiscreteConfig::default(),
    )
    .unwrap();
    assert!(hurdle.converged && hurdle.count_coefs[1] > 0.1);

    // 2. KernelReg (LocalLinear Gaussian).
    let xk: Vec<f64> = (0..60).map(|i| (i as f64) * 0.1).collect();
    let yk: Vec<f64> = xk
        .iter()
        .map(|&v| v.cos() + 0.08 * rng.standard_normal())
        .collect();
    let kr = KernelReg::fit(
        &xk,
        &yk,
        KernelRegKind::LocalLinear,
        SmoothKernel::Gaussian,
        None,
    )
    .unwrap();
    let kp = kr.predict(&[0.0, PI]).unwrap();
    assert!((kp[0] - 1.0).abs() < 0.25 && (kp[1] - (-1.0)).abs() < 0.25);

    // 3. RestrictedLsModel, RollingOls, RecursiveLs, chow_test, goldfeld_quandt_test, LR, delta_method.
    let y_lin: Vec<f64> = (0..n)
        .map(|i| 1.0 + 1.5 * x[(i, 1)] + 0.2 * rng.standard_normal())
        .collect();
    let r_mat = mat_from_row_major(&[0.0, 1.0], 1, 2).unwrap();
    let rls = RestrictedLsModel::fit(x.as_ref(), &y_lin, r_mat.as_ref(), &[1.5]).unwrap();
    assert_abs_close(rls.coefficients[1], 1.5, 1e-13, "RestrictedLs constraint");
    assert!(rls.restriction_test.p_value > 0.05);

    let roll = RollingOls::fit(x.as_ref(), &y_lin, 25).unwrap();
    assert_eq!(roll.params.nrows(), n - 25 + 1);

    let y_brk: Vec<f64> = (0..n)
        .map(|i| {
            let slope = if i < 60 { 1.0 } else { 3.5 };
            1.0 + slope * x[(i, 1)] + 0.2 * rng.standard_normal()
        })
        .collect();
    let rec = RecursiveLs::fit(x.as_ref(), &y_brk).unwrap();
    assert!(rec.cusum_rejects_5pct);
    let chow = chow_test(x.as_ref(), &y_brk, 60).unwrap();
    assert!(chow.p_value < 1e-6);

    let y_het: Vec<f64> = (0..n)
        .map(|i| {
            let sd = if i < 60 { 0.2 } else { 2.0 };
            1.0 + 1.0 * x[(i, 1)] + sd * rng.standard_normal()
        })
        .collect();
    let gq = goldfeld_quandt_test(x.as_ref(), &y_het, 0.5).unwrap();
    assert!(gq.p_value < 1e-8);

    let lr = likelihood_ratio_test(-50.0, -58.0, 2.0).unwrap();
    assert_abs_close(lr.statistic, 16.0, 1e-14, "LR stat");
    assert!(lr.p_value < 1e-3);

    let dm = delta_method(
        &[6.0, 3.0],
        mat_from_row_major(&[0.09, 0.0, 0.0, 0.04], 2, 2)
            .unwrap()
            .as_ref(),
        |b| Ok(vec![b[0] / b[1]]),
        |b| mat_from_row_major(&[1.0 / b[1], -b[0] / (b[1] * b[1])], 1, 2),
        0.05,
    )
    .unwrap();
    assert_abs_close(dm.estimates[0], 2.0, 1e-14, "delta estimate");
    // Var(b0/b1) = (1/3)^2 * 0.09 + (-2/3)^2 * 0.04 = 0.01 + 16/900 = 0.027777...
    assert_rel_close(dm.vcov[(0, 0)], 0.01 + 4.0 * 0.04 / 9.0, 1e-14, "delta var");
}
