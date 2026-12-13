#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use std::f64::consts::{E, LN_2, PI};

use so_special::{
    betainc, betaincc, betainccinv, betaincinv, boxcox, boxcox1p, exp1, expi, gammainc, gammaincc,
    gammainccinv, gammaincinv, hurwitz_zeta, hyp1f1, hyp2f1, log_ndtr, log1mexp, ndtri_exp, spence,
    wright_omega, xlog1py, xlogy, zeta,
};

fn assert_rel_close(got: f64, expected: f64, rel_tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite comparison got={got}, expected={expected}"
    );
    let rel = (got - expected).abs() / expected.abs().max(1e-300);
    assert!(
        rel <= rel_tol,
        "{ctx}: got={got:.16e}, expected={expected:.16e}, rel_err={rel:.3e} > tol={rel_tol:.3e}"
    );
}

#[test]
fn tier_b_analytic_functions_match_50_digit_oracles() {
    // Exponential integral E1(x)
    assert!(exp1(-1.0).is_nan());
    assert_eq!(exp1(0.0), f64::INFINITY);
    assert_eq!(exp1(f64::INFINITY), 0.0);
    assert_rel_close(exp1(0.5), 0.559_773_594_776_160_8, 1e-13, "exp1(0.5)");
    assert_rel_close(exp1(1.0), 0.219_383_934_395_520_29, 1e-13, "exp1(1.0)");
    assert_rel_close(exp1(5.0), 0.001_148_295_591_275_325_7, 1e-13, "exp1(5.0)");

    // Exponential integral Ei(x)
    assert_eq!(expi(0.0), f64::NEG_INFINITY);
    assert_eq!(expi(f64::INFINITY), f64::INFINITY);
    assert_eq!(expi(f64::NEG_INFINITY), 0.0);
    assert_rel_close(expi(-2.0), -0.048_900_510_708_061_12, 1e-13, "expi(-2.0)");
    assert_rel_close(expi(-2.0), -exp1(2.0), 1e-15, "expi(-x) = -exp1(x)");
    // 60-digit Ei(0.3725_f64) = -2.88741831887459645598e-5 (accounting for exact IEEE-754 representation of 0.3725_f64)
    assert_rel_close(
        expi(0.3725),
        -2.887_418_318_874_596_5e-5,
        1e-13,
        "expi near zero",
    );
    assert_rel_close(expi(2.0), 4.954_234_356_001_89, 1e-13, "expi(2.0)");
    assert_rel_close(
        expi(50.0),
        1.058_563_689_713_169e20,
        1e-13,
        "expi(50.0) asymptotic",
    );

    // Riemann zeta and Hurwitz zeta
    assert_eq!(zeta(1.0), f64::INFINITY);
    assert_eq!(zeta(0.0), -0.5);
    assert_eq!(zeta(-2.0), 0.0);
    assert_eq!(zeta(-4.0), 0.0);
    assert_rel_close(zeta(2.0), PI * PI / 6.0, 1e-14, "zeta(2)");
    assert_rel_close(zeta(3.0), 1.202_056_903_159_594_2, 1e-13, "zeta(3)");
    assert_rel_close(zeta(0.5), -1.460_354_508_809_586_8, 1e-13, "zeta(0.5)");
    assert_rel_close(zeta(-1.0), -1.0 / 12.0, 1e-13, "zeta(-1)");
    assert_rel_close(zeta(-3.0), 1.0 / 120.0, 1e-13, "zeta(-3)");

    assert!(hurwitz_zeta(2.0, 0.0).is_nan());
    assert!(hurwitz_zeta(2.0, -1.0).is_nan());
    assert_eq!(hurwitz_zeta(1.0, 2.0), f64::INFINITY);
    assert_rel_close(
        hurwitz_zeta(2.0, 0.5),
        4.934_802_200_544_679,
        1e-13,
        "hurwitz_zeta(2, 0.5)",
    );
    assert_rel_close(
        hurwitz_zeta(3.0, 2.5),
        0.118_102_025_820_863_7,
        1e-13,
        "hurwitz_zeta(3, 2.5)",
    );

    // Spence's dilogarithm Li_2(1 - z)
    assert!(spence(-0.5).is_nan());
    assert_rel_close(spence(0.0), PI * PI / 6.0, 1e-15, "spence(0)");
    assert_eq!(spence(1.0), 0.0);
    assert_eq!(spence(f64::INFINITY), f64::NEG_INFINITY);
    assert_rel_close(spence(0.5), 0.582_240_526_465_012_5, 1e-14, "spence(0.5)");
    assert_rel_close(spence(2.0), -0.822_467_033_424_113_2, 1e-14, "spence(2.0)");
    assert_rel_close(
        spence(10.0),
        -3.950_663_778_244_157_6,
        1e-14,
        "spence(10.0)",
    );
}

#[test]
fn tier_b_wright_omega_ndtri_exp_and_numerics_accuracy() {
    // Wright omega: omega(x) + ln(omega(x)) = x
    assert_eq!(wright_omega(1.0), 1.0);
    assert_rel_close(
        wright_omega(0.0),
        0.567_143_290_409_783_8,
        1e-14,
        "wright_omega(0)",
    );
    assert_rel_close(
        wright_omega(5.0),
        3.693_441_358_960_649_6,
        1e-14,
        "wright_omega(5)",
    );
    assert_rel_close(
        wright_omega(-5.0),
        0.006_693_000_497_730_993,
        1e-14,
        "wright_omega(-5)",
    );
    for &x in &[-25.0, -3.5, 0.5, 12.0, 1e6] {
        let w = wright_omega(x);
        assert_rel_close(w + w.ln(), x, 1e-13, "wright_omega defining equation");
    }

    // ndtri_exp exact inverse of log_ndtr into extreme tails
    assert_eq!(ndtri_exp(0.0), f64::INFINITY);
    assert_eq!(ndtri_exp(f64::NEG_INFINITY), f64::NEG_INFINITY);
    assert_eq!(ndtri_exp(-LN_2), 0.0);
    assert_rel_close(
        ndtri_exp(-100.0),
        -13.888_476_033_003_888,
        1e-13,
        "ndtri_exp(-100)",
    );
    for &y in &[-1e-8, -0.2, -10.0, -500.0, -1e6] {
        let x = ndtri_exp(y);
        assert_rel_close(log_ndtr(x), y, 1e-12, "log_ndtr(ndtri_exp(y))");
    }

    // log1mexp, xlogy, xlog1py, boxcox, boxcox1p
    assert!(log1mexp(0.1).is_nan());
    assert_eq!(log1mexp(0.0), f64::NEG_INFINITY);
    assert_eq!(log1mexp(f64::NEG_INFINITY), 0.0);
    assert_rel_close(
        log1mexp(-100.0),
        -(-100.0_f64).exp(),
        1e-14,
        "log1mexp deep tail",
    );
    assert_rel_close(
        log1mexp(-1e-12),
        (1e-12_f64).ln(),
        1e-11,
        "log1mexp near zero",
    );

    assert_eq!(xlogy(0.0, 0.0), 0.0);
    assert_eq!(xlogy(0.0, -5.0), 0.0);
    assert!(xlogy(0.0, f64::NAN).is_nan());
    assert_rel_close(xlogy(2.5, E), 2.5, 1e-15, "xlogy(2.5, e)");

    assert_eq!(xlog1py(0.0, -1.0), 0.0);
    assert_rel_close(xlog1py(3.0, 1e-12), 3e-12, 1e-12, "xlog1py tiny y");

    assert_rel_close(boxcox(3.0, 0.0), 3.0_f64.ln(), 1e-15, "boxcox lambda=0");
    assert_rel_close(
        boxcox(3.0, 1e-16),
        3.0_f64.ln(),
        1e-14,
        "boxcox tiny lambda",
    );
    assert_rel_close(boxcox(4.0, 0.5), 2.0, 1e-15, "boxcox(4, 0.5)");
    assert_rel_close(boxcox1p(1e-12, 0.5), 1e-12, 1e-12, "boxcox1p tiny x");
    assert_rel_close(boxcox1p(2.0, 0.0), 3.0_f64.ln(), 1e-15, "boxcox1p lambda=0");
}

#[test]
fn gamma_and_beta_edge_fixes_hold_without_cancellation() {
    // Indeterminate (inf, inf) returns NaN
    assert!(gammainc(f64::INFINITY, f64::INFINITY).is_nan());
    assert!(gammaincc(f64::INFINITY, f64::INFINITY).is_nan());

    // Small-a gammaincc direct evaluation (no 1 - P cancellation)
    assert_rel_close(
        gammaincc(1e-9, 0.5),
        5.597_735_950_695_406e-10,
        1e-13,
        "gammaincc(1e-9, 0.5)",
    );
    assert_rel_close(
        gammaincc(1e-6, 1.0),
        2.193_841_588_705_092_5e-7,
        1e-13,
        "gammaincc(1e-6, 1.0)",
    );

    // Small-a inverse gamma saturation fixes (Boost gamma_inv_small_data regime)
    assert_rel_close(
        gammaincinv(1e-4, 0.99),
        1.262_699_809_403_346_6e-44,
        1e-12,
        "gammaincinv(1e-4, 0.99)",
    );
    assert_rel_close(
        gammainccinv(1e-5, 1e-4),
        2.547_833_701_475_499_3e-5,
        1e-12,
        "gammainccinv(1e-5, 1e-4)",
    );
    assert_eq!(
        gammaincinv(1e-6, 0.5),
        0.0,
        "genuine subnormal underflow returns 0.0"
    );

    // Extreme-skew betaincinv / betainccinv roundtrip via betaincinv_half
    for &(a, b) in &[(0.05, 50.0), (50.0, 0.05), (0.02, 0.05)] {
        let x_lo = betaincinv(a, b, 1e-6);
        assert_rel_close(betainc(a, b, x_lo), 1e-6, 1e-11, "skew betaincinv");
        let x_hi = betainccinv(a, b, 1e-6);
        if x_hi < 1.0 {
            assert_rel_close(betaincc(a, b, x_hi), 1e-6, 1e-11, "skew betainccinv");
        }
    }
    // For (0.01, 0.02): true quantile at p = 1e-6 is ~exp(-1341) << f64::MIN_POSITIVE -> exact 0.0;
    // at p = 1e-2, true quantile is ~exp(-420) ~ 4e-183 (representable in f64).
    assert_eq!(
        betaincinv(0.01, 0.02, 1e-6),
        0.0,
        "genuine f64 underflow at (0.01, 0.02, 1e-6)"
    );
    let x_skew_rep = betaincinv(0.01, 0.02, 1e-2);
    assert_rel_close(
        betainc(0.01, 0.02, x_skew_rep),
        1e-2,
        1e-11,
        "skew (0.01, 0.02) representable betaincinv",
    );
}

#[test]
fn hypergeometric_1f1_and_2f1_bug_fixes_match_reference() {
    // SciPy gh-11099: hyp1f1(-n, -n, z) returns exact terminating polynomial sum z^k/k!
    assert_rel_close(hyp1f1(-3.0, -3.0, 1.5), 4.1875, 1e-15, "1F1(-3, -3, 1.5)");

    // Large negative integer a = -150 via 3-term generalized Laguerre recurrence
    assert_rel_close(
        hyp1f1(-150.0, 1.0, 1.5),
        -0.173_364_795_515_420_44,
        1e-12,
        "1F1(-150, 1, 1.5)",
    );

    // Large negative z < -45 with b - a in Z_{<=0} via Kummer exact finite polynomial
    assert_rel_close(
        hyp1f1(3.0, 2.0, -50.0),
        -4.628_999_635_113_402_6e-21,
        1e-13,
        "1F1(3, 2, -50)",
    );

    // hyp2f1 at z = 0 is 1.0 even for negative integer c
    assert_eq!(hyp2f1(1.0, 2.0, -3.0, 0.0), 1.0);
    assert_eq!(hyp2f1(1.0, 2.0, 0.0, 0.0), 1.0);

    // Negative-parameter second-hump / Pfaff selection case (verified to 50 digits via mpmath)
    assert_rel_close(
        hyp2f1(-102.1, -20.3, -80.8, -1.0),
        45_143_784.467_838_85,
        1e-12,
        "2F1(-102.1, -20.3, -80.8, -1.0)",
    );
}
