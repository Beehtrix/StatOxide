//! Regression specification, heteroskedasticity, serial correlation, structural break,
//! likelihood ratio, and multivariate Delta-method inference diagnostics.

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, SoError, SoResult, validate_finite_slice,
    validate_non_empty, validate_positive,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_linalg::{ColPivQrSolver, Mat, MatRef, col_ref_from_slice, col_to_vec, validate_finite_mat};

use crate::utils::{
    has_constant_column, mat_mul, mat_mul_t, mat_vec_mul, normal_inference, serde_mat,
    std_errors_from_vcov, symmetrize, validate_xy,
};

/// Dual Lagrange-Multiplier ($\chi^2$) and finite-sample $F$ diagnostic test output
/// returned by [`breusch_pagan_test`], [`white_test`], and [`breusch_godfrey_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LmFTestResult {
    /// Asymptotic Lagrange Multiplier ($\chi^2$) test result.
    pub lm: HypothesisTest,
    /// Finite-sample $F$-statistic test result.
    pub f_test: HypothesisTest,
}

/// Core auxiliary-regression LM & F-test helper (used by Breusch–Pagan and White tests).
fn auxiliary_lm_f_test(
    z: MatRef<'_, f64>,
    target: &[f64],
    lm_name: &str,
    f_name: &str,
) -> SoResult<LmFTestResult> {
    let n = z.nrows();
    let qr = ColPivQrSolver::factor(z, None)?;
    let rank = qr.rank();
    let has_const = has_constant_column(z);
    let q = if has_const {
        rank.saturating_sub(1)
    } else {
        rank
    };
    if q == 0 {
        return Err(SoError::InvalidInput(format!(
            "{lm_name}: auxiliary design matrix has no non-constant regressors"
        )));
    }
    if n <= rank {
        return Err(SoError::InsufficientObservations {
            context: lm_name.to_owned(),
            required: rank + 1,
            actual: n,
        });
    }

    let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(target))?.as_ref());
    let fitted = mat_vec_mul(z, &beta);
    let rss: f64 = target
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();

    let nf = n as f64;
    let tss: f64 = if has_const {
        let mean = target.iter().sum::<f64>() / nf;
        target.iter().map(|&yi| (yi - mean).powi(2)).sum()
    } else {
        target.iter().map(|&yi| yi * yi).sum()
    };

    let r2 = if tss > 0.0 {
        (1.0_f64 - rss / tss).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let qf = q as f64;
    let df_resid = nf - (rank as f64);
    let lm_stat = nf * r2;
    let lm_p = ChiSquared::new(qf)?.sf(lm_stat).clamp(0.0, 1.0);

    let f_stat = if 1.0 - r2 > 1e-15 {
        (r2 / qf) / ((1.0 - r2) / df_resid)
    } else if r2 > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let f_p = FisherF::new(qf, df_resid)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(LmFTestResult {
        lm: HypothesisTest {
            test_name: lm_name.to_owned(),
            statistic: lm_stat,
            p_value: lm_p,
            df: Some(qf),
            alternative: Alternative::Greater,
            estimate: Some(r2),
            null_value: Some(0.0),
            conf_int: None,
        },
        f_test: HypothesisTest {
            test_name: f_name.to_owned(),
            statistic: f_stat,
            p_value: f_p,
            df: Some(qf),
            alternative: Alternative::Greater,
            estimate: Some(r2),
            null_value: Some(0.0),
            conf_int: None,
        },
    })
}

/// Breusch–Pagan / Koenker (1981) studentized heteroskedasticity test (both LM $\chi^2$ and $F$).
///
/// Regresses squared residuals $e_i^2$ on `x` (which should normally include a constant column).
///
/// # Errors
///
/// Returns [`SoError`] if inputs are invalid or `x` lacks non-constant columns or degrees of freedom.
pub fn breusch_pagan_test(x: MatRef<'_, f64>, resid: &[f64]) -> SoResult<LmFTestResult> {
    let _ = validate_xy("breusch_pagan_test", x, resid)?;
    let e2: Vec<f64> = resid.iter().map(|&r| r * r).collect();
    auxiliary_lm_f_test(x, &e2, "Breusch-Pagan LM test", "Breusch-Pagan F-test")
}

/// White (1980) general heteroskedasticity test (both LM $\chi^2$ and $F$).
///
/// Automatically augments `x` with squares and pairwise cross-products of all non-constant
/// predictors, handling any collinearity cleanly via column-pivoted QR.
///
/// # Errors
///
/// Returns [`SoError`] if inputs are invalid or insufficient observations exist for the expanded basis.
pub fn white_test(x: MatRef<'_, f64>, resid: &[f64]) -> SoResult<LmFTestResult> {
    let (n, p) = validate_xy("white_test", x, resid)?;

    // Identify non-constant columns to form squares and cross-products without redundant duplicates.
    let mut non_const_cols = Vec::new();
    for j in 0..p {
        let first = x[(0, j)];
        let tol = 1e-12 * first.abs().max(1.0);
        let mut varies = false;
        for i in 1..n {
            if (x[(i, j)] - first).abs() > tol {
                varies = true;
                break;
            }
        }
        if varies {
            non_const_cols.push(j);
        }
    }
    if non_const_cols.is_empty() {
        return Err(SoError::InvalidInput(
            "white_test requires at least one non-constant predictor column".to_owned(),
        ));
    }

    let k = non_const_cols.len();
    let total_cols = 1 + k + k * (k + 1) / 2;
    let mut aux = Mat::<f64>::zeros(n, total_cols);
    for i in 0..n {
        aux[(i, 0)] = 1.0;
        let mut col = 1usize;
        for &j in &non_const_cols {
            aux[(i, col)] = x[(i, j)];
            col += 1;
        }
        for a in 0..k {
            let ja = non_const_cols[a];
            for &jb in &non_const_cols[a..] {
                aux[(i, col)] = x[(i, ja)] * x[(i, jb)];
                col += 1;
            }
        }
    }

    let e2: Vec<f64> = resid.iter().map(|&r| r * r).collect();
    auxiliary_lm_f_test(
        aux.as_ref(),
        &e2,
        "White heteroskedasticity LM test",
        "White heteroskedasticity F-test",
    )
}

/// Goldfeld–Quandt (1965) two-regime variance-ratio $F$-test for heteroskedasticity.
///
/// Splits observations at `split_frac` $\in (0, 1)$ into `0..split_idx` and `split_idx..n`,
/// fits OLS on each subsample via `ColPivQrSolver`, and tests $H_0: \sigma_2^2 = \sigma_1^2$
/// against $H_1: \sigma_2^2 > \sigma_1^2$.
///
/// # Errors
///
/// Returns [`SoError`] if `split_frac` is outside `(0, 1)` or either subsample lacks degrees of freedom.
pub fn goldfeld_quandt_test(
    x: MatRef<'_, f64>,
    y: &[f64],
    split_frac: f64,
) -> SoResult<HypothesisTest> {
    let (n, p) = validate_xy("goldfeld_quandt_test", x, y)?;
    if !split_frac.is_finite() || split_frac <= 0.0 || split_frac >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "goldfeld_quandt_test requires split_frac in (0, 1), got {split_frac}"
        )));
    }
    let split_idx = ((n as f64) * split_frac).round() as usize;
    let n1 = split_idx;
    let n2 = n.saturating_sub(split_idx);
    if n1 <= p || n2 <= p {
        return Err(SoError::InsufficientObservations {
            context: "goldfeld_quandt_test subsamples".to_owned(),
            required: p + 1,
            actual: n1.min(n2),
        });
    }

    let x1 = Mat::from_fn(n1, p, |i, j| x[(i, j)]);
    let x2 = Mat::from_fn(n2, p, |i, j| x[(split_idx + i, j)]);

    let qr1 = ColPivQrSolver::factor(x1.as_ref(), None)?;
    let qr2 = ColPivQrSolver::factor(x2.as_ref(), None)?;
    let df1 = (n1 as f64) - (qr1.rank() as f64);
    let df2 = (n2 as f64) - (qr2.rank() as f64);
    if df1 <= 0.0 || df2 <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "goldfeld_quandt_test subsample df".to_owned(),
            required: p + 1,
            actual: n1.min(n2),
        });
    }

    let b1 = col_to_vec(qr1.solve_ls(col_ref_from_slice(&y[..split_idx]))?.as_ref());
    let b2 = col_to_vec(qr2.solve_ls(col_ref_from_slice(&y[split_idx..]))?.as_ref());
    let fit1 = mat_vec_mul(x1.as_ref(), &b1);
    let fit2 = mat_vec_mul(x2.as_ref(), &b2);

    let rss1: f64 = y[..split_idx]
        .iter()
        .zip(fit1.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();
    let rss2: f64 = y[split_idx..]
        .iter()
        .zip(fit2.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();

    let s1 = rss1 / df1;
    let s2 = rss2 / df2;
    let f_stat = if s1 > 0.0 {
        s2 / s1
    } else if s2 > 0.0 {
        f64::INFINITY
    } else {
        1.0
    };
    let p_val = FisherF::new(df2, df1)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Goldfeld-Quandt F-test".to_owned(),
        statistic: f_stat,
        p_value: p_val,
        df: Some(df2),
        alternative: Alternative::Greater,
        estimate: Some(f_stat),
        null_value: Some(1.0),
        conf_int: None,
    })
}

/// Exact Durbin–Watson (1950) first-order autocorrelation test statistic
/// $DW = \frac{\sum_{t=1}^{n-1} (e_t - e_{t-1})^2}{\sum_{t=0}^{n-1} e_t^2} \in [0, 4]$.
///
/// # Errors
///
/// Returns [`SoError`] if `resid` has fewer than 2 observations, contains non-finite values,
/// or has zero total squared norm.
pub fn durbin_watson(resid: &[f64]) -> SoResult<f64> {
    validate_non_empty("durbin_watson", resid)?;
    if resid.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "durbin_watson".to_owned(),
            required: 2,
            actual: resid.len(),
        });
    }
    validate_finite_slice("resid", resid)?;
    let den: f64 = resid.iter().map(|&e| e * e).sum();
    if den <= 0.0 {
        return Err(SoError::NumericalInstability(
            "durbin_watson: residual sum of squares is zero".to_owned(),
        ));
    }
    let num: f64 = resid.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
    Ok(num / den)
}

/// Breusch–Godfrey (1978) Lagrange Multiplier and $F$-test for AR(`nlags`) serial correlation.
///
/// Regresses residuals $e_t$ on $[X, e_{t-1}, \dots, e_{t-\text{nlags}}]$ with zero-padded
/// pre-sample lags (matching Godfrey 1978 and `statsmodels.acorr_breusch_godfrey`).
///
/// # Errors
///
/// Returns [`SoError`] if `nlags == 0`, inputs are invalid, or insufficient degrees of freedom exist.
pub fn breusch_godfrey_test(
    x: MatRef<'_, f64>,
    resid: &[f64],
    nlags: usize,
) -> SoResult<LmFTestResult> {
    let (n, p) = validate_xy("breusch_godfrey_test", x, resid)?;
    if nlags == 0 {
        return Err(SoError::InvalidInput(
            "breusch_godfrey_test requires nlags >= 1".to_owned(),
        ));
    }
    if n <= p + nlags {
        return Err(SoError::InsufficientObservations {
            context: "breusch_godfrey_test".to_owned(),
            required: p + nlags + 1,
            actual: n,
        });
    }

    let aux = Mat::from_fn(n, p + nlags, |t, j| {
        if j < p {
            x[(t, j)]
        } else {
            let lag = j - p + 1;
            if t >= lag { resid[t - lag] } else { 0.0 }
        }
    });

    let qr0 = ColPivQrSolver::factor(x, None)?;
    let qr1 = ColPivQrSolver::factor(aux.as_ref(), None)?;
    let rank1 = qr1.rank();
    let df_resid = (n as f64) - (rank1 as f64);
    if df_resid <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "breusch_godfrey_test auxiliary df".to_owned(),
            required: rank1 + 1,
            actual: n,
        });
    }

    let b0 = col_to_vec(qr0.solve_ls(col_ref_from_slice(resid))?.as_ref());
    let fit0 = mat_vec_mul(x, &b0);
    let rss0: f64 = resid
        .iter()
        .zip(fit0.iter())
        .map(|(&e, &f)| (e - f).powi(2))
        .sum();

    let b1 = col_to_vec(qr1.solve_ls(col_ref_from_slice(resid))?.as_ref());
    let fit1 = mat_vec_mul(aux.as_ref(), &b1);
    let rss1: f64 = resid
        .iter()
        .zip(fit1.iter())
        .map(|(&e, &f)| (e - f).powi(2))
        .sum();

    let tss: f64 = resid.iter().map(|&e| e * e).sum();
    let r2 = if tss > 0.0 {
        (1.0 - rss1 / tss).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let qf = nlags as f64;
    let nf = n as f64;
    let lm_stat = nf * r2;
    let lm_p = ChiSquared::new(qf)?.sf(lm_stat).clamp(0.0, 1.0);

    let f_stat = if rss1 > 0.0 {
        ((rss0 - rss1).max(0.0) / qf) / (rss1 / df_resid)
    } else if rss0 > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let f_p = FisherF::new(qf, df_resid)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(LmFTestResult {
        lm: HypothesisTest {
            test_name: format!("Breusch-Godfrey LM test (lags={nlags})"),
            statistic: lm_stat,
            p_value: lm_p,
            df: Some(qf),
            alternative: Alternative::Greater,
            estimate: Some(r2),
            null_value: Some(0.0),
            conf_int: None,
        },
        f_test: HypothesisTest {
            test_name: format!("Breusch-Godfrey F-test (lags={nlags})"),
            statistic: f_stat,
            p_value: f_p,
            df: Some(qf),
            alternative: Alternative::Greater,
            estimate: Some(r2),
            null_value: Some(0.0),
            conf_int: None,
        },
    })
}

/// Ramsey (1969) RESET functional-form misspecification $F$-test.
///
/// Augments `x` with normalized powers $\hat{y}^2, \dots, \hat{y}^{\text{max\_power}}$
/// of the baseline OLS fitted values and tests their joint exclusion via an exact nested $F$-test.
///
/// # Errors
///
/// Returns [`SoError`] if `max_power < 2`, inputs are invalid, or augmented design has no extra rank.
pub fn ramsey_reset_test(
    x: MatRef<'_, f64>,
    y: &[f64],
    max_power: usize,
) -> SoResult<HypothesisTest> {
    let (n, p) = validate_xy("ramsey_reset_test", x, y)?;
    if max_power < 2 {
        return Err(SoError::InvalidInput(format!(
            "ramsey_reset_test requires max_power >= 2, got {max_power}"
        )));
    }
    let n_powers = max_power - 1;
    if n <= p + n_powers {
        return Err(SoError::InsufficientObservations {
            context: "ramsey_reset_test".to_owned(),
            required: p + n_powers + 1,
            actual: n,
        });
    }

    let qr0 = ColPivQrSolver::factor(x, None)?;
    let rank0 = qr0.rank();
    let beta0 = col_to_vec(qr0.solve_ls(col_ref_from_slice(y))?.as_ref());
    let yhat = mat_vec_mul(x, &beta0);
    let rss0: f64 = y
        .iter()
        .zip(yhat.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();

    // Scale fitted values by max |yhat| to prevent overflow at higher powers (F-test is invariant).
    let scale = yhat
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
        .max(1.0);

    let x_aug = Mat::from_fn(n, p + n_powers, |i, j| {
        if j < p {
            x[(i, j)]
        } else {
            let pow = (j - p + 2) as i32;
            (yhat[i] / scale).powi(pow)
        }
    });
    let qr1 = ColPivQrSolver::factor(x_aug.as_ref(), None)?;
    let rank1 = qr1.rank();
    let df1 = rank1.saturating_sub(rank0);
    if df1 == 0 {
        return Err(SoError::SingularMatrix(
            "ramsey_reset_test: fitted-value powers are collinear with X".to_owned(),
        ));
    }
    let df2 = (n as f64) - (rank1 as f64);
    if df2 <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "ramsey_reset_test augmented model".to_owned(),
            required: rank1 + 1,
            actual: n,
        });
    }

    let beta1 = col_to_vec(qr1.solve_ls(col_ref_from_slice(y))?.as_ref());
    let yhat1 = mat_vec_mul(x_aug.as_ref(), &beta1);
    let rss1: f64 = y
        .iter()
        .zip(yhat1.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();

    let df1_f = df1 as f64;
    let f_stat = if rss1 > 0.0 {
        ((rss0 - rss1).max(0.0) / df1_f) / (rss1 / df2)
    } else if rss0 > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let p_val = FisherF::new(df1_f, df2)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: format!("Ramsey RESET test (max_power={max_power})"),
        statistic: f_stat,
        p_value: p_val,
        df: Some(df1_f),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Chow (1960) structural break $F$-test comparing a pooled OLS regression against separate
/// regressions on `0..split_idx` and `split_idx..n`.
///
/// # Errors
///
/// Returns [`SoError`] if `split_idx` leaves either regime with $\le p$ observations.
pub fn chow_test(x: MatRef<'_, f64>, y: &[f64], split_idx: usize) -> SoResult<HypothesisTest> {
    let (n, p) = validate_xy("chow_test", x, y)?;
    if split_idx <= p || n.saturating_sub(split_idx) <= p {
        return Err(SoError::InsufficientObservations {
            context: "chow_test regime sizes".to_owned(),
            required: p + 1,
            actual: split_idx.min(n.saturating_sub(split_idx)),
        });
    }

    let qr_pool = ColPivQrSolver::factor(x, None)?;
    let k = qr_pool.rank();
    let b_pool = col_to_vec(qr_pool.solve_ls(col_ref_from_slice(y))?.as_ref());
    let fit_pool = mat_vec_mul(x, &b_pool);
    let rss_pool: f64 = y
        .iter()
        .zip(fit_pool.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();

    let n1 = split_idx;
    let n2 = n - split_idx;
    let x1 = Mat::from_fn(n1, p, |i, j| x[(i, j)]);
    let x2 = Mat::from_fn(n2, p, |i, j| x[(split_idx + i, j)]);

    let qr1 = ColPivQrSolver::factor(x1.as_ref(), None)?;
    let qr2 = ColPivQrSolver::factor(x2.as_ref(), None)?;
    let b1 = col_to_vec(qr1.solve_ls(col_ref_from_slice(&y[..split_idx]))?.as_ref());
    let b2 = col_to_vec(qr2.solve_ls(col_ref_from_slice(&y[split_idx..]))?.as_ref());
    let fit1 = mat_vec_mul(x1.as_ref(), &b1);
    let fit2 = mat_vec_mul(x2.as_ref(), &b2);

    let rss1: f64 = y[..split_idx]
        .iter()
        .zip(fit1.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();
    let rss2: f64 = y[split_idx..]
        .iter()
        .zip(fit2.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();
    let rss_unres = rss1 + rss2;

    let df1 = k as f64;
    let df2 = (n as f64) - 2.0 * (k as f64);
    if df1 <= 0.0 || df2 <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "chow_test residual degrees of freedom".to_owned(),
            required: 2 * k + 1,
            actual: n,
        });
    }

    let f_stat = if rss_unres > 0.0 {
        ((rss_pool - rss_unres).max(0.0) / df1) / (rss_unres / df2)
    } else if rss_pool > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let p_val = FisherF::new(df1, df2)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Chow structural break F-test".to_owned(),
        statistic: f_stat,
        p_value: p_val,
        df: Some(df1),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Likelihood Ratio $\chi^2$ test $LR = 2 (\ell_{\text{unrestricted}} - \ell_{\text{restricted}}) \sim \chi^2_{\text{df}}$.
///
/// # Errors
///
/// Returns [`SoError`] if inputs are non-finite, `df <= 0`, or `ll_unrestricted < ll_restricted - 1e-6`.
pub fn likelihood_ratio_test(
    ll_unrestricted: f64,
    ll_restricted: f64,
    df: f64,
) -> SoResult<HypothesisTest> {
    if !ll_unrestricted.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "ll_unrestricted".to_owned(),
            index: 0,
        });
    }
    if !ll_restricted.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "ll_restricted".to_owned(),
            index: 0,
        });
    }
    validate_positive("df", df)?;
    let diff = ll_unrestricted - ll_restricted;
    if diff < -1e-6 {
        return Err(SoError::InvalidInput(format!(
            "likelihood_ratio_test: unrestricted log-likelihood ({ll_unrestricted}) is below restricted ({ll_restricted})"
        )));
    }
    let lr = (2.0 * diff).max(0.0);
    let p_val = ChiSquared::new(df)?.sf(lr).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Likelihood Ratio chi-squared test".to_owned(),
        statistic: lr,
        p_value: p_val,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: Some(diff.max(0.0)),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Result of multivariate Delta-method nonlinear parameter inference for $g(\theta) \in \mathbb{R}^m$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaMethodResult {
    /// Point estimates $\hat{g} = g(\hat{\theta}) \in \mathbb{R}^m$.
    pub estimates: Vec<f64>,
    /// Asymptotic covariance matrix $J(\hat{\theta}) \hat{V} J(\hat{\theta})^\top \in \mathbb{R}^{m \times m}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Delta-method standard errors $\sqrt{\operatorname{diag}(\text{vcov})}$.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Asymptotic `(1 - alpha)` confidence intervals.
    pub conf_int: Vec<ConfInt>,
}

/// Multivariate Delta-method asymptotic inference for a smooth transformation
/// $g: \mathbb{R}^p \to \mathbb{R}^m$ with Jacobian $J(\theta) = \frac{\partial g}{\partial \theta} \in \mathbb{R}^{m \times p}$.
///
/// Computes $\widehat{\operatorname{Cov}}(g(\hat{\theta})) = J(\hat{\theta}) \hat{V} J(\hat{\theta})^\top$,
/// standard errors, $z$-statistics, two-sided $p$-values, and $(1 - \alpha)$ confidence intervals.
///
/// # Errors
///
/// Returns [`SoError`] if dimensions mismatch, inputs or outputs are non-finite, or `alpha` is outside `(0, 1)`.
pub fn delta_method<G, J>(
    params: &[f64],
    vcov: MatRef<'_, f64>,
    g_fn: G,
    grad_fn: J,
    alpha: f64,
) -> SoResult<DeltaMethodResult>
where
    G: Fn(&[f64]) -> SoResult<Vec<f64>>,
    J: Fn(&[f64]) -> SoResult<Mat<f64>>,
{
    let p = params.len();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "delta_method: params must be non-empty".to_owned(),
        ));
    }
    validate_finite_slice("params", params)?;
    if vcov.nrows() != p || vcov.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "delta_method vcov".to_owned(),
            expected: p,
            actual: if vcov.nrows() != p {
                vcov.nrows()
            } else {
                vcov.ncols()
            },
        });
    }
    validate_finite_mat("vcov", vcov)?;

    let estimates = g_fn(params)?;
    let m = estimates.len();
    if m == 0 {
        return Err(SoError::InvalidInput(
            "delta_method: g_fn returned empty vector".to_owned(),
        ));
    }
    validate_finite_slice("g(params)", &estimates)?;

    let jac = grad_fn(params)?;
    if jac.nrows() != m || jac.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "delta_method Jacobian dimensions".to_owned(),
            expected: m * p,
            actual: jac.nrows() * jac.ncols(),
        });
    }
    validate_finite_mat("jacobian", jac.as_ref())?;

    let jv = mat_mul(jac.as_ref(), vcov);
    let mut g_vcov = mat_mul_t(jv.as_ref(), jac.as_ref());
    symmetrize(&mut g_vcov);

    let std_errors = std_errors_from_vcov(g_vcov.as_ref());
    let (z_values, p_values, conf_int) = normal_inference(&estimates, &std_errors, alpha)?;

    Ok(DeltaMethodResult {
        estimates,
        vcov: g_vcov,
        std_errors,
        z_values,
        p_values,
        conf_int,
    })
}
