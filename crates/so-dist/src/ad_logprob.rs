//! Differentiable [`so_autodiff::GraphBuilder`] log-density primitives for
//! Bayesian inference (`so-bayes`: NUTS/HMC, ADVI, Pathfinder, Laplace) and
//! custom gradient-based MLE (`so-optim`).
//!
//! Every helper builds the **exact normalized log-density** (including
//! normalizing constants), so ADVI ELBOs, marginal likelihoods, WAIC/PSIS-LOO,
//! and hierarchical hyperpriors agree with [`crate::continuous`],
//! [`crate::discrete`], and [`crate::multivariate`] to machine precision while
//! constant subtrees fold away automatically during [`GraphBuilder::compile`].

use std::f64::consts::{LN_2, PI};

use so_autodiff::{GraphBuilder, Var, lower_tri_index, lower_tri_len};
use so_core::{SoError, SoResult};

use crate::continuous::HALF_LN_2PI;

/// Exact Normal log-PDF $\ln \mathcal{N}(x \mid \mu, \sigma^2)$ in `gb`.
pub fn normal_logpdf_var(gb: &mut GraphBuilder, x: Var, mu: Var, sigma: Var) -> Var {
    let diff = gb.sub(x, mu);
    let z = gb.div(diff, sigma);
    let z2 = gb.square(z);
    let c_neg_half = gb.constant(-0.5);
    let quad = gb.mul(c_neg_half, z2);
    let ln_sig = gb.ln(sigma);
    let c_const = gb.constant(-HALF_LN_2PI);
    let t = gb.sub(c_const, ln_sig);
    gb.add(t, quad)
}

/// Exact Half-Normal log-PDF $\ln \operatorname{HalfNormal}(x \mid \sigma)$ for $x > 0$ in `gb`.
pub fn half_normal_logpdf_var(gb: &mut GraphBuilder, x: Var, sigma: Var) -> Var {
    let z = gb.div(x, sigma);
    let z2 = gb.square(z);
    let c_neg_half = gb.constant(-0.5);
    let quad = gb.mul(c_neg_half, z2);
    let ln_sig = gb.ln(sigma);
    let c_const = gb.constant(LN_2 - HALF_LN_2PI);
    let t = gb.sub(c_const, ln_sig);
    gb.add(t, quad)
}

/// Exact location-scale Student-$t$ log-PDF $\ln t_\nu(x \mid \mu, s)$ in `gb`.
pub fn student_t_logpdf_var(gb: &mut GraphBuilder, x: Var, df: Var, loc: Var, scale: Var) -> Var {
    let c_half = gb.constant(0.5);
    let c_one = gb.constant(1.0);
    let c_pi = gb.constant(PI);

    let df_p1 = gb.add(df, c_one);
    let half_df = gb.mul(c_half, df);
    let half_df_p1 = gb.mul(c_half, df_p1);

    let lg_num = gb.lgamma(half_df_p1);
    let lg_den = gb.lgamma(half_df);
    let df_pi = gb.mul(df, c_pi);
    let ln_df_pi = gb.ln(df_pi);
    let half_ln_df_pi = gb.mul(c_half, ln_df_pi);
    let ln_scale = gb.ln(scale);

    let diff = gb.sub(x, loc);
    let z = gb.div(diff, scale);
    let z2 = gb.square(z);
    let z2_over_df = gb.div(z2, df);
    let ln_term = gb.ln_1p(z2_over_df);
    let kernel = gb.mul(half_df_p1, ln_term);

    let t1 = gb.sub(lg_num, lg_den);
    let t2 = gb.sub(t1, half_ln_df_pi);
    let t3 = gb.sub(t2, ln_scale);
    gb.sub(t3, kernel)
}

/// Exact Cauchy log-PDF $\ln \operatorname{Cauchy}(x \mid \mu, \gamma)$ in `gb`.
pub fn cauchy_logpdf_var(gb: &mut GraphBuilder, x: Var, loc: Var, scale: Var) -> Var {
    let diff = gb.sub(x, loc);
    let z = gb.div(diff, scale);
    let z2 = gb.square(z);
    let ln_1p_z2 = gb.ln_1p(z2);
    let ln_scale = gb.ln(scale);
    let c_neg_ln_pi = gb.constant(-PI.ln());
    let t = gb.sub(c_neg_ln_pi, ln_scale);
    gb.sub(t, ln_1p_z2)
}

/// Exact Exponential log-PDF $\ln \operatorname{Exp}(x \mid \lambda) = \ln\lambda - \lambda x$
/// for $x \ge 0$ in `gb`.
pub fn exponential_logpdf_var(gb: &mut GraphBuilder, x: Var, rate: Var) -> Var {
    let ln_rate = gb.ln(rate);
    let rx = gb.mul(rate, x);
    gb.sub(ln_rate, rx)
}

/// Exact Gamma log-PDF $\ln \operatorname{Gamma}(x \mid \alpha, \beta)$ (shape-rate)
/// for $x > 0$ in `gb`.
pub fn gamma_logpdf_var(gb: &mut GraphBuilder, x: Var, shape: Var, rate: Var) -> Var {
    let c_one = gb.constant(1.0);
    let ln_rate = gb.ln(rate);
    let a_ln_b = gb.mul(shape, ln_rate);
    let lg_a = gb.lgamma(shape);
    let am1 = gb.sub(shape, c_one);
    let ln_x = gb.ln(x);
    let pow_term = gb.mul(am1, ln_x);
    let bx = gb.mul(rate, x);

    let t1 = gb.sub(a_ln_b, lg_a);
    let t2 = gb.add(t1, pow_term);
    gb.sub(t2, bx)
}

/// Exact Inverse-Gamma log-PDF $\ln \operatorname{InvGamma}(x \mid \alpha, \beta)$
/// for $x > 0$ in `gb`.
pub fn inverse_gamma_logpdf_var(gb: &mut GraphBuilder, x: Var, shape: Var, scale: Var) -> Var {
    let c_one = gb.constant(1.0);
    let ln_b = gb.ln(scale);
    let a_ln_b = gb.mul(shape, ln_b);
    let lg_a = gb.lgamma(shape);
    let ap1 = gb.add(shape, c_one);
    let ln_x = gb.ln(x);
    let pow_term = gb.mul(ap1, ln_x);
    let b_over_x = gb.div(scale, x);

    let t1 = gb.sub(a_ln_b, lg_a);
    let t2 = gb.sub(t1, pow_term);
    gb.sub(t2, b_over_x)
}

/// Exact Beta log-PDF $\ln \operatorname{Beta}(x \mid \alpha, \beta)$ for $x \in (0, 1)$ in `gb`.
pub fn beta_logpdf_var(gb: &mut GraphBuilder, x: Var, alpha: Var, beta: Var) -> Var {
    let c_one = gb.constant(1.0);
    let ab = gb.add(alpha, beta);
    let lg_ab = gb.lgamma(ab);
    let lg_a = gb.lgamma(alpha);
    let lg_b = gb.lgamma(beta);

    let am1 = gb.sub(alpha, c_one);
    let bm1 = gb.sub(beta, c_one);
    let ln_x = gb.ln(x);
    let neg_x = gb.neg(x);
    let ln_1mx = gb.ln_1p(neg_x);

    let term_a = gb.mul(am1, ln_x);
    let term_b = gb.mul(bm1, ln_1mx);

    let t1 = gb.sub(lg_ab, lg_a);
    let t2 = gb.sub(t1, lg_b);
    let t3 = gb.add(t2, term_a);
    gb.add(t3, term_b)
}

/// Exact Laplace log-PDF $\ln \operatorname{Laplace}(x \mid \mu, b)$ in `gb`.
pub fn laplace_logpdf_var(gb: &mut GraphBuilder, x: Var, loc: Var, scale: Var) -> Var {
    let diff = gb.sub(x, loc);
    let abs_diff = gb.abs(diff);
    let z = gb.div(abs_diff, scale);
    let ln_scale = gb.ln(scale);
    let c_neg_ln2 = gb.constant(-LN_2);
    let t = gb.sub(c_neg_ln2, ln_scale);
    gb.sub(t, z)
}

/// Exact Log-Normal log-PDF $\ln \operatorname{LogNormal}(x \mid \mu, \sigma)$ for $x > 0$ in `gb`.
pub fn lognormal_logpdf_var(gb: &mut GraphBuilder, x: Var, mu: Var, sigma: Var) -> Var {
    let ln_x = gb.ln(x);
    let diff = gb.sub(ln_x, mu);
    let z = gb.div(diff, sigma);
    let z2 = gb.square(z);
    let c_neg_half = gb.constant(-0.5);
    let quad = gb.mul(c_neg_half, z2);
    let ln_sig = gb.ln(sigma);
    let c_const = gb.constant(-HALF_LN_2PI);

    let t1 = gb.sub(c_const, ln_x);
    let t2 = gb.sub(t1, ln_sig);
    gb.add(t2, quad)
}

/// Exact Bernoulli-logit log-PMF $y \cdot \eta - \operatorname{softplus}(\eta)$ in `gb`,
/// where $\eta = \operatorname{logit}(p)$.
pub fn bernoulli_logit_logpmf_var(gb: &mut GraphBuilder, y: Var, logit_p: Var) -> Var {
    let y_eta = gb.mul(y, logit_p);
    let sp = gb.softplus(logit_p);
    gb.sub(y_eta, sp)
}

/// Exact Poisson log-rate log-PMF $k \cdot \log\lambda - e^{\log\lambda} - \ln\Gamma(k + 1)$
/// in `gb`.
pub fn poisson_log_logpmf_var(gb: &mut GraphBuilder, k: Var, log_rate: Var) -> Var {
    let c_one = gb.constant(1.0);
    let k_log_lam = gb.mul(k, log_rate);
    let rate = gb.exp(log_rate);
    let k_p1 = gb.add(k, c_one);
    let lg_kp1 = gb.lgamma(k_p1);

    let t1 = gb.sub(k_log_lam, rate);
    gb.sub(t1, lg_kp1)
}

/// Exact Dirichlet log-PDF $\ln \operatorname{Dirichlet}(x \mid \alpha)$ for simplex vector
/// $x$ and concentration vector $\alpha$ (length $K \ge 2$) in `gb`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `x.len() < 2`, or [`SoError::DimensionMismatch`]
/// if `x.len() != alpha.len()`.
pub fn dirichlet_logpdf_var(gb: &mut GraphBuilder, x: &[Var], alpha: &[Var]) -> SoResult<Var> {
    if x.len() != alpha.len() {
        return Err(SoError::DimensionMismatch {
            context: "dirichlet_logpdf_var x vs alpha".to_owned(),
            expected: alpha.len(),
            actual: x.len(),
        });
    }
    if x.len() < 2 {
        return Err(SoError::InvalidInput(format!(
            "dirichlet_logpdf_var requires dimension >= 2, got {}",
            x.len()
        )));
    }
    let c_one = gb.constant(1.0);
    let alpha_sum = gb.sum(alpha);
    let lg_sum = gb.lgamma(alpha_sum);

    let mut terms = Vec::with_capacity(2 * x.len() + 1);
    terms.push(lg_sum);
    for (&xi, &ai) in x.iter().zip(alpha.iter()) {
        let lg_ai = gb.lgamma(ai);
        terms.push(gb.neg(lg_ai));
        let am1 = gb.sub(ai, c_one);
        let ln_xi = gb.ln(xi);
        terms.push(gb.mul(am1, ln_xi));
    }
    Ok(gb.sum(&terms))
}

/// Exact LKJ Cholesky-factor log-PDF $\ln p_L(L \mid \eta)$ in `gb` (including the exact
/// differentiable normalizing constant $\ln c_d(\eta)$), where `chol_lower` holds the
/// packed row-major lower triangle of length `lower_tri_len(dim)` (matching
/// [`crate::Bijector::forward_vars`] for [`crate::Bijector::CholeskyCorr`]).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `dim < 2`, or [`SoError::DimensionMismatch`]
/// if `chol_lower.len() != lower_tri_len(dim)`.
pub fn lkj_cholesky_logpdf_var(
    gb: &mut GraphBuilder,
    dim: usize,
    chol_lower: &[Var],
    eta: Var,
) -> SoResult<Var> {
    if dim < 2 {
        return Err(SoError::InvalidInput(format!(
            "lkj_cholesky_logpdf_var requires dim >= 2, got {dim}"
        )));
    }
    let expected = lower_tri_len(dim);
    if chol_lower.len() != expected {
        return Err(SoError::DimensionMismatch {
            context: format!("lkj_cholesky_logpdf_var(dim={dim}) chol_lower"),
            expected,
            actual: chol_lower.len(),
        });
    }

    let df = dim as f64;
    let c_pi_term = gb.constant(-0.25 * df * (df - 1.0) * PI.ln());
    let c_top_shift = gb.constant(0.5 * (df - 1.0));
    let top_arg = gb.add(eta, c_top_shift);
    let lg_top = gb.lgamma(top_arg);

    let c_two = gb.constant(2.0);
    let two_eta = gb.mul(c_two, eta);

    let mut terms = Vec::with_capacity(1 + 3 * (dim - 1));
    terms.push(c_pi_term);
    for i in 1..dim {
        // Normalizing constant contribution: lgamma(eta + (d - 1)/2) - lgamma(eta + (d - 1 - i)/2)
        let rem_half = 0.5 * ((dim - 1 - i) as f64);
        let lg_bot = if rem_half == 0.0 {
            gb.lgamma(eta)
        } else {
            let c_shift = gb.constant(rem_half);
            let bot_arg = gb.add(eta, c_shift);
            gb.lgamma(bot_arg)
        };
        terms.push(gb.sub(lg_top, lg_bot));

        // Kernel contribution: (2*eta - 2 + d - 1 - i) * ln(L_{i,i})
        let offset = ((dim - 1 - i) as f64) - 2.0;
        let coeff = if offset == 0.0 {
            two_eta
        } else {
            let c_off = gb.constant(offset);
            gb.add(two_eta, c_off)
        };
        let ln_diag = gb.ln(chol_lower[lower_tri_index(i, i)]);
        terms.push(gb.mul(coeff, ln_diag));
    }

    Ok(gb.sum(&terms))
}
