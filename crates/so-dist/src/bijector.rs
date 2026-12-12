//! Unconstrained parameter bijectors with exact log-determinant Jacobians and
//! symbolic [`so_autodiff::GraphBuilder`] lowering for HMC/NUTS, ADVI, and MLE.
//!
//! Every bijector maps unconstrained Euclidean coordinates $z \in \mathbb{R}^m$
//! smoothly onto a constrained statistical parameter manifold $x = T(z)$ and
//! provides the exact change-of-variables correction $\ln \left|\det \frac{\partial x}{\partial z}\right|$
//! needed so that $\ln p_Z(z) = \ln p_X(T(z)) + \ln \left|\det J_T(z)\right|$.

use std::f64::consts::LN_2;

use serde::{Deserialize, Serialize};
use so_autodiff::{GraphBuilder, Var, lower_tri_index, lower_tri_len};
use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::Mat;
use so_special::{expit, softplus};

/// Smooth diffeomorphism mapping unconstrained Euclidean parameters $z$ to a
/// constrained statistical domain $x = T(z)$ with exact log-determinant Jacobian.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Bijector {
    /// Identity map $x = z$ on $\mathbb{R}^d$.
    Identity,
    /// Positive transform $x = e^z$ mapping $\mathbb{R} \to (0, \infty)$.
    Exp,
    /// Lower-bounded transform $x = a + e^z$ mapping $\mathbb{R} \to (a, \infty)$.
    LowerBound(f64),
    /// Upper-bounded transform $x = b - e^z$ mapping $\mathbb{R} \to (-\infty, b)$.
    UpperBound(f64),
    /// Bounded open-interval transform $x = \text{low} + (\text{high} - \text{low}) \operatorname{expit}(z)$
    /// mapping $\mathbb{R} \to (\text{low}, \text{high})$.
    Interval {
        /// Finite strict lower bound.
        low: f64,
        /// Finite strict upper bound (`high > low`).
        high: f64,
    },
    /// Stan stick-breaking simplex transform mapping $\mathbb{R}^{K-1} \to \Delta^{K-1}$
    /// ($x_i > 0$, $\sum_{i=0}^{K-1} x_i = 1$) centered at the uniform simplex for $z = 0$.
    Simplex,
    /// Strictly increasing ordered vector transform mapping
    /// $\mathbb{R}^K \to \{x \in \mathbb{R}^K : x_0 < x_1 < \dots < x_{K-1}\}$
    /// via $x_0 = z_0$ and $x_k = x_{k-1} + e^{z_k}$.
    Ordered,
    /// Stan/LKJ unconstrained correlation Cholesky factor transform mapping
    /// $\mathbb{R}^{d(d-1)/2}$ to the packed row-major lower-triangular unit-row-norm
    /// Cholesky factor $L$ ($L L^\top = R$, length $d(d+1)/2$, $L_{ii} > 0$).
    ///
    /// Its Jacobian is the exact $m \times m$ ($m = d(d-1)/2$) determinant of the
    /// free strictly lower-triangular entries $(L_{ij})_{0 \le j < i < d}$ with
    /// respect to $z$, matching Stan `cholesky_factor_corr` and PyMC `CholeskyCorr`.
    CholeskyCorr {
        /// Matrix dimension $d \ge 1$.
        dim: usize,
    },
    /// Unconstrained lower-triangular Cholesky factor with strictly positive diagonal
    /// mapping $\mathbb{R}^{d(d+1)/2} \to \mathbb{R}^{d(d+1)/2}$ in packed row-major
    /// lower-triangular order (`L_{ii} = exp(z_{ii})`, `L_{ij} = z_{ij}` for $i > j$).
    LowerCholeskyPosDiag {
        /// Matrix dimension $d \ge 1$.
        dim: usize,
    },
}

/// Overflow-free $\ln \operatorname{sech}(z) = -\ln \cosh(z) = \ln 2 - |z| - \operatorname{softplus}(-2|z|)$.
#[inline]
fn ln_sech(z: f64) -> f64 {
    let az = z.abs();
    LN_2 - az - softplus(-2.0 * az)
}

/// Smooth $C^\infty$ symbolic $\ln \operatorname{sech}(z) = \ln 2 - z - \operatorname{softplus}(-2z)$
/// with exact first and second derivatives everywhere including $z = 0$.
fn ln_sech_var(gb: &mut GraphBuilder, z: Var) -> Var {
    let c_ln2 = gb.constant(LN_2);
    let c_neg2 = gb.constant(-2.0);
    let neg2_z = gb.mul(c_neg2, z);
    let sp = gb.softplus(neg2_z);
    let t = gb.sub(c_ln2, z);
    gb.sub(t, sp)
}

fn strictly_lower_len(dim: usize) -> SoResult<usize> {
    let dm1 = dim.saturating_sub(1);
    let prod = dim.checked_mul(dm1).ok_or_else(|| {
        SoError::InvalidInput(format!("CholeskyCorr dimension {dim} overflows usize"))
    })?;
    Ok(prod / 2)
}

fn checked_packed_lower_len(dim: usize) -> SoResult<usize> {
    let prod = dim
        .checked_add(1)
        .and_then(|d1| dim.checked_mul(d1))
        .ok_or_else(|| {
            SoError::InvalidInput(format!("Cholesky dimension {dim} overflows usize"))
        })?;
    Ok(prod / 2)
}

impl Bijector {
    /// Construct a validated [`Bijector::LowerBound`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `bound` is not finite.
    pub fn lower_bound(bound: f64) -> SoResult<Self> {
        let b = Self::LowerBound(bound);
        b.validate()?;
        Ok(b)
    }

    /// Construct a validated [`Bijector::UpperBound`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `bound` is not finite.
    pub fn upper_bound(bound: f64) -> SoResult<Self> {
        let b = Self::UpperBound(bound);
        b.validate()?;
        Ok(b)
    }

    /// Construct a validated [`Bijector::Interval`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if either bound is non-finite, or
    /// [`SoError::InvalidInput`] if `low >= high`.
    pub fn interval(low: f64, high: f64) -> SoResult<Self> {
        let b = Self::Interval { low, high };
        b.validate()?;
        Ok(b)
    }

    /// Construct a validated [`Bijector::CholeskyCorr`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0`.
    pub fn cholesky_corr(dim: usize) -> SoResult<Self> {
        let b = Self::CholeskyCorr { dim };
        b.validate()?;
        Ok(b)
    }

    /// Construct a validated [`Bijector::LowerCholeskyPosDiag`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0`.
    pub fn lower_cholesky_pos_diag(dim: usize) -> SoResult<Self> {
        let b = Self::LowerCholeskyPosDiag { dim };
        b.validate()?;
        Ok(b)
    }

    /// Validate bijector hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if any
    /// bound or dimension is invalid.
    pub fn validate(&self) -> SoResult<()> {
        match *self {
            Self::Identity | Self::Exp | Self::Simplex | Self::Ordered => Ok(()),
            Self::LowerBound(a) => {
                if !a.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "lower_bound".to_owned(),
                        index: 0,
                    });
                }
                Ok(())
            }
            Self::UpperBound(b) => {
                if !b.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "upper_bound".to_owned(),
                        index: 0,
                    });
                }
                Ok(())
            }
            Self::Interval { low, high } => {
                if !low.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "low".to_owned(),
                        index: 0,
                    });
                }
                if !high.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "high".to_owned(),
                        index: 0,
                    });
                }
                if low >= high {
                    return Err(SoError::InvalidInput(format!(
                        "Interval bijector requires low < high, got [{low}, {high}]"
                    )));
                }
                if !(high - low).is_finite() {
                    return Err(SoError::InvalidInput(format!(
                        "Interval bijector span (high - low) overflows f64 for [{low}, {high}]"
                    )));
                }
                Ok(())
            }
            Self::CholeskyCorr { dim } | Self::LowerCholeskyPosDiag { dim } => {
                if dim == 0 {
                    return Err(SoError::InvalidInput(
                        "Cholesky bijector requires dim >= 1".to_owned(),
                    ));
                }
                let _ = checked_packed_lower_len(dim)?;
                Ok(())
            }
        }
    }

    /// Constrained output length for a given unconstrained input length `unconstrained_dim`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::DimensionMismatch`] if the
    /// input length is incompatible with this bijector.
    pub fn constrained_dim(&self, unconstrained_dim: usize) -> SoResult<usize> {
        self.validate()?;
        match *self {
            Self::Identity
            | Self::Exp
            | Self::LowerBound(_)
            | Self::UpperBound(_)
            | Self::Interval { .. } => Ok(unconstrained_dim),
            Self::Ordered => {
                if unconstrained_dim == 0 {
                    return Err(SoError::InvalidInput(
                        "Ordered bijector requires at least 1 element".to_owned(),
                    ));
                }
                Ok(unconstrained_dim)
            }
            Self::Simplex => unconstrained_dim.checked_add(1).ok_or_else(|| {
                SoError::InvalidInput("Simplex dimension overflows usize".to_owned())
            }),
            Self::CholeskyCorr { dim } => {
                let expected = strictly_lower_len(dim)?;
                if unconstrained_dim != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("CholeskyCorr(dim={dim}) unconstrained length"),
                        expected,
                        actual: unconstrained_dim,
                    });
                }
                checked_packed_lower_len(dim)
            }
            Self::LowerCholeskyPosDiag { dim } => {
                let expected = checked_packed_lower_len(dim)?;
                if unconstrained_dim != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("LowerCholeskyPosDiag(dim={dim}) unconstrained length"),
                        expected,
                        actual: unconstrained_dim,
                    });
                }
                Ok(expected)
            }
        }
    }

    /// Unconstrained input length for a given constrained length `constrained_dim`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::DimensionMismatch`] if the
    /// length is incompatible with this bijector.
    pub fn unconstrained_dim(&self, constrained_dim: usize) -> SoResult<usize> {
        self.validate()?;
        match *self {
            Self::Identity
            | Self::Exp
            | Self::LowerBound(_)
            | Self::UpperBound(_)
            | Self::Interval { .. } => Ok(constrained_dim),
            Self::Ordered | Self::Simplex => {
                if constrained_dim == 0 {
                    return Err(SoError::InvalidInput(
                        "bijector requires constrained dimension >= 1".to_owned(),
                    ));
                }
                Ok(match self {
                    Self::Simplex => constrained_dim - 1,
                    _ => constrained_dim,
                })
            }
            Self::CholeskyCorr { dim } => {
                let expected = checked_packed_lower_len(dim)?;
                if constrained_dim != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("CholeskyCorr(dim={dim}) packed lower length"),
                        expected,
                        actual: constrained_dim,
                    });
                }
                strictly_lower_len(dim)
            }
            Self::LowerCholeskyPosDiag { dim } => {
                let expected = checked_packed_lower_len(dim)?;
                if constrained_dim != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("LowerCholeskyPosDiag(dim={dim}) packed lower length"),
                        expected,
                        actual: constrained_dim,
                    });
                }
                Ok(expected)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Numeric forward, inverse, and log-det Jacobian (slice API)
    // -------------------------------------------------------------------------

    /// Forward map $x = T(z)$ from unconstrained coordinates `z` to constrained domain.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`], [`SoError::DimensionMismatch`],
    /// [`SoError::InvalidInput`], or [`SoError::NumericalInstability`] if `z` is
    /// invalid or overflows to non-finite values.
    pub fn forward(&self, z: &[f64]) -> SoResult<Vec<f64>> {
        self.validate()?;
        validate_finite_slice("z", z)?;
        match *self {
            Self::Identity => Ok(z.to_vec()),
            Self::Exp => {
                let mut out = Vec::with_capacity(z.len());
                for &zi in z {
                    let x = zi.exp();
                    if !x.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "Exp bijector overflowed at z = {zi}"
                        )));
                    }
                    out.push(x);
                }
                Ok(out)
            }
            Self::LowerBound(a) => {
                let mut out = Vec::with_capacity(z.len());
                for &zi in z {
                    let x = a + zi.exp();
                    if !x.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "LowerBound bijector overflowed at z = {zi}"
                        )));
                    }
                    out.push(x);
                }
                Ok(out)
            }
            Self::UpperBound(b) => {
                let mut out = Vec::with_capacity(z.len());
                for &zi in z {
                    let x = b - zi.exp();
                    if !x.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "UpperBound bijector overflowed at z = {zi}"
                        )));
                    }
                    out.push(x);
                }
                Ok(out)
            }
            Self::Interval { low, high } => {
                let span = high - low;
                Ok(z.iter().map(|&zi| low + span * expit(zi)).collect())
            }
            Self::Ordered => {
                if z.is_empty() {
                    return Err(SoError::InvalidInput(
                        "Ordered bijector requires non-empty input".to_owned(),
                    ));
                }
                let mut out = Vec::with_capacity(z.len());
                let mut cur = z[0];
                out.push(cur);
                for &zi in &z[1..] {
                    cur += zi.exp();
                    if !cur.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "Ordered bijector overflowed at increment z = {zi}"
                        )));
                    }
                    out.push(cur);
                }
                Ok(out)
            }
            Self::Simplex => {
                let k = z.len() + 1;
                let mut out = Vec::with_capacity(k);
                let mut stick = 1.0_f64;
                for (i, &zi) in z.iter().enumerate() {
                    let rem = (k - 1 - i) as f64;
                    let y = zi - rem.ln();
                    let u = expit(y);
                    let om_u = expit(-y);
                    out.push(stick * u);
                    stick *= om_u;
                }
                out.push(stick);
                Ok(out)
            }
            Self::CholeskyCorr { dim } => {
                let expected = strictly_lower_len(dim)?;
                if z.len() != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("CholeskyCorr(dim={dim})::forward"),
                        expected,
                        actual: z.len(),
                    });
                }
                let mut out = vec![0.0_f64; lower_tri_len(dim)];
                out[0] = 1.0;
                let mut z_idx = 0usize;
                for i in 1..dim {
                    let mut rem_log_norm = 0.0_f64;
                    for j in 0..i {
                        let zij = z[z_idx];
                        z_idx += 1;
                        let u = zij.tanh();
                        out[lower_tri_index(i, j)] = rem_log_norm.exp() * u;
                        rem_log_norm += ln_sech(zij);
                    }
                    out[lower_tri_index(i, i)] = rem_log_norm.exp();
                }
                Ok(out)
            }
            Self::LowerCholeskyPosDiag { dim } => {
                let expected = checked_packed_lower_len(dim)?;
                if z.len() != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("LowerCholeskyPosDiag(dim={dim})::forward"),
                        expected,
                        actual: z.len(),
                    });
                }
                let mut out = Vec::with_capacity(expected);
                for i in 0..dim {
                    for j in 0..i {
                        out.push(z[lower_tri_index(i, j)]);
                    }
                    let diag_z = z[lower_tri_index(i, i)];
                    let diag_l = diag_z.exp();
                    if !diag_l.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "LowerCholeskyPosDiag overflowed at diagonal ({i},{i}) with z = {diag_z}"
                        )));
                    }
                    out.push(diag_l);
                }
                Ok(out)
            }
        }
    }

    /// Forward map returning a dense $d \times d$ lower-triangular [`Mat<f64>`] for
    /// Cholesky bijectors (`CholeskyCorr` and `LowerCholeskyPosDiag`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for non-matrix bijectors, or
    /// propagates errors from [`Self::forward`].
    pub fn forward_mat(&self, z: &[f64]) -> SoResult<Mat<f64>> {
        let dim = match *self {
            Self::CholeskyCorr { dim } | Self::LowerCholeskyPosDiag { dim } => dim,
            _ => {
                return Err(SoError::UnsupportedOperation(
                    "forward_mat is only defined for CholeskyCorr and LowerCholeskyPosDiag"
                        .to_owned(),
                ));
            }
        };
        let packed = self.forward(z)?;
        let mut mat = Mat::<f64>::zeros(dim, dim);
        for i in 0..dim {
            for j in 0..=i {
                mat[(i, j)] = packed[lower_tri_index(i, j)];
            }
        }
        Ok(mat)
    }

    /// Inverse map $z = T^{-1}(x)$ from constrained coordinates `x` back to unconstrained space.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`], [`SoError::DimensionMismatch`], or
    /// [`SoError::InvalidInput`] if `x` violates the bijector's constrained domain.
    pub fn inverse(&self, x: &[f64]) -> SoResult<Vec<f64>> {
        self.validate()?;
        validate_finite_slice("x", x)?;
        match *self {
            Self::Identity => Ok(x.to_vec()),
            Self::Exp => {
                let mut out = Vec::with_capacity(x.len());
                for (i, &xi) in x.iter().enumerate() {
                    if xi <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "Exp::inverse requires x[{i}] > 0, got {xi}"
                        )));
                    }
                    out.push(xi.ln());
                }
                Ok(out)
            }
            Self::LowerBound(a) => {
                let mut out = Vec::with_capacity(x.len());
                for (i, &xi) in x.iter().enumerate() {
                    let diff = xi - a;
                    if diff <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "LowerBound({a})::inverse requires x[{i}] > {a}, got {xi}"
                        )));
                    }
                    out.push(diff.ln());
                }
                Ok(out)
            }
            Self::UpperBound(b) => {
                let mut out = Vec::with_capacity(x.len());
                for (i, &xi) in x.iter().enumerate() {
                    let diff = b - xi;
                    if diff <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "UpperBound({b})::inverse requires x[{i}] < {b}, got {xi}"
                        )));
                    }
                    out.push(diff.ln());
                }
                Ok(out)
            }
            Self::Interval { low, high } => {
                let mut out = Vec::with_capacity(x.len());
                for (i, &xi) in x.iter().enumerate() {
                    if !(xi > low && xi < high) {
                        return Err(SoError::InvalidInput(format!(
                            "Interval({low}, {high})::inverse requires x[{i}] in ({low}, {high}), got {xi}"
                        )));
                    }
                    // Exact cancellation-free logit((x - low) / (high - low)) = ln(x - low) - ln(high - x).
                    out.push((xi - low).ln() - (high - xi).ln());
                }
                Ok(out)
            }
            Self::Ordered => {
                if x.is_empty() {
                    return Err(SoError::InvalidInput(
                        "Ordered::inverse requires non-empty input".to_owned(),
                    ));
                }
                let mut out = Vec::with_capacity(x.len());
                out.push(x[0]);
                for i in 1..x.len() {
                    let diff = x[i] - x[i - 1];
                    if diff <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "Ordered::inverse requires strictly increasing x, but x[{i}]={} <= x[{}]={}",
                            x[i],
                            i - 1,
                            x[i - 1]
                        )));
                    }
                    out.push(diff.ln());
                }
                Ok(out)
            }
            Self::Simplex => {
                let k = x.len();
                if k == 0 {
                    return Err(SoError::InvalidInput(
                        "Simplex::inverse requires non-empty simplex vector".to_owned(),
                    ));
                }
                for (i, &xi) in x.iter().enumerate() {
                    if xi <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "Simplex::inverse requires strictly positive x[{i}], got {xi}"
                        )));
                    }
                }
                let mut suffix = vec![0.0_f64; k];
                suffix[k - 1] = x[k - 1];
                for i in (0..(k - 1)).rev() {
                    suffix[i] = suffix[i + 1] + x[i];
                }
                if (suffix[0] - 1.0).abs() > 1e-7 {
                    return Err(SoError::InvalidInput(format!(
                        "Simplex::inverse requires sum(x) == 1, got {}",
                        suffix[0]
                    )));
                }
                let mut z = Vec::with_capacity(k - 1);
                for i in 0..(k - 1) {
                    let rem = (k - 1 - i) as f64;
                    z.push(x[i].ln() - suffix[i + 1].ln() + rem.ln());
                }
                Ok(z)
            }
            Self::CholeskyCorr { dim } => {
                let expected = checked_packed_lower_len(dim)?;
                if x.len() != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("CholeskyCorr(dim={dim})::inverse"),
                        expected,
                        actual: x.len(),
                    });
                }
                if (x[0] - 1.0).abs() > 1e-7 {
                    return Err(SoError::InvalidInput(format!(
                        "CholeskyCorr::inverse requires L[0,0] == 1, got {}",
                        x[0]
                    )));
                }
                let mut z = vec![0.0_f64; strictly_lower_len(dim)?];
                let mut offset = 0usize;
                for i in 1..dim {
                    let diag = x[lower_tri_index(i, i)];
                    if diag <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "CholeskyCorr::inverse requires positive diagonal L[{i},{i}], got {diag}"
                        )));
                    }
                    let mut w = diag * diag;
                    for j in (0..i).rev() {
                        let lij = x[lower_tri_index(i, j)];
                        let w_before = w + lij * lij;
                        let u = (lij / w_before.sqrt()).clamp(-1.0, 1.0);
                        z[offset + j] = if u.abs() < 0.5 {
                            u.atanh()
                        } else {
                            u.signum() * (u.abs().ln_1p() + 0.5 * (w_before.ln() - w.ln()))
                        };
                        w = w_before;
                    }
                    if (w - 1.0).abs() > 1e-7 {
                        return Err(SoError::InvalidInput(format!(
                            "CholeskyCorr::inverse requires unit row norm squared for row {i}, got {w}"
                        )));
                    }
                    offset += i;
                }
                Ok(z)
            }
            Self::LowerCholeskyPosDiag { dim } => {
                let expected = checked_packed_lower_len(dim)?;
                if x.len() != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("LowerCholeskyPosDiag(dim={dim})::inverse"),
                        expected,
                        actual: x.len(),
                    });
                }
                let mut out = Vec::with_capacity(expected);
                for i in 0..dim {
                    for j in 0..i {
                        out.push(x[lower_tri_index(i, j)]);
                    }
                    let diag = x[lower_tri_index(i, i)];
                    if diag <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "LowerCholeskyPosDiag::inverse requires L[{i},{i}] > 0, got {diag}"
                        )));
                    }
                    out.push(diag.ln());
                }
                Ok(out)
            }
        }
    }

    /// Exact log absolute Jacobian determinant $\ln \left|\det \frac{\partial T(z)}{\partial z}\right|$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`], [`SoError::DimensionMismatch`], or
    /// [`SoError::InvalidInput`] on invalid input shape or non-finite coordinates.
    pub fn log_det_jacobian_forward(&self, z: &[f64]) -> SoResult<f64> {
        self.validate()?;
        validate_finite_slice("z", z)?;
        match *self {
            Self::Identity => Ok(0.0),
            Self::Exp | Self::LowerBound(_) | Self::UpperBound(_) => Ok(z.iter().sum()),
            Self::Interval { low, high } => {
                let ln_span = (high - low).ln();
                let mut acc = 0.0_f64;
                for &zi in z {
                    acc += ln_span - softplus(zi) - softplus(-zi);
                }
                Ok(acc)
            }
            Self::Ordered => {
                if z.is_empty() {
                    return Err(SoError::InvalidInput(
                        "Ordered::log_det_jacobian_forward requires non-empty input".to_owned(),
                    ));
                }
                Ok(z[1..].iter().sum())
            }
            Self::Simplex => {
                let k = z.len() + 1;
                let mut acc = 0.0_f64;
                for (i, &zi) in z.iter().enumerate() {
                    let rem = (k - 1 - i) as f64;
                    let y = zi - rem.ln();
                    acc += -softplus(-y) - rem * softplus(y);
                }
                Ok(acc)
            }
            Self::CholeskyCorr { dim } => {
                let expected = strictly_lower_len(dim)?;
                if z.len() != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("CholeskyCorr(dim={dim})::log_det_jacobian_forward"),
                        expected,
                        actual: z.len(),
                    });
                }
                let mut acc = 0.0_f64;
                let mut z_idx = 0usize;
                for i in 1..dim {
                    for j in 0..i {
                        let weight = (i - j + 1) as f64;
                        acc += weight * ln_sech(z[z_idx]);
                        z_idx += 1;
                    }
                }
                Ok(acc)
            }
            Self::LowerCholeskyPosDiag { dim } => {
                let expected = checked_packed_lower_len(dim)?;
                if z.len() != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!(
                            "LowerCholeskyPosDiag(dim={dim})::log_det_jacobian_forward"
                        ),
                        expected,
                        actual: z.len(),
                    });
                }
                let mut acc = 0.0_f64;
                for i in 0..dim {
                    acc += z[lower_tri_index(i, i)];
                }
                Ok(acc)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Scalar convenience wrappers for 1D bijectors
    // -------------------------------------------------------------------------

    /// Scalar forward transform for 1D bijectors (`Identity`, `Exp`, `LowerBound`,
    /// `UpperBound`, `Interval`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for vector/matrix bijectors, or
    /// validation/overflow errors from [`Self::forward`].
    pub fn forward_scalar(&self, z: f64) -> SoResult<f64> {
        match *self {
            Self::Identity
            | Self::Exp
            | Self::LowerBound(_)
            | Self::UpperBound(_)
            | Self::Interval { .. } => Ok(self.forward(&[z])?[0]),
            _ => Err(SoError::UnsupportedOperation(
                "forward_scalar is only defined for 1D bijectors".to_owned(),
            )),
        }
    }

    /// Scalar inverse transform for 1D bijectors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for vector/matrix bijectors, or
    /// validation errors from [`Self::inverse`].
    pub fn inverse_scalar(&self, x: f64) -> SoResult<f64> {
        match *self {
            Self::Identity
            | Self::Exp
            | Self::LowerBound(_)
            | Self::UpperBound(_)
            | Self::Interval { .. } => Ok(self.inverse(&[x])?[0]),
            _ => Err(SoError::UnsupportedOperation(
                "inverse_scalar is only defined for 1D bijectors".to_owned(),
            )),
        }
    }

    /// Scalar log-det Jacobian $\ln |T'(z)|$ for 1D bijectors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for vector/matrix bijectors, or
    /// validation errors from [`Self::log_det_jacobian_forward`].
    pub fn log_det_jacobian_scalar(&self, z: f64) -> SoResult<f64> {
        match *self {
            Self::Identity
            | Self::Exp
            | Self::LowerBound(_)
            | Self::UpperBound(_)
            | Self::Interval { .. } => self.log_det_jacobian_forward(&[z]),
            _ => Err(SoError::UnsupportedOperation(
                "log_det_jacobian_scalar is only defined for 1D bijectors".to_owned(),
            )),
        }
    }

    // -------------------------------------------------------------------------
    // Symbolic `so_autodiff::GraphBuilder` lowering
    // -------------------------------------------------------------------------

    /// Lower a scalar 1D bijector's forward map $x = T(z)$ into `gb`.
    ///
    /// Supported on `Identity`, `Exp`, `LowerBound`, `UpperBound`, and `Interval`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for multi-dimensional bijectors
    /// (use [`Self::forward_vars`] instead), or parameter validation errors.
    pub fn forward_var(&self, gb: &mut GraphBuilder, z: Var) -> SoResult<Var> {
        self.validate()?;
        match *self {
            Self::Identity => Ok(z),
            Self::Exp => Ok(gb.exp(z)),
            Self::LowerBound(a) => {
                let c_a = gb.constant(a);
                let ez = gb.exp(z);
                Ok(gb.add(c_a, ez))
            }
            Self::UpperBound(b) => {
                let c_b = gb.constant(b);
                let ez = gb.exp(z);
                Ok(gb.sub(c_b, ez))
            }
            Self::Interval { low, high } => {
                let c_low = gb.constant(low);
                let c_span = gb.constant(high - low);
                let sig = gb.expit(z);
                let scaled = gb.mul(c_span, sig);
                Ok(gb.add(c_low, scaled))
            }
            _ => Err(SoError::UnsupportedOperation(
                "forward_var is only defined for 1D bijectors; use forward_vars for vector/matrix bijectors"
                    .to_owned(),
            )),
        }
    }

    /// Lower a scalar 1D bijector's log-det Jacobian $\ln |T'(z)|$ into `gb`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for multi-dimensional bijectors
    /// (use [`Self::log_det_jacobian_vars`] instead), or parameter validation errors.
    pub fn log_det_jacobian_var(&self, gb: &mut GraphBuilder, z: Var) -> SoResult<Var> {
        self.validate()?;
        match *self {
            Self::Identity => Ok(gb.constant(0.0)),
            Self::Exp | Self::LowerBound(_) | Self::UpperBound(_) => Ok(z),
            Self::Interval { low, high } => {
                let c_ln_span = gb.constant((high - low).ln());
                let neg_z = gb.neg(z);
                let sp_pos = gb.softplus(z);
                let sp_neg = gb.softplus(neg_z);
                let t = gb.sub(c_ln_span, sp_pos);
                Ok(gb.sub(t, sp_neg))
            }
            _ => Err(SoError::UnsupportedOperation(
                "log_det_jacobian_var is only defined for 1D bijectors; use log_det_jacobian_vars"
                    .to_owned(),
            )),
        }
    }

    /// Lower both `(forward_var, log_det_jacobian_var)` for a 1D bijector into `gb`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::forward_var`] / [`Self::log_det_jacobian_var`].
    pub fn forward_and_log_det_var(&self, gb: &mut GraphBuilder, z: Var) -> SoResult<(Var, Var)> {
        let x = self.forward_var(gb, z)?;
        let ldj = self.log_det_jacobian_var(gb, z)?;
        Ok((x, ldj))
    }

    /// Lower any bijector's forward map $x = T(z)$ over a slice of graph variables
    /// into `gb` (supports all 9 variants including `Ordered`, `Simplex`,
    /// `CholeskyCorr`, and `LowerCholeskyPosDiag`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::InvalidInput`] on
    /// invalid parameter or slice lengths.
    pub fn forward_vars(&self, gb: &mut GraphBuilder, z: &[Var]) -> SoResult<Vec<Var>> {
        Ok(self.forward_and_log_det_vars(gb, z)?.0)
    }

    /// Lower any bijector's log-det Jacobian $\ln |\det J_T(z)|$ over a slice of
    /// graph variables into `gb`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::InvalidInput`] on
    /// invalid parameter or slice lengths.
    pub fn log_det_jacobian_vars(&self, gb: &mut GraphBuilder, z: &[Var]) -> SoResult<Var> {
        self.validate()?;
        match *self {
            Self::Identity => Ok(gb.constant(0.0)),
            Self::Exp | Self::LowerBound(_) | Self::UpperBound(_) => Ok(gb.sum(z)),
            Self::Interval { .. } => {
                let mut terms = Vec::with_capacity(z.len());
                for &zi in z {
                    terms.push(self.log_det_jacobian_var(gb, zi)?);
                }
                Ok(gb.sum(&terms))
            }
            Self::Ordered => {
                if z.is_empty() {
                    return Err(SoError::InvalidInput(
                        "Ordered::log_det_jacobian_vars requires non-empty input".to_owned(),
                    ));
                }
                Ok(gb.sum(&z[1..]))
            }
            Self::Simplex => {
                let k = z.len() + 1;
                let mut terms = Vec::with_capacity(z.len());
                for (i, &zi) in z.iter().enumerate() {
                    let rem = (k - 1 - i) as f64;
                    let c_offset = gb.constant(rem.ln());
                    let y = gb.sub(zi, c_offset);
                    let neg_y = gb.neg(y);
                    let sp_neg = gb.softplus(neg_y);
                    let sp_pos = gb.softplus(y);
                    let c_rem = gb.constant(rem);
                    let weighted = gb.mul(c_rem, sp_pos);
                    let sum_sp = gb.add(sp_neg, weighted);
                    terms.push(gb.neg(sum_sp));
                }
                Ok(gb.sum(&terms))
            }
            Self::CholeskyCorr { dim } => {
                let expected = strictly_lower_len(dim)?;
                if z.len() != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("CholeskyCorr(dim={dim})::log_det_jacobian_vars"),
                        expected,
                        actual: z.len(),
                    });
                }
                if expected == 0 {
                    return Ok(gb.constant(0.0));
                }
                let mut weights = Vec::with_capacity(expected);
                let mut log_sechs = Vec::with_capacity(expected);
                let mut z_idx = 0usize;
                for i in 1..dim {
                    for j in 0..i {
                        weights.push((i - j + 1) as f64);
                        log_sechs.push(ln_sech_var(gb, z[z_idx]));
                        z_idx += 1;
                    }
                }
                gb.linear_combination(&weights, &log_sechs)
            }
            Self::LowerCholeskyPosDiag { dim } => {
                let expected = checked_packed_lower_len(dim)?;
                if z.len() != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("LowerCholeskyPosDiag(dim={dim})::log_det_jacobian_vars"),
                        expected,
                        actual: z.len(),
                    });
                }
                let mut diag_vars = Vec::with_capacity(dim);
                for i in 0..dim {
                    diag_vars.push(z[lower_tri_index(i, i)]);
                }
                Ok(gb.sum(&diag_vars))
            }
        }
    }

    /// Lower both `(forward_vars, log_det_jacobian_vars)` simultaneously while
    /// sharing intermediate symbolic nodes (`softplus`, `ln_sech`, `exp`) in `gb`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::InvalidInput`] on
    /// invalid parameter or slice lengths.
    pub fn forward_and_log_det_vars(
        &self,
        gb: &mut GraphBuilder,
        z: &[Var],
    ) -> SoResult<(Vec<Var>, Var)> {
        self.validate()?;
        match *self {
            Self::Identity => Ok((z.to_vec(), gb.constant(0.0))),
            Self::Exp | Self::LowerBound(_) | Self::UpperBound(_) | Self::Interval { .. } => {
                let mut xs = Vec::with_capacity(z.len());
                let mut ldjs = Vec::with_capacity(z.len());
                for &zi in z {
                    let (xi, li) = self.forward_and_log_det_var(gb, zi)?;
                    xs.push(xi);
                    ldjs.push(li);
                }
                Ok((xs, gb.sum(&ldjs)))
            }
            Self::Ordered => {
                if z.is_empty() {
                    return Err(SoError::InvalidInput(
                        "Ordered::forward_and_log_det_vars requires non-empty input".to_owned(),
                    ));
                }
                let mut xs = Vec::with_capacity(z.len());
                let mut cur = z[0];
                xs.push(cur);
                for &zi in &z[1..] {
                    let inc = gb.exp(zi);
                    cur = gb.add(cur, inc);
                    xs.push(cur);
                }
                let ldj = gb.sum(&z[1..]);
                Ok((xs, ldj))
            }
            Self::Simplex => {
                let k = z.len() + 1;
                if z.is_empty() {
                    return Ok((vec![gb.constant(1.0)], gb.constant(0.0)));
                }
                let mut xs = Vec::with_capacity(k);
                let mut ldj_terms = Vec::with_capacity(z.len());
                let mut stick = gb.constant(1.0);
                for (i, &zi) in z.iter().enumerate() {
                    let rem = (k - 1 - i) as f64;
                    let c_offset = gb.constant(rem.ln());
                    let y = gb.sub(zi, c_offset);
                    let neg_y = gb.neg(y);
                    let u = gb.expit(y);
                    let om_u = gb.expit(neg_y);
                    let xi = if i == 0 { u } else { gb.mul(stick, u) };
                    xs.push(xi);
                    stick = if i == 0 { om_u } else { gb.mul(stick, om_u) };

                    let sp_neg = gb.softplus(neg_y);
                    let sp_pos = gb.softplus(y);
                    let c_rem = gb.constant(rem);
                    let weighted = gb.mul(c_rem, sp_pos);
                    let sum_sp = gb.add(sp_neg, weighted);
                    ldj_terms.push(gb.neg(sum_sp));
                }
                xs.push(stick);
                Ok((xs, gb.sum(&ldj_terms)))
            }
            Self::CholeskyCorr { dim } => {
                let expected = strictly_lower_len(dim)?;
                if z.len() != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!("CholeskyCorr(dim={dim})::forward_and_log_det_vars"),
                        expected,
                        actual: z.len(),
                    });
                }
                let c_one = gb.constant(1.0);
                let mut out = vec![c_one; lower_tri_len(dim)];
                if expected == 0 {
                    return Ok((out, gb.constant(0.0)));
                }
                let mut weights = Vec::with_capacity(expected);
                let mut log_sechs = Vec::with_capacity(expected);
                let mut z_idx = 0usize;
                for i in 1..dim {
                    let mut rem_norm = c_one;
                    for j in 0..i {
                        let zij = z[z_idx];
                        z_idx += 1;
                        let u = gb.tanh(zij);
                        let lij = if j == 0 { u } else { gb.mul(rem_norm, u) };
                        out[lower_tri_index(i, j)] = lij;

                        let lsech = ln_sech_var(gb, zij);
                        let sech = gb.exp(lsech);
                        rem_norm = if j == 0 { sech } else { gb.mul(rem_norm, sech) };

                        weights.push((i - j + 1) as f64);
                        log_sechs.push(lsech);
                    }
                    out[lower_tri_index(i, i)] = rem_norm;
                }
                let ldj = gb.linear_combination(&weights, &log_sechs)?;
                Ok((out, ldj))
            }
            Self::LowerCholeskyPosDiag { dim } => {
                let expected = checked_packed_lower_len(dim)?;
                if z.len() != expected {
                    return Err(SoError::DimensionMismatch {
                        context: format!(
                            "LowerCholeskyPosDiag(dim={dim})::forward_and_log_det_vars"
                        ),
                        expected,
                        actual: z.len(),
                    });
                }
                let mut out = Vec::with_capacity(expected);
                let mut diag_z = Vec::with_capacity(dim);
                for i in 0..dim {
                    for j in 0..i {
                        out.push(z[lower_tri_index(i, j)]);
                    }
                    let dz = z[lower_tri_index(i, i)];
                    diag_z.push(dz);
                    out.push(gb.exp(dz));
                }
                Ok((out, gb.sum(&diag_z)))
            }
        }
    }
}
