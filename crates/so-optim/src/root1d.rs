//! One-dimensional root finding and unimodal minimization (Brent–Dekker,
//! Brent parabolic/golden-section minimization, and golden-section search).

use so_core::{SoError, SoResult, validate_positive};

fn validate_bracket(context: &str, a: f64, b: f64, tol: f64, max_iter: usize) -> SoResult<()> {
    if !a.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "a".to_owned(),
            index: 0,
        });
    }
    if !b.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "b".to_owned(),
            index: 0,
        });
    }
    if a >= b {
        return Err(SoError::InvalidInput(format!(
            "{context}: bracket must satisfy a < b, got [{a}, {b}]"
        )));
    }
    validate_positive("tol", tol)?;
    if max_iter == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: max_iter must be at least 1"
        )));
    }
    Ok(())
}

/// Find a root $x^* \in [a, b]$ satisfying $f(x^*) = 0$ via the Brent–Dekker algorithm
/// (inverse quadratic interpolation + secant + guaranteed bisection bracket).
///
/// Requires $f(a)$ and $f(b)$ to have opposite signs (or one endpoint to be an exact root).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $a \ge b$, `tol <= 0`, `max_iter == 0`, or the root
/// is not bracketed; [`SoError::NonFiniteInput`] if `a`, `b`, or `tol` is non-finite;
/// [`SoError::NumericalInstability`] if $f$ returns a non-finite value; or
/// [`SoError::ConvergenceFailure`] if the root is not localized within `max_iter` iterations.
pub fn brent_root<F>(mut f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> SoResult<f64>
where
    F: FnMut(f64) -> f64,
{
    brent_root_try(|x| Ok(f(x)), a, b, tol, max_iter)
}

/// Fallible variant of [`brent_root`] accepting closures returning `SoResult<f64>`.
///
/// # Errors
///
/// Propagates closure errors and returns the same validation/convergence errors as [`brent_root`].
pub fn brent_root_try<F>(mut f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> SoResult<f64>
where
    F: FnMut(f64) -> SoResult<f64>,
{
    validate_bracket("brent_root", a, b, tol, max_iter)?;

    let mut a = a;
    let mut b = b;
    let mut fa = f(a)?;
    let mut fb = f(b)?;
    if !fa.is_finite() || !fb.is_finite() {
        return Err(SoError::NumericalInstability(
            "brent_root: objective returned non-finite value at bracket endpoint".to_owned(),
        ));
    }

    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(SoError::InvalidInput(format!(
            "brent_root: root not bracketed on [{a}, {b}] (f(a)={fa:.3e}, f(b)={fb:.3e})"
        )));
    }

    let mut c = b;
    let mut fc = fb;
    let mut d = b - a;
    let mut e = d;

    for _ in 0..max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);

        if xm.abs() <= tol1 || fb == 0.0 {
            return Ok(b);
        }

        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if (a - c).abs() == 0.0 {
                // Linear secant interpolation
                (2.0 * xm * s, 1.0 - s)
            } else {
                // Inverse quadratic interpolation
                let q_r = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q_r * (q_r - r) - (b - a) * (r - 1.0)),
                    (q_r - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };

            if p > 0.0 {
                q = -q;
            }
            p = p.abs();

            let bound1 = 3.0 * xm * q - (tol1 * q).abs();
            let bound2 = (e * q).abs();
            if 2.0 * p < bound1.min(bound2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += tol1.copysign(xm);
        }

        fb = f(b)?;
        if !fb.is_finite() {
            return Err(SoError::NumericalInstability(
                "brent_root: objective returned non-finite value during iteration".to_owned(),
            ));
        }
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "brent_root".to_owned(),
        iterations: max_iter,
        detail: format!("bracket did not shrink within tolerance {tol:.3e} (residual {fb:.3e})"),
    })
}

/// Minimize a 1D unimodal objective on $[a, b]$ via Brent's parabolic-interpolation
/// and golden-section method, returning `(x_min, f(x_min))`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $a \ge b$, `tol <= 0`, or `max_iter == 0`;
/// [`SoError::NonFiniteInput`] for non-finite arguments; [`SoError::NumericalInstability`]
/// if $f$ yields a non-finite value; or [`SoError::ConvergenceFailure`] if the bracket
/// fails to converge within `max_iter` iterations.
pub fn brent_min<F>(mut f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> SoResult<(f64, f64)>
where
    F: FnMut(f64) -> f64,
{
    brent_min_try(|x| Ok(f(x)), a, b, tol, max_iter)
}

/// Fallible variant of [`brent_min`] accepting closures returning `SoResult<f64>`.
///
/// # Errors
///
/// Propagates closure errors and returns the same validation/convergence errors as [`brent_min`].
pub fn brent_min_try<F>(mut f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> SoResult<(f64, f64)>
where
    F: FnMut(f64) -> SoResult<f64>,
{
    validate_bracket("brent_min", a, b, tol, max_iter)?;

    let cgold = 0.5 * (3.0 - 5.0_f64.sqrt());
    let mut a = a;
    let mut b = b;
    let mut x = a + cgold * (b - a);
    let mut w = x;
    let mut v = x;

    let mut fx = f(x)?;
    if !fx.is_finite() {
        return Err(SoError::NumericalInstability(
            "brent_min: objective returned non-finite value at initial point".to_owned(),
        ));
    }
    let mut fw = fx;
    let mut fv = fx;

    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _ in 0..max_iter {
        let xm = 0.5 * (a + b);
        let tol1 = (0.5 * tol * x.abs().max(1.0)).max(2.0 * f64::EPSILON * x.abs());
        let tol2 = 2.0 * tol1;

        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return Ok((x, fx));
        }

        let use_golden = if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let e_prev = e;
            e = d;

            if p.abs() < (0.5 * q * e_prev).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = tol1.copysign(xm - x);
                }
                false
            } else {
                true
            }
        } else {
            true
        };

        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = cgold * e;
        }

        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1.copysign(d)
        };

        let fu = f(u)?;
        if !fu.is_finite() {
            return Err(SoError::NumericalInstability(
                "brent_min: objective returned non-finite value during iteration".to_owned(),
            ));
        }

        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || (w - x).abs() == 0.0 {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || (v - x).abs() == 0.0 || (v - w).abs() == 0.0 {
                v = u;
                fv = fu;
            }
        }
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "brent_min".to_owned(),
        iterations: max_iter,
        detail: format!("bracket width {:.3e} exceeded tolerance {tol:.3e}", b - a),
    })
}

/// Minimize a 1D unimodal objective on $[a, b]$ via golden-section search,
/// returning `(x_min, f(x_min))`.
///
/// Performs exactly one objective evaluation per iteration after initialization.
///
/// # Errors
///
/// Returns the same validation, numerical, and convergence errors as [`brent_min`].
pub fn golden_section_min<F>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> SoResult<(f64, f64)>
where
    F: FnMut(f64) -> f64,
{
    golden_section_min_try(|x| Ok(f(x)), a, b, tol, max_iter)
}

/// Fallible variant of [`golden_section_min`] accepting closures returning `SoResult<f64>`.
///
/// # Errors
///
/// Propagates closure errors and returns the same validation/convergence errors as
/// [`golden_section_min`].
pub fn golden_section_min_try<F>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> SoResult<(f64, f64)>
where
    F: FnMut(f64) -> SoResult<f64>,
{
    validate_bracket("golden_section_min", a, b, tol, max_iter)?;

    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut a = a;
    let mut b = b;

    let mut c = b - inv_phi * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = f(c)?;
    let mut fd = f(d)?;
    if !fc.is_finite() || !fd.is_finite() {
        return Err(SoError::NumericalInstability(
            "golden_section_min: objective returned non-finite value".to_owned(),
        ));
    }

    for _ in 0..max_iter {
        let scale = c.abs().max(d.abs()).max(1.0);
        if (b - a) <= tol * scale {
            return Ok(if fc <= fd { (c, fc) } else { (d, fd) });
        }

        if fc <= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = f(c)?;
            if !fc.is_finite() {
                return Err(SoError::NumericalInstability(
                    "golden_section_min: objective returned non-finite value".to_owned(),
                ));
            }
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = f(d)?;
            if !fd.is_finite() {
                return Err(SoError::NumericalInstability(
                    "golden_section_min: objective returned non-finite value".to_owned(),
                ));
            }
        }
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "golden_section_min".to_owned(),
        iterations: max_iter,
        detail: format!("bracket width {:.3e} exceeded tolerance {tol:.3e}", b - a),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brent_root_hits_machine_accuracy_on_transcendental_and_polynomial() {
        // cos(x) - x = 0 (Dottie number ~ 0.7390851332151607)
        let r1 = brent_root(|x| x.cos() - x, 0.0, 1.0, 1e-15, 100).unwrap();
        assert!((r1.cos() - r1).abs() < 1e-14, "residual={}", r1.cos() - r1);

        // x^3 - 2x - 5 = 0 (classic Wilkinson/Newton benchmark)
        let r2 = brent_root(|x| x * x * x - 2.0 * x - 5.0, 2.0, 3.0, 1e-15, 100).unwrap();
        assert!((r2 * r2 * r2 - 2.0 * r2 - 5.0).abs() < 1e-13);

        // exp(x) - 3x^2 = 0 on [0, 1]
        let r3 = brent_root(|x| x.exp() - 3.0 * x * x, 0.0, 1.0, 1e-15, 100).unwrap();
        assert!((r3.exp() - 3.0 * r3 * r3).abs() < 1e-14);

        // Unbracketed sign error
        assert!(matches!(
            brent_root(|x| x * x + 1.0, -1.0, 1.0, 1e-12, 100),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn brent_min_and_golden_section_solve_unimodal_objectives() {
        // f(x) = (x - sqrt(2))^2 has zero minimum so x* can be determined to < 1e-13!
        let target = std::f64::consts::SQRT_2;
        let (x_b, f_b) = brent_min(|x| (x - target).powi(2), 0.0, 3.0, 1e-14, 200).unwrap();
        assert!(
            (x_b - target).abs() < 1e-13,
            "x err={}",
            (x_b - target).abs()
        );
        assert!(f_b < 1e-26);

        // Transcendental: f(x) = exp(x) - 2x - 2(1 - ln 2) has minimum 0 at x = ln 2.
        // Because the sum cancels O(2) terms, IEEE-754 f64 limits derivative-free x localization
        // to O(sqrt(eps_mach)) ~ 1.5e-8 while f(x) achieves full machine accuracy (< 1e-15).
        let ln2 = std::f64::consts::LN_2;
        let shift = 2.0 * (1.0 - ln2);
        let (x_t, f_t) = brent_min(|x| x.exp() - 2.0 * x - shift, -1.0, 2.0, 1e-14, 200).unwrap();
        assert!((x_t - ln2).abs() < 1e-8, "x err={}", (x_t - ln2).abs());
        assert!(f_t.abs() < 1e-15, "f_t={f_t:.3e}");
        // Derivative root via brent_root locates ln 2 to full machine precision (< 1e-14).
        let x_root = brent_root(|x| x.exp() - 2.0, 0.0, 2.0, 1e-15, 100).unwrap();
        assert!((x_root - ln2).abs() < 1e-14);

        // Golden section on (x - 1.5)^2 + 3.0
        let (x_g, f_g) =
            golden_section_min(|x| (x - 1.5).powi(2) + 3.0, -2.0, 5.0, 1e-9, 200).unwrap();
        assert!((x_g - 1.5).abs() < 1e-7);
        assert!((f_g - 3.0).abs() < 1e-14);
    }
}
