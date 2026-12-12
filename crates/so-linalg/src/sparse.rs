//! Sparse Compressed Sparse Column (CSC) linear algebra and exact $O(n b^2)$
//! banded symmetric positive definite (SPD) Cholesky solvers.

use faer::linalg::solvers::Solve;
use faer::sparse::linalg::LltError as SparseLltError;
use faer::sparse::{CreationError, SparseColMat, Triplet};
use faer::{Mat, Side};
use so_core::{SoError, SoResult, validate_finite_slice, validate_positive};

use crate::view::{dot_unchecked, l2_norm};

/// Compressed Sparse Column (CSC) matrix backed by `faer::sparse::SparseColMat`.
///
/// Duplicate coordinates supplied during construction are deterministically summed.
#[derive(Debug, Clone)]
pub struct SparseCsc {
    inner: SparseColMat<usize, f64>,
}

impl SparseCsc {
    /// Construct a `nrows x ncols` sparse CSC matrix from `(row, col, value)` triplets.
    ///
    /// Duplicate `(row, col)` entries are summed deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if dimensions are zero or any coordinate is out
    /// of bounds, [`SoError::NonFiniteInput`] if any value is non-finite, or
    /// [`SoError::NumericalInstability`] on sparse index/allocation failure.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> SoResult<Self> {
        if nrows == 0 || ncols == 0 {
            return Err(SoError::InvalidInput(format!(
                "SparseCsc::from_triplets: dimensions must be positive, got {nrows}x{ncols}"
            )));
        }
        let mut entries = Vec::with_capacity(triplets.len());
        for (index, &(row, col, val)) in triplets.iter().enumerate() {
            if row >= nrows || col >= ncols {
                return Err(SoError::InvalidInput(format!(
                    "SparseCsc triplet index ({row}, {col}) out of bounds for {nrows}x{ncols} matrix"
                )));
            }
            if !val.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "triplets".to_owned(),
                    index,
                });
            }
            entries.push(Triplet::new(row, col, val));
        }

        let inner = SparseColMat::<usize, f64>::try_new_from_triplets(nrows, ncols, &entries)
            .map_err(|err| match err {
                CreationError::OutOfBounds { row, col } => SoError::InvalidInput(format!(
                    "SparseCsc triplet index ({row}, {col}) out of bounds for {nrows}x{ncols} matrix"
                )),
                CreationError::Generic(e) => {
                    SoError::NumericalInstability(format!("failed to construct SparseCsc: {e}"))
                }
            })?;

        Ok(Self { inner })
    }

    /// Number of rows.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    /// Number of columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    /// Number of stored non-zero entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.inner.compute_nnz()
    }

    /// Lookup entry `(row, col)`, returning `0.0` if absent or out of bounds.
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        if row >= self.nrows() || col >= self.ncols() {
            return 0.0;
        }
        self.inner.get(row, col).copied().unwrap_or(0.0)
    }

    /// CSC column pointer slice of length `ncols + 1`.
    #[must_use]
    pub fn col_ptr(&self) -> &[usize] {
        self.inner.symbolic().col_ptr()
    }

    /// CSC row index slice.
    #[must_use]
    pub fn row_idx(&self) -> &[usize] {
        self.inner.symbolic().row_idx()
    }

    /// CSC non-zero values slice.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        self.inner.val()
    }

    /// Convert to a dense [`Mat<f64>`].
    #[must_use]
    pub fn to_dense(&self) -> Mat<f64> {
        self.inner.to_dense()
    }

    fn spmv_into(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        let sym = self.inner.symbolic();
        for (j, &xj) in x.iter().enumerate() {
            if xj == 0.0 {
                continue;
            }
            let rows = sym.row_idx_of_col_raw(j);
            let vals = self.inner.val_of_col(j);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                y[r] += v * xj;
            }
        }
    }

    /// Compute the sparse matrix-vector product $y = A x$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.len() != self.ncols()`, or
    /// [`SoError::NonFiniteInput`] if `x` contains non-finite values.
    pub fn spmv(&self, x: &[f64]) -> SoResult<Vec<f64>> {
        if x.len() != self.ncols() {
            return Err(SoError::DimensionMismatch {
                context: "SparseCsc::spmv vector length".to_owned(),
                expected: self.ncols(),
                actual: x.len(),
            });
        }
        validate_finite_slice("x", x)?;
        let mut y = vec![0.0_f64; self.nrows()];
        self.spmv_into(x, &mut y);
        Ok(y)
    }

    fn validate_square_rhs(&self, context: &str, b: &[f64]) -> SoResult<usize> {
        let n = self.nrows();
        if n != self.ncols() {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} (matrix must be square)"),
                expected: n,
                actual: self.ncols(),
            });
        }
        if b.len() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} rhs length"),
                expected: n,
                actual: b.len(),
            });
        }
        validate_finite_slice("b", b)?;
        Ok(n)
    }

    /// Solve a symmetric positive definite linear system $A x = b$ via
    /// Jacobi-preconditioned Conjugate Gradient (zero fill-in, zero allocations inside
    /// the iteration loop).
    ///
    /// The matrix `self` must store the full symmetric matrix (both upper and lower
    /// triangles) so `spmv` computes $A p$ accurately.
    ///
    /// Convergence is declared when $\|b - A x\|_2 \le \text{tol} \cdot \|b\|_2$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] for non-square or mismatched RHS,
    /// [`SoError::InvalidInput`] if `tol <= 0` or `max_iter == 0`,
    /// [`SoError::NonFiniteInput`] if `b` or `tol` is non-finite,
    /// [`SoError::SingularMatrix`] if any diagonal entry or curvature $p^\top A p$ is non-positive,
    /// or [`SoError::ConvergenceFailure`] if tolerance is not achieved within `max_iter`.
    pub fn solve_spd_cg(&self, b: &[f64], tol: f64, max_iter: usize) -> SoResult<Vec<f64>> {
        let n = self.validate_square_rhs("SparseCsc::solve_spd_cg", b)?;
        validate_positive("tol", tol)?;
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SparseCsc::solve_spd_cg: max_iter must be at least 1".to_owned(),
            ));
        }

        let mut inv_diag = Vec::with_capacity(n);
        for i in 0..n {
            let d = self.get(i, i);
            if !d.is_finite() || d <= 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "non-positive diagonal entry ({d}) at index {i} in sparse SPD matrix"
                )));
            }
            inv_diag.push(1.0 / d);
        }

        let b_norm = l2_norm(b);
        if b_norm == 0.0 {
            return Ok(vec![0.0_f64; n]);
        }

        let target = tol * b_norm;
        let mut x = vec![0.0_f64; n];
        let mut r = b.to_vec();
        let mut z: Vec<f64> = r
            .iter()
            .zip(inv_diag.iter())
            .map(|(&ri, &idi)| ri * idi)
            .collect();
        let mut p = z.clone();
        let mut ap = vec![0.0_f64; n];
        let mut rho = dot_unchecked(&r, &z);
        let mut last_r_norm = b_norm;

        for _iter in 0..max_iter {
            self.spmv_into(&p, &mut ap);
            let p_ap = dot_unchecked(&p, &ap);
            if !p_ap.is_finite() || p_ap <= 0.0 {
                return Err(SoError::SingularMatrix(
                    "sparse matrix is not positive definite (non-positive curvature p^T A p in CG)"
                        .to_owned(),
                ));
            }

            let alpha = rho / p_ap;
            for (xi, &pi) in x.iter_mut().zip(p.iter()) {
                *xi += alpha * pi;
            }
            for (ri, &api) in r.iter_mut().zip(ap.iter()) {
                *ri -= alpha * api;
            }

            let r_norm = l2_norm(&r);
            if !r_norm.is_finite() {
                return Err(SoError::NumericalInstability(
                    "sparse CG encountered non-finite residual".to_owned(),
                ));
            }
            last_r_norm = r_norm;
            if r_norm <= target {
                return Ok(x);
            }

            for ((zi, &ri), &idi) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter()) {
                *zi = ri * idi;
            }
            let rho_new = dot_unchecked(&r, &z);
            if !rho_new.is_finite() || rho_new < 0.0 {
                return Err(SoError::NumericalInstability(
                    "sparse CG encountered invalid preconditioned inner product".to_owned(),
                ));
            }
            if rho_new == 0.0 {
                return Ok(x);
            }

            let beta = rho_new / rho;
            for (pi, &zi) in p.iter_mut().zip(z.iter()) {
                *pi = zi + beta * *pi;
            }
            rho = rho_new;
        }

        Err(SoError::ConvergenceFailure {
            algorithm: "Jacobi-preconditioned sparse CG".to_owned(),
            iterations: max_iter,
            detail: format!(
                "relative residual {:.3e} exceeded tolerance {:.3e}",
                last_r_norm / b_norm,
                tol
            ),
        })
    }

    /// Solve a symmetric positive definite linear system $A x = b$ via exact sparse
    /// simplicial/supernodal Cholesky factorization ($L L^\top$ with AMD fill-reducing
    /// ordering) provided by `faer::sparse`.
    ///
    /// Only the lower triangular part (`row >= col`) of `self` is accessed, so both
    /// full symmetric and lower-triangular sparse representations are accepted.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] for non-square or mismatched RHS,
    /// [`SoError::NonFiniteInput`] if `b` contains non-finite values,
    /// [`SoError::SingularMatrix`] if `self` is not strictly positive definite, or
    /// [`SoError::NumericalInstability`] if sparse symbolic/numeric allocation fails.
    pub fn solve_spd_cholesky(&self, b: &[f64]) -> SoResult<Vec<f64>> {
        let n = self.validate_square_rhs("SparseCsc::solve_spd_cholesky", b)?;

        let llt = self
            .inner
            .sp_cholesky(Side::Lower)
            .map_err(|err| match err {
                SparseLltError::Numeric(_) => SoError::SingularMatrix(
                    "sparse matrix is not symmetric positive definite".to_owned(),
                ),
                SparseLltError::Generic(e) => {
                    SoError::NumericalInstability(format!("sparse Cholesky failed: {e}"))
                }
            })?;

        let mut rhs = Mat::<f64>::from_fn(n, 1, |i, _| b[i]);
        llt.solve_in_place(&mut rhs);

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let val = rhs[(i, 0)];
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "sparse Cholesky produced non-finite solution".to_owned(),
                ));
            }
            out.push(val);
        }
        Ok(out)
    }
}

/// Solve a banded symmetric positive definite system $A x = b$ in $O(n b^2)$ time and
/// $O(n b)$ memory via exact banded Cholesky factorization ($A = L L^\top$).
///
/// Ideal for tridiagonal ($b = 1$) and pentadiagonal ($b = 2$) systems such as the
/// Hodrick–Prescott filter ($I + \lambda D_2^\top D_2$) and cubic smoothing splines.
///
/// # Band Storage Layout
///
/// `lower_bands` has length $b + 1$, where $b$ is the half-bandwidth:
/// - `lower_bands[0]` has length $n$ and stores the main diagonal $A_{j, j}$.
/// - `lower_bands[k]` ($1 \le k \le b$) stores the $k$-th subdiagonal $A_{j + k, j}$
///   at index $j \in [0, n - k)$. Both compact length `n - k` and LAPACK/SciPy-style
///   padded length `n` (ignoring the trailing `k` entries) are accepted.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `lower_bands` or `b` is empty or bandwidth $\ge n$,
/// [`SoError::DimensionMismatch`] if any band length is incompatible with `b.len()`,
/// [`SoError::NonFiniteInput`] if any active entry or RHS element is non-finite, or
/// [`SoError::SingularMatrix`] if `A` is not strictly positive definite.
pub fn solve_banded_spd(lower_bands: &[Vec<f64>], b: &[f64]) -> SoResult<Vec<f64>> {
    if lower_bands.is_empty() {
        return Err(SoError::InvalidInput(
            "solve_banded_spd: lower_bands must contain at least the main diagonal".to_owned(),
        ));
    }
    let n = b.len();
    if n == 0 {
        return Err(SoError::InvalidInput(
            "solve_banded_spd: rhs must be non-empty".to_owned(),
        ));
    }
    let bw = lower_bands.len() - 1;
    if bw >= n {
        return Err(SoError::InvalidInput(format!(
            "solve_banded_spd: half-bandwidth ({bw}) must be strictly less than dimension ({n})"
        )));
    }
    validate_finite_slice("b", b)?;

    let mut l: Vec<Vec<f64>> = Vec::with_capacity(bw + 1);
    for (k, band) in lower_bands.iter().enumerate() {
        let active_len = n - k;
        if band.len() != active_len && band.len() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("solve_banded_spd subdiagonal {k} length"),
                expected: active_len,
                actual: band.len(),
            });
        }
        let active = &band[..active_len];
        validate_finite_slice("lower_bands", active)?;
        l.push(active.to_vec());
    }

    // Banded Cholesky factorization: A = L L^T in O(n * bw^2)
    for j in 0..n {
        let d_max = bw.min(j);
        let mut diag = l[0][j];
        for d in 1..=d_max {
            let v = l[d][j - d];
            diag -= v * v;
        }
        if !diag.is_finite() || diag <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "banded matrix is not symmetric positive definite (non-positive pivot at index {j})"
            )));
        }
        let ljj = diag.sqrt();
        l[0][j] = ljj;

        let k_max = bw.min(n - 1 - j);
        for k in 1..=k_max {
            let mut sum = l[k][j];
            let inner_max = (bw - k).min(j);
            for d in 1..=inner_max {
                sum -= l[k + d][j - d] * l[d][j - d];
            }
            l[k][j] = sum / ljj;
        }
    }

    // Forward substitution: L y = b
    let mut x = b.to_vec();
    for i in 0..n {
        let d_max = bw.min(i);
        let mut rhs = x[i];
        for d in 1..=d_max {
            rhs -= l[d][i - d] * x[i - d];
        }
        x[i] = rhs / l[0][i];
    }

    // Backward substitution: L^T z = y
    for i in (0..n).rev() {
        let k_max = bw.min(n - 1 - i);
        let mut rhs = x[i];
        for k in 1..=k_max {
            rhs -= l[k][i] * x[i + k];
        }
        x[i] = rhs / l[0][i];
    }

    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomp::CholeskySolver;
    use crate::view::col_ref_from_slice;

    fn build_hp_filter_bands(n: usize, lambda: f64) -> Vec<Vec<f64>> {
        // A = I + lambda * D2^T D2 (pentadiagonal SPD for n >= 4, lambda > 0)
        let mut d0 = vec![1.0 + 6.0 * lambda; n];
        d0[0] = 1.0 + lambda;
        d0[n - 1] = 1.0 + lambda;
        d0[1] = 1.0 + 5.0 * lambda;
        d0[n - 2] = 1.0 + 5.0 * lambda;

        let mut d1 = vec![-4.0 * lambda; n - 1];
        d1[0] = -2.0 * lambda;
        d1[n - 2] = -2.0 * lambda;

        let d2 = vec![lambda; n - 2];
        vec![d0, d1, d2]
    }

    #[test]
    fn banded_spd_hp_filter_matches_dense_cholesky_and_preserves_linear_trend() {
        let n = 40;
        let lambda = 1600.0;
        let bands = build_hp_filter_bands(n, lambda);

        // Build identical dense matrix for reference verification.
        let mut dense = Mat::<f64>::zeros(n, n);
        for (k, band) in bands.iter().enumerate() {
            for (j, &val) in band.iter().enumerate() {
                dense[(j + k, j)] = val;
                dense[(j, j + k)] = val;
            }
        }

        let y: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64;
                2.5 + 0.4 * t + (0.3 * t).sin() * 1.2
            })
            .collect();

        let x_banded = solve_banded_spd(&bands, &y).unwrap();
        let chol = CholeskySolver::factor(dense.as_ref()).unwrap();
        let x_dense = chol.solve(col_ref_from_slice(&y)).unwrap();

        for (i, &xb) in x_banded.iter().enumerate() {
            assert!(
                (xb - x_dense[i]).abs() < 1e-11,
                "HP mismatch at {i}: banded={xb} vs dense={}",
                x_dense[i]
            );
        }

        // Exact linear trend y_t = a + c*t is a fixed point of HP filter (D2 y = 0).
        let linear: Vec<f64> = (0..n).map(|i| 3.0 - 0.75 * (i as f64)).collect();
        let trend = solve_banded_spd(&bands, &linear).unwrap();
        for (i, (&t, &orig)) in trend.iter().zip(linear.iter()).enumerate() {
            assert!((t - orig).abs() < 1e-10, "linear trend drift at {i}");
        }

        // Also verify LAPACK/SciPy padded band length n works identically.
        let mut padded = bands.clone();
        padded[1].push(999.0);
        padded[2].extend_from_slice(&[999.0, 999.0]);
        let x_padded = solve_banded_spd(&padded, &y).unwrap();
        for (&a, &b) in x_banded.iter().zip(x_padded.iter()) {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn sparse_csc_cg_and_cholesky_match_dense_solve() {
        // 25x25 symmetric diagonally dominant sparse SPD matrix with duplicate triplet summing.
        let n = 25;
        let mut triplets = Vec::new();
        for i in 0..n {
            // Split diagonal across two duplicate triplets to verify deterministic summing.
            triplets.push((i, i, 3.0));
            triplets.push((i, i, 2.5));
            if i + 1 < n {
                triplets.push((i, i + 1, -1.0));
                triplets.push((i + 1, i, -1.0));
            }
            if i + 4 < n {
                triplets.push((i, i + 4, -0.35));
                triplets.push((i + 4, i, -0.35));
            }
        }

        let sp = SparseCsc::from_triplets(n, n, &triplets).unwrap();
        assert!((sp.get(0, 0) - 5.5).abs() < 1e-14);

        let b: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 13) as f64 - 5.0).collect();

        let x_cg = sp.solve_spd_cg(&b, 1e-12, 500).unwrap();
        let x_chol = sp.solve_spd_cholesky(&b).unwrap();

        let dense = sp.to_dense();
        let dense_chol = CholeskySolver::factor(dense.as_ref()).unwrap();
        let x_dense = dense_chol.solve(col_ref_from_slice(&b)).unwrap();

        for i in 0..n {
            assert!((x_cg[i] - x_dense[i]).abs() < 1e-10);
            assert!((x_chol[i] - x_dense[i]).abs() < 1e-12);
        }

        // Verify spmv residual ||A x - b||_2 < 1e-11
        let ax = sp.spmv(&x_chol).unwrap();
        let res_sq: f64 = ax
            .iter()
            .zip(b.iter())
            .map(|(&a, &bi)| (a - bi).powi(2))
            .sum();
        assert!(res_sq.sqrt() < 1e-11);
    }
}
