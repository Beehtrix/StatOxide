//! Live end-to-end R dogfood integration tests for `so-r2`.
//!
//! Each dogfood test:
//! 1. Executes an unmodified pure-R statistical estimator + runnable example
//!    via live `Rscript --vanilla` (`so_r2::trace_r_sources`).
//! 2. Compiles the R estimator through Stages 2–5 (`so_r2::compile_r_to_rust`),
//!    including automatic `so-autodiff` gradient lowering for `optim(..., gr = NULL)`.
//! 3. Compiles the dynamically generated Rust module AND its auto-generated
//!    golden oracle parity tests using `rustc --edition 2024 --test -D warnings`
//!    linked against the workspace's compiled StatOxide kernel crates.
//! 4. Executes the compiled Rust test binary and verifies exact numerical parity
//!    against live R golden outputs!

#![allow(
    unused_crate_dependencies,
    clippy::expect_used,
    clippy::panic,
    reason = "integration test harness exercises generated artifacts against workspace kernel crates"
)]

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use so_r2::{AutodiffMode, CodegenConfig, TracerConfig, compile_r_to_rust, trace_r_sources};

static HARNESS_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Reference every kernel dev-dependency + `serde` so Cargo is guaranteed to build
/// their `.rlib`s into `target/debug/deps` and record exact paths in our `.d` file.
#[inline(never)]
fn ensure_kernel_crates_linked() {
    let _ = std::any::type_name::<so_core::SoError>();
    let _ = std::any::type_name::<so_linalg::Mat<f64>>();
    let _ = std::any::type_name::<so_special::NeumaierSum>();
    let _ = std::any::type_name::<so_dist::StudentT>();
    let _ = std::any::type_name::<so_autodiff::GraphBuilder>();
    let _ = std::any::type_name::<so_optim::LbfgsConfig>();
    let _ = std::any::type_name::<serde::de::value::Error>();
}

/// Locate exact `.rlib` paths and all `dependency` search directories across both
/// classic (`target/<profile>/deps`) and per-unit (`target/<profile>/build/<pkg>/<hash>/out`)
/// Cargo layouts.
fn discover_kernel_rlibs() -> (Vec<PathBuf>, HashMap<String, PathBuf>) {
    ensure_kernel_crates_linked();
    let exe = std::env::current_exe().expect("current test executable path");

    // Walk upward to find the `<target>/<profile>` directory (parent of `deps` or `build`).
    let mut profile_dir = exe.parent().expect("exe parent").to_path_buf();
    for anc in exe.ancestors() {
        let name = anc.file_name().and_then(|s| s.to_str());
        if matches!(name, Some("deps" | "build"))
            && let Some(p) = anc.parent()
        {
            profile_dir = p.to_path_buf();
            break;
        }
    }

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    let deps_dir = profile_dir.join("deps");
    if deps_dir.is_dir() {
        search_dirs.push(deps_dir);
    }
    let build_dir = profile_dir.join("build");
    if build_dir.is_dir()
        && let Ok(pkgs) = fs::read_dir(&build_dir)
    {
        for pkg in pkgs.flatten() {
            let pkg_path = pkg.path();
            if !pkg_path.is_dir() {
                continue;
            }
            if let Ok(hashes) = fs::read_dir(&pkg_path) {
                for h in hashes.flatten() {
                    let out_dir = h.path().join("out");
                    if out_dir.is_dir() {
                        search_dirs.push(out_dir);
                    }
                }
            }
        }
    }

    let needed = [
        "so_core",
        "so_linalg",
        "so_special",
        "so_dist",
        "so_autodiff",
        "so_optim",
        "serde",
    ];
    let mut candidates: HashMap<String, Vec<(std::time::SystemTime, PathBuf)>> = HashMap::new();

    for dir in &search_dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("rlib") {
                continue;
            }
            if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                for &krate in &needed {
                    let prefix = format!("lib{krate}-");
                    if fname.starts_with(&prefix) {
                        let mtime = entry
                            .metadata()
                            .and_then(|m| m.modified())
                            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                        candidates
                            .entry(krate.to_owned())
                            .or_default()
                            .push((mtime, p.clone()));
                    }
                }
            }
        }
    }

    let mut found: HashMap<String, PathBuf> = HashMap::new();
    for (krate, mut list) in candidates {
        list.sort_by_key(|(t, _)| *t);
        if let Some((_, newest)) = list.pop() {
            found.insert(krate, newest);
        }
    }

    for &krate in &needed {
        assert!(
            found.contains_key(krate),
            "could not locate compiled rlib for `{krate}` under {}",
            profile_dir.display()
        );
    }

    (search_dirs, found)
}

/// Compile `combined_rs` via `rustc --edition 2024 --test -D warnings` and execute it,
/// asserting zero compiler warnings and all tests passing!
fn compile_and_run_generated_rust(test_id: &str, combined_rs: &str) {
    let (search_dirs, rlibs) = discover_kernel_rlibs();
    let seq = HARNESS_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work_dir =
        std::env::temp_dir().join(format!("so_r2_e2e_{test_id}_{}_{seq}", std::process::id()));
    fs::create_dir_all(&work_dir).expect("create e2e temp dir");

    let src_path = work_dir.join(format!("{test_id}.rs"));
    let bin_path = work_dir.join(format!("{test_id}_test_bin"));
    fs::write(&src_path, combined_rs).expect("write generated rust");

    let mut cmd = Command::new("rustc");
    cmd.arg("--edition")
        .arg("2024")
        .arg("--test")
        .arg("-D")
        .arg("warnings");

    for dir in &search_dirs {
        cmd.arg("-L").arg(format!("dependency={}", dir.display()));
    }

    for (krate, path) in &rlibs {
        cmd.arg("--extern")
            .arg(format!("{krate}={}", path.display()));
    }

    cmd.arg(&src_path).arg("-o").arg(&bin_path);

    let compile_out = cmd.output().expect("spawn rustc");
    if !compile_out.status.success() {
        let stderr = String::from_utf8_lossy(&compile_out.stderr);
        let _ = fs::remove_dir_all(&work_dir);
        panic!(
            "generated Rust for `{test_id}` failed `rustc --test -D warnings`!\n--- STDERR ---\n{stderr}\n--- GENERATED CODE ---\n{combined_rs}"
        );
    }

    let run_out = Command::new(&bin_path)
        .arg("--nocapture")
        .output()
        .expect("execute generated test binary");
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    let stderr = String::from_utf8_lossy(&run_out.stderr);
    let _ = fs::remove_dir_all(&work_dir);

    assert!(
        run_out.status.success(),
        "generated oracle parity tests failed for `{test_id}`!\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}\n--- GENERATED CODE ---\n{combined_rs}"
    );
}

#[test]
fn dogfood_live_r_ridge_regression_exact_parity_under_1e10() {
    let estimator_r = r#"
# Ridge regression estimator with classical standard errors, Student-t p-values, and R-squared.
ridge_fit <- function(X, y, lambda) {
  n <- nrow(X)
  p <- ncol(X)
  xtx <- crossprod(X)
  xty <- crossprod(X, y)
  A <- xtx + lambda * diag(p)
  beta <- solve(A, xty)
  fitted <- as.vector(X %*% beta)
  resid <- y - fitted
  rss <- sum(resid^2)
  tss <- sum((y - mean(y))^2)
  df <- n - p
  s2 <- rss / df
  A_inv <- solve(A)
  cov_mat <- s2 * (A_inv %*% xtx %*% A_inv)
  se <- sqrt(diag(cov_mat))
  t_stat <- beta / se
  pvals <- 2 * pt(-abs(t_stat), df = df)
  r2 <- 1 - rss / tss
  list(
    coef = beta,
    resid_var = s2,
    se = se,
    p_values = pvals,
    r_squared = r2
  )
}
"#;

    let example_r = r#"
set.seed(2026)
n <- 30L
x1 <- seq(-1.5, 1.5, length.out = n)
x2 <- sin(seq(0.1, 3.0, length.out = n))
x3 <- cos(seq(0.2, 2.5, length.out = n))
X <- cbind(1.0, x1, x2, x3)
y <- 2.5 + 1.8 * x1 - 0.9 * x2 + 0.6 * x3 + rnorm(n, 0, 0.15)
res <- ridge_fit(X, y, 0.5)
"#;

    let trace = trace_r_sources(
        estimator_r,
        "ridge_fit.R",
        example_r,
        "ridge_example.R",
        &TracerConfig::default(),
    )
    .expect("live R trace of ridge_fit must succeed");

    assert_eq!(trace.calls.len(), 1);
    assert_eq!(trace.calls[0].function, "ridge_fit");

    // Verify TraceArtifact JSON round-trip.
    let json = trace.to_json_pretty().expect("serialize trace");
    let roundtrip = so_r2::TraceArtifact::from_json_str(&json).expect("deserialize trace");
    assert_eq!(roundtrip.calls.len(), 1);

    let cfg = CodegenConfig {
        module_name: "ridge_fit".to_owned(),
        rtol: 1e-10,
        atol: 1e-12,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(estimator_r, "ridge_fit.R", &roundtrip, &cfg)
        .expect("compile ridge_fit.R to Rust");

    assert!(artifact.diagnostics.is_empty());
    assert!(artifact.rust_source.contains("#![forbid(unsafe_code)]"));
    assert!(artifact.rust_source.contains("pub struct RidgeFitResult"));
    assert!(artifact.rust_source.contains("so_linalg::gram_xtx"));
    assert!(artifact.rust_source.contains("so_linalg::LuSolver::factor"));
    assert!(artifact.rust_source.contains("so_dist::StudentT::new"));
    assert!(!artifact.rust_source.contains(".unwrap("));
    assert!(!artifact.rust_source.contains(".expect("));
    assert!(!artifact.rust_source.contains("panic!("));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("dogfood_ridge_fit", &combined);
}

#[test]
fn dogfood_live_r_logistic_mle_optim_autodiff_graph_builder_parity() {
    let estimator_r = r#"
# Binary logistic regression MLE via unannotated optim(..., gr = NULL).
logistic_mle <- function(X, y) {
  p <- ncol(X)
  init_beta <- rep(0.0, p)
  nll <- function(beta) {
    eta <- as.vector(X %*% beta)
    sum(log(1 + exp(eta)) - y * eta)
  }
  fit <- optim(par = init_beta, fn = nll, method = "BFGS", control = list(reltol = 1e-13))
  list(
    coef = fit$par,
    neg_loglik = fit$value,
    converged = fit$convergence == 0L
  )
}
"#;

    let example_r = r#"
set.seed(42)
n <- 60L
x1 <- seq(-2.0, 2.0, length.out = n)
x2 <- sin(seq(0.0, 6.0, length.out = n))
X <- cbind(1.0, x1, x2)
prob <- plogis(-0.3 + 1.4 * x1 - 0.8 * x2)
y <- as.numeric(runif(n) < prob)
fit <- logistic_mle(X, y)
"#;

    let trace = trace_r_sources(
        estimator_r,
        "logistic_mle.R",
        example_r,
        "logistic_example.R",
        &TracerConfig::default(),
    )
    .expect("live R trace of logistic_mle must succeed");

    assert_eq!(trace.calls.len(), 1);
    assert_eq!(trace.calls[0].function, "logistic_mle");

    let cfg = CodegenConfig {
        module_name: "logistic_mle".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        rtol: 1e-5,
        atol: 1e-6,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(estimator_r, "logistic_mle.R", &trace, &cfg)
        .expect("compile logistic_mle.R with automatic so-autodiff GraphBuilder");

    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(artifact.diagnostics.is_empty());
    assert!(artifact.rust_source.contains("so_autodiff::GraphBuilder"));
    assert!(artifact.rust_source.contains("__gb.softplus"));
    assert!(artifact.rust_source.contains("so_optim::minimize_lbfgs_b"));
    assert!(!artifact.rust_source.contains("FiniteDiffObjective"));
    assert!(!artifact.rust_source.contains(".unwrap("));
    assert!(!artifact.rust_source.contains(".expect("));
    assert!(!artifact.rust_source.contains("panic!("));

    // Add an extra tightened < 1e-7 log-likelihood parity check inside the test binary!
    let expected_nll = match &trace.calls[0].result {
        so_r2::TracedValue::ListStruct { fields } => match fields.get("neg_loglik") {
            Some(so_r2::TracedValue::ScalarF64 { value }) => value.0,
            other => panic!("unexpected neg_loglik traced value: {other:?}"),
        },
        other => panic!("unexpected logistic_mle result: {other:?}"),
    };
    let (x_nrow, x_ncol, x_vals) = match trace.calls[0].args.get("X") {
        Some(so_r2::TracedValue::MatF64 { nrow, ncol, data }) => (
            *nrow,
            *ncol,
            data.iter()
                .map(|v| so_r2::format_f64_lit(v.0))
                .collect::<Vec<_>>()
                .join(", "),
        ),
        other => panic!("unexpected X arg: {other:?}"),
    };
    let y_vals = match trace.calls[0].args.get("y") {
        Some(so_r2::TracedValue::VecF64 { values, .. }) => values
            .iter()
            .map(|v| so_r2::format_f64_lit(v.0))
            .collect::<Vec<_>>()
            .join(", "),
        other => panic!("unexpected y arg: {other:?}"),
    };
    let tight_nll_test = format!(
        r#"
#[cfg(test)]
mod tight_nll_parity {{
    use super::*;

    #[test]
    fn logistic_nll_matches_live_r_within_1e7() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {x_nrow}, {x_ncol})?;
        let y = vec![{y_vals}];
        let got = logistic_mle(x, &y)?;
        assert!(got.converged);
        let diff = (got.neg_loglik - {}).abs();
        assert!(diff < 1e-7, "neg_loglik diff={{diff:.3e}} >= 1e-7");
        Ok(())
    }}
}}
"#,
        so_r2::format_f64_lit(expected_nll)
    );

    let combined = format!(
        "{}\n{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source, tight_nll_test
    );
    compile_and_run_generated_rust("dogfood_logistic_mle", &combined);
}

#[test]
fn dogfood_live_r_huber_mle_piecewise_smooth_forward_dual_parity() {
    let estimator_r = r#"
# Piecewise-smooth Huber M-estimator via optim(..., gr = NULL) -> ForwardDual AD!
huber_fit <- function(X, y, delta) {
  p <- ncol(X)
  init_beta <- rep(0.0, p)
  loss_fn <- function(beta) {
    r <- y - as.vector(X %*% beta)
    ar <- abs(r)
    terms <- ifelse(ar <= delta, 0.5 * r^2, delta * (ar - 0.5 * delta))
    sum(terms)
  }
  fit <- optim(par = init_beta, fn = loss_fn, method = "BFGS")
  list(
    coef = fit$par,
    objective = fit$value,
    converged = fit$convergence == 0L
  )
}
"#;

    let example_r = r#"
set.seed(7)
n <- 35L
x1 <- seq(-2.0, 2.0, length.out = n)
X <- cbind(1.0, x1)
y <- 1.2 + 2.5 * x1 + rnorm(n, 0, 0.2)
y[5] <- y[5] + 8.0
y[20] <- y[20] - 9.0
res <- huber_fit(X, y, 1.345)
"#;

    let trace = trace_r_sources(
        estimator_r,
        "huber_fit.R",
        example_r,
        "huber_example.R",
        &TracerConfig::default(),
    )
    .expect("live R trace of huber_fit must succeed");

    let cfg = CodegenConfig {
        module_name: "huber_fit".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        rtol: 1e-5,
        atol: 1e-6,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(estimator_r, "huber_fit.R", &trace, &cfg)
        .expect("compile huber_fit.R with automatic ForwardDual AD");

    // `ifelse` on active residual automatically selects ForwardDual (exact piecewise gradient)!
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ForwardDual));
    assert!(artifact.rust_source.contains("so_autodiff::Dual"));
    assert!(artifact.rust_source.contains("so_optim::minimize_lbfgs_b"));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("dogfood_huber_fit", &combined);
}

#[test]
fn cli_binary_smoke_trace_translate_absorb_and_verify() {
    let bin = env!("CARGO_BIN_EXE_so-r2");
    let seq = HARNESS_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work_dir =
        std::env::temp_dir().join(format!("so_r2_cli_smoke_{}_{seq}", std::process::id()));
    fs::create_dir_all(&work_dir).expect("create cli temp dir");

    let est_path = work_dir.join("ols_simple.R");
    let ex_path = work_dir.join("example.R");
    let trace_path = work_dir.join("trace.json");
    let out_rs = work_dir.join("ols_simple.rs");
    let test_rs = work_dir.join("ols_simple_test.rs");

    fs::write(
        &est_path,
        "ols_simple <- function(X, y) {\n  beta <- qr.solve(X, y)\n  list(coef = beta, rss = sum((y - as.vector(X %*% beta))^2))\n}\n",
    )
    .expect("write estimator");
    fs::write(
        &ex_path,
        "X <- cbind(1, c(1, 2, 3, 4, 5))\ny <- c(2.1, 3.9, 6.2, 7.8, 10.1)\nols_simple(X, y)\n",
    )
    .expect("write example");

    // 1. trace
    let st = Command::new(bin)
        .args([
            "trace",
            est_path.to_str().expect("utf8"),
            "--example",
            ex_path.to_str().expect("utf8"),
            "-o",
            trace_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run so-r2 trace");
    assert!(
        st.status.success(),
        "so-r2 trace failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(trace_path.is_file());

    // 2. translate (offline from trace.json)
    let st = Command::new(bin)
        .args([
            "translate",
            est_path.to_str().expect("utf8"),
            "--trace",
            trace_path.to_str().expect("utf8"),
            "-o",
            out_rs.to_str().expect("utf8"),
            "--test-out",
            test_rs.to_str().expect("utf8"),
        ])
        .output()
        .expect("run so-r2 translate");
    assert!(
        st.status.success(),
        "so-r2 translate failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(out_rs.is_file());
    assert!(test_rs.is_file());

    // 3. absorb --dry-run
    let st = Command::new(bin)
        .args([
            "absorb",
            est_path.to_str().expect("utf8"),
            "--example",
            ex_path.to_str().expect("utf8"),
            "--into",
            work_dir.join("absorbed.rs").to_str().expect("utf8"),
            "--dry-run",
        ])
        .output()
        .expect("run so-r2 absorb --dry-run");
    assert!(
        st.status.success(),
        "so-r2 absorb failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    // 4. verify
    let st = Command::new(bin)
        .args([
            "verify",
            est_path.to_str().expect("utf8"),
            "--trace",
            trace_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run so-r2 verify");
    assert!(
        st.status.success(),
        "so-r2 verify failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let verify_stdout = String::from_utf8_lossy(&st.stdout);
    assert!(verify_stdout.contains("so-r2 verify PASS"));

    let _ = fs::remove_dir_all(&work_dir);
}
