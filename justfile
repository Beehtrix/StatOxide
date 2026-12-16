# StatOxide workspace task runner (cross-platform: Linux, macOS, Windows).
# Install `just` via `cargo install just` or your system package manager.

set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

export CARGO_BUILD_JOBS := env_var_or_default("CARGO_BUILD_JOBS", "4")
export RAYON_NUM_THREADS := env_var_or_default("RAYON_NUM_THREADS", "4")

python := if os_family() == "windows" { "python" } else { "python3" }
uv_py := "uv run --project py-statoxide --no-sync"

# Show all available recipes
default:
    @just --list

# Sync Python development environment (`maturin`, `pytest`, `ruff`)
sync:
    uv --directory py-statoxide sync --extra dev

# Build the `--release` `so-py` Python extension into the local `uv` venv
build:
    {{python}} -c "import glob, os; [os.remove(p) for pat in ('py-statoxide/statoxide/_core*.so', 'py-statoxide/statoxide/_core*.pyd') for p in glob.glob(pat)]"
    uv --directory py-statoxide run --no-sync maturin develop --release

# Build the debug `so-py` Python extension into the local `uv` venv
build-dev:
    {{python}} -c "import glob, os; [os.remove(p) for pat in ('py-statoxide/statoxide/_core*.so', 'py-statoxide/statoxide/_core*.pyd') for p in glob.glob(pat)]"
    uv --directory py-statoxide run --no-sync maturin develop

# Verify Rust formatting across the entire workspace
fmt:
    cargo fmt --all -- --check

# Run strict Rust Clippy (`-D warnings`) and Python `ruff` checks (incl. `tools/`)
lint:
    cargo clippy --workspace --lib --no-deps -- -D warnings
    {{uv_py}} ruff check --config py-statoxide/pyproject.toml py-statoxide/statoxide/ py-statoxide/tests/ tools/

# Audit third-party licenses, RustSec advisories, banned crates, and sources
deny:
    {{python}} -c "import pathlib, subprocess; pathlib.Path('Cargo.lock').exists() or subprocess.check_call(['cargo', 'generate-lockfile', '-q'])"
    cargo update --dry-run -q
    cargo deny fetch db index
    cargo deny check advisories bans sources licenses

# Enforce 3-tier DAG, unsafe allowlist, lint ratchet, diff-guard, and OSS hygiene
policy:
    {{python}} tools/check_policy.py

# Verify rustdoc builds with zero warnings and zero broken intra-doc links
doc-check:
    {{python}} -c "import os, subprocess; env = {**os.environ, 'RUSTDOCFLAGS': '-D warnings'}; subprocess.check_call(['cargo', 'doc', '--workspace', '--exclude', 'so-py', '--no-deps'], env=env)"

# Run all static checks (`fmt`, `lint`, `deny`, `policy`, and `cargo check --workspace`)
check: fmt lint deny policy
    cargo check --workspace

# Run all Rust unit and integration tests (excluding the PyO3 cdylib `so-py`)
test-rust:
    cargo test --workspace --exclude so-py

# Run tests for a single workspace crate (e.g., `just test-crate so-infer`)
test-crate crate:
    cargo test -p {{crate}}

# Run Python unit, Arrow PyCapsule, and surface parity tests (non-oracle)
test-py:
    uv --directory py-statoxide run --no-sync pytest tests/ --ignore=tests/oracles -m "not oracle" -q

# Run Rust workspace tests followed by Python non-oracle tests
test: test-rust test-py

# Run live external Python/R ecosystem oracle parity tests (`pytest -m oracle`)
oracle:
    uv --directory py-statoxide run --no-sync pytest tests/ -m oracle -q

# Run Rust Criterion benchmarks across the workspace (excluding `so-py`)
bench:
    cargo bench --workspace --exclude so-py

# Build and verify the static documentation site in git-ignored `target/docs-site/`
docs-site:
    {{python}} tools/build_docs_site.py --verify

# Remove Cargo build artifacts in `target/`
clean-target:
    cargo clean
