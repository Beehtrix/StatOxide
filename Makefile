.PHONY: sync build build-dev fmt lint deny policy check test-rust test-py test oracle bench clean-target

export CARGO_BUILD_JOBS ?= 4
UV := uv run --project py-statoxide --no-sync

sync:
	cd py-statoxide && uv sync --extra dev

build:
	rm -f py-statoxide/statoxide/_core*.so py-statoxide/statoxide/_core*.pyd
	cd py-statoxide && uv run --no-sync maturin develop --release

build-dev:
	rm -f py-statoxide/statoxide/_core*.so py-statoxide/statoxide/_core*.pyd
	cd py-statoxide && uv run --no-sync maturin develop

fmt:
	cargo fmt --all -- --check

lint:
	cargo clippy --workspace --lib --no-deps -- -D warnings
	$(UV) ruff check --config py-statoxide/pyproject.toml py-statoxide/statoxide/ py-statoxide/tests/ tools/

deny:
	[ -f Cargo.lock ] || cargo generate-lockfile -q
	cargo update --dry-run -q
	cargo deny fetch db index
	cargo deny check advisories bans sources licenses

policy:
	python3 tools/check_policy.py

check: fmt lint deny policy
	cargo check --workspace

test-rust:
	cargo test --workspace --exclude so-py

test-py:
	cd py-statoxide && uv run --no-sync pytest tests/ --ignore=tests/oracles -m "not oracle" -q

test: test-rust test-py

oracle:
	cd py-statoxide && uv run --no-sync pytest tests/ -m oracle -q

bench:
	cargo bench --workspace --exclude so-py

clean-target:
	cargo clean
