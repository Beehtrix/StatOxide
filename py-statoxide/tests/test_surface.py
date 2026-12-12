"""Three-place Python surface synchronization & smoke tests for `statoxide`."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import statoxide as so

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_ROOT = REPO_ROOT / "py-statoxide"
SO_PY_SRC = REPO_ROOT / "crates" / "so-py" / "src"


def _registered_pyclasses() -> set[str]:
    source = "\n".join(path.read_text(encoding="utf-8") for path in sorted(SO_PY_SRC.rglob("*.rs")))
    rust_types = set(re.findall(r"m\.add_class::<(\w+)>\(\)\?;", source))
    public_by_rust = {
        rust_type: public_name
        for public_name, rust_type in re.findall(
            r'#\[pyclass\(name = "([^"]+)"[^\]]*\)\]\s*'
            r"(?:#\[[^\]]+\]\s*)*(?:pub(?:\([^)]+\))?\s+)?struct\s+(\w+)",
            source,
        )
    }
    assert rust_types <= public_by_rust.keys(), (
        f"unmapped PyClass registrations: {rust_types - public_by_rust.keys()}"
    )
    return {public_by_rust[rust_type] for rust_type in rust_types}


def _registered_pyfunctions() -> set[str]:
    source = (SO_PY_SRC / "lib.rs").read_text(encoding="utf-8")
    return {
        name
        for name in re.findall(
            r"m\.add_function\(wrap_pyfunction!\((?:\w+::)*(\w+),\s*m\)\?\)\?;", source
        )
        if not name.startswith("_")
    }


def _registered_exceptions() -> set[str]:
    source = (SO_PY_SRC / "lib.rs").read_text(encoding="utf-8")
    return {
        name
        for name in re.findall(r'm\.add\("(\w+)",\s*py\.get_type::<\w+>\(\)\)\?;', source)
        if not name.startswith("_")
    }


def _direct_core_imports() -> tuple[set[str], bool]:
    tree = ast.parse((PY_ROOT / "statoxide" / "__init__.py").read_text(encoding="utf-8"))
    public_names: set[str] = set()
    has_version_dunder = False
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == "_core":
            for alias in node.names:
                bound = alias.asname or alias.name
                if bound == "__version__":
                    has_version_dunder = True
                elif not bound.startswith("_"):
                    public_names.add(bound)
    return public_names, has_version_dunder


def _pyi_surface() -> tuple[set[str], list[str], bool]:
    tree = ast.parse((PY_ROOT / "statoxide" / "__init__.pyi").read_text(encoding="utf-8"))
    declared: set[str] = set()
    all_list: list[str] | None = None
    has_version_dunder = False
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                declared.add(node.name)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__version__"
        ):
            has_version_dunder = True
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__all__"
        ):
            val = ast.literal_eval(node.value)
            assert isinstance(val, list) and all(isinstance(x, str) for x in val)
            all_list = val
    assert all_list is not None, "statoxide/__init__.pyi must define __all__"
    return declared, all_list, has_version_dunder


def test_three_place_surface_sync() -> None:
    """Verify exact 3-place sync across `so-py/src/lib.rs`, `__init__.py`, and `__init__.pyi`."""
    import statoxide._core as core_module

    rust_registered = _registered_pyclasses() | _registered_pyfunctions() | _registered_exceptions()
    runtime_core = {name for name in dir(core_module) if not name.startswith("_")}
    init_imported, init_has_ver = _direct_core_imports()
    init_all_list = list(so.__all__)
    init_all = set(init_all_list)
    pyi_declared, pyi_all_list, pyi_has_ver = _pyi_surface()
    pyi_all = set(pyi_all_list)

    assert init_has_ver, "statoxide/__init__.py must re-export __version__ from ._core"
    assert pyi_has_ver, "statoxide/__init__.pyi must annotate __version__: str"
    assert runtime_core == rust_registered
    assert init_imported == runtime_core
    assert len(init_all_list) == len(init_all), "duplicate entries in statoxide.__all__"
    assert init_all == init_imported
    assert pyi_declared == init_all
    assert len(pyi_all_list) == len(pyi_all), "duplicate entries in __init__.pyi __all__"
    assert pyi_all == init_all
    assert init_all == {"StatOxideError", "version"}


def test_version_and_exception_runtime_contract() -> None:
    import statoxide._core as core_module

    cargo_ver = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"][
        "package"
    ]["version"]
    pyproject_ver = tomllib.loads((PY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["version"]
    cargo_pep440 = re.sub(
        r"-(alpha|beta|rc)\.(\d+)$",
        lambda m: {"alpha": "a", "beta": "b", "rc": "rc"}[m.group(1)] + m.group(2),
        cargo_ver,
    )

    assert so.__version__ == core_module.__version__ == cargo_ver
    assert so.version() == cargo_ver
    assert cargo_pep440 == pyproject_ver
    assert issubclass(so.StatOxideError, RuntimeError)
