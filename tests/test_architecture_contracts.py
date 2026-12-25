"""Workspace architecture, purity, zero-Protocol, zero-monkeypatch, verl-loader, and offline isolation contracts.

Modeled after career's `test_import_rules.py`/`test_patch_ratchet.py` and auto-factory's
`test_architecture_contracts.py`: every structural rule parses the live AST or `grimp` graph
directly and includes planted positive-control cases proving the rule catches violations.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import socket
from collections.abc import Iterator
from pathlib import Path

import grimp
import pytest
from pytest_socket import SocketBlockedError, SocketConnectBlockedError

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "packages"
TESTS_DIR = REPO_ROOT / "tests"

_WORKSPACE_PACKAGES = (
    "pageground_core",
    "pageground_bench",
    "pageground_env",
    "pageground_serve",
)
_PACKAGE_SRC_ROOTS: tuple[tuple[str, Path], ...] = (
    ("pageground_core", PACKAGES_DIR / "pageground-core" / "src" / "pageground_core"),
    ("pageground_bench", PACKAGES_DIR / "pageground-bench" / "src" / "pageground_bench"),
    ("pageground_env", PACKAGES_DIR / "pageground-env" / "src" / "pageground_env"),
    ("pageground_serve", PACKAGES_DIR / "pageground-serve" / "src" / "pageground_serve"),
)
_PURE_CORE_FILES = frozenset(
    {
        "provenance.py",
        "reliability.py",
        "pairwise.py",
        "abstention.py",
        "retrieval.py",
    }
)
_PURE_CORE_FORBIDDEN_IMPORTS = frozenset(
    {
        "httpx",
        "requests",
        "aiohttp",
        "urllib.request",
        "fastapi",
        "starlette",
        "uvicorn",
        "typer",
        "inspect_ai",
        "huggingface_hub",
        "pymupdf",
        "pypdf",
        "bs4",
        "lancedb",
        "pyarrow",
    }
)
_PURE_CORE_FORBIDDEN_ATTRS = frozenset(
    {"read_text", "write_text", "read_bytes", "write_bytes", "mkdir", "unlink", "rmdir"}
)
_PURE_CORE_FORBIDDEN_CALLS = frozenset({"open"})
_ALLOWED_OPTIONAL_DYNAMIC_IMPORTS = frozenset({"lancedb", "lancedb.query", "syntok.segmenter"})
_PATCH_RECEIVERS = frozenset({"monkeypatch", "mp"})


def _iter_package_trees() -> Iterator[tuple[str, ast.AST]]:
    for pkg_name, root in _PACKAGE_SRC_ROOTS:
        for path in sorted(root.rglob("*.py")):
            rel = f"{pkg_name}/{path.relative_to(root).as_posix()}"
            yield rel, ast.parse(path.read_text(encoding="utf-8"))


def _private_imports(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("pageground_"):
            found.extend(alias.name for alias in node.names if alias.name.startswith("_"))
    return found


def _banned_constructs(tree: ast.AST) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level > 0:
                hits.append(f"relative:{node.module or '.'}")
            if node.module == "typing":
                hits.extend(f"typing.{a.name}" for a in node.names if a.name == "Protocol")
            if node.module == "urllib.request":
                hits.append("urllib.request")
        elif isinstance(node, ast.Import):
            hits.extend("urllib.request" for a in node.names if a.name == "urllib.request")
        elif isinstance(node, ast.Call):
            hits.extend(_dynamic_import_violation(node))
    return hits


def _dynamic_import_violation(node: ast.Call) -> list[str]:
    if isinstance(node.func, ast.Name) and node.func.id == "__import__":
        return ["__import__"]
    if isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
        if (
            node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value in _ALLOWED_OPTIONAL_DYNAMIC_IMPORTS
        ):
            return []
        return ["importlib.import_module"]
    return []


def _forbidden_import_hits(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [
            f"import:{alias.name}"
            for alias in node.names
            if alias.name in _PURE_CORE_FORBIDDEN_IMPORTS or alias.name.split(".")[0] in _PURE_CORE_FORBIDDEN_IMPORTS
        ]
    if isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        if mod in _PURE_CORE_FORBIDDEN_IMPORTS or mod.split(".")[0] in _PURE_CORE_FORBIDDEN_IMPORTS:
            return [f"from:{mod}"]
    return []


def _forbidden_io_hits(node: ast.AST) -> list[str]:
    if not isinstance(node, ast.Call):
        return []
    if isinstance(node.func, ast.Name) and node.func.id in _PURE_CORE_FORBIDDEN_CALLS:
        return [f"call:{node.func.id}"]
    if isinstance(node.func, ast.Attribute) and node.func.attr in _PURE_CORE_FORBIDDEN_ATTRS:
        return [f"io:{node.func.attr}"]
    return []


def _pure_core_violations(tree: ast.AST) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        hits.extend(_forbidden_import_hits(node))
        hits.extend(_forbidden_io_hits(node))
    return hits


def _find_cycle(adj: dict[str, set[str]]) -> list[str]:
    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node: str) -> list[str]:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(adj.get(node, ())):
            st = state.get(nxt, 0)
            if st == 1:
                return [*stack[stack.index(nxt) :], nxt]
            if st == 0 and (found := dfs(nxt)):
                return found
        stack.pop()
        state[node] = 2
        return []

    for node in sorted(adj):
        if state.get(node, 0) == 0 and (found := dfs(node)):
            return found
    return []


def _decorator_name(dec: ast.expr) -> str:
    if isinstance(dec, ast.Name):
        return dec.id
    if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name):
        return dec.func.id
    return ""


def _local_dataclass_defs(tree: ast.AST) -> list[str]:
    return [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and any(_decorator_name(dec) == "dataclass" for dec in node.decorator_list)
    ]


def _test_mock_or_patch_calls(tree: ast.AST) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits.extend(f"import:{a.name}" for a in node.names if a.name.startswith("unittest.mock"))
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("unittest.mock"):
            hits.append(f"from:{node.module}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setattr"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in _PATCH_RECEIVERS
        ):
            hits.append(f"{node.func.value.id}.setattr:{node.lineno}")
    return hits


def test_workspace_layer_boundaries_and_acyclicity_via_grimp() -> None:
    """Enforce `pageground_core` as a leaf, strict sibling independence, and zero import cycles."""
    graph = grimp.build_graph(*_WORKSPACE_PACKAGES, cache_dir=None)
    modules = set(graph.modules)
    by_pkg = {pkg: {m for m in modules if m == pkg or m.startswith(f"{pkg}.")} for pkg in _WORKSPACE_PACKAGES}

    # 1. `pageground_core` never imports bench, env, or serve (directly or transitively).
    non_core = by_pkg["pageground_bench"] | by_pkg["pageground_env"] | by_pkg["pageground_serve"]
    core_leaks = [
        (mod, bad)
        for mod in sorted(by_pkg["pageground_core"])
        for bad in sorted(graph.find_upstream_modules(mod) & non_core)
    ]
    assert core_leaks == [], f"pageground_core must remain a strict leaf package: {core_leaks}"

    # 2. Sibling packages (`bench`, `env`, `serve`) stay completely decoupled.
    siblings = ("pageground_bench", "pageground_env", "pageground_serve")
    sibling_leaks: list[tuple[str, str]] = []
    for pkg in siblings:
        others = set().union(*(by_pkg[o] for o in siblings if o != pkg))
        for mod in sorted(by_pkg[pkg]):
            sibling_leaks.extend((mod, bad) for bad in sorted(graph.find_upstream_modules(mod) & others))
    assert sibling_leaks == [], f"sibling packages must remain independent: {sibling_leaks}"

    # 3. Module-level import graph across all 4 packages is strictly acyclic.
    adj = {m: set(graph.find_modules_directly_imported_by(m)) & modules for m in modules}
    assert _find_cycle(adj) == [], f"import cycle detected: {_find_cycle(adj)}"


def test_pure_core_modules_stay_pure_and_io_free() -> None:
    """Core scoring, stats, pairwise, abstention, and retrieval modules stay pure (zero network/FS I/O)."""
    core_root = PACKAGES_DIR / "pageground-core" / "src" / "pageground_core"
    found: dict[str, list[str]] = {}
    for filename in sorted(_PURE_CORE_FILES):
        tree = ast.parse((core_root / filename).read_text(encoding="utf-8"))
        if hits := _pure_core_violations(tree):
            found[filename] = hits
    assert found == {}, f"Pure core modules must not perform I/O or import web/CLI deps: {found}"


def test_no_cross_module_private_imports_in_packages() -> None:
    found = {rel: names for rel, tree in _iter_package_trees() if (names := _private_imports(tree))}
    assert found == {}, f"Make shared helpers public instead of importing _private names: {found}"


def test_zero_protocol_urllib_request_relative_or_internal_dynamic_imports() -> None:
    found = {rel: hits for rel, tree in _iter_package_trees() if (hits := _banned_constructs(tree))}
    assert found == {}, f"Banned typing/import violations in packages/: {found}"


def test_verl_bridge_has_no_local_dataclasses_and_loads_via_spec_from_file_location() -> None:
    """Verify `verl_bridge.py` loads cleanly under `verl 0.10` `spec_from_file_location` without `sys.modules`."""
    bridge_path = PACKAGES_DIR / "pageground-env" / "src" / "pageground_env" / "verl_bridge.py"
    tree = ast.parse(bridge_path.read_text(encoding="utf-8"))
    assert _local_dataclass_defs(tree) == [], "verl_bridge.py must remain free of local @dataclass definitions"

    spec = importlib.util.spec_from_file_location("_verl_isolated_contract_probe", bridge_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Intentionally NOT inserted into sys.modules — matches verl 0.10 dynamic loader behavior on Python 3.12+.
    spec.loader.exec_module(module)

    gt = json.dumps({"suite": "abstention", "expected": {"absent": True, "local_sufficient": False}})
    sol = json.dumps({"abstain": True, "citations": []})
    channels = module.compute_gdpo_channels("abstention", sol, gt)
    assert channels["task"] == 1.0
    assert channels["provenance"] == 1.0
    assert module.compute_score("abstention", sol, gt) == channels["scalar"]
    assert module.trl_reward_func([[{"role": "assistant", "content": sol}]], [gt]) == [channels["scalar"]]


def test_zero_monkeypatch_or_mock_patching_in_tests() -> None:
    """Lock the test suite at zero `monkeypatch.setattr` and zero `unittest.mock` (typed fakes + DI only)."""
    found: dict[str, list[str]] = {}
    for path in sorted(TESTS_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if hits := _test_mock_or_patch_calls(tree):
            found[path.relative_to(TESTS_DIR).as_posix()] = hits
    assert found == {}, f"Prefer typed fakes + explicit DI over monkeypatch/mock patching: {found}"


def test_zero_duplicate_test_names_across_suite() -> None:
    seen: dict[str, list[str]] = {}
    for path in sorted(TESTS_DIR.rglob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(TESTS_DIR).as_posix()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                seen.setdefault(node.name, []).append(rel)
    dups = {name: files for name, files in seen.items() if len(files) > 1}
    assert dups == {}, f"Duplicate top-level test names detected: {dups}"


def test_offline_socket_isolation_blocks_outbound_network() -> None:
    """Confirm pytest-socket fails closed on external network access."""
    with pytest.raises((SocketBlockedError, SocketConnectBlockedError, UserWarning)):
        socket.create_connection(("198.51.100.1", 443), timeout=0.1)


def test_architecture_rules_catch_planted_violations() -> None:
    assert _private_imports(ast.parse("from pageground_core.schema import _internal")) == ["_internal"]
    assert _banned_constructs(
        ast.parse(
            "from typing import Protocol\n"
            "from .local import x\n"
            "import urllib.request\n"
            "__import__('os')\n"
            "importlib.import_module('pageground_core.schema')\n"
        )
    ) == ["typing.Protocol", "relative:local", "urllib.request", "__import__", "importlib.import_module"]
    assert _banned_constructs(ast.parse("importlib.import_module('lancedb')")) == []
    assert _pure_core_violations(ast.parse("import httpx\nopen('x')\np.read_text()\n")) == [
        "import:httpx",
        "call:open",
        "io:read_text",
    ]
    assert _find_cycle({"a": {"b"}, "b": {"c"}, "c": {"a"}}) == ["a", "b", "c", "a"]
    assert _find_cycle({"a": {"b"}, "b": set()}) == []
    assert _local_dataclass_defs(ast.parse("@dataclass(frozen=True)\nclass Bad:\n    x: int\n")) == ["Bad"]
    assert _test_mock_or_patch_calls(
        ast.parse("from unittest.mock import patch\nmonkeypatch.setattr(x, 'y', 1)\n")
    ) == ["from:unittest.mock", "monkeypatch.setattr:2"]
