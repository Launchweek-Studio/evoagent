"""Only cli.py, evaluation/gate.py and select_final.py may import the sealed holdout store."""
from __future__ import annotations

import ast
from pathlib import Path

from evoagent.evaluation.gate_checks import SuiteResult
from evoagent.sealed import SealedStore

PACKAGE = Path(__file__).resolve().parent.parent / "evoagent"
ALLOWED = {"cli.py", "evaluation/gate.py", "select_final.py"}
# The allowed modules import SealedStore themselves, so importing them is a way in too.
FORBIDDEN = {"sealed", "select_final", "cli"}


def imports_sealed(source: str, rel: str) -> list[str]:
    """Every way `rel` reaches the sealed module, directly or through a module that holds
    it: import evoagent.sealed, from . import sealed, from ..select_final import X,
    importlib.import_module('evoagent.sealed'), __import__."""
    hits = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            hits += [a.name for a in node.names if FORBIDDEN & set(a.name.split("."))]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if FORBIDDEN & set(module.split(".")) or any(a.name in FORBIDDEN for a in node.names):
                hits.append("." * node.level + module)
        elif isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            if name in ("import_module", "__import__") and any(
                    isinstance(a, ast.Constant) and isinstance(a.value, str)
                    and FORBIDDEN & set(a.value.split(".")) for a in node.args):
                hits.append(f"{name}(...)")
    return [f"{rel}: {h}" for h in hits]


def test_no_other_module_imports_the_sealed_store():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel not in ALLOWED and rel != "sealed.py":
            offenders += imports_sealed(path.read_text(), rel)
    assert offenders == []


def test_the_scanner_catches_every_import_form():
    for src in ("import evoagent.sealed", "from evoagent.sealed import SealedStore", "from . import sealed",
                "from ..sealed import SealedStore", "import importlib\nimportlib.import_module('evoagent.sealed')",
                "__import__('evoagent.sealed')", "from ..select_final import select_final",
                "from evoagent import cli", "import evoagent.select_final"):
        assert imports_sealed(src, "x.py"), src
    assert not imports_sealed("from .gate_checks import SuiteResult\nsealed_count = 1", "x.py")


def test_sealed_store_writes_and_reads_holdout_results(tmp_path):
    store = SealedStore(tmp_path / "sealed.db")
    store.write("p1", SuiteResult(2, 1, ["h::b"], [("h::a", "pass"), ("h::b", "fail")]))
    store.write("p1", SuiteResult(2, 2, [], [("h::a", "pass"), ("h::b", "pass")]))  # re-grade replaces
    got = SealedStore(tmp_path / "sealed.db").read(["p1", "missing"])
    assert list(got) == ["p1"] and got["p1"].pass_rate == 1.0 and got["p1"].outcomes[1] == ("h::b", "pass")
    assert store.read([]) == {}
