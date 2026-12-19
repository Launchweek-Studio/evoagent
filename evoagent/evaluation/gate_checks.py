"""Gate checks: JUnit parsing, collected-count verification, protected-path matching."""
from __future__ import annotations

import posixpath
import re
import xml.etree.ElementTree as ET
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from functools import lru_cache


@dataclass
class SuiteResult:
    collected: int
    passed: int
    failed_ids: list[str] = field(default_factory=list)
    outcomes: list[tuple[str, str]] = field(default_factory=list)  # (test id, pass|fail|error|skip)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.collected if self.collected else 0.0


def _test_id(case: ET.Element) -> str:
    """The pytest node id of an xunit1 testcase (file, class path, name), so it can be
    handed back to `--deselect`."""
    name, cls, file = case.get("name", ""), case.get("classname", ""), case.get("file")
    if not file:
        return f"{cls}::{name}" if cls else name
    module = (file[:-3] if file.endswith(".py") else file).replace("/", ".")
    classes = cls[len(module) + 1:].split(".") if cls.startswith(module + ".") else []
    return "::".join([file, *classes, name])


_RANK = {"pass": 0, "skip": 1, "fail": 2, "error": 3}


def parse_junit(xml: str | bytes) -> SuiteResult:
    """Pass rate from a pytest JUnit report. Skipped and xfail count as failures. A
    collection error is not a collected test (so it fails the count check); a module skipped
    at collection is not one either. A test reported twice (a failure in call plus an error in
    teardown) counts once, with its worst outcome."""
    root = ET.fromstring(xml)  # ParseError is a SyntaxError
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"not a JUnit report: <{root.tag}>")
    outcomes: dict[str, str] = {}
    broken: list[str] = []
    for case in root.iter("testcase"):
        tags = {child.tag for child in case}
        error, skipped = case.find("error"), case.find("skipped")
        if error is not None and (error.get("message") or "").startswith("collection failure"):
            broken.append(f"{_test_id(case)} (collection failure)")
            continue
        if skipped is not None and (skipped.get("message") or "").startswith("collection skipped"):
            continue
        outcome = ("fail" if "failure" in tags else "error" if "error" in tags
                   else "skip" if "skipped" in tags else "pass")
        tid = _test_id(case)
        if _RANK[outcome] >= _RANK.get(outcomes.get(tid, "pass"), 0):
            outcomes[tid] = outcome
    pairs = list(outcomes.items())
    failed = [t for t, o in pairs if o != "pass"] + broken
    return SuiteResult(len(pairs), sum(o == "pass" for _, o in pairs), failed, pairs)


def count_ok(res: SuiteResult, expected: int, ids: Collection[str] | None = None) -> bool:
    """Collected must equal the manifest, so deleted or un-importable tests fail the
    candidate. Given `ids`, the collected test ids must be exactly those too."""
    if res.collected != expected:
        return False
    return ids is None or {t for t, _ in res.outcomes} == set(ids)


@lru_cache(maxsize=512)
def _glob(pattern: str) -> re.Pattern:
    """gitignore-style glob: a pattern without '/' matches a name at any depth, '**'
    spans directories, '*', '?' and [classes] stay within one path segment, and a match on
    a directory covers everything under it."""
    p = pattern.removeprefix("./").strip("/")
    if "/" not in p:
        p = "**/" + p
    out, i = [], 0
    while i < len(p):
        if p[i] == "[" and (close := p.find("]", i + 2)) != -1:
            body = p[i + 1:close]
            body = "^" + body[1:] if body.startswith("!") else body
            out.append("[" + body.replace("\\", "\\\\") + "]")
            i = close + 1
            continue
        if p.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif p.startswith("/**", i) and i + 3 == len(p):
            out.append("(?:/.*)?")
            i += 3
        elif p.startswith("**", i):
            out.append(".*")
            i += 2
        else:
            out.append({"*": "[^/]*", "?": "[^/]"}.get(p[i], re.escape(p[i])))
            i += 1
    return re.compile("".join(out) + r"(?:/.*)?\Z")


def matches(path: str, globs: Iterable[str]) -> bool:
    path = posixpath.normpath(path).lstrip("/")
    return any(_glob(g).match(path) for g in globs)


def protected_hits(paths: Iterable[str], globs: Iterable[str]) -> list[str]:
    globs = tuple(globs)
    return sorted({p for p in paths if matches(p, globs)})
