"""snapshots.py: the run-local git repo."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from evoagent.snapshots import Snapshots


def tree(root: Path) -> dict[str, tuple[bytes, bool]]:
    return {p.relative_to(root).as_posix(): (p.read_bytes(), os.access(p, os.X_OK))
            for p in sorted(root.rglob("*")) if p.is_file()}


def write(root: Path, files: dict[str, bytes]) -> Path:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


def test_commit_then_checkout_gives_an_identical_tree(tmp_path):
    kept = {
        "a.txt": b"alpha\n",
        "pkg/mod.py": b"def f():\n    return 1\n",
        "pkg/sub/deep.bin": bytes(range(256)),
        "run.sh": b"#!/bin/sh\necho hi\n",
        "empty.txt": b"",
        "unicode ünï.txt": b"caf\xc3\xa9\n",
        "crlf.txt": b"a\r\nb\r\n",
        # Would rewrite line endings and drop *.txt from an archive if git honoured it.
        ".gitattributes": b"* text eol=crlf\n*.txt export-ignore\n",
    }
    ignored = {"pkg/__pycache__/mod.cpython-312.pyc": b"\0", ".git/HEAD": b"ref: x\n",
               "node_modules/m.js": b"x", ".pytest_cache/v": b"x"}
    ws = write(tmp_path / "ws", {**kept, **ignored})
    (ws / "run.sh").chmod(0o755)

    snap = Snapshots(tmp_path / "snap.git")
    sha = snap.commit(ws, [], "c1", ref="c1")
    out = snap.checkout(sha, tmp_path / "out")

    assert tree(out) == {k: v for k, v in tree(ws).items() if k not in ignored}
    assert tree(out)["run.sh"][1] is True and tree(out)["a.txt"][1] is False


def test_diff_changed_paths_merge_base_and_crossover_parents(tmp_path):
    snap = Snapshots(tmp_path / "snap.git")
    base_ws = write(tmp_path / "base", {"a.txt": b"one\n", "b.txt": b"keep\n"})
    base = snap.commit(base_ws, [], "base")

    a_ws = write(tmp_path / "a", {"a.txt": b"one\nnew line\n", "b.txt": b"keep\n"})
    a = snap.commit(a_ws, [base], "child a")
    b_ws = write(tmp_path / "b", {"a.txt": b"one\n", "b.txt": b"keep\n", "c.txt": b"added\n"})
    b = snap.commit(b_ws, [base], "child b")

    assert snap.changed_paths(base, a) == ["a.txt"]
    assert snap.changed_paths(base, b) == ["c.txt"]
    assert "+new line" in snap.diff(base, a)
    assert snap.merge_base(a, b) == base

    x = snap.commit(a_ws, [a, b], "crossover")
    parents = snap._git("rev-list", "--parents", "-n", "1", x).stdout.decode().split()[1:]
    assert parents == [a, b]
    loner = snap.commit(a_ws, [], "unrelated root")
    assert snap.merge_base(a, loner) is None


def test_import_base_snapshots_a_ref_or_the_directory(tmp_path):
    repo = write(tmp_path / "repo", {"m.py": b"v1\n", ".gitignore": b"*.log\n"})
    g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-qm", "v1"], check=True)
    write(repo, {"m.py": b"v2\n", "debug.log": b"noise\n"})
    subprocess.run(g + ["commit", "-qam", "v2"], check=True)

    snap = Snapshots(tmp_path / "snap.git")
    at_v1 = snap.checkout(snap.import_base(repo, "HEAD~1"), tmp_path / "v1")
    assert (at_v1 / "m.py").read_bytes() == b"v1\n"
    as_is = snap.checkout(snap.import_base(repo), tmp_path / "as_is")
    assert (as_is / "m.py").read_bytes() == b"v2\n"
    assert not (as_is / "debug.log").exists() and not (as_is / ".git").exists()


def test_global_git_config_and_excludes_are_ignored(tmp_path, monkeypatch):
    home = tmp_path / "home"
    write(home, {".config/git/ignore": b"*.txt\n", ".config/git/attributes": b"* text eol=crlf\n"})
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    ws = write(tmp_path / "ws", {"notes.txt": b"kept\r\n"})
    snap = Snapshots(tmp_path / "snap.git")
    out = snap.checkout(snap.commit(ws, [], "c"), tmp_path / "out")
    assert (out / "notes.txt").read_bytes() == b"kept\r\n"


def test_files_the_parent_tracks_stay_tracked_despite_gitignore(tmp_path):
    snap = Snapshots(tmp_path / "snap.git")
    repo = write(tmp_path / "repo", {".gitignore": b"*.log\n", "keep.log": b"tracked on purpose\n", "m.py": b"x\n"})
    g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(g + ["add", "-f", "-A"], check=True)
    subprocess.run(g + ["commit", "-qm", "v1"], check=True)
    base = snap.import_base(repo)                      # plain directory that is a git checkout
    assert (snap.checkout(base, tmp_path / "b") / "keep.log").exists()
    write(repo, {"m.py": b"y\n", "new.log": b"untracked noise\n"})
    child = snap.commit(repo, [base], "child")        # e.g. a copy_out of /work
    assert snap.changed_paths(base, child) == ["m.py"]


def test_import_base_ref_copies_the_exact_tree_and_checkout_keeps_symlinks(tmp_path):
    repo = write(tmp_path / "repo", {".gitattributes": b"* text eol=crlf\nsecret.txt export-ignore\n",
                                     "secret.txt": b"a\nb\n"})
    (repo / "abs_link").symlink_to("/etc/hosts")
    g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-qm", "v1"], check=True)
    snap = Snapshots(tmp_path / "snap.git")
    out = snap.checkout(snap.import_base(repo, "HEAD"), tmp_path / "out")
    assert (out / "secret.txt").read_bytes() == b"a\nb\n"   # not dropped, not CRLF-converted
    assert os.readlink(out / "abs_link") == "/etc/hosts"     # graded tree == stored tree


def test_case_only_rename_and_literal_names(tmp_path):
    snap = Snapshots(tmp_path / "snap.git")
    ws = write(tmp_path / "ws", {"Foo.py": b"x\n", ":colon.py": b"c\n", "star*.py": b"s\n"})
    base = snap.commit(ws, [], "base", tracked=[":colon.py", "star*.py"])
    (ws / "Foo.py").rename(ws / "tmp.py")
    (ws / "tmp.py").rename(ws / "foo.py")
    child = snap.commit(ws, [base], "rename")
    assert sorted(snap.changed_paths(base, child)) == ["Foo.py", "foo.py"]


def test_a_parent_gitlink_is_replaced_by_the_directorys_real_files(tmp_path):
    snap = Snapshots(tmp_path / "snap.git")
    blob_tree = snap._git("mktree", input=b"160000 commit " + b"1" * 40 + b"\tvendor\n").stdout.decode().strip()
    parent = snap._git("commit-tree", blob_tree, "-m", "gitlink").stdout.decode().strip()
    ws = write(tmp_path / "ws", {"vendor/lib.py": b"real\n"})
    child = snap.commit(ws, [parent], "child")
    assert (snap.checkout(child, tmp_path / "out") / "vendor" / "lib.py").read_bytes() == b"real\n"
