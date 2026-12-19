"""Run-local git repo: one commit per candidate, so diffs and merge bases come free.

A bare repo with no working tree of its own; every commit stays reachable through
refs/evo/<name>. The user's git config, global excludes and attributes are ignored, and
an info/attributes file turns off eol conversion, filters and export-ignore, so the bytes
committed are the bytes checked out. Trees are read and written by git itself (no tar).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

EXCLUDE = "__pycache__/\n*.pyc\n.pytest_cache/\nnode_modules/\n.venv/\n"
ATTRIBUTES = "* -text -filter -ident -export-ignore -export-subst !working-tree-encoding\n"
_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "evoagent", "GIT_AUTHOR_EMAIL": "evoagent@localhost",
    "GIT_COMMITTER_NAME": "evoagent", "GIT_COMMITTER_EMAIL": "evoagent@localhost",
}
# These default to ~/.config/git/{ignore,attributes} even with no global config file.
# ignorecase/precomposeunicode: keep exact names on macOS (a case-only rename must stick).
_PIN = ["-c", f"core.excludesFile={os.devnull}", "-c", f"core.attributesFile={os.devnull}",
        "-c", "core.ignorecase=false", "-c", "core.precomposeunicode=false"]


def _run_git(args: list[str], *, cwd=None, env=None, input: bytes | None = None,
             check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run(["git", *_PIN, *args], cwd=cwd, input=input, capture_output=True,
                       env={**os.environ, **_ENV, **(env or {})})
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.decode(errors='replace').strip()}")
    return r


class Snapshots:
    def __init__(self, git_dir: str | Path):
        self.git_dir = Path(git_dir).resolve()
        if not (self.git_dir / "HEAD").exists():
            self.git_dir.mkdir(parents=True, exist_ok=True)
            self._git("init", "--bare", "-q")
            (self.git_dir / "info").mkdir(exist_ok=True)
            (self.git_dir / "info" / "exclude").write_text(EXCLUDE)
            (self.git_dir / "info" / "attributes").write_text(ATTRIBUTES)

    def _git(self, *args: str, **kw) -> subprocess.CompletedProcess:
        return _run_git([f"--git-dir={self.git_dir}", *args], **kw)

    def commit(self, workspace: str | Path, parents: Sequence[str], message: str,
               ref: str | None = None, *, tracked: Sequence[str] = (), keep: Sequence[str] = ()) -> str:
        """Snapshot a directory as a commit. .gitignore'd files are left out unless the first
        parent (or `tracked`) already tracks them, as git itself would do. Paths in `keep`
        (e.g. symlinks copy_out would not bring over) take the first parent's version."""
        workspace = Path(workspace).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            env = {"GIT_INDEX_FILE": os.path.join(tmp, "index")}
            wt = f"--work-tree={workspace}"
            if parents:
                self._git("read-tree", parents[0], env=env)
                self._unstage_stale(workspace, env)
            if tracked:
                self._git("--literal-pathspecs", wt, "add", "-f", "--pathspec-from-file=-",
                          "--pathspec-file-nul", cwd=workspace, env=env, input="\0".join(tracked).encode())
            self._git(wt, "add", "-A", ".", cwd=workspace, env=env)
            if keep and parents:
                self._git("--literal-pathspecs", wt, "reset", "-q", parents[0], "--pathspec-from-file=-",
                          "--pathspec-file-nul", cwd=workspace, env=env, input="\0".join(keep).encode())
            tree = self._git("write-tree", env=env).stdout.decode().strip()
        args = ["commit-tree", tree, "-m", message]
        for p in parents:
            args += ["-p", p]
        sha = self._git(*args).stdout.decode().strip()
        if ref:
            self._git("update-ref", f"refs/evo/{ref}", sha)
        return sha

    def _unstage_stale(self, workspace: Path, env: dict) -> None:
        """After seeding the index from a parent, drop gitlinks (so a directory's real files are
        snapshotted) and entries whose exact name is gone (a case-only rename on a
        case-insensitive disk would otherwise keep the old name)."""
        entries = self._git("ls-files", "-s", "-z", env=env).stdout.decode(errors="surrogateescape")
        listing: dict[Path, set[str]] = {}

        def present(rel: str) -> bool:
            d = workspace
            for part in rel.split("/"):
                if d not in listing:
                    try:
                        listing[d] = set(os.listdir(d))
                    except OSError:
                        listing[d] = set()
                if part not in listing[d]:
                    return False
                d = d / part
            return True

        drop = [path for meta, path in (e.split("\t", 1) for e in entries.split("\0") if e)
                if meta.startswith("160000") or not present(path)]
        if drop:
            self._git(f"--work-tree={workspace}", "update-index", "--force-remove", "-z", "--stdin",
                      cwd=workspace, env=env, input="\0".join(drop).encode(errors="surrogateescape"))

    def import_base(self, repo: str | Path, base_ref: str | None = None) -> str:
        """The task's starting point: the exact tree of `base_ref` in a git checkout, or the
        directory as-is (keeping files its own git index tracks)."""
        repo = Path(repo).resolve()
        if base_ref is None:
            tracked: list[str] = []
            if (repo / ".git").exists():
                out = _run_git(["-C", str(repo), "ls-files", "-z"]).stdout.decode()
                tracked = [p for p in out.split("\0") if p and os.path.lexists(repo / p)]
            return self.commit(repo, [], "base", ref="base", tracked=tracked)
        src = _run_git(["-C", str(repo), "rev-parse", "--verify", f"{base_ref}^{{commit}}"]).stdout.decode().strip()
        self._git("fetch", "-q", "--no-tags", str(repo), src)
        sha = self._git("commit-tree", f"{src}^{{tree}}", "-m", f"base {base_ref}").stdout.decode().strip()
        self._git("update-ref", "refs/evo/base", sha)
        return sha

    def checkout(self, sha: str, dest: str | Path) -> Path:
        """Write the commit's tree into `dest` (created if missing), symlinks included."""
        dest = Path(dest).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            env = {"GIT_INDEX_FILE": os.path.join(tmp, "index")}
            self._git("read-tree", sha, env=env)
            self._git(f"--work-tree={dest}", "checkout-index", "-a", "-f", cwd=dest, env=env)
        return dest

    def diff(self, a: str, b: str) -> str:
        return self._git("diff", "--no-color", "--no-ext-diff", a, b).stdout.decode(errors="replace")

    def diff_stat(self, a: str, b: str) -> str:
        return self._git("diff", "--stat=200", "--no-color", a, b).stdout.decode(errors="replace")

    def changed_paths(self, a: str, b: str) -> list[str]:
        out = self._git("diff", "--name-only", "--no-renames", "-z", a, b).stdout.decode()
        return [p for p in out.split("\0") if p]

    def merge_base(self, a: str, b: str) -> str | None:
        r = self._git("merge-base", a, b, check=False)
        if r.returncode not in (0, 1):  # 1 means no common ancestor
            raise RuntimeError(f"git merge-base: {r.stderr.decode(errors='replace').strip()}")
        return r.stdout.decode().strip() or None
