"""The agent's tools: schemas sent to the LLM, and their execution inside the sandbox."""
from __future__ import annotations

import posixpath
from dataclasses import dataclass
from typing import Any

_STR = {"type": "string"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "bash",
        "description": (
            "Run a command in a persistent bash shell. The working directory starts at /work, "
            "and cd, environment variables and background processes carry over between calls. "
            "Output is cut to its head and tail when long; every result ends with the exit "
            "code and wall time."),
        "input_schema": {"type": "object", "properties": {"command": _STR},
                         "required": ["command"], "additionalProperties": False},
    },
    {
        "name": "read_file",
        "description": "Read a text file. Relative paths are relative to /work.",
        "input_schema": {"type": "object", "properties": {"path": _STR},
                         "required": ["path"], "additionalProperties": False},
    },
    {
        "name": "write_file",
        "description": ("Create or overwrite a file with the given content. Relative paths are "
                        "relative to /work; missing directories are created."),
        "input_schema": {"type": "object", "properties": {"path": _STR, "content": _STR},
                         "required": ["path", "content"], "additionalProperties": False},
    },
    {
        "name": "run_visible_tests",
        "description": "Run the visible behaviour tests in /visible_tests against /work.",
        "input_schema": {"type": "object", "properties": {}, "required": [],
                         "additionalProperties": False},
    },
    {
        "name": "submit",
        "description": (
            "Hand back /work for grading and end this attempt. A separate grader scores it on "
            "hidden tests. The notes are what the next worker reads, so make them specific."),
        "input_schema": {
            "type": "object",
            "properties": {"notes": {
                "type": "object",
                "properties": {
                    "tried": {"type": "string", "description": "What you changed and why."},
                    "observed": {"type": "string", "description": "What the tests and runs showed."},
                    "why": {"type": "string", "description": "Your best explanation of what worked or failed."},
                    "next": {"type": "string", "description": "What the next attempt should try."},
                },
                "required": ["tried", "observed", "why", "next"],
                "additionalProperties": False,
            }},
            "required": ["notes"],
            "additionalProperties": False,
        },
    },
]

NOTE_FIELDS = ("tried", "observed", "why", "next")

# Workspace fingerprint: the git tree of /work, staged into a private index so the
# agent's own git index is untouched, plus the files changed since the previous one.
_STATE = ('export GIT_INDEX_FILE=/tmp/.evo-index; git add -A . >/dev/null 2>&1 '
          '&& t=$(git write-tree) && echo "$t" && git diff-tree -r --name-only --no-renames "$1" "$t"')
_INIT = ("git init -q && printf '%s\\n' __pycache__/ '*.pyc' .pytest_cache/ >> .git/info/exclude "
         "&& git add -A && git -c user.name=evoagent -c user.email=evoagent@localhost "
         "commit -q --allow-empty -m base && git rev-parse 'HEAD^{tree}'")


@dataclass
class ToolOutcome:
    text: str
    is_error: bool = False
    exit_code: int | None = None
    wall_s: float = 0.0


class ToolBox:
    def __init__(self, sandbox, shell, visible_cmd: str, *, cmd_timeout_s: float,
                 max_output: int, workdir: str = "/work"):
        self.sandbox, self.shell, self.visible_cmd = sandbox, shell, visible_cmd
        self.cmd_timeout_s, self.max_output, self.workdir = cmd_timeout_s, max_output, workdir
        self._tree: str | None = None

    async def init_workspace(self) -> None:
        """Make /work a git repo with the starting state committed: the agent can
        `git diff` its own changes, and workspace_state() has a baseline."""
        res = await self.sandbox.exec(_INIT, 120)
        if res.exit_code != 0:
            raise RuntimeError(f"workspace init failed: {res.output[-1000:]}")
        self._tree = res.output.strip().splitlines()[-1]

    async def workspace_state(self) -> tuple[str | None, list[str]]:
        """(tree hash of /work, files changed since the last call); (None, []) if the
        agent broke /work/.git."""
        res = await self.sandbox.exec(["bash", "-c", _STATE, "_", self._tree or "HEAD"], 120)
        lines = res.output.splitlines()
        if res.exit_code != 0 or not lines:
            return None, []
        self._tree = lines[0]
        return lines[0], lines[1:]

    def _path(self, p: str) -> str:
        return posixpath.join(self.workdir, p)  # an absolute p stays absolute

    async def run(self, name: str, args: dict[str, Any], time_left: float | None = None) -> ToolOutcome:
        """Run one tool call; commands get at most `time_left` seconds (the job's deadline)."""
        timeout = self.cmd_timeout_s if time_left is None else max(1.0, min(self.cmd_timeout_s, time_left))
        try:
            if name == "bash":
                res = await self.shell.run(args["command"], timeout)
                return ToolOutcome(res.render(), False, res.exit_code, res.wall_s)
            if name == "run_visible_tests":
                res = await self.sandbox.exec(self.visible_cmd, timeout, max_output=self.max_output)
                return ToolOutcome(res.render(), False, res.exit_code, res.wall_s)
            if name == "read_file":
                res = await self.sandbox.read_file(self._path(args["path"]), self.max_output)
                if res.exit_code != 0:
                    return ToolOutcome(res.output.strip() or "read failed", True, res.exit_code, res.wall_s)
                return ToolOutcome(res.output or "(empty file)", False, 0, res.wall_s)
            if name == "write_file":
                path, data = self._path(args["path"]), args["content"].encode()
                res = await self.sandbox.write_file(path, data)
                if res.exit_code != 0:
                    return ToolOutcome(res.output.strip() or "write failed", True, res.exit_code, res.wall_s)
                return ToolOutcome(f"Wrote {len(data)} bytes to {path}.", False, 0, res.wall_s)
        except (KeyError, TypeError, AttributeError) as exc:
            return ToolOutcome(f"Bad arguments for {name}: {exc!r}", True)
        return ToolOutcome(f"Unknown tool {name!r}.", True)
