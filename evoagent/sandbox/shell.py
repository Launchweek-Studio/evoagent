"""One long-lived bash process per sandbox, driven through sentinel-delimited commands.

`cd`, env vars and background processes persist between commands. Every result carries
the exit code and wall time. The transport is any argv that starts bash with stdin and
stdout as pipes: `bash` for local use, `docker exec -i <id> bash` for a container.
"""
from __future__ import annotations

import asyncio
import base64
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

_CHUNK = 65536
_KEEP = 256 * 1024  # bytes kept from each end of a runaway output while reading


def truncate(text: str, limit: int, omitted: int = 0) -> str:
    """Keep the head and tail of `text`; `omitted` counts output dropped earlier."""
    if len(text) <= limit and not omitted:
        return text
    if len(text) <= limit:
        cut, head, tail = 0, text, ""
    else:
        half = limit // 2
        cut, head, tail = len(text) - limit, text[:half], text[-(limit - half):]
    return f"{head}\n... [{cut + omitted} characters omitted] ...\n{tail}"


@dataclass
class ShellResult:
    output: str
    exit_code: int | None    # None when the shell had to be killed or died
    wall_s: float
    timed_out: bool = False
    note: str = ""           # e.g. the shell restarted and lost its state

    def render(self) -> str:
        meta = f"exit code: {self.exit_code} | wall time: {self.wall_s:.2f}s"
        if self.timed_out:
            meta += " | TIMED OUT"
        if self.note:
            meta += f" | {self.note}"
        return f"{self.output}\n[{meta}]"


async def _local_oob(cmd: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        "bash", "-c", cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    await proc.wait()


# Kill every descendant of a pid (deepest first). Needs pgrep (procps).
_KILL_TREE = 'k(){ for c in $(pgrep -P "$1"); do k "$c"; done; kill -9 "$1" 2>/dev/null; }; '


class Shell:
    def __init__(self, argv: list[str], *, cwd: str | None = None,
                 oob: Callable[[str], Awaitable[object]] = _local_oob,
                 max_output: int = 8000, grace_s: float = 5.0):
        """`oob` runs a one-off command next to the shell (same machine or container);
        it is how a hung command's process tree gets killed."""
        self.argv, self.cwd, self.oob = argv, cwd, oob
        self.max_output, self.grace_s = max_output, grace_s
        self.proc: asyncio.subprocess.Process | None = None
        self.pid: int | None = None   # bash's pid where it runs, for out-of-band kills
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        self.proc = await asyncio.create_subprocess_exec(
            *self.argv, cwd=self.cwd, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        # fd 9: a private copy of stdout for the sentinel, so `exec >file` cannot swallow it.
        self.proc.stdin.write(b"exec 9>&1\n")
        res = await self._run("echo $$", 30)
        try:
            self.pid = int(res.output.strip())
        except ValueError:
            await self.close()
            raise RuntimeError(f"shell failed to start: {res.output.strip()[:500]!r}") from None

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def run(self, cmd: str, timeout: float) -> ShellResult:
        async with self._lock:
            restarted = not self.alive
            if restarted:
                await self.start()
            res = await self._run(cmd, timeout)
            if restarted:
                res.note = ", ".join(filter(None, ["new shell: cwd and env were reset", res.note]))
            return res

    async def _run(self, cmd: str, timeout: float) -> ShellResult:
        assert self.proc and self.proc.stdin and self.proc.stdout
        token = f"__EVO_{secrets.token_hex(8)}__".encode()
        done = re.compile(rb"\n" + token + rb" (\d+)\n")
        b64 = base64.b64encode(cmd.encode()).decode()
        # Record the shell's existing children (background jobs, every pipeline stage) so a
        # timeout spares them. eval keeps a syntax error from swallowing the sentinel;
        # `command -p` survives a broken PATH; </dev/null keeps the command off our pipe;
        # >&9 gives every command the pipe as stdout, whatever an earlier `exec >...` did;
        # 9>&- hides the sentinel fd from the command.
        line = (f"{{ command -p pgrep -P $$ >|/tmp/.evo-jobs-$$; }} 2>/dev/null; "
                f"eval \"$(printf %s {b64} | command -p base64 -d)\" </dev/null >&9 2>&1 9>&-; "
                f"printf '\\n%s %s\\n' {token.decode()} \"$?\" >&9\n")
        start = time.monotonic()
        try:
            self.proc.stdin.write(line.encode())
            await self.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            return await self._died(b"", 0, start)

        # On timeout, escalate one step per grace period: kill the command's processes, then
        # every child of the shell (e.g. `wait` on an earlier job), then the shell itself.
        buf, omitted, stage = bytearray(), 0, 0
        deadline = start + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                if stage == 2:  # bash itself is stuck (e.g. a builtin loop)
                    await self._kill_shell()
                    return ShellResult(self._decode(buf, omitted), None, time.monotonic() - start,
                                       True, "shell killed and restarted: cwd and env were reset")
                spare = f'grep -qx "$c" /tmp/.evo-jobs-{self.pid} 2>/dev/null || ' if stage == 0 else ""
                await self.oob(_KILL_TREE + f'for c in $(pgrep -P {self.pid}); do {spare}k "$c"; done')
                stage += 1
                deadline = time.monotonic() + self.grace_s
                continue
            try:
                chunk = await asyncio.wait_for(self.proc.stdout.read(_CHUNK), left)
            except asyncio.TimeoutError:
                continue
            if not chunk:
                return await self._died(buf, omitted, start)
            buf += chunk
            m = done.search(buf, max(0, len(buf) - len(chunk) - len(token) - 32))
            if m:
                out = self._decode(buf[:m.start()], omitted)
                return ShellResult(out, int(m.group(1)), time.monotonic() - start, stage > 0,
                                   "background jobs were killed too" if stage == 2 else "")
            if len(buf) > 4 * _KEEP:  # bound memory on runaway output
                omitted += len(buf) - 2 * _KEEP
                buf = buf[:_KEEP] + buf[-_KEEP:]

    async def _died(self, buf: bytes, omitted: int, start: float) -> ShellResult:
        code = await self.proc.wait() if self.proc else None
        self.proc = None
        return ShellResult(self._decode(buf, omitted), code, time.monotonic() - start,
                           note="shell exited; the next command starts a new shell")

    def _decode(self, raw: bytes, omitted: int) -> str:
        return truncate(raw.decode("utf-8", errors="replace"), self.max_output, omitted)

    async def _kill_shell(self) -> None:
        if self.pid is not None:
            await self.oob(_KILL_TREE + f"k {self.pid}")
        await self.close()

    async def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc and proc.returncode is None:
            proc.kill()
            await proc.wait()
