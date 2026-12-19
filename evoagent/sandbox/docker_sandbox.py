"""Docker sandbox: one container per job with fixed CPU, memory and pid limits.

Lifecycle, file copies and one-off execs go through docker-py; the long-lived shell
streams through `docker exec -i`, since docker-py has no clean async stdio stream.
Everything that comes back from the container is bounded before it is held in memory.
"""
from __future__ import annotations

import asyncio
import fcntl
import io
import os
import posixpath
import secrets
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath

import docker
from docker.errors import APIError, DockerException, NotFound

from .shell import Shell, ShellResult, truncate

_EXEC_KEEP = 256 * 1024  # bytes kept from each end of a one-off command's output

# Registry-only network: an internal Docker network (no route out) whose one way out is a
# proxy that tunnels HTTPS CONNECTs to the package registries and refuses everything else.
REGISTRY_HOSTS = ("pypi.org", "files.pythonhosted.org", "registry.npmjs.org")
REGISTRY_NETWORK = "evoagent-registry"
PROXY_NAME = "evoagent-registry-proxy"
PROXY_URL = "http://registry-proxy:3128"
PROXY_ENV = {k: PROXY_URL for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")}
_PROXY_SRC = r"""
import asyncio, sys
ALLOW = set(sys.argv[1:])
async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except Exception:
        pass
    finally:
        w.close()
async def head(r):
    line = await r.readline()
    for _ in range(100):
        if (await r.readline()) in (b"\r\n", b"\n", b""):
            return line.decode("latin-1")
    raise ValueError("too many header lines")
async def handle(r, w):
    try:
        method, target, _ = (await asyncio.wait_for(head(r), 10)).split(" ", 2)
        host, _, port = target.rpartition(":")
        if method != "CONNECT" or host not in ALLOW or port != "443":
            w.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            await w.drain()
            w.close()
            return
        ur, uw = await asyncio.wait_for(asyncio.open_connection(host, 443), 30)
        w.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await w.drain()
        await asyncio.gather(pipe(r, uw), pipe(ur, w))
    except Exception:
        w.close()
async def main():
    server = await asyncio.start_server(handle, "0.0.0.0", 3128)
    async with server:
        await server.serve_forever()
asyncio.run(main())
"""
_registry_lock = threading.Lock()


def ensure_registry(client: docker.DockerClient, image: str, hosts=REGISTRY_HOSTS) -> None:
    """Create, once, the internal network and the proxy container that is its only way out.
    Serialised across threads and processes on this host."""
    lock_path = os.path.join(tempfile.gettempdir(), "evoagent-registry.lock")
    with _registry_lock, open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _ensure_registry(client, image, hosts)


def _ensure_registry(client: docker.DockerClient, image: str, hosts) -> None:
    try:
        net = client.networks.get(REGISTRY_NETWORK)
    except NotFound:
        try:
            net = client.networks.create(REGISTRY_NETWORK, driver="bridge", internal=True,
                                         labels={"evoagent": "registry"})
        except APIError:  # created concurrently by another process
            net = client.networks.get(REGISTRY_NETWORK)
    allow = ",".join(hosts)
    try:
        proxy = client.containers.get(PROXY_NAME)
        if proxy.status != "running" or proxy.labels.get("evoagent.hosts") != allow:
            proxy.remove(force=True)
            proxy = None
    except NotFound:
        proxy = None
    if proxy is not None:
        if REGISTRY_NETWORK not in proxy.attrs["NetworkSettings"]["Networks"]:
            net.connect(proxy, aliases=["registry-proxy"])
        return
    proxy = client.containers.run(
        image, ["python", "-c", _PROXY_SRC, *hosts], name=PROXY_NAME, detach=True, init=True,
        network="bridge", user="agent", cap_drop=["ALL"], security_opt=["no-new-privileges"],
        mem_limit="256m", pids_limit=256,
        ulimits=[docker.types.Ulimit(name="nofile", soft=65536, hard=65536)],  # one busy sandbox must not starve installs
        labels={"evoagent": "registry-proxy", "evoagent.hosts": allow})
    net.connect(proxy, aliases=["registry-proxy"])
    probe = ["python", "-c", "import socket; socket.create_connection(('127.0.0.1', 3128), 1)"]
    for _ in range(50):  # until it listens
        if proxy.exec_run(probe).exit_code == 0:
            return
        time.sleep(0.1)
    raise RuntimeError("registry proxy did not start")


def remove_registry(client: docker.DockerClient) -> None:
    for remove in (lambda: client.containers.get(PROXY_NAME).remove(force=True),
                   lambda: client.networks.get(REGISTRY_NETWORK).remove()):
        try:
            remove()
        except (NotFound, APIError):  # gone already, or still in use by a sandbox
            pass


def docker_client() -> docker.DockerClient:
    """docker.from_env(), falling back to the docker CLI's current context, because
    docker-py ignores contexts (Colima and OrbStack do not use /var/run/docker.sock)."""
    try:
        client = docker.from_env()
        client.ping()
        return client
    except DockerException:
        host = subprocess.run(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
            capture_output=True, text=True, check=True).stdout.strip()
        return docker.DockerClient(base_url=host)


def _tar_dir(src: Path, uid: int, arcname: str = ".") -> bytes:
    def own(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = ti.gid = uid
        ti.uname = ti.gname = ""
        ti.mode |= 0o555 if ti.isdir() else 0o444  # always readable inside the sandbox
        return ti
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w") as tar:
        tar.add(src, arcname=arcname, filter=own)
    return bio.getvalue()


def _bounded(chunks, keep: int = _EXEC_KEEP) -> bytes:
    """Join a byte stream keeping only `keep` bytes from each end."""
    head, tail, total = bytearray(), bytearray(), 0
    for chunk in chunks:
        total += len(chunk)
        room = keep - len(head)
        if room > 0:
            head += chunk[:room]
            chunk = chunk[room:]
        if chunk:
            tail += chunk
            del tail[:max(0, len(tail) - keep)]
    dropped = total - len(head) - len(tail)
    return bytes(head) + (f"\n... [{dropped} bytes omitted] ...\n".encode() if dropped else b"") + bytes(tail)


def _extract_tree(tar: tarfile.TarFile, dest: Path, root: str, max_bytes: int) -> list[str]:
    """Extract the members under `root/` into `dest` without trusting the archive: only
    directories, regular files, hard links (written as copies, counted against max_bytes)
    and symlinks that resolve inside the tree; never .git. Symlinks are made last, so
    nothing is written through one. No reliance on tarfile's extraction filters.
    Returns the symlinks left out because they point outside the tree."""
    dest.mkdir(parents=True, exist_ok=True)
    members = tar.getmembers()
    by_name = {m.name: m for m in members}
    links, refused, written = [], [], 0
    for m in members:
        if not m.name.startswith(root + "/"):
            continue
        rel = PurePosixPath(m.name[len(root) + 1:])
        if not rel.parts or rel.is_absolute() or ".." in rel.parts or ".git" in rel.parts:
            continue
        out = dest.joinpath(*rel.parts)
        src = by_name.get(m.linkname) if m.islnk() else m
        if src is None:
            continue
        if m.isdir():
            out.mkdir(parents=True, exist_ok=True)
        elif src.issym():  # a symlink, or a hard link to one
            links.append((out, rel, src.linkname))
        elif src.isreg():
            data = tar.extractfile(src)
            if data is None:
                continue
            written += src.size
            if written > max_bytes:
                raise RuntimeError(f"workspace is larger than {max_bytes} bytes")
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "wb") as f:
                shutil.copyfileobj(data, f)
            out.chmod(0o755 if src.mode & 0o100 else 0o644)
    for out, rel, target in links:
        resolved = posixpath.normpath(posixpath.join(str(rel.parent), target))
        if target.startswith("/") or resolved == ".." or resolved.startswith("../"):
            refused.append(rel.as_posix())
        elif not os.path.lexists(out):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.symlink_to(target)
    top = os.path.realpath(dest)
    for out, rel, _ in links:  # a chain through another in-tree link can still escape
        if out.is_symlink():
            real = os.path.realpath(out)
            if real != top and not real.startswith(top + os.sep):
                out.unlink()
                refused.append(rel.as_posix())
    return refused


class DockerSandbox:
    def __init__(self, image: str, *, cpus: float = 2.0, memory: str = "4g",
                 pids_limit: int = 512, network: str = "none", workdir: str = "/work",
                 user: str = "agent", uid: int = 1000, labels: dict[str, str] | None = None,
                 client: docker.DockerClient | None = None):
        self.image, self.cpus, self.memory, self.pids_limit = image, cpus, memory, pids_limit
        self.network, self.workdir, self.user, self.uid = network, workdir, user, uid
        self.labels = labels or {}
        self.client = client
        self.container = None
        self.env: dict[str, str] = {}  # proxy settings while on the registry network

    async def __aenter__(self) -> DockerSandbox:
        await self.start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.destroy()

    @property
    def id(self) -> str:
        return self.container.id

    def _create_and_start(self):
        # pid 1 runs as root (no capabilities), so the agent cannot stop its own container;
        # every exec still runs as the agent user.
        c = self.client.containers.create(
            self.image, ["sleep", "infinity"], init=True, nano_cpus=int(self.cpus * 1e9),
            mem_limit=self.memory, memswap_limit=self.memory,  # equal: no swap
            pids_limit=self.pids_limit,
            network_mode=REGISTRY_NETWORK if self.network == "registry" else self.network,
            working_dir=self.workdir, user="root",
            cap_drop=["ALL"], security_opt=["no-new-privileges"],
            labels={"evoagent": "sandbox", **self.labels})
        try:
            c.start()
        except BaseException:
            c.remove(force=True)
            raise
        return c

    async def start(self) -> None:
        if self.client is None:
            self.client = await asyncio.to_thread(docker_client)
        if self.network == "registry":
            await asyncio.to_thread(ensure_registry, self.client, self.image)
            self.env = dict(PROXY_ENV)
        # Shielded: if the job is cancelled mid-create, wait for the container and remove it.
        fut = asyncio.ensure_future(asyncio.to_thread(self._create_and_start))
        try:
            self.container = await asyncio.shield(fut)
        except asyncio.CancelledError:
            def reap(f: asyncio.Future) -> None:  # no await here, so a second cancel cannot skip it
                if not f.cancelled() and f.exception() is None:
                    threading.Thread(target=f.result().remove, kwargs={"force": True}, daemon=True).start()
            fut.add_done_callback(reap)
            raise

    async def destroy(self) -> None:
        if self.container is not None:
            for wait in (0.25, 0.5, 1, 2, 4, None):
                try:
                    await asyncio.to_thread(self.container.remove, force=True)
                    break
                except NotFound:
                    break
                except APIError as exc:  # 409: Docker is still stopping or removing it. Raising loses the attempt's work.
                    if exc.status_code != 409 or wait is None:
                        raise
                await asyncio.sleep(wait)
            self.container = None

    async def exec(self, cmd: str | list[str], timeout: float, *, user: str | None = None,
                   workdir: str | None = None, max_output: int | None = None,
                   keep: int = _EXEC_KEEP) -> ShellResult:
        """One-off command, not in the agent's shell. A string runs under `bash -c`.
        Output is streamed and bounded, so a runaway command cannot exhaust host memory."""
        argv = ["bash", "-c", cmd] if isinstance(cmd, str) else list(cmd)
        argv = ["timeout", "-k", "5", f"{max(timeout, 1):g}", *argv]

        def run() -> tuple[int | None, bytes]:
            api = self.client.api
            eid = api.exec_create(self.container.id, argv, user=user or self.user,
                                  workdir=workdir or self.workdir, environment=self.env or None)["Id"]
            out = _bounded(api.exec_start(eid, stream=True), keep)
            return api.exec_inspect(eid)["ExitCode"], out

        start = time.monotonic()
        code, out = await asyncio.to_thread(run)
        wall = time.monotonic() - start
        text = out.decode("utf-8", errors="replace")
        if max_output is not None:
            text = truncate(text, max_output)
        return ShellResult(text, code, wall, timed_out=code == 124 or (code == 137 and wall >= timeout))

    async def shell(self, max_output: int = 8000) -> Shell:
        sh = Shell(["docker", "exec", "-i", "-u", self.user, "-w", self.workdir, self.id,
                    "bash", "--noprofile", "--norc"],
                   oob=lambda c: self.exec(c, 30), max_output=max_output)
        await sh.start()
        return sh

    async def copy_in(self, src: str | Path, dest: str, *, uid: int | None = None) -> None:
        """Copy a host directory's contents into `dest`, owned by `uid` (default: the agent;
        pass 0 for a tree the agent may read but not change)."""
        # The directory itself is an entry of the archive, put into its parent: Docker does not
        # apply a '.' entry to the destination, so a new dest would stay root-owned.
        dest_path = PurePosixPath(dest)
        await self.exec(["mkdir", "-p", str(dest_path.parent)], 30, user="root")
        data = await asyncio.to_thread(_tar_dir, Path(src), self.uid if uid is None else uid, dest_path.name)
        if not await asyncio.to_thread(self.container.put_archive, str(dest_path.parent), data):
            raise RuntimeError(f"copy into {dest} failed")

    async def copy_out(self, src: str, dest: str | Path, *, max_bytes: int = 2 << 30) -> list[str]:
        """Copy container directory `src` into host directory `dest`. A running container is
        paused while it is archived, so background processes cannot change files mid-read.
        Returns the symlinks left out because they point outside the tree."""
        def fetch(f) -> None:
            self.container.reload()
            running = self.container.status == "running"  # the agent may have stopped it
            if running:
                self.container.pause()
            try:
                stream, _ = self.container.get_archive(src)
                size = 0
                for chunk in stream:
                    size += len(chunk)
                    if size > max_bytes:
                        raise RuntimeError(f"{src} is larger than {max_bytes} bytes")
                    f.write(chunk)
            finally:
                if running:
                    self.container.unpause()

        with tempfile.TemporaryFile() as f:
            await asyncio.to_thread(fetch, f)
            f.seek(0)
            with tarfile.open(fileobj=f) as tar:
                return await asyncio.to_thread(_extract_tree, tar, Path(dest), PurePosixPath(src).name, max_bytes)

    async def read_bytes(self, path: str, max_bytes: int = 16 << 20) -> bytes:
        """A regular file's bytes, read by the daemon. FileNotFoundError if it is missing,
        ValueError if it is not a regular file or is larger than max_bytes."""
        def fetch() -> bytes:
            try:
                stream, _ = self.container.get_archive(path)
            except NotFound:
                raise FileNotFoundError(path) from None
            buf = bytearray()
            for chunk in stream:
                buf += chunk
                if len(buf) > max_bytes + (1 << 20):
                    raise ValueError(f"{path} is larger than {max_bytes} bytes")
            return bytes(buf)
        data = await asyncio.to_thread(fetch)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            member = tar.next()
            if member is None or not member.isreg() or member.size > max_bytes:
                raise ValueError(f"{path} is not a regular file under {max_bytes} bytes")
            return tar.extractfile(member).read()

    async def read_file(self, path: str, limit: int) -> ShellResult:
        """Head and tail of a regular file, cut inside the sandbox so a huge file never
        crosses over."""
        script = ('[ -f "$1" ] || { echo "not a regular file: $1"; exit 1; }; s=$(stat -L -c %s -- "$1") || exit 1; '
                  'if [ "$s" -le "$2" ]; then head -c "$2" -- "$1"; '
                  'else head -c "$3" -- "$1"; printf "\\n... [%s bytes omitted] ...\\n" $((s - 2 * $3)); '
                  'tail -c "$3" -- "$1"; fi')
        return await self.exec(["bash", "-c", script, "_", path, str(limit), str(limit // 2)], 60)

    async def write_file(self, path: str, data: bytes) -> ShellResult:
        """Write as the agent user, so file permissions inside the sandbox still apply."""
        stage = f".evo-upload-{secrets.token_hex(6)}"
        ti = tarfile.TarInfo(stage)
        ti.size, ti.mode, ti.uid, ti.gid = len(data), 0o600, self.uid, self.uid
        bio = io.BytesIO()
        with tarfile.open(fileobj=bio, mode="w") as tar:
            tar.addfile(ti, io.BytesIO(data))
        await asyncio.to_thread(self.container.put_archive, "/tmp", bio.getvalue())
        return await self.exec(
            ["bash", "-c", 'mkdir -p -- "$(dirname -- "$1")" && cat -- "$2" > "$1"; s=$?; rm -f -- "$2"; exit $s',
             "_", path, f"/tmp/{stage}"], 60)

    async def networks(self) -> list[str]:
        await asyncio.to_thread(self.container.reload)
        return sorted(n for n in self.container.attrs["NetworkSettings"]["Networks"] if n != "none")

    async def disconnect_network(self) -> None:
        """Cut every network mid-run (after install_cmd), proxy settings included."""
        self.env = {}
        await asyncio.to_thread(self.container.reload)
        for name in self.container.attrs["NetworkSettings"]["Networks"]:
            if name != "none":
                net = await asyncio.to_thread(self.client.networks.get, name)
                await asyncio.to_thread(net.disconnect, self.container)
