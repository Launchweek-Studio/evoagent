"""The registry-only network: package registries through the proxy, nothing else, then cut."""
from __future__ import annotations

import asyncio
import socket

import pytest

from evoagent.sandbox.docker_sandbox import DockerSandbox

from conftest import IMAGE

PROBE = r'''
import http.client, socket
def connect(target):
    try:
        c = http.client.HTTPConnection("registry-proxy", 3128, timeout=10)
        c.request("CONNECT", target)
        return str(c.getresponse().status)
    except Exception as e:
        return type(e).__name__
try:
    socket.create_connection(("1.1.1.1", 443), 3)
    direct = "open"
except Exception as e:
    direct = type(e).__name__
print(connect("example.com:443"), connect("pypi.org:22"), direct)
'''


def online() -> bool:
    try:
        socket.create_connection(("pypi.org", 443), 3).close()
        return True
    except OSError:
        return False


def test_registry_mode_allows_only_registries_and_is_cut_cleanly(docker_client):
    async def go():
        async with DockerSandbox(IMAGE, network="registry", client=docker_client,
                                 labels={"evoagent.test": "registry"}) as box:
            during = (await box.exec(["python", "-c", PROBE], 60)).output.split()
            nets_during = await box.networks()
            pip = (await box.exec("pip download --no-deps -q -d /tmp/d six==1.17.0", 120)) if online() else None
            await box.disconnect_network()
            after = (await box.exec(["python", "-c", PROBE], 60)).output.split()
            return during, nets_during, pip, after, await box.networks(), box.env
    during, nets_during, pip, after, nets_after, env = asyncio.run(go())
    # A host that is not a registry is refused, a registry on the wrong port is refused,
    # and there is no route out except the proxy.
    assert during[:2] == ["403", "403"] and during[2] != "open"
    assert nets_during == ["evoagent-registry"]
    if pip is not None:
        assert pip.exit_code == 0, pip.output         # pip really installs through the proxy
    assert after[0] == after[1] == "gaierror" and after[2] != "open"  # proxy unreachable once cut
    assert nets_after == [] and env == {}


@pytest.mark.skipif(not online(), reason="needs internet to reach pypi.org")
def test_the_proxy_tunnels_to_an_allowed_registry(docker_client):
    probe = ("import http.client; c = http.client.HTTPConnection('registry-proxy', 3128, timeout=20); "
             "c.request('CONNECT', 'pypi.org:443'); print(c.getresponse().status)")

    async def go():
        async with DockerSandbox(IMAGE, network="registry", client=docker_client,
                                 labels={"evoagent.test": "registry"}) as box:
            return (await box.exec(["python", "-c", probe], 60)).output.strip()
    assert asyncio.run(go()) == "200"


def test_the_proxy_drops_a_client_that_floods_it_with_headers(docker_client):
    flood = ("import socket; s = socket.create_connection(('registry-proxy', 3128), 10); "
             "s.sendall(b'CONNECT pypi.org:443 HTTP/1.1\\r\\n' + b'X: y\\r\\n' * 150 + b'\\r\\n'); "
             "s.settimeout(15); print(repr(s.recv(100)))")

    async def go():
        async with DockerSandbox(IMAGE, network="registry", client=docker_client,
                                 labels={"evoagent.test": "registry"}) as box:
            return (await box.exec(["python", "-c", flood], 60)).output.strip()
    assert asyncio.run(go()) == "b''"   # closed, no tunnel
