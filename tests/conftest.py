import pytest

IMAGE = "evoagent-sandbox:latest"


@pytest.fixture(scope="session")
def docker_client():
    """A Docker client with the sandbox image present, or skip the test."""
    try:
        from evoagent.sandbox.docker_sandbox import docker_client as connect
        client = connect()
        client.images.get(IMAGE)
    except Exception as exc:  # no daemon, no CLI, or image not built
        pytest.skip(f"Docker sandbox unavailable ({exc!r}); build it with "
                    f"`docker build -f docker/sandbox.Dockerfile -t {IMAGE} docker`")
    return client


@pytest.fixture(scope="session", autouse=True)
def _remove_registry_proxy_we_started():
    """Gate tests start the shared registry proxy; remove it afterwards unless it was
    already running before the session."""
    try:
        from evoagent.sandbox.docker_sandbox import PROXY_NAME, docker_client as connect
        client = connect()
        existed = bool(client.containers.list(all=True, filters={"name": PROXY_NAME}))
    except Exception:
        yield
        return
    yield
    if not existed:
        from evoagent.sandbox.docker_sandbox import remove_registry
        remove_registry(client)
