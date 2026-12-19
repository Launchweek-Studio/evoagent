# One image for dev and eval sandboxes: Python, Node, git, pytest, jest, non-root user.
# Build: docker build -f docker/sandbox.Dockerfile -t evoagent-sandbox:latest docker
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git nodejs npm procps ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "pytest>=8,<9" \
 && npm install -g jest@29 \
 && npm cache clean --force

# uid 1000 matches DockerSandbox(uid=1000), which sets file ownership on copy_in.
RUN useradd --create-home --uid 1000 --shell /bin/bash agent \
 && mkdir -p /work \
 && chown agent:agent /work

USER agent
RUN git config --global user.name agent \
 && git config --global user.email agent@evoagent.local \
 && git config --global init.defaultBranch main

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PAGER=cat \
    GIT_PAGER=cat
WORKDIR /work
CMD ["sleep", "infinity"]
