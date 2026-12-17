FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libosmesa6-dev \
    libgl1 \
    libglib2.0-0 \
    git \
    gosu \
    && rm -rf /var/lib/apt/lists/*

ARG USERNAME=appuser
ARG USER_UID=1000
ARG USER_GID=1000

RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m -s /bin/bash $USERNAME \
    && mkdir -p /app /app/.venv \
    && chown -R $USER_UID:$USER_GID /app

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

USER $USERNAME
COPY --chown=$USER_UID:$USER_GID pyproject.toml ./
RUN uv sync --no-install-project

USER root
COPY --chmod=755 <<'EOF' /usr/local/bin/entrypoint.sh
#!/usr/bin/env bash
set -e

HOST_UID=$(stat -c '%u' /app)

if [ "$HOST_UID" != "0" ] && [ "$HOST_UID" != "$(id -u appuser)" ]; then
    usermod -o -u "$HOST_UID" appuser
    chown -R "$HOST_UID":1000 /home/appuser
    if [ -d /app/.venv ] && [ "$(stat -c '%u' /app/.venv)" != "$HOST_UID" ]; then
        chown -R "$HOST_UID":1000 /app/.venv
    fi
fi

if [ "$HOST_UID" = "0" ]; then
    exec "$@"
else
    exec gosu appuser "$@"
fi
EOF

EXPOSE 8080 8090
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["sleep", "infinity"]