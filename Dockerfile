FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# System libraries required for headless MuJoCo rendering (OSMesa / OpenGL)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libosmesa6-dev \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Compile bytecode for faster startup and keep venv inside /app/.venv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install dependencies first for layer caching
COPY pyproject.toml ./
RUN uv sync --no-install-project

# Copy application code
COPY . .
RUN uv sync

EXPOSE 8080

CMD ["uv", "run", "main.py"]
