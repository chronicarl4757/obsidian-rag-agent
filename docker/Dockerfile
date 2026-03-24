FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

COPY pyproject.toml .
RUN uv sync

COPY src/ ./src/
COPY .env.example .env

ENV PYTHONPATH=/app
ENV KIMI_API_KEY=""
ENV OBSIDIAN_VAULT_PATH="/vault"

EXPOSE 8000

CMD ["uv", "run", "python", "-m", "src.mcp_server"]
