FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
COPY pyproject.toml uv.lock ./
RUN uv sync --no-dev

RUN test -x /app/.venv/bin/python && /app/.venv/bin/python -c "import sqlalchemy"

COPY . .

EXPOSE 8501

CMD ["uv", "run", "--no-sync", "streamlit", "run", "app/web.py", "--server.address=0.0.0.0", "--server.port=8501"]