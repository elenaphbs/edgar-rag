FROM python:3.13-slim

# uv for dependency management (same tool as local development)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
# Show startup progress (filing ingestion) in docker logs right away
ENV PYTHONUNBUFFERED=1

# Install dependencies first so code changes don't invalidate this layer
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY backend ./backend
COPY frontend ./frontend
COPY scripts ./scripts
COPY evals/questions.json ./evals/questions.json

# The app resolves ../frontend and ../data relative to backend/
WORKDIR /app/backend
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
