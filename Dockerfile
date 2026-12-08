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
COPY evals/questions.json evals/test_questions.json ./evals/
# The filings to download on the first start (the data itself is not in the image)
COPY data/manifest.csv ./manifest.csv

# First start: download the filings and build the financial facts into /app/data (a volume);
# then the app (run from backend/, it resolves ../frontend and ../data) embeds the filings
EXPOSE 8000
CMD ["sh", "scripts/docker_start.sh"]
