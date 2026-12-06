#!/bin/bash

# Check if backend directory exists
if [ ! -d "backend" ]; then
    echo "Error: backend directory not found"
    exit 1
fi

echo "Starting EdgarRAG..."
echo "Make sure Qwen is being served (e.g. Ollama: ollama pull qwen3:8b) and .env sets LLM_PROVIDER=local"

# Start Weaviate
docker compose up -d weaviate

# Change to backend directory and start the server
cd backend && uv run uvicorn app:app --reload --port 8000
