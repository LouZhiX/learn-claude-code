#!/bin/bash
# Quick start script for Agent Sandbox
# Usage: ./start.sh [port]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PORT="${1:-8080}"

# Activate venv if exists
if [ -d "$PROJECT_ROOT/.venv" ]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi

# Check .env
if [ ! -f "$PROJECT_ROOT/.env" ]; then
    echo "❌ .env file not found. Copy .env.example and configure your API key."
    echo "   cp $PROJECT_ROOT/.env.example $PROJECT_ROOT/.env"
    exit 1
fi

# Start
echo "🚀 Starting Agent Sandbox on port $PORT..."
cd "$PROJECT_ROOT"
python agents/deploy/app.py --port "$PORT" --work-dir "$PROJECT_ROOT"
