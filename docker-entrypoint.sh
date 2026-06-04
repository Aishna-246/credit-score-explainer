#!/bin/bash
set -e

echo "Starting backend..."
uvicorn backend.main:app --host 0.0.0.0 --port 8000 &

echo "Starting frontend..."
exec streamlit run app/app.py --server.port 8501 --server.address 0.0.0.0
