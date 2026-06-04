#!/bin/bash
echo "Starting backend..."
uvicorn backend.main:app --reload --port 8000 &
echo "Starting frontend..."
streamlit run app/app.py --server.port 8501
