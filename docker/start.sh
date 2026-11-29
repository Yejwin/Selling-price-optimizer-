#!/bin/sh
# Start the API in the background and the Streamlit UI in the foreground (container stays up with the UI).
set -e
uvicorn api.main:app --host 0.0.0.0 --port "${API_PORT:-8000}" &
exec streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port "${PORT:-8501}" \
    --server.headless true --browser.gatherUsageStats false
