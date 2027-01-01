#!/bin/sh
# Chooses which service this container runs, so the host never has to parse a
# start command. SERVICE=ui runs the Streamlit page; anything else runs the API.
# Render (and most hosts) set $PORT; default to 8000 locally.
set -e
PORT="${PORT:-8000}"

if [ "$SERVICE" = "ui" ]; then
  exec streamlit run demo_page.py --server.port "$PORT" --server.address 0.0.0.0 --server.headless true
else
  exec uvicorn main:app --host 0.0.0.0 --port "$PORT"
fi
