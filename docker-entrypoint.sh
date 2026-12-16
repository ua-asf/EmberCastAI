#!/usr/bin/env bash
# usage: docker run embercast <command> [args...]
set -euo pipefail

cmd="${1:-api}"; shift || true

case "$cmd" in
  api)
    exec uvicorn api:app --host 0.0.0.0 --port "${PORT:-8000}" "$@"
    ;;
  pipeline)
    exec python3 /app/pipeline.py "$@"
    ;;
  device)
    exec python3 /app/model.py  # which gpus this container can see
    ;;
  shell|bash)
    exec bash "$@"
    ;;
  *)
    exec "$cmd" "$@"
    ;;
esac
