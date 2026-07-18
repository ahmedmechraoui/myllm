#!/usr/bin/env bash
# Supervisor for the tokenizer mini-service.
# Restarts index.py if it exits. Logs to /tmp/tokenizer-svc.log.
# Usage: ./supervise.sh   (run in background)

set -u
cd "$(dirname "$0")"

while true; do
  echo "[supervisor] starting tokenizer-service at $(date +%H:%M:%S)..." >> /tmp/tokenizer-svc.log 2>&1
  python3 index.py >> /tmp/tokenizer-svc.log 2>&1
  code=$?
  echo "[supervisor] tokenizer-service exited (code=$code) at $(date +%H:%M:%S); restarting in 2s..." >> /tmp/tokenizer-svc.log 2>&1
  sleep 2
done
