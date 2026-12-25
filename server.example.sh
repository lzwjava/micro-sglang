#!/usr/bin/env bash
# Template for server.sh — copy to server.sh and fill in your own values.
#   cp server.example.sh server.sh && chmod +x server.sh
# server.sh is gitignored so your host/port stays private.
#
# Forwards localhost:8080 -> the remote server's port 8000, e.g. a vast.ai box:
#   ssh -p <instance_port> root@<instance_host> -L 8080:localhost:8000
set -euo pipefail

SSH_PORT="${SSH_PORT:-22}"
SSH_USER="${SSH_USER:-root}"
SSH_HOST="${SSH_HOST:-example.com}"
LOCAL_PORT="${LOCAL_PORT:-8080}"
REMOTE_PORT="${REMOTE_PORT:-8000}"

ssh -p "$SSH_PORT" "$SSH_USER@$SSH_HOST" -L "$LOCAL_PORT:localhost:$REMOTE_PORT" "$@"
