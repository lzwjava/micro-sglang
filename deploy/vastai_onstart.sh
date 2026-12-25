#!/usr/bin/env bash
# vast.ai "On-start script" for micro-sglang.
#
# Paste this into the instance's On-start script field (or run it by hand at the
# top of a fresh instance). Edit REPO / MODEL / ports as needed, then from your
# laptop create a tunnel and open http://localhost:8080/ :
#
#   ssh -p <instance_port> root@<instance_host> -L 8080:localhost:8000
#
set -uo pipefail

REPO="${REPO:-https://github.com/lzwjava/micro-sglang.git}"
WORKDIR="${WORKDIR:-/workspace}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
PORT="${PORT:-8000}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-0}"          # 0 = auto from free GPU memory
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
LOG="${LOG:-$WORKDIR/micro-sglang.log}"

set -e
mkdir -p "$WORKDIR"
cd "$WORKDIR"

if [ ! -d micro-sglang ]; then
  git clone "$REPO" micro-sglang
fi
cd micro-sglang

python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt

echo "[micro-sglang] starting server on port $PORT -> $LOG"
nohup python -m micro_sglang serve \
  --model "$MODEL" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --mem-fraction-static "$MEM_FRACTION_STATIC" \
  --max-total-tokens "$MAX_TOTAL_TOKENS" \
  >> "$LOG" 2>&1 &

sleep 5
tail -n 20 "$LOG"
