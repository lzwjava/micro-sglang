#!/bin/bash
# cloudflared watchdog: restarts a named tunnel whose /ready endpoint stops
# answering. On this shared vast.ai host the container's egress occasionally
# freezes (QUIC handshakes time out, Cloudflare serves Error 1033) and
# cloudflared can sit in a reconnect backoff for minutes; this bounces it.
#
# Thresholds: 3 consecutive failures at 60 s -> restart, then 10 min cooldown.
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"

INTERVAL="${WATCHDOG_INTERVAL:-60}"
FAILS_MAX="${WATCHDOG_FAILS:-3}"
COOLDOWN="${WATCHDOG_COOLDOWN:-600}"

# program -> cloudflared metrics port (/ready returns 200 while connected)
PROGS="cloudflared-chat cloudflared-vllm cloudflared-sglang cloudflared-flux"
port_of() {
  case "$1" in
    cloudflared-chat)   echo 20250 ;;
    cloudflared-vllm)   echo 20251 ;;
    cloudflared-sglang) echo 20252 ;;
    cloudflared-flux)   echo 20253 ;;
  esac
}

declare -A fails=() last_restart=()
echo "$(date -Is) watchdog up: interval=${INTERVAL}s threshold=${FAILS_MAX} cooldown=${COOLDOWN}s"

while true; do
  for prog in $PROGS; do
    port=$(port_of "$prog")
    now=$(date +%s)
    if curl -sf -m 5 -o /dev/null "http://127.0.0.1:${port}/ready"; then
      if [ "${fails[$prog]:-0}" -gt 0 ]; then
        echo "$(date -Is) ${prog}: recovered"
      fi
      fails[$prog]=0
      continue
    fi

    fails[$prog]=$(( ${fails[$prog]:-0} + 1 ))
    echo "$(date -Is) ${prog}: /ready failed on port ${port} (${fails[$prog]}/${FAILS_MAX})"
    if [ "${fails[$prog]}" -lt "$FAILS_MAX" ]; then
      continue
    fi

    since=$(( now - ${last_restart[$prog]:-0} ))
    if [ "$since" -lt "$COOLDOWN" ]; then
      echo "$(date -Is) ${prog}: still down, restart suppressed (cooldown ${since}/${COOLDOWN}s)"
      continue
    fi

    echo "$(date -Is) ${prog}: restarting tunnel"
    supervisorctl restart "$prog" || echo "$(date -Is) ${prog}: supervisorctl restart failed"
    last_restart[$prog]=$now
    fails[$prog]=0
  done
  sleep "$INTERVAL"
done
