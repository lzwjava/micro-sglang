#!/bin/bash
# Cloudflare named tunnel -> sglang.lzwjava.com -> micro-sglang :10201
# ingress (remote-managed, cloudflare-side): sglang.lzwjava.com -> http://localhost:10201
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"

TOKEN=$(cat /etc/cloudflared/sglang.token)

exec /opt/instance-tools/bin/cloudflared tunnel \
  --no-autoupdate \
  --metrics 127.0.0.1:20252 \
  run --token "$TOKEN"
