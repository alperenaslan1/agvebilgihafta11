#!/bin/sh
# flwr 1.45 SuperLink serves Fleet, Control and Runtime APIs on ONE HTTP port. It binds loopback :9091 only;
# fleet-gw (same netns) exposes /v1/fleet/ on :9092 and /v1/control/ on :9093.
# ServerApp runs in subprocess isolation, so the Runtime API never leaves loopback.
# FL_INSECURE=1 is used only by docker-compose.insecure.yml for the S6 pcap comparison.
set -eu
if [ "${FL_INSECURE:-0}" = 1 ]; then
  set -- --insecure
else
  set -- --ssl-certfile /certs/server.crt --ssl-keyfile /certs/server.key --ssl-ca-certfile /certs/ca.crt \
         --enable-supernode-auth
fi
# Dependencies are baked into the image; runtime `uv sync` would need internet and a writable rootfs.
exec flower-superlink --host 127.0.0.1 --port 9091 --isolation subprocess \
  --disable-runtime-dependency-installation "$@"
