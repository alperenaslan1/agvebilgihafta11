#!/bin/sh
# Started as root only to add static routes to the other zones (needs NET_ADMIN).
# Then drops to uid 10001 with an empty capability bounding set and runs the service.
# ROUTES="<subnet>=<gateway> ..."; "default=<gw>" sets the default route via fw, so edge/infer reach nothing but what fw allows.
set -eu
if [ "$(id -u)" = 0 ]; then
  for r in ${ROUTES:-}; do
    ip route replace "${r%=*}" via "${r#*=}"
  done
  exec setpriv --reuid=10001 --regid=10001 --clear-groups --inh-caps=-all --bounding-set=-all -- "$@"
fi
exec "$@"
