#!/bin/sh
# SuperNode for partition $1 (0..4 of a0.1_n5_s0). Connects to fleet-gw at 10.20.0.10:9092 through fw.
# Default: TLS verified against the demo CA + node-auth private key pre-registered on the SuperLink.
# FL_INSECURE=1 is used only by docker-compose.insecure.yml for the S6 pcap comparison.
set -eu
if [ "${FL_INSECURE:-0}" = 1 ]; then
  set -- --insecure --node-config "partition-id=$1"
else
  set -- --root-certificates /certs/ca.crt --auth-supernode-private-key /certs/node.key \
         --node-config "partition-id=$1"
fi
exec flower-supernode --superlink 10.20.0.10:9092 --isolation subprocess "$@"
