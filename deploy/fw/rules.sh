#!/bin/sh
# Inter-zone policy: default DROP; only edge -> Fleet API (10.20.0.10:9092) and edge -> inference (10.30.0.10:8000).
# Everything else is logged with prefix FW-DROP and dropped.
set -eu
EDGE=10.10.0.0/24

iptables -P FORWARD DROP
iptables -F FORWARD
iptables -A FORWARD -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
iptables -A FORWARD -s "$EDGE" -d 10.20.0.10 -p tcp --dport 9092 -j ACCEPT
iptables -A FORWARD -s "$EDGE" -d 10.30.0.10 -p tcp --dport 8000 -j ACCEPT
# The LOG target is silent outside the host netns (kernel nf_log_all_netns=0), so drops go to NFLOG
# group 1 and are printed below; `docker logs fw | grep FW-DROP` shows them.
iptables -A FORWARD -j NFLOG --nflog-group 1 --nflog-prefix "FW-DROP "
iptables -A FORWARD -j DROP
iptables -L FORWARD -v -n

# The router must outlive the logger: if the listener dies, keep the container (and its netns/routing) up.
tcpdump -l -n -i nflog:1 2>&1 | while read -r line; do echo "FW-DROP $line"; done \
  || echo "FW-DROP listener failed" >&2
echo "FW-DROP listener exited; fw keeps routing (counters: iptables -L FORWARD -v -n)" >&2
exec tail -f /dev/null   # busybox-safe "sleep forever"
