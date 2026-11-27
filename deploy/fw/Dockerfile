# Zone firewall/router. tcpdump is also used by the pcap sidecar (same image, different entrypoint).
FROM alpine:3.20
RUN apk add --no-cache iptables tcpdump
COPY rules.sh /rules.sh
ENTRYPOINT ["/bin/sh", "/rules.sh"]
