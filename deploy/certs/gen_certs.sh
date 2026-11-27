#!/usr/bin/env bash
# Demo PKI for the 3-zone deployment, written to deploy/certs/out/ (gitignored, never committed).
#   ca.crt/ca.key        demo CA (ca.key is never mounted into any container)
#   server.crt/.key      SuperLink TLS cert, served by fleet-gw (:9092 edge, :9093 host) and the SuperLink itself (loopback :9091)
#   supernode-N[.pub]    SuperNode auth key pairs (OpenSSH ECDSA P-384, the format flwr 1.45 loads)
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash would rewrite "/CN=..." into a Windows path
OUT="$(cd "$(dirname "$0")" && pwd)/out"
mkdir -p "$OUT"
cd "$OUT"

openssl req -x509 -newkey rsa:4096 -sha256 -days 365 -nodes \
  -keyout ca.key -out ca.crt -subj "/CN=fliot-demo-ca" 2>/dev/null

# SAN: superlink/10.20.0.10 for the edge zone; localhost/127.0.0.1 because flwr 1.45's SuperExec
# reaches the Runtime API on loopback with TLS, and the host CLI uses the 127.0.0.1:9093 publish.
cat > server.ext <<'EOF'
subjectAltName = DNS:superlink, IP:10.20.0.10, DNS:localhost, IP:127.0.0.1
basicConstraints = CA:FALSE
keyUsage = digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
EOF
openssl req -newkey rsa:4096 -nodes -keyout server.key -out server.csr -subj "/CN=superlink" 2>/dev/null
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out server.crt -days 365 -sha256 -extfile server.ext 2>/dev/null
rm -f server.csr server.ext

for i in 1 2 3 4 5; do
  rm -f "supernode-$i" "supernode-$i.pub"
  ssh-keygen -q -t ecdsa -b 384 -N "" -C "supernode-$i" -f "supernode-$i"
done
echo "certs and keys written to $OUT"
