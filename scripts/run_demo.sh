#!/usr/bin/env bash
# Distributed FL demo (deploy/docker-compose.yml) and evidence for scenarios S4, S5, S6, S8.
# Usage: bash scripts/run_demo.sh {up|s4|s5|s6|s8|down}
#   up      demo certs + SuperNode keys, MLP ONNX model, compose up, SuperNode key registration
#   sN      run one scenario; writes evidence/sN.json (+ logs/pcaps under evidence/)
#   down    stop and remove the deployment (evidence/ and results_demo/ are kept)
# Run order used for the report: up, s4, s5, s6, s8, down.
set -euo pipefail
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1  # keep /container/paths intact in Git Bash
PY=.venv/Scripts/python; [[ -x $PY ]] || PY=.venv/bin/python
FLWR=.venv/Scripts/flwr; [[ -x $FLWR ]] || FLWR=.venv/bin/flwr
ROOT=$(pwd -W 2>/dev/null || pwd)   # absolute Windows-style path for the Windows python/flwr
CERTS=deploy/certs/out
# Separate Flower CLI config: the default ~/.flwr "local" simulation federation used by run_sweep.sh stays untouched.
export FLWR_HOME="$ROOT/$CERTS/flwr-home"
RUN_DIR=results_demo/fedavg_mlp_a0.1_mu0.0_s0
INSECURE=""   # non-empty only between `up insecure` and the next `down` (S6)

dc() { docker compose -f deploy/docker-compose.yml ${INSECURE:+-f deploy/docker-compose.insecure.yml} "$@"; }
conn() { if [[ -n $INSECURE ]]; then echo docker-insecure; else echo docker; fi; }

wait_for() {  # wait_for <ERE> <seconds> <file>...: true once the pattern shows up in any file
  local re=$1 n=$2 t; shift 2
  for ((t = 0; t < n; t++)); do grep -Eqs "$re" "$@" && return 0; sleep 1; done
  return 1
}

evidence() {  # evidence <ID> <true|false> <expected> <actual> <artifact>... -> evidence/<id>.json (Task 8 schema)
  printf '%s\n' "$@" | "$PY" -c '
import json, sys
a = sys.stdin.buffer.read().decode("utf-8").split("\n")[:-1]
ok = a[1] == "true"
d = {"id": a[0], "expected": a[2], "actual": a[3], "passed": ok, "artifacts": a[4:]}
open(f"evidence/{a[0].lower()}.json", "w").write(json.dumps(d, indent=2) + "\n")
print(f"{a[0]}: passed={ok} | {a[3]}")'
}

oneline() { tr -d '\r' | tr '\n' ' ' | cut -c1-200; }

run_fl() {  # run_fl <rounds> <logfile>: FedAvg, MLP, a0.1 over the 5 SuperNode partitions; run log streamed to file
  timeout 2400 "$FLWR" run . "$(conn)" --stream --run-config \
    "num-server-rounds=$1 local-epochs=2 model='mlp' strategy='fedavg' mu=0.0 scheme='a0.1' seed=0 num-clients=5 min-clients=3 data-dir='/data/processed' out-dir='/results' eval-split='val'" \
    > "$2" 2>&1
}

ensure_onnx() {  # demo model for the inference service (results/onnx/ is filled only by the long sweep)
  local m=deploy/inference/model/mlp.onnx
  [[ -f $m ]] && return 0
  mkdir -p "$(dirname "$m")"
  "$PY" -c '
import sys, torch
from fliot.models import build_model
from fliot.onnx_bench import export_onnx
m = build_model("mlp")
m.load_state_dict(torch.load("results/central_mlp_s0/model.pt", weights_only=True))
export_onnx(m, "mlp", sys.argv[1])' "$m"
}

write_flwr_config() {
  mkdir -p "$FLWR_HOME"
  cat > "$FLWR_HOME/config.toml" <<EOF
[superlink]
default = "docker"

[superlink.docker]
address = "127.0.0.1:9093"
root-certificates = "$ROOT/$CERTS/ca.crt"

[superlink.docker-insecure]
address = "127.0.0.1:9093"
insecure = true
EOF
}

control_up() {  # GET /health through fleet-gw :9093 (TLS verified against the demo CA unless insecure)
  "$PY" - "$ROOT/$CERTS/ca.crt" "${INSECURE:+http}" >/dev/null 2>&1 <<'EOF'
import ssl, sys, urllib.request
url = ("http" if sys.argv[2] else "https") + "://127.0.0.1:9093/health"
urllib.request.urlopen(url, timeout=3, context=ssl.create_default_context(cafile=sys.argv[1]))
EOF
}

cmd_up() {
  INSECURE=""
  if [[ ${1:-} == insecure ]]; then INSECURE=1; fi
  [[ -f $CERTS/ca.crt ]] || bash deploy/certs/gen_certs.sh
  ensure_onnx
  write_flwr_config
  mkdir -p evidence results_demo
  dc up -d --build fw superlink fleet-gw tcpdump inference
  local t
  for ((t = 0; t < 90; t++)); do control_up && break; sleep 2; done
  control_up || { echo "SuperLink Control API not reachable on 127.0.0.1:9093" >&2; dc logs superlink fleet-gw >&2; exit 1; }
  if [[ -z $INSECURE ]]; then
    for t in 1 2 3 4 5; do  # node auth: only these five public keys may join
      "$FLWR" supernode register "$CERTS/supernode-$t.pub" docker --name "supernode-$t" \
        || echo "note: supernode-$t key not registered (already registered?)"
    done
  fi
  dc up -d supernode-1 supernode-2 supernode-3 supernode-4 supernode-5
  dc ps
}

cmd_down() { dc --profile rogue down --remove-orphans; }

cmd_s4() {
  local log=evidence/s4_run.log slog=evidence/s4_superlink.log pid rc=0 stopped=0 fails passed=false actual
  rm -rf "$RUN_DIR"
  run_fl 6 "$log" &
  pid=$!
  if wait_for '\[ROUND 3/6\]' 1200 "$log"; then   # round 2 finished: drop 2 of 5 clients mid-training
    docker stop supernode-4 supernode-5
    stopped=1
  fi
  wait "$pid" || rc=$?
  docker logs superlink > "$slog" 2>&1 || true
  docker start supernode-4 supernode-5 >/dev/null || true   # restore for the next scenarios
  fails=$(grep -Eho 'Received [0-9]+ results and [1-9][0-9]* failures' "$log" "$slog" | head -n1 || true)
  if [[ $stopped == 1 && $rc == 0 && -f $RUN_DIR/model.pt ]] && grep -qs '\[ROUND 6/6\]' "$log" "$slog" \
     && grep -qs 'Strategy execution finished' "$log" "$slog"; then
    passed=true
    actual="6/6 tur tamamlandı; 3. tur başında supernode-4 ve supernode-5 durduruldu; ${fails:-hata yanıtı loglanmadı}; model.pt yazıldı"
  else
    actual="Başarısız: durdurma=$stopped, flwr run çıkış kodu=$rc, model.pt $([[ -f $RUN_DIR/model.pt ]] && echo var || echo yok)"
  fi
  evidence S4 "$passed" "Eğitim kalan 3 istemciyle 6. tura kadar sürer, hata vermez" "$actual" \
    "$log" "$slog" "$RUN_DIR/metrics.csv"
}

cmd_s5() {
  local tls_re='CERTIFICATE_VERIFY_FAILED|SSL'   # nocert must fail in the TLS handshake, not on a timeout
  local re='401|412|[Uu]nauthori|[Rr]egistration|[Aa]ctivat|[Ee]rror|[Ff]ail'
  local e1 e2 ok2xx rej passed=false
  dc --profile rogue up -d --no-deps rogue-nocert rogue-nokey
  sleep 30
  for r in rogue-nocert rogue-nokey; do docker logs "$r" > "evidence/s5_$r.log" 2>&1 || true; done
  docker logs fleet-gw > evidence/s5_fleet_gw.log 2>&1 || true
  docker logs superlink > evidence/s5_superlink.log 2>&1 || true
  dc --profile rogue rm -sf rogue-nocert rogue-nokey >/dev/null
  cp evidence/fl_tls.pcap evidence/s5_tls.pcap
  e1=$(grep -Em1 "$tls_re" evidence/s5_rogue-nocert.log | oneline || true)
  e2=$(grep -Em1 "$re" evidence/s5_rogue-nokey.log | oneline || true)
  # Gateway access log: any 2xx answer to a rogue IP (10.10.0.66/67) would mean it got in;
  # rogue-nokey must actually reach the SuperLink and be refused (412 registration/activation, 401 node-auth).
  ok2xx=$(grep -Ec '^10\.10\.0\.6[67] .*" 2[0-9]{2} ' evidence/s5_fleet_gw.log || true)
  rej=$(grep -Ec '^10\.10\.0\.67 .*" (401|412) ' evidence/s5_fleet_gw.log || true)
  if [[ -n $e1 && -n $e2 && $ok2xx == 0 && $rej -gt 0 ]]; then passed=true; fi
  evidence S5 "$passed" "Sertifikasız ve kayıtsız anahtarlı SuperNode 30 sn içinde bağlanamaz; bağlantı reddedilir" \
    "rogue-nocert (CA yok, TLS hatası): ${e1:-TLS hata satırı yok}; rogue-nokey (kayıtsız anahtar): ${e2:-hata satırı yok}; gateway'de rogue-nokey'e 401/412 ret: $rej; rogue'lara 2xx yanıt: $ok2xx" \
    evidence/s5_rogue-nocert.log evidence/s5_rogue-nokey.log evidence/s5_fleet_gw.log evidence/s5_superlink.log evidence/s5_tls.pcap
}

cmd_s6() {
  # flwr 1.45 Fleet API is protobuf over HTTP/1.1 (no gRPC/HTTP2 preface), so the plaintext marker is the request line.
  local mark='POST /v1/fleet/' tls_n ins_n size passed=false
  run_fl 1 evidence/s6_tls_run.log || true
  cp evidence/fl_tls.pcap evidence/s6_tls.pcap
  cmd_down
  cmd_up insecure
  run_fl 1 evidence/s6_insecure_run.log || true
  cp evidence/fl_insecure.pcap evidence/s6_insecure.pcap
  cmd_down
  cmd_up   # back to the secure default
  tls_n=$(grep -a -c "$mark" evidence/s6_tls.pcap || true)
  ins_n=$(grep -a -c "$mark" evidence/s6_insecure.pcap || true)
  size=$(wc -c < evidence/s6_tls.pcap)
  # both 1-round runs must really have finished, otherwise an empty/failed capture would pass vacuously
  if [[ $tls_n == 0 && $ins_n -gt 0 && $size -gt 10000 && $(grep -c 'Strategy execution finished' evidence/s6_tls_run.log) -gt 0 \
        && $(grep -c 'Strategy execution finished' evidence/s6_insecure_run.log) -gt 0 ]]; then passed=true; fi
  evidence S6 "$passed" "TLS'li pcap'te HTTP istek satırı ve protobuf gövdesi okunamaz; TLS'siz pcap'te açık metin görünür" \
    "'$mark' eşleşen satır: TLS pcap=$tls_n ($size bayt), TLS'siz pcap=$ins_n" \
    evidence/s6_tls.pcap evidence/s6_insecure.pcap evidence/s6_tls_run.log evidence/s6_insecure_run.log
}

cmd_s8() {
  local stats ok p50 p95 sp95 acc inet=engellendi ctrl=engellendi drops passed=false
  docker exec -i -u 10001 supernode-1 python - > evidence/s8_predict.log 2>&1 <<'EOF' || true
import json, time, urllib.request
import numpy as np
from fliot.data import CLASSES
sc = json.load(open("/data/processed/scaler.json"))
z = np.load("/data/processed/val.npz")
X = z["X"][:200, 0, :] * np.asarray(sc["scale"]) + np.asarray(sc["mean"])  # raw features; the API scales them
y = z["y_rows"][:200, 0]
rtt, srv, ok, hit = [], [], 0, 0
for i in range(200):
    body = json.dumps({"features": [X[i].tolist()]}).encode()
    req = urllib.request.Request("http://10.30.0.10:8000/predict", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=5) as r:
        out = json.load(r)
        ok += r.status == 200
    rtt.append((time.perf_counter() - t0) * 1e3)
    srv.append(out["latency_ms"])
    hit += out["labels"][0] == CLASSES[int(y[i])]
print(json.dumps({"n": 200, "ok": ok, "p50_ms": round(float(np.percentile(rtt, 50)), 2),
                  "p95_ms": round(float(np.percentile(rtt, 95)), 2),
                  "server_p95_ms": round(float(np.percentile(srv, 95)), 3), "acc": round(hit / 200, 3)}))
EOF
  docker exec -u 10001 supernode-1 curl -sS -m 5 https://1.1.1.1 > evidence/s8_internet.log 2>&1 && inet=açık
  docker exec -u 10001 supernode-1 curl -sS -m 5 -k https://10.20.0.10:9093/health \
    > evidence/s8_control_from_edge.log 2>&1 && ctrl=açık
  docker exec fw iptables -L FORWARD -v -n > evidence/s8_fw_forward.log 2>&1 || true
  docker logs fw 2>&1 | grep '^FW-DROP [0-9]' > evidence/s8_fw_drops.log || true
  drops=$(wc -l < evidence/s8_fw_drops.log)
  stats=$(tail -n1 evidence/s8_predict.log | "$PY" -c '
import json, sys
d = json.loads(sys.stdin.read())
print(d["ok"], d["p50_ms"], d["p95_ms"], d["server_p95_ms"], d["acc"])' 2>/dev/null) || stats="0 - - - -"
  read -r ok p50 p95 sp95 acc <<< "$stats"
  if [[ $ok == 200 && $inet == engellendi && $ctrl == engellendi ]]; then passed=true; fi
  evidence S8 "$passed" "edge→inference tahmini döner (p95 ölçülür); edge→internet ve edge→Control API (:9093) başarısız" \
    "200 istekten $ok başarılı; istemci p50=$p50 ms, p95=$p95 ms; sunucu p95=$sp95 ms; doğruluk=$acc; edge→internet (curl https://1.1.1.1): $inet ($(oneline < evidence/s8_internet.log)); edge→10.20.0.10:9093: $ctrl; FW-DROP satırı: $drops" \
    evidence/s8_predict.log evidence/s8_internet.log evidence/s8_control_from_edge.log evidence/s8_fw_forward.log evidence/s8_fw_drops.log
}

case "${1:-}" in
  up) cmd_up "${2:-}" ;;
  s4 | s5 | s6 | s8 | down) "cmd_$1" ;;
  *) echo "usage: $0 {up|s4|s5|s6|s8|down}" >&2; exit 2 ;;
esac
