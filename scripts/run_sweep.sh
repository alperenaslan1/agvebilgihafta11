#!/usr/bin/env bash
# Resumable sweep. Usage: bash scripts/run_sweep.sh [--quick]
# Runs with a model.pt already present are skipped. Any failure stops the script.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
FLWR=.venv/Scripts/flwr
ROOT=$(pwd -W 2>/dev/null || pwd)   # absolute Windows-style path (ruling R12)

if [[ "${1:-}" == "--quick" ]]; then
  OUT=results_quick; R=2; E=1; CEP=1; SEEDS="0"; SCHEMES="a0.1"
else
  OUT=results; R=30; E=2; CEP=20; SEEDS="0 1 2"; SCHEMES="iid a0.1 a0.5 a1.0"
fi
mkdir -p "$OUT"
[[ -f "$OUT/timings.csv" ]] || echo "run_id,seconds" > "$OUT/timings.csv"

timed() {  # timed <run_id> <cmd...>: skip if done, else run, check model.pt, log seconds
  local id=$1; shift
  if [[ -f "$OUT/$id/model.pt" ]]; then echo "skip $id"; return; fi
  echo "run $id"; local t0=$SECONDS
  "$@"
  [[ -f "$OUT/$id/model.pt" ]] || { echo "FAIL: $OUT/$id/model.pt missing" >&2; exit 1; }
  echo "$id,$((SECONDS - t0))" >> "$OUT/timings.csv"
}

fl() {  # fl <strategy> <model> <scheme> <mu> <seed>
  local s=$1 m=$2 sc=$3 mu=$4 seed=$5
  local id; id=$($PY -c "print(f'{\"$s\"}_{\"$m\"}_{\"$sc\"}_mu{float($mu)}_s{$seed}')")
  timed "$id" "$FLWR" run . --run-config "num-server-rounds=$R local-epochs=$E model='$m' strategy='$s' mu=$mu scheme='$sc' seed=$seed num-clients=10 min-clients=10 data-dir='$ROOT/data/processed' out-dir='$ROOT/$OUT'" --federation-config "num-supernodes=10 client-resources-num-cpus=1" --stream
}

# 1. centralized baselines
for m in mlp gru; do for s in $SEEDS; do
  timed "central_${m}_s$s" $PY -m fliot.centralized --model $m --seed $s --epochs $CEP --data data/processed --out "$OUT"
done; done

# 2. mu sweep
for mu in 0.001 0.01 0.1; do fl fedprox mlp a0.1 $mu 0; done

# 3. mu selection
MU=$($PY -m fliot.select_mu --results "$OUT")
echo "mu_star=$MU"

# 4. main grid
for m in mlp gru; do for sc in $SCHEMES; do for s in $SEEDS; do
  fl fedavg $m $sc 0.0 $s
  fl fedprox $m $sc $MU $s
done; done; done
echo "sweep done"
