#!/bin/bash
# Sequential GPU queue for the v2 comparison. Every arm shares the encoder, loss,
# schedule, augmentation and seed; only the graph changes, so a difference is
# attributable to the connectome rather than to five confounded hyper-parameters.
set -u
cd "$(dirname "$0")/.."
mkdir -p runs

wait_for_gpu () {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; do sleep 30; done
  sleep 10
}

run () {
  name=$1; shift
  if [ -f "runs/$name/results.json" ]; then echo "SKIP $name (already finished)"; return 0; fi
  wait_for_gpu
  echo "=== $(date +%H:%M) START $name ==="
  python3 -u experiments/train_v2.py --run-name "$name" "$@" > "runs/$name.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "=== $(date +%H:%M) FAILED $name (rc=$rc) — stopping the queue ==="
    tail -n 15 "runs/$name.log"
    exit $rc
  fi
  echo "=== $(date +%H:%M) DONE $name ==="
  grep -E "MEAN image|MEAN patient" "runs/$name.log" | tail -1
}

COMMON="--encoder densenet121 --hidden 128 --layers 4 --seed 0 --workers 8 --patience 4"

# Arm 2: authentic BANC connectome, image injected into the optic lobe — the wiring
#        the architecture always claimed, and never actually had.
run v2_dn121_banc      $COMMON --graph banc80k   --inject idx_visual --batch-size 16 --epochs 14

# Arm 3: degree-preserving random control, everything else identical.
run v2_dn121_random    $COMMON --graph random80k --inject idx_visual --batch-size 16 --epochs 14

# Arm 4: the old (buggy) injection point, to separate "where the image enters"
#        from "which graph is used".
run v2_dn121_banc_rows $COMMON --graph banc80k   --inject rows       --batch-size 16 --epochs 14

echo "=== $(date +%H:%M) QUEUE COMPLETE ==="
python3 scripts/compare_v2_runs.py
