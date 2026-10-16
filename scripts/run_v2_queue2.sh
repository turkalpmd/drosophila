#!/bin/bash
# Queue, reordered: the cheap single-change ablations run first so the question
# "which change produced the gain" gets a number tonight, then the remaining
# connectome arms.
set -u
cd "$(dirname "$0")/.."
mkdir -p runs

wait_for_gpu () {
  while pgrep -f "experiments/train_v2.py" > /dev/null; do sleep 30; done
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; do sleep 30; done
  sleep 10
}

run () {
  name=$1; shift
  if [ -f "runs/$name/results.json" ]; then echo "SKIP $name (finished)"; return 0; fi
  wait_for_gpu
  echo "=== $(date +%H:%M) START $name ==="
  python3 -u experiments/train_v2.py --run-name "$name" "$@" > "runs/$name.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "=== $(date +%H:%M) FAILED $name (rc=$rc) ==="; tail -n 12 "runs/$name.log"; return 1
  fi
  echo "=== $(date +%H:%M) DONE $name ==="
  grep -E "MEAN image" "runs/$name.log" | tail -1
}

BASE="--encoder densenet121 --hidden 128 --layers 4 --seed 0 --workers 8 --patience 4 --batch-size 64 --epochs 20"

# --- single-change ablations off the full v2 configuration (no graph) ---
# each removes exactly one ingredient, so the drop is that ingredient's contribution
run v2_abl_binaryhead  $BASE --head binary        # regression head -> three independent logits
run v2_abl_noimagenet  $BASE --no-pretrained      # DenseNet-121 trained from scratch
run v2_abl_cnn4        $BASE --encoder cnn4 --no-pretrained   # the old 4-layer scratch encoder
run v2_abl_noclahe     $BASE --no-clahe           # no contrast-limited histogram equalisation

# --- remaining connectome arms ---
GRAPH="--encoder densenet121 --hidden 128 --layers 4 --seed 0 --workers 8 --patience 4 --batch-size 16 --epochs 14"
run v2_dn121_random    $GRAPH --graph random80k --inject idx_visual
run v2_dn121_banc_rows $GRAPH --graph banc80k   --inject rows

echo "=== $(date +%H:%M) QUEUE COMPLETE ==="
python3 scripts/compare_v2_runs.py
