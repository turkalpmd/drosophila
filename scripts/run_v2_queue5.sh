#!/bin/bash
# Retrained graph model, with the three fixes the measurements pointed at, then
# the incremental runs that attribute the change, then the paused control arms.
set -u
cd "$(dirname "$0")/.."
mkdir -p runs

run () {
  name=$1; shift
  [ -f "runs/$name/results.json" ] && { echo "SKIP $name (finished)"; return 0; }
  while pgrep -f "experiments/train_v2.py" > /dev/null; do sleep 30; done
  sleep 5
  echo "=== $(date +%H:%M) START $name ==="
  python3 -u experiments/train_v2.py --run-name "$name" "$@" > "runs/$name.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && { echo "=== $(date +%H:%M) FAILED $name rc=$rc ==="; tail -n 12 "runs/$name.log"; return 1; }
  echo "=== $(date +%H:%M) DONE $name ==="
  grep -E "MEAN image" "runs/$name.log" | tail -1
}

G="--encoder densenet121 --hidden 128 --layers 4 --seed 0 --workers 8 --patience 4 --batch-size 16 --epochs 14 --graph banc80k"

# headline: every fix at once
run v2_banc_full          $G --inject best_optic --readout attention --encoder-skip
# attribution: one fix at a time
run v2_banc_bestoptic     $G --inject best_optic
run v2_banc_bestoptic_att $G --inject best_optic --readout attention
# controls that were paused or still pending
run v2_dn121_random       --encoder densenet121 --hidden 128 --layers 4 --seed 0 --workers 8 \
                          --patience 4 --batch-size 16 --epochs 14 --graph random80k \
                          --inject idx_visual --resume
run v2_abl_binaryhead     --encoder densenet121 --hidden 128 --layers 4 --seed 0 --workers 8 \
                          --patience 4 --batch-size 64 --epochs 20 --head binary
run v2_dn121_banc_rows    $G --inject rows

echo "=== $(date +%H:%M) QUEUE 5 COMPLETE ==="
python3 scripts/compare_v2_runs.py
