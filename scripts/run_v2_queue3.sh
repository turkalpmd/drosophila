#!/bin/bash
# Retry of the binary-head ablation, which crashed on the first attempt because
# evaluate() assumed every head reports a variance. Waits for queue 2 to finish.
set -u
cd "$(dirname "$0")/.."
while pgrep -f "run_v2_queue2.sh" > /dev/null; do sleep 60; done
while pgrep -f "experiments/train_v2.py" > /dev/null; do sleep 30; done
sleep 10
name=v2_abl_binaryhead
rm -rf "runs/$name"
echo "=== $(date +%H:%M) START $name (retry) ==="
python3 -u experiments/train_v2.py --run-name $name --encoder densenet121 --hidden 128 \
  --layers 4 --seed 0 --workers 8 --patience 4 --batch-size 64 --epochs 20 \
  --head binary > "runs/$name.log" 2>&1
echo "=== $(date +%H:%M) DONE $name rc=$? ==="
grep -E "MEAN image" "runs/$name.log" | tail -1
python3 scripts/compare_v2_runs.py
