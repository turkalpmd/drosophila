#!/bin/bash
# Improved graph model, informed by the measured bottlenecks:
#   * input nodes: the builder's arbitrary first 1,024 optic neurons have mean
#     out-degree 6.5, 135 with no outgoing synapse at all, and only 883/1,024
#     reach the readout within 4 hops. `best_optic` picks the 1,024 optic neurons
#     that are actually wired to the readout: mean out-degree 22.6, none dead,
#     all reaching the readout within 2 hops.
#   * readout pooling: the hub has mean in-degree 104 and averaging all 2,347 of
#     its nodes buries the few the image reaches (their deviation is 5% of the
#     optic lobe's). Attention pooling lets the model weight them.
#   * encoder skip: makes the no-graph model a strict special case, so the graph's
#     contribution is additive and the comparison is nested.
set -u
cd "$(dirname "$0")/.."
while pgrep -f "run_v2_queue3.sh" > /dev/null; do sleep 60; done
while pgrep -f "experiments/train_v2.py" > /dev/null; do sleep 30; done
sleep 10

run () {
  name=$1; shift
  [ -f "runs/$name/results.json" ] && { echo "SKIP $name"; return 0; }
  while pgrep -f "experiments/train_v2.py" > /dev/null; do sleep 30; done
  echo "=== $(date +%H:%M) START $name ==="
  python3 -u experiments/train_v2.py --run-name "$name" "$@" > "runs/$name.log" 2>&1
  echo "=== $(date +%H:%M) DONE $name rc=$? ==="
  grep -E "MEAN image" "runs/$name.log" | tail -1
}

G="--encoder densenet121 --hidden 128 --layers 4 --seed 0 --workers 8 --patience 4 --batch-size 16 --epochs 14 --graph banc80k"

run v2_banc_bestoptic     $G --inject best_optic                                   # input fix only
run v2_banc_bestoptic_att $G --inject best_optic --readout attention                # + attention readout
run v2_banc_full          $G --inject best_optic --readout attention --encoder-skip # + nested skip path
run v2_dn121_banc_rows    $G --inject rows                                          # old buggy injection, last

echo "=== $(date +%H:%M) QUEUE 4 COMPLETE ==="
python3 scripts/compare_v2_runs.py
