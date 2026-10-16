#!/bin/bash
# Runs required by the referee report, in the order fixed in
# manuscript/analysis_plan/revision_analysis_plan_2026-09-19.md. Finished runs are skipped.
set -u
cd "$(dirname "$0")/.."
busy () { pgrep -f "experiments/(train_v2|train_graph_probe|connectome_reservoir)" > /dev/null; }
run () {
  name=$1; shift
  [ -f "runs/$name/results.json" ] && { echo "SKIP $name"; return; }
  while busy; do sleep 30; done
  echo "=== $(date '+%d %H:%M') START $name ==="
  python3 -u experiments/train_v2.py --run-name "$name" "$@" > "runs/$name.log" 2>&1 || { echo "FAILED $name"; tail -5 "runs/$name.log"; return; }
  grep -E "MEAN image" "runs/$name.log" | tail -1
}
# 1. reservoir: 99 draws per family, positive control, sign sensitivity
if [ ! -f reports/analysis/reservoir_revision.done ]; then
  echo "=== $(date '+%d %H:%M') START reservoir (99 draws x 3 families) ==="
  python3 -u experiments/connectome_reservoir_revision.py > runs/reservoir_revision.log 2>&1 && touch reports/analysis/reservoir_revision.done
  grep -E "endpoint|control_|bio_" runs/reservoir_revision.log | tail -14
fi
ENC="--encoder densenet121 --hidden 128 --layers 4 --workers 8 --patience 4"
NG="$ENC --batch-size 64 --epochs 20"
GM="$ENC --batch-size 16 --epochs 14 --no-resting --prune --inject idx_visual"
GE="$ENC --batch-size 16 --epochs 14 --inject idx_visual"
# 2. no-graph replicates
for k in 0 1 2; do run v2r_none_s$k $NG --seed $k; done
# 3. matched comparison, interleaved so that partial results stay balanced
for k in 0 1 2; do
  run v2r_fly_s$k     $GM --graph banc80k    --seed $k
  run v2r_comp_s$k    $GM --graph comp_$k    --seed $k
  run v2r_degpres_s$k $GM --graph degpres_$k --seed $k
done
# 4. temporal hold-out
run v2t_none $NG --seed 0 --temporal-holdout
run v2t_fly  $GM --graph banc80k --seed 0 --temporal-holdout
run v2t_comp $GM --graph comp_0  --seed 0 --temporal-holdout
# 5. embedding block SKIPPED (user, 20 Sep
#or k in 1 2; do
# run v2e_fly_s$k     $GE --graph banc80k    --seed $k
# run v2e_degpres_s$k $GE --graph degpres_$k --seed $k
#one
echo "=== $(date '+%d %H:%M') REVISION QUEUE COMPLETE ==="
python3 scripts/analysis/revision_stats.py
