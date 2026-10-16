#!/bin/bash
# Runs requested by the peer review of 3 October 2026 (manuscript/notes/peer_review_2026-10-03.md).
# Finished runs are skipped, so the script can be restarted. Order: cheap and decisive first.
#   nohup setsid bash scripts/run_review_queue.sh > runs/review_queue.log 2>&1 < /dev/null &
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
step () {   # step <marker> <log> <command...>: analysis steps that run once
  marker=$1; log=$2; shift 2
  [ -f "$marker" ] && { echo "SKIP $(basename "$marker")"; return; }
  while busy; do sleep 30; done
  echo "=== $(date '+%d %H:%M') START $(basename "$marker" .done) ==="
  "$@" > "$log" 2>&1 && touch "$marker" || { echo "FAILED $(basename "$marker")"; tail -5 "$log"; }
}
ENC="--encoder densenet121 --hidden 128 --layers 4 --workers 8 --patience 4"
NG="$ENC --batch-size 64 --epochs 20"                                           # no graph, as in the analysis plan
NB="$ENC --batch-size 16 --epochs 14"                                           # no graph, at the budget of the graph arms
GM="$ENC --batch-size 16 --epochs 14 --no-resting --prune --inject idx_visual"  # graph arms of the matched comparison

# 1. weight lesion on the matched connectome models (inference only)
step reports/analysis/lesion_matched.done runs/lesion_matched.log python3 -u scripts/analysis/lesion_matched.py
# 2. no graph at the budget of the graph arms
for k in 0 1 2; do run v2rb_none_s$k $NB --seed $k; done
# 3. positive controls: wirings with a known handicap
for k in 0 1; do run v2c_cut_s$k $GM --graph ctrl_cut --seed $k; done
for p in 03 10 30; do for k in 0 1; do run v2c_thin${p}_s$k $GM --graph ctrl_thin${p}_$k --seed $k; done; done
# 4. third replicate of the connectome and of the compartment-preserving rewiring
run v2r_fly_s2  $GM --graph banc80k --seed 2
run v2r_comp_s2 $GM --graph comp_2  --seed 2
# 5. temporal hold-out (train to 2015, test 2016 to 2018), as planned, plus no graph at the matched budget
run v2t_none  $NG --seed 0 --temporal-holdout
run v2tb_none $NB --seed 0 --temporal-holdout
run v2t_fly   $GM --graph banc80k --seed 0 --temporal-holdout
run v2t_comp  $GM --graph comp_0  --seed 0 --temporal-holdout
step reports/analysis/reservoir_temporal.done runs/reservoir_temporal.log python3 -u experiments/connectome_reservoir_temporal.py
# 6. the two missing degree-preserving replicates (the longest runs)
run v2r_degpres_s1 $GM --graph degpres_1 --seed 1
run v2r_degpres_s2 $GM --graph degpres_2 --seed 2
# 7. lesion again, now with the third connectome model, then every analysis, figure and document
rm -f reports/analysis/lesion_matched.done
step reports/analysis/lesion_matched.done runs/lesion_matched.log python3 -u scripts/analysis/lesion_matched.py
echo "=== $(date '+%d %H:%M') REVIEW QUEUE COMPLETE ==="
bash scripts/finalize_manuscript.sh
