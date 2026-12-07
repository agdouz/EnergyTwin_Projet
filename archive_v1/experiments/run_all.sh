#!/usr/bin/env bash
# Runs every complementary experiment after the main notebook (models/ must exist).
# Four chains in parallel (A, B part 1, B part 2, other buildings), each limited to 4 CPU threads.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/c/ProgramData/anaconda3/python.exe}
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 OMP_NUM_THREADS=4 LOKY_MAX_CPU_COUNT=4 TF_CPP_MIN_LOG_LEVEL=3
mkdir -p logs
chain() {
  key=$1; shift
  for s in "$@"; do
    echo "$(date +%H:%M:%S) start $s $key" >> logs/progress.log
    $PY experiments/$s.py $key > logs/${s}_$key.log 2>&1
    echo "$(date +%H:%M:%S) end   $s $key (exit $?)" >> logs/progress.log
  done
}
chain A exp1_walkforward exp9_uncertainty exp2_attention_ablation exp5_features exp8_alerts exp7_losses exp13_case_study exp10_robustness exp6_horizons exp3_more_models exp4_random_search &
chain B exp1_walkforward exp9_uncertainty exp5_features exp8_alerts exp10_robustness exp13_case_study exp6_horizons &
chain B exp2_attention_ablation exp7_losses exp3_more_models exp4_random_search &
chain - exp11_more_buildings &
wait
echo "$(date +%H:%M:%S) ALL DONE" >> logs/progress.log
