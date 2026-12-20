#!/usr/bin/env bash
set -uo pipefail
source /home/chenrq/miniforge3/bin/activate gnn270
cd /home/data/lulei/graphsummary01
export PYTHON_BIN="$(which python)"
export CUDA_VISIBLE_DEVICES=1

run_with_retry() {
  local name="$1"
  local logfile="$2"
  shift 2
  local attempt=1
  while (( attempt <= 3 )); do
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Starting $name (attempt $attempt/3)" | tee -a "$logfile"
    if "$@" 2>&1 | tee -a "$logfile"; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Finished $name" | tee -a "$logfile"
      return 0
    fi
    local rc=${PIPESTATUS[0]}
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $name failed with exit=$rc (attempt $attempt/3)" | tee -a "$logfile"
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $name exit=$rc attempt=$attempt" >> exp_mgmt/ERROR_LOG.md
    (( attempt++ ))
    sleep 5
  done
  return 1
}

run_with_retry "e3_pilot" "exp_mgmt/logs/e3_pilot.log" bash run_5090.sh e3 --profile pilot
run_with_retry "e4_pilot" "exp_mgmt/logs/e4_pilot.log" bash run_5090.sh e4 --profile pilot
run_with_retry "report_pilot" "exp_mgmt/logs/report_pilot.log" bash run_5090.sh report --profile pilot
run_with_retry "plot_pilot" "exp_mgmt/logs/plot_pilot.log" bash run_5090.sh plot --profile pilot

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] ALL_PILOT_DONE" | tee -a exp_mgmt/logs/pipeline.log
