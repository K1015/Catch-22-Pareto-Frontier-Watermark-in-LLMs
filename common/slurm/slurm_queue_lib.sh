#!/bin/bash
set -euo pipefail

bounded_cap() {
  local requested="$1"
  local maximum="$2"
  local label="$3"
  if [[ ! "$requested" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid $label cap: $requested" >&2
    return 1
  fi
  if ((requested > maximum)); then
    echo "Refusing $label cap $requested above hard maximum $maximum; using $maximum." >&2
    requested="$maximum"
  fi
  echo "$requested"
}

gpu_partition_cap() {
  bounded_cap "${CATCH22_SLURM_MAX_GPU_JOBS:-${GPU_PARALLEL_CAP:-4}}" 4 gpu
}

gpu_short_partition_cap() {
  bounded_cap "${CATCH22_SLURM_MAX_GPU_SHORT_JOBS:-${GPU_SHORT_PARALLEL_CAP:-2}}" 2 gpu-short
}

short_partition_cap() {
  bounded_cap "${CATCH22_SLURM_MAX_CPU_JOBS:-${SHORT_PARALLEL_CAP:-8}}" 8 short
}

active_partition_job_count() {
  local partition="$1"
  squeue -u "${USER}" -h -t RUNNING,CONFIGURING,COMPLETING -o "%P" | awk -v target="$partition" '$1 == target {count += 1} END {print count + 0}'
}

submitted_partition_job_count() {
  local partition="$1"
  # -r expands compact job arrays so QOS submit limits are counted per task,
  # including jobs that are pending on dependencies or scheduler priority.
  squeue -r -u "${USER}" -h -t PENDING,RUNNING,CONFIGURING,COMPLETING -o "%P" \
    | awk -v target="$partition" '$1 == target {count += 1} END {print count + 0}'
}

wait_for_partition_slots() {
  local partition="$1"
  local cap="$2"
  local required="$3"
  local poll_seconds="${4:-20}"
  [[ "$required" =~ ^[1-9][0-9]*$ && "$required" -le "$cap" ]] || {
    echo "Invalid required $partition slot count: required=$required cap=$cap" >&2
    return 1
  }

  while true; do
    local submitted
    submitted="$(submitted_partition_job_count "$partition")"
    if (( submitted + required <= cap )); then
      break
    fi
    echo "Waiting for $partition submit slots: submitted=$submitted required=$required cap=$cap" >&2
    sleep "$poll_seconds"
  done
}

wait_for_partition_headroom() {
  local partition="$1"
  local cap="$2"
  local poll_seconds="${3:-20}"

  while true; do
    local active
    active="$(active_partition_job_count "$partition")"
    if (( active < cap )); then
      break
    fi
    echo "Waiting for $partition headroom: active=$active cap=$cap" >&2
    sleep "$poll_seconds"
  done
}

submit_with_headroom() {
  local partition="$1"
  local cap="$2"
  shift 2
  wait_for_partition_headroom "$partition" "$cap"
  "$@"
}

join_afterok() {
  local ids=()
  local item
  for item in "$@"; do
    [[ -n "$item" ]] && ids+=("$item")
  done
  if ((${#ids[@]} == 0)); then
    echo ""
    return
  fi
  local IFS=:
  echo "afterok:${ids[*]}"
}
