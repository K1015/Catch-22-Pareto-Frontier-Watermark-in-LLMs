#!/bin/bash
# ---------------------------------------------------------------------------
# Shared environment for all SLURM launchers.
#
# Every path here comes from the CATCH22_* variables defined in the repo-root
# `env.sh` (copied from `env.example.sh`). Nothing is hard-coded to a specific
# user, cluster, or filesystem. Source `env.sh` in your shell before you
# submit jobs; SLURM propagates the variables to the job via `--export=ALL`.
# ---------------------------------------------------------------------------
set -euo pipefail

# Self-locate the repository root if CATCH22_ROOT was not already exported.
_hpc_env_dir="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
: "${CATCH22_ROOT:=$(cd "$_hpc_env_dir/../.." && pwd)}"

# Load user configuration (env.sh preferred; fall back to the tracked example).
if [[ -f "$CATCH22_ROOT/env.sh" ]]; then
  # shellcheck source=/dev/null
  source "$CATCH22_ROOT/env.sh"
elif [[ -f "$CATCH22_ROOT/env.example.sh" ]]; then
  # shellcheck source=/dev/null
  source "$CATCH22_ROOT/env.example.sh"
fi

ROOT="$CATCH22_ROOT"
cd "$ROOT"

# Optional conda activation (skipped cleanly if not configured / not present).
if [[ -n "${CATCH22_CONDA_SH:-}" && -f "${CATCH22_CONDA_SH}" ]]; then
  # shellcheck source=/dev/null
  source "${CATCH22_CONDA_SH}"
  conda activate "${CATCH22_CONDA_ENV:-catch22}" || true
fi

export HF_HOME="${CATCH22_HF_CACHE:-$ROOT/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME}"
export HF_CACHE="${HF_CACHE:-$HF_HOME}"

# Optional exact-stack lock (see common/exact_stack.py). When required, every
# model reference resolves to a frozen local snapshot and the Hub is never contacted.
EXACT_STACK_FILE="${EXACT_STACK_FILE:-${CATCH22_EXACT_STACK_FILE:-}}"
REQUIRE_EXACT_STACK="${REQUIRE_EXACT_STACK:-${CATCH22_REQUIRE_EXACT_STACK:-0}}"
if [[ "$REQUIRE_EXACT_STACK" == "1" ]]; then
  if [[ -z "$EXACT_STACK_FILE" || ! -s "$EXACT_STACK_FILE" ]]; then
    echo "Strict execution requires a non-empty exact-stack lock: ${EXACT_STACK_FILE:-unset}" >&2
    exit 1
  fi
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi
export EXACT_STACK_FILE REQUIRE_EXACT_STACK
export CATCH22_EXACT_STACK_FILE="$EXACT_STACK_FILE"
export CATCH22_REQUIRE_EXACT_STACK="$REQUIRE_EXACT_STACK"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export TRANSFORMERS_NO_TF="${TRANSFORMERS_NO_TF:-1}"
export USE_TF="${USE_TF:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_FLOAT32_MATMUL_PRECISION="${TORCH_FLOAT32_MATMUL_PRECISION:-high}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "${CATCH22_LOG_DIR:-$ROOT/logs}"
