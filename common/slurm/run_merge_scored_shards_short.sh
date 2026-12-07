#!/bin/bash
#SBATCH --partition=short
#SBATCH --time=08:00:00
#SBATCH --job-name=catch22_merge_score
#SBATCH --mem=32GB
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

ROOT="${CATCH22_ROOT:?source env.sh first}"
# shellcheck source=/dev/null
source "$ROOT/common/slurm/hpc_env.sh"

INPUT_DIR="${INPUT_DIR:?INPUT_DIR is required}"
OUTPUT_FILE="${OUTPUT_FILE:?OUTPUT_FILE is required}"
SUMMARY_FILE="${SUMMARY_FILE:?SUMMARY_FILE is required}"
EXPECTED_TOTAL="${EXPECTED_TOTAL:-}"
EXPECTED_IDS_FILE="${EXPECTED_IDS_FILE:-}"
REQUIRE_PROTOCOL_SAMPLE_IDS="${REQUIRE_PROTOCOL_SAMPLE_IDS:-0}"

cmd=(
  python3 "$ROOT/common/merge_scored_shards.py"
  --input-dir "$INPUT_DIR"
  --output-file "$OUTPUT_FILE"
  --summary-file "$SUMMARY_FILE"
)
if [[ -n "$EXPECTED_TOTAL" ]]; then
  cmd+=(--expected-total "$EXPECTED_TOTAL")
fi
if [[ -n "$EXPECTED_IDS_FILE" ]]; then
  cmd+=(--expected-ids-file "$EXPECTED_IDS_FILE")
fi
if [[ "$REQUIRE_PROTOCOL_SAMPLE_IDS" == "1" ]]; then
  cmd+=(--require-protocol-sample-ids)
fi
"${cmd[@]}"
