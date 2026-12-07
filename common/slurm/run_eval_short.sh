#!/bin/bash
#SBATCH --partition=short
#SBATCH --time=08:00:00
#SBATCH --job-name=catch22_eval
#SBATCH --mem=32GB
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

ROOT="${CATCH22_ROOT:?source env.sh first}"
# shellcheck source=/dev/null
source "$ROOT/common/slurm/hpc_env.sh"

POSITIVE_FILE="${POSITIVE_FILE:?POSITIVE_FILE is required}"
NEGATIVE_FILE="${NEGATIVE_FILE:?NEGATIVE_FILE is required}"
CALIBRATION_FILE="${CALIBRATION_FILE:?CALIBRATION_FILE is required}"
KEYLESS_NULL_A_FILE="${KEYLESS_NULL_A_FILE:-}"
KEYLESS_NULL_B_FILE="${KEYLESS_NULL_B_FILE:-}"
KEYLESS_METRIC="${KEYLESS_METRIC:-legacy-unigram}"
TOKENIZER_MODEL="${TOKENIZER_MODEL:?TOKENIZER_MODEL is required}"
OUTPUT_JSON="${OUTPUT_JSON:?OUTPUT_JSON is required}"
OUTPUT_CSV="${OUTPUT_CSV:-}"
CONDITION_LABEL="${CONDITION_LABEL:-}"
Z_SCORE_DEFINITION="${Z_SCORE_DEFINITION:-mean-standardized}"
REQUIRE_DISJOINT_CALIBRATION="${REQUIRE_DISJOINT_CALIBRATION:-0}"
REQUIRE_PROTOCOL_SAMPLE_IDS="${REQUIRE_PROTOCOL_SAMPLE_IDS:-0}"
MULTIPLICITY_TESTS="${MULTIPLICITY_TESTS:-1}"
TARGET_FPR="${TARGET_FPR:-0.01}"

cmd=(
  python3 "$ROOT/common/evaluate_outputs.py"
  --positive-file "$POSITIVE_FILE"
  --negative-file "$NEGATIVE_FILE"
  --keyless-calibration-file "$CALIBRATION_FILE"
  --tokenizer-model "$TOKENIZER_MODEL"
  --output-json "$OUTPUT_JSON"
  --z-score-definition "$Z_SCORE_DEFINITION"
  --multiplicity-tests "$MULTIPLICITY_TESTS"
  --target-fpr "$TARGET_FPR"
  --keyless-metric "$KEYLESS_METRIC"
)
[[ "$REQUIRE_DISJOINT_CALIBRATION" == "1" ]] && cmd+=(--require-disjoint-calibration)
[[ "$REQUIRE_PROTOCOL_SAMPLE_IDS" == "1" ]] && cmd+=(--require-protocol-sample-ids)
[[ -n "$OUTPUT_CSV" ]] && cmd+=(--output-csv "$OUTPUT_CSV")
[[ -n "$CONDITION_LABEL" ]] && cmd+=(--condition-label "$CONDITION_LABEL")
[[ -n "$KEYLESS_NULL_A_FILE" ]] && cmd+=(--keyless-null-a-file "$KEYLESS_NULL_A_FILE")
[[ -n "$KEYLESS_NULL_B_FILE" ]] && cmd+=(--keyless-null-b-file "$KEYLESS_NULL_B_FILE")
"${cmd[@]}"
