#!/bin/bash
#SBATCH --partition=short
#SBATCH --time=08:00:00
#SBATCH --job-name=catch22_render
#SBATCH --mem=16GB
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

ROOT="${CATCH22_ROOT:?source env.sh first}"
# shellcheck source=/dev/null
source "$ROOT/common/slurm/hpc_env.sh"

MANIFEST="${MANIFEST:?MANIFEST is required}"
RESULTS_ROOT="${RESULTS_ROOT:-}"
OUTPUT_TEX="${OUTPUT_TEX:-}"
OUTPUT_JSON="${OUTPUT_JSON:-}"

if [[ -z "$RESULTS_ROOT" ]]; then
  subdir="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["results_subdir"])' "$MANIFEST")"
  RESULTS_ROOT="${CATCH22_RESULTS_DIR:-$ROOT/results}/$subdir"
fi
RUN_HYBRID="${RUN_HYBRID:-$(python3 -c 'import json,sys; print(int("hybrid" in json.load(open(sys.argv[1]))["methods"]))' "$MANIFEST")}"
if [[ "$RUN_HYBRID" == "1" ]]; then
  tokenizer="${MODEL_NAME:-$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_name"])' "$MANIFEST")}"
  attacks="${ATTACKS:-$(python3 -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["attacks"]))' "$MANIFEST")}"
  sample_count="${NUM_SAMPLES:-$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["num_samples"])' "$MANIFEST")}"
  split="${HYBRID_SPLIT:-$((sample_count / 2))}"
  if ((split < 1 || split >= sample_count)); then
    echo "Hybrid selection needs samples on both sides of the split." >&2
    exit 1
  fi
  python3 "$ROOT/common/paper_hybrid_rule.py" --tree "$RESULTS_ROOT" \
    --tokenizer-model "$tokenizer" --attacks "$attacks" --split "$split" \
    --output "$RESULTS_ROOT/hybrid/paper_rule.json"
fi

cmd=(python3 "$ROOT/common/render_tables.py" --manifest "$MANIFEST")
[[ -n "$RESULTS_ROOT" ]] && cmd+=(--results-root "$RESULTS_ROOT")
[[ -n "$OUTPUT_TEX" ]] && cmd+=(--output-tex "$OUTPUT_TEX")
[[ -n "$OUTPUT_JSON" ]] && cmd+=(--output-json "$OUTPUT_JSON")
"${cmd[@]}"

