#!/bin/bash
#SBATCH --partition=short
#SBATCH --time=08:00:00
#SBATCH --job-name=catch22_stage_assets
#SBATCH --mem=32GB
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

ROOT="${CATCH22_ROOT:?source env.sh first}"
# shellcheck source=/dev/null
source "$ROOT/common/slurm/hpc_env.sh"

HF_CACHE="${HF_CACHE:-$HF_HOME}"
OUTPUT_JSON="${OUTPUT_JSON:-$ROOT/results/asset_stage_summary.json}"
BERT_SCORE_VERSION="${BERT_SCORE_VERSION:-0.3.13}"
EXACT_STACK_SPEC="${EXACT_STACK_SPEC:-}"

verify_bert_score() {
  python3 - "$BERT_SCORE_VERSION" <<'PY'
from importlib.metadata import version
import sys

required = sys.argv[1]
try:
    installed = version("bert-score")
    import bert_score  # noqa: F401
    from bert_score.utils import model2layers
except Exception as exc:
    print(f"bert-score runtime check failed: {exc}", file=sys.stderr)
    raise SystemExit(1)

if installed != required:
    print(f"bert-score version mismatch: found {installed}, require {required}", file=sys.stderr)
    raise SystemExit(1)
if "roberta-large" not in model2layers:
    print("bert-score does not expose the required roberta-large layer mapping", file=sys.stderr)
    raise SystemExit(1)
print(f"bert-score runtime ready: version={installed}")
PY
}

ensure_bert_score() {
  if verify_bert_score; then
    return
  fi
  echo "Installing bert-score==$BERT_SCORE_VERSION into $CATCH22_PYTHON_TARGET"
  python3 -m pip install \
    --disable-pip-version-check \
    --no-deps \
    --upgrade \
    --target "$CATCH22_PYTHON_TARGET" \
    "bert-score==$BERT_SCORE_VERSION"
  verify_bert_score
}

if command -v flock >/dev/null 2>&1; then
  (
    flock -w 900 9 || { echo "Timed out waiting for the bert-score install lock." >&2; exit 1; }
    ensure_bert_score
  ) 9>"$CATCH22_PYTHON_TARGET/.bert_score_install.lock"
else
  ensure_bert_score
fi

stage_cmd=(
  python3 "$ROOT/common/stage_attack_assets.py"
  --hf-cache "$HF_CACHE"
  --output-json "$OUTPUT_JSON"
)
[[ -n "$EXACT_STACK_SPEC" ]] && stage_cmd+=(--exact-stack-spec "$EXACT_STACK_SPEC")
[[ -n "$EXACT_STACK_FILE" ]] && stage_cmd+=(--exact-stack-file "$EXACT_STACK_FILE")
"${stage_cmd[@]}"
