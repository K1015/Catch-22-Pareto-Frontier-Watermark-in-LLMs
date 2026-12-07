#!/usr/bin/env bash
# Catch-22 container entry point. Mounts:
#   /data/results  results trees (the shipped artifacts/results, or a fresh run's output)
#   /hf_cache      Hugging Face hub cache holding models--<org>--<name>/ (tokenizers at least)
set -euo pipefail
cd /opt/catch22
RESULTS="${CATCH22_RESULTS_DIR:-/data/results}"
cmd="${1:-help}"; shift || true
for kv in "$@"; do [[ "$kv" == *=* ]] && export "${kv?}"; done

run_tests() {
  python -m unittest discover -s tests -t . -v
}
run_verify() {
  mkdir -p "$RESULTS/verification"
  local status=0
  for spec in "llama2_entropy_strata/low|meta-llama/Llama-2-7b-hf" "llama2_entropy_strata/high|meta-llama/Llama-2-7b-hf" \
              "mistral7b_entropy_strata/low|mistralai/Mistral-7B-v0.1" "mistral7b_entropy_strata/high|mistralai/Mistral-7B-v0.1"; do
    IFS='|' read -r tree tok <<<"$spec"
    [[ -d "$RESULTS/$tree" ]] || { echo "skip $tree (not mounted)"; continue; }
    python scripts/verify_evaluations.py --tree "$RESULTS/$tree" --tokenizer-model "$tok" \
      --report "$RESULTS/verification/evaluations_${tree//\//_}.json" | tail -1 || status=1
  done
  return $status
}
run_hybrid() { RESULTS="$RESULTS" bash scripts/run_hybrid_experiment.sh; }
run_tables() { python scripts/render_lfqa_tables.py --results "$RESULTS"; }

# The CPU-side commands read only cached tokenizers; keep them offline.
case "$cmd" in
  test|verify|hybrid|tables|all) export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" ;;
esac

case "$cmd" in
  test)     run_tests ;;
  verify)   run_verify ;;
  hybrid)   run_hybrid ;;
  tables)   run_tables ;;
  all)      run_tests && run_verify && run_hybrid && run_tables ;;
  pipeline) bash scripts/run_strata_pipeline.sh ;;                 # GPU image; MODEL=llama2|mistral ARM=low|high
  rescore)  python scripts/verify_rescoring.py "$@" ;;             # GPU image; see --help
  shell)    exec bash ;;
  *) cat <<'USAGE'
usage: docker run ... catch22:<cpu|gpu> <command> [KEY=VALUE ...]
  test        unit tests (detector invariants, hybrid rule, pipeline checks)
  verify      re-run the evaluator on the shipped scored rows; must reproduce every evaluation
  hybrid      the paper's hybrid selection rule on both models' LFQA prompt sets
  tables      render reports/lfqa_tables.{md,tex}
  all         test + verify + hybrid + tables (CPU)
  pipeline    full run for one arm on a GPU: MODEL=llama2|mistral ARM=low|high [METHODS="..."]
  rescore     re-score stored rows with this code (GPU): --tree ... --method ... --manifest ...
  shell       interactive shell
USAGE
  ;;
esac
