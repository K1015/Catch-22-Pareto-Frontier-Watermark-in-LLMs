#!/usr/bin/env bash
# Hybrid selection with the paper's rule (common/paper_hybrid_rule.py) on the LFQA prompt
# sets of both models. CPU only. Paths are relative to the repository root.
#
#   RESULTS=<dir holding llama2_entropy_strata/ and mistral7b_entropy_strata/>  (default artifacts/results)
#   OUT=<output dir>                                                             (default $RESULTS/hybrid_paper_rule)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
RESULTS="${RESULTS:-artifacts/results}"
OUT="${OUT:-$RESULTS/hybrid_paper_rule}"
export PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}"

# name | tree | tokenizer
ARMS=(
  "llama2_low|llama2_entropy_strata/low|meta-llama/Llama-2-7b-hf"
  "llama2_high|llama2_entropy_strata/high|meta-llama/Llama-2-7b-hf"
  "mistral_low|mistral7b_entropy_strata/low|mistralai/Mistral-7B-v0.1"
  "mistral_high|mistral7b_entropy_strata/high|mistralai/Mistral-7B-v0.1"
)
for spec in "${ARMS[@]}"; do
  IFS='|' read -r name tree tok <<<"$spec"
  [[ -d "$RESULTS/$tree" ]] || { echo "[hybrid] skip $name ($RESULTS/$tree not found)"; continue; }
  mkdir -p "$OUT/$name"
  python3 common/paper_hybrid_rule.py --tree "$RESULTS/$tree" --tokenizer-model "$tok" \
    --exclude-schemes pmark_len30 --output "$OUT/$name/paper_rule.json" > "$OUT/$name/paper_rule.txt" 2>&1
  echo "[hybrid] $name -> $OUT/$name/paper_rule.json"
done
