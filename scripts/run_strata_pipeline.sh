#!/usr/bin/env bash
# End-to-end run for one model and one LFQA prompt set on a single GPU node
# (inside the Docker image or any machine with the pinned environment).
#
#   MODEL=llama2|mistral   ARM=low|high   [METHODS="unigram hcw cgw kgw simplexwater pmark"]
#   scripts/run_strata_pipeline.sh
#
# Stages (each is resumable and skipped when its output is complete):
#   A  vanilla generation on the 487-prompt reserve pool + entropy selection (only when the
#      arm's negatives are absent; the shipped prompt sets and negatives make this optional)
#   1  watermarked generation        common/run_generation.py
#   2  frozen paper-v1 attacks       common/run_attack_suite.py (negatives first, with a rate gate)
#   3  detection                     common/score_outputs.py
#   4  evaluation                    common/evaluate_outputs.py (keyless metric: legacy-unigram)
#   5  hybrid selection              common/paper_hybrid_rule.py
# The SLURM wrappers in common/slurm/ are plain bash and are called directly here, so the
# arguments are exactly the ones the cluster runs used.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CATCH22_ROOT="${CATCH22_ROOT:-$ROOT}"
# shellcheck source=/dev/null
source "$ROOT/common/slurm/hpc_env.sh"
MODEL="${MODEL:?MODEL=llama2|mistral}"; ARM="${ARM:?ARM=low|high}"
METHODS="${METHODS:-unigram hcw cgw kgw simplexwater pmark}"
ATTACKS="dipper opt wm-removal synonym backtranslation"
N="${N:-150}"
RESULTS="${CATCH22_RESULTS_DIR:-$ROOT/results}"
case "$MODEL" in
  llama2)  TREE=llama2_entropy_strata;    TOK=meta-llama/Llama-2-7b-hf;  PROMPT_DIR=data/LFQA_entropy ;;
  mistral) TREE=mistral7b_entropy_strata; TOK=mistralai/Mistral-7B-v0.1; PROMPT_DIR=data/LFQA_entropy_mistral ;;
  *) echo "MODEL must be llama2 or mistral" >&2; exit 1 ;;
esac
MF="$ROOT/experiments/$TREE/manifest.json"
PROFILE="$ROOT/experiments/attack_profiles/frozen_attack_profiles_paper_v1.json"
SRC=meta-llama/Llama-2-7b-hf   # edit rates are controlled and measured in Llama-2 tokens for both models
R="$RESULTS/$TREE/$ARM"; PROMPTS="$ROOT/$PROMPT_DIR/$ARM.jsonl"; VAN="$R/vanilla/raw/clean.jsonl"
rows() { [[ -s "$1" ]] && wc -l < "$1" | tr -d ' ' || echo 0; }
log() { echo "[$(date +%H:%M:%S)] $*"; }
attack_env() {
  case "$1" in
    dipper) echo "ATTACK_MODEL=kalpeshk2011/dipper-paraphraser-xxl" ;;
    opt|wm-removal) echo "ATTACK_MODEL=facebook/opt-2.7b" ;;
    backtranslation) echo "FORWARD_MODEL=Helsinki-NLP/opus-mt-en-fr BACKWARD_MODEL=Helsinki-NLP/opus-mt-fr-en" ;;
  esac
}
target() { case "$1" in dipper) echo 0.25 ;; backtranslation) echo 0.42 ;; *) echo 0.15 ;; esac; }

# ---- A: negatives / prompt sets ---------------------------------------------------------
if (( $(rows "$VAN") < N )); then
  POOL_VAN="$RESULTS/$TREE/pool/vanilla/raw/clean.jsonl"
  if (( $(rows "$POOL_VAN") < 487 )); then
    log "stage A: vanilla generation on the reserve pool"
    MANIFEST="$MF" METHOD=vanilla INPUT_FILE="$ROOT/data/LFQA_v2/reserve.jsonl" OUTPUT_FILE="$POOL_VAN" \
      SUMMARY_FILE="$RESULTS/$TREE/pool/vanilla/summary/clean_generation.json" NUM_SAMPLES=487 RESUME=1 \
      bash "$ROOT/common/slurm/run_generation_gpu.sh"
  fi
  python3 "$ROOT/scripts/select_entropy_strata.py" --pool-vanilla "$POOL_VAN" --prompts-out "$ROOT/$PROMPT_DIR" \
    --results "$RESULTS/$TREE" --k "$N"
fi

# ---- 1: watermarked generation ------------------------------------------------------------
for m in $METHODS; do
  out="$R/$m/raw/clean.jsonl"
  (( $(rows "$out") >= N )) && continue
  log "generate $m"
  MANIFEST="$MF" METHOD="$m" INPUT_FILE="$PROMPTS" OUTPUT_FILE="$out" SUMMARY_FILE="$R/$m/summary/clean_generation.json" \
    NUM_SAMPLES="$N" RESUME=1 BATCH_SAVE=$([[ $m == pmark ]] && echo 1 || echo 5) bash "$ROOT/common/slurm/run_generation_gpu.sh"
done

# ---- 2: attacks (negatives + rate gate, then positives) --------------------------------------
for a in $ATTACKS; do
  nd="$R/negatives/$a"
  if (( $(rows "$nd/negative_attacked.jsonl") < N )); then
    log "attack $a on negatives"
    env $(attack_env "$a") MANIFEST="$MF" SOURCE_MODEL="$SRC" ATTACK_PROFILE_FILE="$PROFILE" REQUIRE_FROZEN_PROFILE=1 \
      ATTACK_NAME="$a" INPUT_FILE="$VAN" OUTPUT_FILE="$nd/negative_attacked.jsonl" SUMMARY_FILE="$nd/negative_summary.json" \
      NUM_SAMPLES="$N" bash "$ROOT/common/slurm/run_attack_gpu.sh"
  fi
  python3 - "$nd" "$(target "$a")" <<'PYG'
import json, sys
nd, tgt = sys.argv[1], float(sys.argv[2])
eps = float(json.load(open(f"{nd}/negative_summary.json"))["mean_realized_edit_rate"])
ok = abs(eps - tgt) <= 0.05
json.dump({"realized": eps, "target": tgt, "tolerance": 0.05, "pass": ok}, open(f"{nd}/gate.json", "w"), indent=1)
print(f"rate gate {nd}: realized {eps:.4f} target {tgt} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PYG
  for m in $METHODS; do
    ad="$R/$m/attacks/$a"
    (( $(rows "$ad/positive_attacked.jsonl") >= N )) && continue
    log "attack $a on $m"
    env $(attack_env "$a") MANIFEST="$MF" SOURCE_MODEL="$SRC" ATTACK_PROFILE_FILE="$PROFILE" REQUIRE_FROZEN_PROFILE=1 \
      ATTACK_NAME="$a" INPUT_FILE="$R/$m/raw/clean.jsonl" OUTPUT_FILE="$ad/positive_attacked.jsonl" \
      SUMMARY_FILE="$ad/positive_summary.json" NUM_SAMPLES="$N" bash "$ROOT/common/slurm/run_attack_gpu.sh"
  done
done

# ---- 3 + 4: detection and evaluation ---------------------------------------------------------
export PMARK_HF_BATCH_SIZE="${PMARK_HF_BATCH_SIZE:-16}"
for m in $METHODS; do
  for c in none $ATTACKS; do
    if [[ $c == none ]]; then pin="$R/$m/raw/clean.jsonl"; nin="$VAN"
    else pin="$R/$m/attacks/$c/positive_attacked.jsonl"; nin="$R/negatives/$c/negative_attacked.jsonl"; fi
    sdir="$R/$m/scored/$c"; mkdir -p "$sdir" "$R/$m/evaluations"
    for side in positive negative; do
      in=$pin; [[ $side == negative ]] && in=$nin
      (( $(rows "$sdir/${side}_scored.jsonl") >= N )) && continue
      log "score $m/$c/$side"
      python3 "$ROOT/common/score_outputs.py" --manifest "$MF" --method "$m" --input-file "$in" \
        --output-file "$sdir/${side}_scored.jsonl" --summary-file "$sdir/${side}_summary.json" \
        --seed 1234 --batch-save $([[ $m == pmark ]] && echo 1 || echo 5) --torch-dtype float16 --resume
    done
    [[ -s "$R/$m/evaluations/$c.json" ]] && continue
    POSITIVE_FILE="$sdir/positive_scored.jsonl" NEGATIVE_FILE="$sdir/negative_scored.jsonl" CALIBRATION_FILE="$VAN" \
      TOKENIZER_MODEL="$TOK" OUTPUT_JSON="$R/$m/evaluations/$c.json" CONDITION_LABEL="$c" \
      bash "$ROOT/common/slurm/run_eval_short.sh"
  done
done

# ---- 5: hybrid selection ------------------------------------------------------------------
python3 "$ROOT/common/paper_hybrid_rule.py" --tree "$R" --tokenizer-model "$TOK" --output "$R/paper_hybrid_rule.json"
log "done: $R"
