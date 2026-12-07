#!/bin/bash
#SBATCH --job-name=c22_verify
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mem=48GB
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Re-score a sample of stored rows per method with this code (scripts/verify_rescoring.py).
# Required env: TREE (results tree), MANIFEST, METHODS; optional CONDITIONS, N, WORKDIR.
# Separate METHODS / CONDITIONS with ':' (sbatch --export splits on commas).
# Example:
#   sbatch -p <gpu-partition> --export=ALL,TREE=$CATCH22_RESULTS_DIR/llama2_entropy_strata/low,\
#     MANIFEST=experiments/llama2_entropy_strata/manifest.json,METHODS=unigram:hcw scripts/slurm/verify_rescoring.sbatch
set -uo pipefail
ROOT="${CATCH22_ROOT:?source env.sh first}"
# shellcheck source=/dev/null
source "$ROOT/common/slurm/hpc_env.sh"
export PYTHONUNBUFFERED=1 PMARK_HF_BATCH_SIZE="${PMARK_HF_BATCH_SIZE:-16}"
WORKDIR="${WORKDIR:-$ROOT/outputs/verify_rescoring/$(basename "$(dirname "$TREE")")_$(basename "$TREE")}"
status=0
IFS=':,' read -r -a methods <<<"${METHODS:?METHODS is required}"
CONDITIONS="${CONDITIONS:-none:dipper}"
for m in "${methods[@]}"; do
  n="${N:-20}"; [[ "$m" == pmark ]] && n="${N_PMARK:-4}"
  python3 "$ROOT/scripts/verify_rescoring.py" --tree "${TREE:?TREE is required}" --method "$m" \
    --manifest "${MANIFEST:?MANIFEST is required}" --conditions "${CONDITIONS//:/,}" --n "$n" \
    --workdir "$WORKDIR" ${AUXILIARY_MODEL:+--auxiliary-model "$AUXILIARY_MODEL"} || status=1
done
exit $status
