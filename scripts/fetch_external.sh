#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Clone the upstream watermark method repositories into $CATCH22_EXTERNAL_DIR
# at pinned commits. These provide the genuine SemStamp / PMark /
# HeavyWater / SimplexWater implementations that the pipeline adapts.
#
# Usage:
#   source env.sh
#   scripts/fetch_external.sh
#
# The external/ directory is git-ignored; re-running is idempotent.
# ---------------------------------------------------------------------------
set -euo pipefail

# Load configuration if the caller did not already source it.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ -z "${CATCH22_EXTERNAL_DIR:-}" ]]; then
  if [[ -f "$REPO_ROOT/env.sh" ]]; then source "$REPO_ROOT/env.sh"; else source "$REPO_ROOT/env.example.sh"; fi
fi

EXTERNAL_DIR="${CATCH22_EXTERNAL_DIR:-$REPO_ROOT/external}"
mkdir -p "$EXTERNAL_DIR"

# name|url|pinned-commit
REPOS=(
  "SemStamp|https://github.com/abehou/SemStamp|97db73d11fd80f376a02b0a604d500627622f7e6"
  "PMark|https://github.com/PMark-repo/PMark|75140fe7142f88c51ba50984d9eb07f44f5961b3"
  "HeavyWater_SimplexWater|https://github.com/DorTsur/HeavyWater_SimplexWater|5be1467810f607e0f844fe7ce57a6214c92d6160"
)

# Adaptations applied on top of the pinned commits (patches/external/<name>.patch):
#   PMark    - first-sentence candidate extraction and a per-candidate token cap,
#              matching the authors' API generation path.
#   SemStamp - device-aware LSH mask and generator, non-empty accept mask.
#   HeavyWater_SimplexWater - one host synchronization per detection (same scores).
# The experiments were run with these patches applied.
PATCH_DIR="$REPO_ROOT/patches/external"
apply_patch() {
  local name="$1" dest="$2" patch="$PATCH_DIR/$1.patch"
  if [[ ! -f "$patch" ]]; then
    echo "[fetch_external] ERROR: missing $patch; the experiments require it" >&2
    exit 1
  fi
  if git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
    echo "[fetch_external] $name: local patch already applied"
  else
    git -C "$dest" apply "$patch"
    echo "[fetch_external] $name: applied $(basename "$patch")"
  fi
}

clone_pinned() {
  local name="$1" url="$2" commit="$3"
  local dest="$EXTERNAL_DIR/$name"
  if [[ -d "$dest/.git" ]]; then
    echo "[fetch_external] $name already present -> checking out $commit"
    git -C "$dest" fetch --quiet origin || true
  else
    echo "[fetch_external] cloning $name from $url"
    git clone --quiet "$url" "$dest"
  fi
  git -C "$dest" checkout --quiet "$commit"
  # SemStamp ships its evaluation data as a submodule.
  if [[ -f "$dest/.gitmodules" ]]; then
    git -C "$dest" submodule update --init --recursive --quiet || \
      echo "[fetch_external] WARN: submodule init failed for $name (data-only, usually optional)"
  fi
  apply_patch "$name" "$dest"
  echo "[fetch_external] $name @ $(git -C "$dest" rev-parse --short HEAD)"
}

for spec in "${REPOS[@]}"; do
  IFS='|' read -r name url commit <<<"$spec"
  clone_pinned "$name" "$url" "$commit"
done

echo "[fetch_external] Done. Upstream repos are in $EXTERNAL_DIR"
echo "[fetch_external] Install their Python requirements into the same environment, e.g.:"
echo "                 pip install -r $EXTERNAL_DIR/SemStamp/requirements.txt"
