# Reproduce the hybrid-selection results

This guide replays the prepared paper-rule hybrid experiment on a CPU. It
checks 24 selections across two models, two prompt groups, and six edit
conditions, then regenerates the three result reports.

The public bundle is text-free. It contains detector scores, per-row surprisal
values, calibration statistics, and measured edit and semantic-flip rates.
The replay recomputes the selection scores, family and scheme choices, and
split metrics from these inputs. Original answers and discussion metadata
remain outside the distribution. Tokenizer scoring, model generation, and
attacks are separate parts of the original experiment.

## 1. Get and check the bundle

Download the three assets from the [hybrid-replay-v2 release](https://github.com/K1015/Catch-22-Pareto-Frontier-Watermark-in-LLMs/releases/tag/hybrid-replay-v2).
Use the code from that release tag so the replay code matches the bundle.

From the repository root:

```bash
mkdir -p artifacts/bundles
BUNDLE_URL=https://github.com/K1015/Catch-22-Pareto-Frontier-Watermark-in-LLMs/releases/download/hybrid-replay-v2
for name in catch22-hybrid-replay-v2.tar.gz catch22-hybrid-replay-v2.tar.gz.sha256 catch22-hybrid-replay-v2.manifest.json; do
  curl --fail --location --retry 3 "$BUNDLE_URL/$name" -o "artifacts/bundles/$name"
done
(cd artifacts/bundles && shasum -a 256 -c catch22-hybrid-replay-v2.tar.gz.sha256)
tar -xzf artifacts/bundles/catch22-hybrid-replay-v2.tar.gz -C artifacts
python3 scripts/hybrid_replay_bundle.py verify \
  --bundle artifacts/catch22-hybrid-replay-v2
```

On Linux, `sha256sum -c` can replace `shasum -a 256 -c`. The verifier uses only
Python's standard library and requires Python 3.10 or later. It checks every
payload file, all four cohorts, 150 evaluation records, and 45,000 numeric rows.

## 2. Build the replay image

```bash
docker build -f docker/Dockerfile.replay -t catch22:replay .
```

Building requires internet access to obtain Python packages. The image pins
Python 3.11.7, NumPy 1.26.4, SciPy 1.11.4, and scikit-learn 1.8.0. Replay needs
no GPU, tokenizer downloads, model weights, or account credentials.

## 3. Replay offline

Choose a new, empty output directory:

```bash
mkdir -p artifacts/hybrid-replay-run
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/artifacts/catch22-hybrid-replay-v2:/bundle:ro" \
  -v "$PWD/artifacts/hybrid-replay-run:/replay" \
  catch22:replay replay --bundle /bundle --output /replay
```

Expected final line:

```text
PASS: 24 hybrid selections match; all three reports are byte-identical.
```

The output directory contains:

- `replay-summary.json`: integrity checks and pass status.
- `hybrid_paper_rule/<cohort>/paper_rule.json`: recomputed selections and metrics.
- `reports/lfqa_tables.md`, `reports/lfqa_tables.tex`, and
  `reports/hybrid_selection.md`: regenerated reports.

Each numeric report value must match its reference at relative and absolute
tolerance `1e-9`. The three formatted reports must match byte for byte. Missing
or changed inputs and different results cause a nonzero exit status. The input
bundle is mounted read-only.

See the [validation record](hybrid_replay_validation.md) for the completed
local test and the archive checksum.

## Experiment scope

The selection schemes are KGW, Unigram, HCW, SimplexWater, PMark, and CGW. Each
of the four model/entropy cohorts has 150 positive and 150 negative records
per condition. The conditions are clean text, DIPPER, OPT-2.7B,
watermark-removal, synonym substitution, and back-translation.

Stage two uses rows 0–74 to choose a scheme. The output also reports the
selected scheme's metrics on rows 75–149 and on all 150 rows. Per-row detector
scores and surprisal values are retained so these split metrics are recomputed.
The token and semantic-flip measurements were derived from the original text
before packaging; their numeric values are supplied in the bundle.

The bundle preserves the prepared October 12 tables. It includes six extra
PMark length-control evaluation records for completeness. The prepared hybrid
rule excludes `pmark_len30` and uses its original PMark setting. The later
cross-family comparison and the 500-prompt experiments are separate results.

## Paths and privacy

Repository and bundle paths are relative. `$PWD` supplies the current checkout
location when Docker mounts it. `/bundle`, `/replay`, and `/opt/catch22` are
fixed locations inside the container, not paths on the author's computer.

The public bundle contains no answers, prompts, discussion posts, email
addresses, phone numbers, host names, or personal filesystem paths. The
original records stay in private local storage. Public paper citations and
upstream credit are retained in the code documentation.

## Maintainer: rebuild from private records

The `build` command runs in the original experiment environment, which includes
the tokenizers used to calculate the numeric inputs:

```bash
python3 scripts/hybrid_replay_bundle.py build \
  --artifacts artifacts --output-dir "$BUNDLE_STORAGE"
```

Choose an empty distribution directory for `BUNDLE_STORAGE`. The builder reads
the private experiment records and writes only numeric inputs, evaluation
metrics, references, and a manifest. Publish the three v2 files from step 1 with
the matching code. Keep private source records outside the distribution and
keep `artifacts/` out of Git.
