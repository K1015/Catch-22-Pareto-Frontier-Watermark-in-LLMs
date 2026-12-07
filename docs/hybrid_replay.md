# Run hybrid selection on CPU

Use the [hybrid-selection-v3 release](https://github.com/K1015/Catch-22-Pareto-Frontier-Watermark-in-LLMs/releases/tag/hybrid-selection-v3)
to reproduce the hybrid selection results for Llama-2-7B and Mistral-7B.
The Docker run writes 24 selections and the result tables.

Run these commands from the repository root.

## 1. Download the data

```bash
mkdir -p artifacts/bundles
BUNDLE_URL=https://github.com/K1015/Catch-22-Pareto-Frontier-Watermark-in-LLMs/releases/download/hybrid-selection-v3
for name in catch22-hybrid-selection-v3.tar.gz catch22-hybrid-selection-v3.tar.gz.sha256 catch22-hybrid-selection-v3.manifest.json; do
  curl --fail --location --retry 3 "$BUNDLE_URL/$name" -o "artifacts/bundles/$name"
done
(cd artifacts/bundles && shasum -a 256 -c catch22-hybrid-selection-v3.tar.gz.sha256)
tar -xzf artifacts/bundles/catch22-hybrid-selection-v3.tar.gz -C artifacts
```

On Linux, use `sha256sum -c` for the checksum command.

## 2. Build the Docker image

```bash
docker build -f docker/Dockerfile.replay -t catch22:cpu-selection .
```

The image runs on CPU with Python 3.11.7, NumPy 1.26.4, SciPy 1.11.4, and
scikit-learn 1.8.0.

## 3. Run the selection

Use an empty output directory:

```bash
mkdir -p artifacts/hybrid-selection-run
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/artifacts/catch22-hybrid-selection-v3:/bundle:ro" \
  -v "$PWD/artifacts/hybrid-selection-run:/results" \
  catch22:cpu-selection replay --bundle /bundle --output /results
```

The final line is:

```text
Completed: 24 hybrid selections and 3 reports.
```

## Results

Open the generated files in `artifacts/hybrid-selection-run/`:

| File | Output |
| --- | --- |
| `reports/hybrid_selection.md` | Selected method, AUROC, TPR at 1% FPR, and keyless z for each condition |
| `reports/lfqa_tables.md` | AUROC comparison across methods and edit conditions |
| `reports/lfqa_tables.tex` | LaTeX result tables |
| `hybrid_paper_rule/<group>/paper_rule.json` | Selection results in JSON |
| `replay-summary.json` | Run status and output counts |

The tables contain results for the low- and high-entropy prompt groups of
Llama-2-7B and Mistral-7B. The conditions are clean text, DIPPER, OPT-2.7B,
watermark-removal, synonym substitution, and back-translation.
