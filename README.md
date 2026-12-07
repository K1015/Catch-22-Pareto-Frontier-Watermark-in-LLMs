# Catch-22: hybrid watermark selection

Code and results for the ICML 2026 paper *Catch-22: On the Fundamental Tradeoff
Between Detectability and Robustness in LLM Watermarking*.

[Project website](https://k1015.github.io/Catch-22-Pareto-Frontier-Watermark-in-LLMs/) ·
[Paper](https://icml.cc/virtual/2026/poster/66807) ·
[Code](https://github.com/K1015/Catch-22-Pareto-Frontier-Watermark-in-LLMs) ·
[Release](https://github.com/K1015/Catch-22-Pareto-Frontier-Watermark-in-LLMs/releases/tag/hybrid-selection-v3)

![Catch-22 watermarking overview](figures/HLV.png)

## Replicate the hybrid selection results

The release provides the code and data for reproducing the hybrid selection
results for Llama-2-7B and Mistral-7B. The Docker image runs on CPU.

Follow the [CPU Docker instructions](docs/hybrid_replay.md) to download the
data, build the image, and run the selection code.

The run produces 24 hybrid selections and three result reports. For each edit
condition, it reports the selected method, AUROC, TPR at 1% FPR, and keyless z.

## Results

| File | Output |
| --- | --- |
| [Hybrid selection results](reports/hybrid_selection.md) | Selected methods and detection metrics |
| [Method comparison](reports/lfqa_tables.md) | AUROC for each method and edit condition |
| [LaTeX tables](reports/lfqa_tables.tex) | Tables for use in a document |
| [Run results](docs/hybrid_replay_validation.md) | Summary of the CPU run |

Generated files are written to the output directory chosen in the Docker
command. The directory contains `hybrid_paper_rule/`, `reports/`, and
`replay-summary.json`.

## Code

| Folder | Contents |
| --- | --- |
| `common/` | Selection, scoring, evaluation, and generation code |
| `Llama2-Watermark/` | Watermark methods and references |
| `experiments/` | Experiment settings and submission scripts |
| `data/` | LFQA prompts |
| `docker/` | Docker image definitions |
| `scripts/` | Data preparation and result-table tools |
| `reports/` | Result tables |

For model generation and scoring, see the [experiment instructions](docs/reproduce_lfqa.md).
For cluster execution, see the [SLURM instructions](docs/slurm.md).

## Citation

```bibtex
@inproceedings{catch22watermarking2026,
  title = {Catch-22: On the Fundamental Tradeoff Between Detectability and Robustness in LLM Watermarking},
  author = {Pratihar, Kuheli and Mukhopadhyay, Debdeep},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year = {2026},
  url = {https://icml.cc/virtual/2026/poster/66807}
}
```
