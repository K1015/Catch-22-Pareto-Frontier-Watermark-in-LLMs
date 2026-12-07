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

## Implemented methods

| Method | Paper | Code |
| --- | --- | --- |
| KGW | Kirchenbauer et al., ["A Watermark for Large Language Models"](https://openreview.net/pdf?id=aX8ig9X2a7), ICML 2023 | [Python](Llama2-Watermark/llama2_KGW_inference_LFQA.py) |
| Unigram | Zhao et al., ["Provable Robust Watermarking for AI-Generated Text"](https://openreview.net/pdf?id=SsmT8aO45L), ICLR 2024 | [Python](Llama2-Watermark/llama2_Unigram_inference_LFQA.py) |
| DiPMark | Wu et al., ["A Resilient and Accessible Distribution-Preserving Watermark for Large Language Models"](https://openreview.net/pdf?id=c8qWiNiqRY), ICML 2024 | [Python](Llama2-Watermark/llama2_DiPMark_inference_LFQA.py) |
| HCW | Hu et al., ["Unbiased Watermark for Large Language Models"](https://openreview.net/forum?id=uWVC5FVidc), ICLR 2024 | [Python](Llama2-Watermark/llama2_HCW_inference_LFQA.py) |
| HeavyWater | Tsur et al., ["HeavyWater and SimplexWater: Distortion-free LLM Watermarks for Low-Entropy Distributions"](https://openreview.net/forum?id=R5EBtNE2Y9), NeurIPS 2025 | [Python](Llama2-Watermark/llama2_HeavyWater_inference_LFQA.py) |
| SimplexWater | Tsur et al., ["HeavyWater and SimplexWater: Distortion-free LLM Watermarks for Low-Entropy Distributions"](https://openreview.net/forum?id=R5EBtNE2Y9), NeurIPS 2025 | [Python](Llama2-Watermark/llama2_SimplexWater_inference_LFQA.py) |
| Kuditipudi | Kuditipudi et al., ["Robust Distortion-free Watermarks for Language Models"](https://openreview.net/forum?id=FpaCL1MO2C), TMLR 2024 | [Python](Llama2-Watermark/llama2_Kuditipudi_inference_LFQA.py) |
| SemStamp | Hou et al., ["SemStamp: A Semantic Watermark with Paraphrastic Robustness for Text Generation"](https://aclanthology.org/2024.naacl-long.226/), NAACL 2024 | [Python](Llama2-Watermark/llama2_SemStamp_inference_LFQA.py) |
| PMark | Huo et al., ["PMark: Towards Robust and Distortion-free Semantic-level Watermarking with Channel Constraints"](https://arxiv.org/abs/2509.21057), 2025 | [Python](Llama2-Watermark/llama2_PMark_inference_LFQA.py) |
| SimMark | Dabiriaghdam and Wang, ["SimMark: A Robust Sentence-Level Similarity-Based Watermarking Algorithm for Large Language Models"](https://arxiv.org/pdf/2502.02787), 2025 | [Python](Llama2-Watermark/llama2_SimMark_inference_LFQA.py) |
| CGW | Christ, Gunn, and Zamir, ["Undetectable Watermarks for Language Models"](https://proceedings.mlr.press/v247/christ24a.html), COLT 2024 | [Python](Llama2-Watermark/llama2_CGW_inference_LFQA.py) |
| GaussMark | Block, Rakhlin, and Sekhari, ["GaussMark: A Practical Approach for Structural Watermarking of Language Models"](https://openreview.net/pdf?id=YG3DbpAQBf), ICML 2025 | [Python](Llama2-Watermark/llama2_GaussMark_inference_LFQA.py) |
| DAWA | He et al., ["Theoretically Grounded Framework for LLM Watermarking: A Distribution-Adaptive Approach"](https://openreview.net/forum?id=Lzi8raVEQu), 2025 | [Python](common/dawa_watermark.py) |
| Hybrid | ["Catch-22: On the Fundamental Tradeoff Between Detectability and Robustness in LLM Watermarking"](https://icml.cc/virtual/2026/poster/66807), ICML 2026 | [Python](common/paper_hybrid_rule.py) |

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
