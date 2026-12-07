# Catch-22: LLM watermark detection and robustness

Code and result reports for the ICML 2026 paper *Catch-22: On the Fundamental
Tradeoff Between Detectability and Robustness in LLM Watermarking*.

The prepared replay covers Llama-2-7B and Mistral-7B on low- and high-entropy
long-form question-answering (LFQA) prompt sets. It compares six watermark schemes and computes the paper's
hybrid selection rule for six conditions in each of the four cohorts.

## Start here: reproduce the hybrid selections

Use the [Docker replay guide](docs/hybrid_replay.md). It explains how to obtain
and verify the result bundle, build the CPU image, and run the replay offline.
No GPU, model weights, tokenizers, or credentials are needed for this replay.

The public bundle contains numeric experiment inputs and reference reports.
The runner recomputes all 24 hybrid selections and their split metrics, then
checks that the three result reports match. Original text and discussion
metadata remain outside the distribution.

- [Result tables](reports/lfqa_tables.md)
- [Hybrid selections](reports/hybrid_selection.md)
- [Package validation](docs/hybrid_replay_validation.md)
- [Original experiment verification](reports/VERIFICATION.md)

The replay preserves the prepared October 12 results. Its scope and the PMark
length-control setting are described in the guide. Generating new text and
recomputing detector scores are separate workflows.

## Run new model experiments

The full pipeline supports generation, edits, detector scoring, evaluation,
and table rendering. See [the experiment guide](docs/reproduce_lfqa.md) and
[SLURM configuration](docs/slurm.md). Model access and compute resources are
needed for those runs.

Copy `env.example.sh` to the ignored `env.sh` file and set the `CATCH22_*`
values for your environment. Default data and output locations are relative
to the checkout. Host names, accounts, and remote locations are supplied by
the user. Docker uses standard internal mount locations.

## Repository map

| Path | Contents |
| --- | --- |
| `common/` | Generation, edit, scoring, evaluation, and selection code |
| `Llama2-Watermark/` | Watermark implementations and wrappers |
| `experiments/` | Experiment settings and submission scripts |
| `data/` | Public LFQA prompts with unused discussion metadata removed |
| `reports/` | Prepared tables and verification reports |
| `docker/` | CPU replay and full experiment image definitions |
| `scripts/` | Bundle preparation, replay, setup, and reporting tools |
| `tests/` | Method and protocol tests |
| `patches/external/` | Adaptations for the pinned upstream implementations |
| `docs/` | Replay and model-experiment instructions |

## Implemented methods

These methods belong to the full experiment code. The small replay bundle
uses the six representatives listed in the replay guide.

| Method | Code | Reference |
| --- | --- | --- |
| `kgw` | `Llama2-Watermark/llama2_KGW_inference_LFQA.py` | Kirchenbauer et al., ["A Watermark for Large Language Models"](https://openreview.net/pdf?id=aX8ig9X2a7), ICML 2023 |
| `unigram` | `Llama2-Watermark/llama2_Unigram_inference_LFQA.py` | Zhao et al., ["Provable Robust Watermarking for AI-Generated Text"](https://openreview.net/pdf?id=SsmT8aO45L), ICLR 2024 |
| `dipmark` | `Llama2-Watermark/llama2_DiPMark_inference_LFQA.py` | Wu et al., ["A Resilient and Accessible Distribution-Preserving Watermark for Large Language Models"](https://openreview.net/pdf?id=c8qWiNiqRY), ICML 2024 |
| `hcw` | `Llama2-Watermark/llama2_HCW_inference_LFQA.py` | Hu et al., ["Unbiased Watermark for Large Language Models"](https://openreview.net/forum?id=uWVC5FVidc), ICLR 2024 |
| `heavywater` | `Llama2-Watermark/llama2_HeavyWater_inference_LFQA.py` | Tsur et al., ["HeavyWater and SimplexWater: Distortion-free LLM Watermarks for Low-Entropy Distributions"](https://openreview.net/forum?id=R5EBtNE2Y9), NeurIPS 2025 |
| `simplexwater` | `Llama2-Watermark/llama2_SimplexWater_inference_LFQA.py` | Tsur et al., ["HeavyWater and SimplexWater: Distortion-free LLM Watermarks for Low-Entropy Distributions"](https://openreview.net/forum?id=R5EBtNE2Y9), NeurIPS 2025 |
| `kuditipudi` | `Llama2-Watermark/llama2_Kuditipudi_inference_LFQA.py` | Kuditipudi et al., ["Robust Distortion-free Watermarks for Language Models"](https://openreview.net/forum?id=FpaCL1MO2C), TMLR 2024 |
| `semstamp` | `Llama2-Watermark/llama2_SemStamp_inference_LFQA.py` | Hou et al., ["SemStamp: A Semantic Watermark with Paraphrastic Robustness for Text Generation"](https://aclanthology.org/2024.naacl-long.226/), NAACL 2024 |
| `pmark` | `Llama2-Watermark/llama2_PMark_inference_LFQA.py` | Huo et al., ["PMark: Towards Robust and Distortion-free Semantic-level Watermarking with Channel Constraints"](https://arxiv.org/abs/2509.21057), 2025 |
| `simmark` | `Llama2-Watermark/llama2_SimMark_inference_LFQA.py` | Dabiriaghdam and Wang, ["SimMark: A Robust Sentence-Level Similarity-Based Watermarking Algorithm for Large Language Models"](https://arxiv.org/pdf/2502.02787), 2025 |
| `cgw` | `Llama2-Watermark/llama2_CGW_inference_LFQA.py` | Christ, Gunn, and Zamir, ["Undetectable Watermarks for Language Models"](https://proceedings.mlr.press/v247/christ24a.html), COLT 2024 |
| `gaussmark` | `Llama2-Watermark/llama2_GaussMark_inference_LFQA.py` | Block, Rakhlin, and Sekhari, ["GaussMark: A Practical Approach for Structural Watermarking of Language Models"](https://openreview.net/pdf?id=YG3DbpAQBf), ICML 2025 |
| `dawa` | `common/dawa_watermark.py` | He et al., ["Theoretically Grounded Framework for LLM Watermarking: A Distribution-Adaptive Approach"](https://openreview.net/forum?id=Lzi8raVEQu), 2025 |
| `hybrid` | `common/paper_hybrid_rule.py` (selection rule of Section 4) | ["Catch-22: On the Fundamental Tradeoff Between Detectability and Robustness in LLM Watermarking"](https://icml.cc/virtual/2026/poster/66807), ICML 2026 |


## Citation

Please cite the paper when using this code or its results:

```bibtex
@inproceedings{catch22watermarking2026,
  title = {Catch-22: On the Fundamental Tradeoff Between Detectability and Robustness in LLM Watermarking},
  author = {Pratihar, Kuheli and Mukhopadhyay, Debdeep},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year = {2026},
  url = {https://icml.cc/virtual/2026/poster/66807}
}
```

The upstream implementations retain their original credit and applicable terms.
