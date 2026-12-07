# Llama2-Watermark — per-method inference wrappers

This directory contains the per-method inference-time watermarking wrappers that
`common/watermark_adapters.py` loads and drives. Each file implements one
watermarking scheme's generation logic and, where applicable, its keyed
detection logic. The adapter layer maps a method key to a file in this directory
and instantiates the corresponding wrapper class with the run's `model_name`.

The wrappers use the model selected for each run. The model is selected per run through the manifest `model_name`
field, which resolves to the `CATCH22_MODEL_LLAMA2` and `CATCH22_MODEL_MISTRAL`
macros defined in `env.sh`. The same files therefore back both the Llama-2-7B
main experiment (`experiments/llama2_lfqa_main/`) and the Mistral-7B appendix
experiment (`experiments/mistral7b_appendix/`).

## Method files

Each file exposes a wrapper consumed by `common/watermark_adapters.py`:

| File | Method key |
| --- | --- |
| `llama2_vanilla_inference_LFQA.py` | `vanilla` (unwatermarked baseline) |
| `llama2_KGW_inference_LFQA.py` | `kgw` |
| `llama2_Unigram_inference_LFQA.py` | `unigram` |
| `llama2_DiPMark_inference_LFQA.py` | `dipmark` |
| `llama2_HCW_inference_LFQA.py` | `hcw` |
| `llama2_HCW_v2_inference_LFQA.py` | `hcw-v2` |
| `llama2_Kuditipudi_inference_LFQA.py` | `kuditipudi` |
| `llama2_CGW_inference_LFQA.py` | `cgw` |
| `llama2_GaussMark_inference_LFQA.py` | `gaussmark` |
| `llama2_HeavyWater_inference_LFQA.py` | `heavywater` |
| `llama2_SimplexWater_inference_LFQA.py` | `simplexwater` |
| `llama2_PMark_inference_LFQA.py` | `pmark` |
| `llama2_SemStamp_inference_LFQA.py` | `semstamp` |
| `llama2_SimMark_inference_LFQA.py` | `simmark` |

`common/paper_hybrid_rule.py` computes the hybrid selection from the per-method results.

`heavywater` and `simplexwater` are re-export shims: both delegate to the shared
implementation in `llama2_HeavySimplex_inference_common.py`.

## Shared helpers

| File | Role |
| --- | --- |
| `watermark_rebuild_common.py` | Common model and tokenizer loading plus numerical utilities (for example `load_tokenizer_compat` and probability-safety helpers) reused across wrappers; also routes model-specific tokenizer settings through `model_name`. |
| `semantic_embedder_compat.py` | Sentence-embedding wrapper used by the semantic method paths (PMark and SemStamp), built on `watermark_rebuild_common`. |
| `llama2_HeavySimplex_inference_common.py` | Shared HeavyWater and SimplexWater implementation behind the two re-export shims listed above. |

## External dependencies

The semantic and distortion-free schemes rely on the upstream method
repositories fetched into `external/` by `scripts/fetch_external.sh` (SemStamp,
PMark, and HeavyWater/SimplexWater at pinned commits). Run
`scripts/setup_env.sh`, which installs `requirements.txt` and the NLTK corpora
and invokes `scripts/fetch_external.sh`, before running those methods.

## Method references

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
