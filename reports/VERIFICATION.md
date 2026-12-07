# Verification

## 1. Method code

`scripts/fetch_external.sh` clones SemStamp, PMark and HeavyWater/SimplexWater at the pinned commits and
applies `patches/external/*.patch`. The fetched code is identical (SHA-256, 42 of 42 Python files) to the
method code used for the experiments.

## 2. Evaluations reproduce from the stored scored rows

`scripts/verify_evaluations.py` checks, for every `evaluations/<condition>.json`, that the positive,
negative and calibration files have the SHA-256 recorded in the evaluation, then re-runs
`common/evaluate_outputs.py` and compares AUROC, TPR@1%FPR, the AUROC bootstrap interval, the keyless z
statistics, the measured edit rates and the mean scores (tolerance 1e-9).

| Prompt set | Evaluations reproduced |
| --- | --- |
| Llama-2-7B, LFQA low-entropy set | 42 / 42 |
| Llama-2-7B, LFQA high-entropy set | 36 / 36 |
| Mistral-7B, LFQA low-entropy set | 36 / 36 |
| Mistral-7B, LFQA high-entropy set | 36 / 36 |

The check passes in three environments: the CPU Docker image, Python 3.11.7 with the pinned packages of
`docker/requirements.lock.txt`, and Python 3.13 with transformers 4.57.

## 3. Detector scores reproduce on GPU

`scripts/verify_rescoring.py` re-scored a sample of stored rows with this code on V100 GPUs and compared each
score with the stored one.

| Results tree | Schemes | Rows per scheme | Agreement with stored scores |
| --- | --- | --- | --- |
| Llama-2, LFQA low-entropy (no attack, DIPPER) | Unigram, KGW, SimplexWater, CGW, HCW | 80 | identical (HCW within 3e-7) |
| Mistral, LFQA low-entropy (no attack, synonym) | Unigram, KGW, HCW, SimplexWater, CGW | 80 | identical |
| Llama-2, 500 prompts (DIPPER, synonym) | DiPMark, HeavyWater, Kuditipudi, SemStamp, SimMark | 60 | identical |
| Llama-2, 500 prompts (DIPPER, synonym) | GaussMark | 60 | within 0.8% (scores are gradients of the fp16 model), Spearman .9999 |
| Llama-2 / Mistral, LFQA low-entropy | PMark | 16 / 12 | Spearman .93 / .97 (detection samples candidate sentences) |

## 4. Docker images

Both images were built and run on a workstation with an NVIDIA RTX A4000 (Ubuntu 22.04, Docker 29.3, NVIDIA
container runtime):

| Image | Runtime | Result |
| --- | --- | --- |
| `catch22:cpu` (`docker/Dockerfile.cpu`) | Python 3.11.7, torch 2.5.1 (CPU), transformers 4.36.0 | `all`: 90 unit tests pass; 150 / 150 evaluations reproduced; hybrid selection and tables byte-identical to `reports/` |
| `catch22:gpu` (`docker/Dockerfile`) | Python 3.11.10, torch 2.5.1+cu121, transformers 4.36.0, bitsandbytes 0.41.3 | CUDA device visible, fp16 matmul and 4-bit quantization on the GPU; 90 unit tests pass; GPU re-scoring below |

### GPU re-scoring in `catch22:gpu` (RTX A4000)

The same samples as in section 3 were re-scored inside the GPU image with the Llama-2-7B weights
(SHA-256 identical to the cluster copy) and compared with the stored scores:

| Schemes | Rows per scheme | Agreement with stored scores |
| --- | --- | --- |
| Unigram, KGW, SimplexWater (Llama-2 LFQA low-entropy, no attack and DIPPER) | 80 | identical |
| DiPMark, HeavyWater, Kuditipudi, SemStamp (Llama-2 500 prompts, DIPPER and synonym) | 60 | identical |
| SimMark | 60 | within 0.005, Spearman 1.000, same AUROC |
| CGW | 80 | Spearman .9997, same AUROC |
| HCW | 80 | Spearman .9993, same sign on every row; AUROC .647 / .657 on the 40-row DIPPER sample |
| PMark | 16 | Spearman .93, same AUROC (detection samples candidate sentences) |
| GaussMark | 60 | see the GaussMark key note below |

HCW, CGW and SimMark compute their scores from model or embedder outputs, so their floating-point results
depend on the GPU architecture's kernels: the stored scores reproduce exactly on V100 GPUs (section 3), and on
the A4000 HCW and CGW are deterministic (two runs give identical scores on all 80 rows).

GaussMark key. With `GAUSSMARK_KEY_DEVICE=cuda` (the mode of the stored GaussMark results) the key is drawn
with PyTorch's CUDA generator, which fills a large tensor differently on GPUs with different multiprocessor
counts, so the stored GaussMark rows are re-scored on V100 GPUs: there they reproduce on all 60 sampled rows
within 1% (Spearman .9999, same AUROC). The default mode, `GAUSSMARK_KEY_DEVICE=cpu`, draws the key with a
seeded CPU generator; every generated row records the key mode and the key's SHA-256, and detection checks
both. Checks of the default mode:

| Check | Result |
| --- | --- |
| Key for seed 1234 (11008 x 4096) | SHA-256 `a58d2e25...` on both the RTX A4000 and a V100 |
| 10 LFQA low-entropy prompts generated on the RTX A4000, scored on the A4000 and on a V100 (10 unwatermarked controls) | identical key fingerprints on both GPUs for every row; AUROC .89 (A4000) / .88 (V100); scores within 0.026, Spearman .9985 |
| Stored (CUDA-key) row scored in the default mode | rejected with an instruction to set `GAUSSMARK_KEY_DEVICE=cuda` |

## 5. Unit tests

`python -m unittest discover -s tests -t .` runs 90 tests: detector invariants (text-only scoring, fixed
Unigram and HCW keys, keyed GaussMark scoring of unwatermarked rows, Kuditipudi re-tokenization, DiPMark
statistic, PMark token budget, GaussMark key mode and fingerprint), the hybrid selection rule against the paper's printed stage-2 scores and
Corollary 3.5, and the attack, provenance and protocol checks.
