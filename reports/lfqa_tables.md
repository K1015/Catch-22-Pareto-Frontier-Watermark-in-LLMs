# LFQA results: Llama-2-7B and Mistral-7B

Cells: **AUROC / TPR@1%FPR / keyless z**, with the AUROC 95% paired-bootstrap interval in brackets (2000 resamples over prompts). Each cell compares 150 watermarked with 150 unwatermarked completions of the same prompts.

**Prompts.** The prompt sets are drawn from LFQA (Krishna et al., 2023), using the 487 LFQA prompts in `data/LFQA_v2/reserve.jsonl`. For each model, the prompts are ranked by the next-token entropy of the base model's unwatermarked completion; the 150 lowest-entropy prompts form the low-entropy set and the 150 highest the high-entropy set (`data/LFQA_entropy*/`, `scripts/select_entropy_strata.py`). The sets are fixed before any watermarked text is generated. Attacks use the frozen attack profiles in `experiments/attack_profiles/`.

**Keyless z-test.** As described in the paper's appendix (Detectability metrics), the keyless detector tests the deviation of observed token statistics from their expected values under the null. A unigram model p̂ (add-one smoothing) is fitted on the unwatermarked completions of the same prompts; each text has mean surprisal s(x) = −(1/|x|) Σ log p̂(x_t); with μ₀, σ₀ the mean and standard deviation of s over the unwatermarked completions, z = (mean_i s(y_i) − μ₀)/(σ₀/√N) over the N watermarked texts of the condition (`common/evaluate_outputs.py`, metric `legacy-unigram`).

**Hybrid.** The selection rule of Section 4 (`common/paper_hybrid_rule.py`): the family is chosen from the measured edit rate ε̂ and semantic flip rate ε̂_s by Definition 4.1 with the criterion of eq. (6), and the scheme within the family by the appendix score S = AUC + 1/(1 + max(z, 0)), computed on rows 0–74. The cell shows the selected scheme and its metrics.


## Llama-2-7B, LFQA low-entropy set

Measured edit rate ε̂: DIPPER 0.249, OPT-2.7B 0.166, WM-removal 0.190, Synonym 0.158, Back-trans. 0.390.

| Method | No attack | DIPPER | OPT-2.7B | WM-removal | Synonym | Back-trans. |
|---|---|---|---|---|---|---|
| KGW<sup>B</sup> | .986 / .83 / 17.4 <br><sub>[.974, .995]</sub> | .965 / .53 / 18.3 <br><sub>[.943, .981]</sub> | .980 / .79 / 17.6 <br><sub>[.966, .992]</sub> | .980 / .78 / 18.1 <br><sub>[.964, .992]</sub> | .976 / .59 / 23.3 <br><sub>[.957, .990]</sub> | .960 / .51 / 19.3 <br><sub>[.936, .978]</sub> |
| Unigram<sup>B</sup> | .997 / .97 / 18.8 <br><sub>[.993, 1.000]</sub> | .990 / .85 / 19.3 <br><sub>[.982, .996]</sub> | .994 / .93 / 19.3 <br><sub>[.989, .998]</sub> | .993 / .93 / 19.1 <br><sub>[.985, .998]</sub> | .995 / .93 / 23.4 <br><sub>[.989, .999]</sub> | .982 / .67 / 20.7 <br><sub>[.970, .991]</sub> |
| HCW<sup>F</sup> | 1.000 / 1.00 / 12.1 <br><sub>[1.000, 1.000]</sub> | .824 / .21 / 14.7 <br><sub>[.778, .867]</sub> | .992 / .91 / 13.7 <br><sub>[.983, .997]</sub> | .990 / .89 / 13.2 <br><sub>[.979, .997]</sub> | .731 / .05 / 17.9 <br><sub>[.678, .782]</sub> | .836 / .42 / 15.4 <br><sub>[.785, .879]</sub> |
| SimplexWater<sup>F</sup> | .993 / .91 / 12.0 <br><sub>[.983, .999]</sub> | .984 / .81 / 14.3 <br><sub>[.970, .994]</sub> | .993 / .93 / 13.8 <br><sub>[.984, .999]</sub> | .993 / .91 / 13.8 <br><sub>[.983, .999]</sub> | .988 / .83 / 17.4 <br><sub>[.978, .995]</sub> | .986 / .78 / 15.5 <br><sub>[.975, .995]</sub> |
| PMark<sup>S</sup> | .976 / .87 / 11.7 <br><sub>[.963, .988]</sub> | .846 / .23 / 11.4 <br><sub>[.799, .886]</sub> | .888 / .63 / 11.0 <br><sub>[.846, .923]</sub> | .842 / .59 / 11.1 <br><sub>[.792, .887]</sub> | .957 / .73 / 18.4 <br><sub>[.934, .975]</sub> | .856 / .61 / 11.7 <br><sub>[.814, .897]</sub> |
| CGW<sup>D</sup> | .972 / .91 / 11.2 <br><sub>[.947, .993]</sub> | .331 / .00 / 13.7 <br><sub>[.270, .394]</sub> | .408 / .07 / 12.9 <br><sub>[.341, .471]</sub> | .428 / .07 / 12.6 <br><sub>[.362, .494]</sub> | .318 / .00 / 17.1 <br><sub>[.260, .377]</sub> | .376 / .07 / 14.8 <br><sub>[.318, .435]</sub> |
| **Hybrid**⋆ | CGW .972 / .91 / 11.2 | PMark .846 / .23 / 11.4 | PMark .888 / .63 / 11.0 | PMark .842 / .59 / 11.1 | PMark .957 / .73 / 18.4 | PMark .856 / .61 / 11.7 |

## Llama-2-7B, LFQA high-entropy set

Measured edit rate ε̂: DIPPER 0.249, OPT-2.7B 0.146, WM-removal 0.165, Synonym 0.159, Back-trans. 0.400.

| Method | No attack | DIPPER | OPT-2.7B | WM-removal | Synonym | Back-trans. |
|---|---|---|---|---|---|---|
| KGW<sup>B</sup> | .998 / .99 / 7.8 <br><sub>[.994, 1.000]</sub> | .990 / .89 / 8.8 <br><sub>[.982, .997]</sub> | .997 / .97 / 8.6 <br><sub>[.991, 1.000]</sub> | .996 / .95 / 8.2 <br><sub>[.990, 1.000]</sub> | .992 / .91 / 15.0 <br><sub>[.980, .999]</sub> | .993 / .95 / 9.0 <br><sub>[.985, .999]</sub> |
| Unigram<sup>B</sup> | 1.000 / 1.00 / 11.0 <br><sub>[1.000, 1.000]</sub> | 1.000 / .99 / 10.5 <br><sub>[.999, 1.000]</sub> | 1.000 / 1.00 / 11.3 <br><sub>[1.000, 1.000]</sub> | 1.000 / 1.00 / 11.2 <br><sub>[1.000, 1.000]</sub> | 1.000 / 1.00 / 17.2 <br><sub>[1.000, 1.000]</sub> | 1.000 / .99 / 11.8 <br><sub>[.999, 1.000]</sub> |
| HCW<sup>F</sup> | 1.000 / 1.00 / 4.5 <br><sub>[1.000, 1.000]</sub> | .953 / .13 / 7.2 <br><sub>[.924, .978]</sub> | .997 / .87 / 6.7 <br><sub>[.993, 1.000]</sub> | .997 / .91 / 6.9 <br><sub>[.993, .999]</sub> | .945 / .02 / 12.0 <br><sub>[.913, .974]</sub> | .948 / .32 / 8.1 <br><sub>[.924, .970]</sub> |
| SimplexWater<sup>F</sup> | .999 / .99 / 7.7 <br><sub>[.997, 1.000]</sub> | .999 / .98 / 10.3 <br><sub>[.996, 1.000]</sub> | .999 / .99 / 9.0 <br><sub>[.997, 1.000]</sub> | .999 / .99 / 9.3 <br><sub>[.998, 1.000]</sub> | .996 / .99 / 14.2 <br><sub>[.987, 1.000]</sub> | .994 / .95 / 11.0 <br><sub>[.985, .999]</sub> |
| PMark<sup>S</sup> | .977 / .93 / 9.4 <br><sub>[.957, .993]</sub> | .862 / .51 / 9.8 <br><sub>[.818, .904]</sub> | .918 / .74 / 8.2 <br><sub>[.881, .949]</sub> | .917 / .73 / 8.6 <br><sub>[.881, .946]</sub> | .956 / .84 / 16.9 <br><sub>[.928, .979]</sub> | .909 / .59 / 9.6 <br><sub>[.873, .942]</sub> |
| CGW<sup>D</sup> | .993 / .95 / 3.8 <br><sub>[.985, .999]</sub> | .654 / .00 / 6.5 <br><sub>[.595, .709]</sub> | .748 / .09 / 6.4 <br><sub>[.691, .802]</sub> | .778 / .07 / 5.8 <br><sub>[.719, .836]</sub> | .686 / .00 / 11.3 <br><sub>[.624, .747]</sub> | .669 / .08 / 8.2 <br><sub>[.607, .729]</sub> |
| **Hybrid**⋆ | CGW .993 / .95 / 3.8 | PMark .862 / .51 / 9.8 | PMark .918 / .74 / 8.2 | PMark .917 / .73 / 8.6 | PMark .956 / .84 / 16.9 | PMark .909 / .59 / 9.6 |

## Mistral-7B, LFQA low-entropy set

Measured edit rate ε̂: DIPPER 0.251, OPT-2.7B 0.165, WM-removal 0.188, Synonym 0.150, Back-trans. 0.402.

| Method | No attack | DIPPER | OPT-2.7B | WM-removal | Synonym | Back-trans. |
|---|---|---|---|---|---|---|
| KGW<sup>B</sup> | 1.000 / 1.00 / 16.7 <br><sub>[1.000, 1.000]</sub> | .998 / .90 / 19.0 <br><sub>[.995, 1.000]</sub> | 1.000 / .99 / 18.9 <br><sub>[.999, 1.000]</sub> | 1.000 / 1.00 / 18.5 <br><sub>[1.000, 1.000]</sub> | 1.000 / 1.00 / 21.1 <br><sub>[.999, 1.000]</sub> | .993 / .89 / 21.1 <br><sub>[.985, .999]</sub> |
| Unigram<sup>B</sup> | 1.000 / 1.00 / 26.4 <br><sub>[1.000, 1.000]</sub> | .998 / .93 / 26.6 <br><sub>[.993, 1.000]</sub> | 1.000 / 1.00 / 26.8 <br><sub>[1.000, 1.000]</sub> | 1.000 / .99 / 26.6 <br><sub>[.999, 1.000]</sub> | 1.000 / .99 / 30.7 <br><sub>[.999, 1.000]</sub> | .995 / .92 / 27.4 <br><sub>[.988, 1.000]</sub> |
| HCW<sup>F</sup> | 1.000 / 1.00 / 7.8 <br><sub>[1.000, 1.000]</sub> | .818 / .19 / 12.1 <br><sub>[.765, .864]</sub> | .992 / .89 / 11.4 <br><sub>[.985, .997]</sub> | .993 / .91 / 11.1 <br><sub>[.987, .998]</sub> | .715 / .07 / 13.3 <br><sub>[.658, .774]</sub> | .785 / .31 / 14.3 <br><sub>[.737, .835]</sub> |
| SimplexWater<sup>F</sup> | .999 / .99 / 18.6 <br><sub>[.997, 1.000]</sub> | .992 / .87 / 20.2 <br><sub>[.985, .997]</sub> | .995 / .89 / 19.7 <br><sub>[.990, .999]</sub> | .997 / .95 / 19.8 <br><sub>[.994, .999]</sub> | .996 / .91 / 23.2 <br><sub>[.992, .999]</sub> | .989 / .73 / 21.1 <br><sub>[.981, .996]</sub> |
| PMark<sup>S</sup> | .977 / .88 / 14.6 <br><sub>[.957, .992]</sub> | .822 / .25 / 14.2 <br><sub>[.776, .866]</sub> | .854 / .60 / 13.5 <br><sub>[.803, .899]</sub> | .839 / .49 / 13.1 <br><sub>[.792, .884]</sub> | .944 / .70 / 21.6 <br><sub>[.916, .970]</sub> | .872 / .51 / 14.5 <br><sub>[.828, .912]</sub> |
| CGW<sup>D</sup> | .974 / .89 / 9.7 <br><sub>[.952, .992]</sub> | .356 / .00 / 13.6 <br><sub>[.297, .419]</sub> | .386 / .03 / 13.6 <br><sub>[.323, .450]</sub> | .426 / .05 / 13.4 <br><sub>[.363, .497]</sub> | .361 / .00 / 15.2 <br><sub>[.303, .425]</sub> | .398 / .07 / 16.4 <br><sub>[.339, .461]</sub> |
| **Hybrid**⋆ | CGW .974 / .89 / 9.7 | PMark .822 / .25 / 14.2 | PMark .854 / .60 / 13.5 | PMark .839 / .49 / 13.1 | PMark .944 / .70 / 21.6 | PMark .872 / .51 / 14.5 |

## Mistral-7B, LFQA high-entropy set

Measured edit rate ε̂: DIPPER 0.251, OPT-2.7B 0.138, WM-removal 0.165, Synonym 0.157, Back-trans. 0.392.

| Method | No attack | DIPPER | OPT-2.7B | WM-removal | Synonym | Back-trans. |
|---|---|---|---|---|---|---|
| KGW<sup>B</sup> | 1.000 / 1.00 / 13.5 <br><sub>[1.000, 1.000]</sub> | 1.000 / 1.00 / 16.1 <br><sub>[1.000, 1.000]</sub> | 1.000 / 1.00 / 16.1 <br><sub>[1.000, 1.000]</sub> | 1.000 / 1.00 / 16.0 <br><sub>[1.000, 1.000]</sub> | 1.000 / 1.00 / 20.7 <br><sub>[1.000, 1.000]</sub> | .999 / .99 / 17.0 <br><sub>[.997, 1.000]</sub> |
| Unigram<sup>B</sup> | 1.000 / 1.00 / 23.6 <br><sub>[1.000, 1.000]</sub> | 1.000 / 1.00 / 24.1 <br><sub>[1.000, 1.000]</sub> | 1.000 / 1.00 / 23.7 <br><sub>[1.000, 1.000]</sub> | 1.000 / .99 / 24.0 <br><sub>[.999, 1.000]</sub> | 1.000 / 1.00 / 30.8 <br><sub>[1.000, 1.000]</sub> | 1.000 / 1.00 / 24.1 <br><sub>[1.000, 1.000]</sub> |
| HCW<sup>F</sup> | 1.000 / 1.00 / 6.4 <br><sub>[1.000, 1.000]</sub> | .967 / .45 / 10.6 <br><sub>[.950, .983]</sub> | 1.000 / .99 / 10.0 <br><sub>[.999, 1.000]</sub> | 1.000 / .99 / 9.9 <br><sub>[.998, 1.000]</sub> | .962 / .48 / 14.4 <br><sub>[.941, .979]</sub> | .962 / .73 / 12.7 <br><sub>[.943, .979]</sub> |
| SimplexWater<sup>F</sup> | .999 / .99 / 12.8 <br><sub>[.998, 1.000]</sub> | .999 / .99 / 14.0 <br><sub>[.995, 1.000]</sub> | .998 / .99 / 13.7 <br><sub>[.992, 1.000]</sub> | .998 / .99 / 13.7 <br><sub>[.992, 1.000]</sub> | .997 / .99 / 20.8 <br><sub>[.990, 1.000]</sub> | .996 / .97 / 14.5 <br><sub>[.990, 1.000]</sub> |
| PMark<sup>S</sup> | .991 / .93 / 13.0 <br><sub>[.983, .997]</sub> | .855 / .41 / 13.6 <br><sub>[.810, .896]</sub> | .853 / .61 / 11.8 <br><sub>[.803, .895]</sub> | .879 / .57 / 11.6 <br><sub>[.839, .917]</sub> | .969 / .85 / 21.6 <br><sub>[.949, .985]</sub> | .866 / .63 / 12.2 <br><sub>[.818, .905]</sub> |
| CGW<sup>D</sup> | .991 / .95 / 5.4 <br><sub>[.982, .997]</sub> | .689 / .05 / 9.4 <br><sub>[.629, .743]</sub> | .804 / .23 / 9.1 <br><sub>[.753, .853]</sub> | .763 / .21 / 8.9 <br><sub>[.709, .815]</sub> | .712 / .09 / 12.9 <br><sub>[.650, .769]</sub> | .665 / .17 / 11.3 <br><sub>[.598, .728]</sub> |
| **Hybrid**⋆ | CGW .991 / .95 / 5.4 | PMark .855 / .41 / 13.6 | PMark .853 / .61 / 11.8 | PMark .879 / .57 / 11.6 | PMark .969 / .85 / 21.6 | PMark .866 / .63 / 12.2 |

Superscripts: B biased, F bias-free, S semantic, D distribution-preserving, ⋆ Hybrid.

