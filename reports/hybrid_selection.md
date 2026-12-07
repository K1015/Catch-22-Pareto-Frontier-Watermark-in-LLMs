# Hybrid selection on the LFQA prompt sets

Rule: Section 4 of the paper, `common/paper_hybrid_rule.py`. Stage 1 chooses the family: distribution-preserving when Pr[X < t] <= beta for X ~ Binomial(K, 1 - eps) (K = T, t = 0.9 K); otherwise D_req^tok = log2(1/beta)/(T(1-eps)^2) and D_req^sem = log2(1/beta)/(T_s(1-2 eps_s)^2) are computed and the semantic family is chosen when (1-2 eps_s)^2/(1-eps)^2 > T_s/T (eq. 6). Stage 2 chooses the scheme within the family by S = AUC + 1/(1 + max(z, 0)) on rows 0-74. beta = 0.01.

Inputs: eps = token edit rate of the attacked unwatermarked texts; eps_s = Appendix G.4 flip rate of the PMark sentence evidence bits (unaligned sentences counted as changed); T = tokens scored by the token-level verifier; T_s = sentences scored by the semantic verifier.


## Llama-2-7B, LFQA low-entropy set

| Condition | eps | eps_s | T | T_s | (1-2eps_s)^2/(1-eps)^2 | T_s/T | Family | Scheme | AUROC | TPR@1% | z |
|---|---|---|---|---|---|---|---|---|---|---|---|
| No attack | 0.000 | 0.000 | 294 | 11.6 | -- | -- | distribution-preserving | CGW | .972 | .91 | 11.2 |
| DIPPER | 0.249 | 0.317 | 279 | 11.5 | 0.24 | 0.041 | semantic | PMark | .846 | .23 | 11.4 |
| OPT-2.7B | 0.166 | 0.216 | 309 | 11.6 | 0.47 | 0.038 | semantic | PMark | .888 | .63 | 11.0 |
| WM-removal | 0.190 | 0.239 | 303 | 11.6 | 0.42 | 0.038 | semantic | PMark | .842 | .59 | 11.1 |
| Synonym | 0.158 | 0.090 | 305 | 11.6 | 0.95 | 0.038 | semantic | PMark | .957 | .73 | 18.4 |
| Back-trans. | 0.390 | 0.249 | 209 | 10.1 | 0.68 | 0.049 | semantic | PMark | .856 | .61 | 11.7 |

## Llama-2-7B, LFQA high-entropy set

| Condition | eps | eps_s | T | T_s | (1-2eps_s)^2/(1-eps)^2 | T_s/T | Family | Scheme | AUROC | TPR@1% | z |
|---|---|---|---|---|---|---|---|---|---|---|---|
| No attack | 0.000 | 0.000 | 280 | 10.9 | -- | -- | distribution-preserving | CGW | .993 | .95 | 3.8 |
| DIPPER | 0.249 | 0.312 | 264 | 10.8 | 0.25 | 0.041 | semantic | PMark | .862 | .51 | 9.8 |
| OPT-2.7B | 0.146 | 0.160 | 296 | 11.0 | 0.63 | 0.037 | semantic | PMark | .918 | .74 | 8.2 |
| WM-removal | 0.165 | 0.182 | 305 | 11.0 | 0.58 | 0.036 | semantic | PMark | .917 | .73 | 8.6 |
| Synonym | 0.159 | 0.075 | 289 | 10.9 | 1.02 | 0.038 | semantic | PMark | .956 | .84 | 16.9 |
| Back-trans. | 0.400 | 0.260 | 189 | 9.1 | 0.64 | 0.048 | semantic | PMark | .909 | .59 | 9.6 |

## Mistral-7B, LFQA low-entropy set

| Condition | eps | eps_s | T | T_s | (1-2eps_s)^2/(1-eps)^2 | T_s/T | Family | Scheme | AUROC | TPR@1% | z |
|---|---|---|---|---|---|---|---|---|---|---|---|
| No attack | 0.000 | 0.000 | 297 | 11.4 | -- | -- | distribution-preserving | CGW | .974 | .89 | 9.7 |
| DIPPER | 0.251 | 0.324 | 278 | 11.5 | 0.22 | 0.041 | semantic | PMark | .822 | .25 | 14.2 |
| OPT-2.7B | 0.165 | 0.198 | 303 | 11.5 | 0.52 | 0.038 | semantic | PMark | .854 | .60 | 13.5 |
| WM-removal | 0.188 | 0.228 | 306 | 11.4 | 0.45 | 0.037 | semantic | PMark | .839 | .49 | 13.1 |
| Synonym | 0.150 | 0.081 | 306 | 11.4 | 0.97 | 0.037 | semantic | PMark | .944 | .70 | 21.6 |
| Back-trans. | 0.402 | 0.237 | 209 | 10.1 | 0.77 | 0.048 | semantic | PMark | .872 | .51 | 14.5 |

## Mistral-7B, LFQA high-entropy set

| Condition | eps | eps_s | T | T_s | (1-2eps_s)^2/(1-eps)^2 | T_s/T | Family | Scheme | AUROC | TPR@1% | z |
|---|---|---|---|---|---|---|---|---|---|---|---|
| No attack | 0.000 | 0.000 | 279 | 11.2 | -- | -- | distribution-preserving | CGW | .991 | .95 | 5.4 |
| DIPPER | 0.251 | 0.288 | 260 | 11.0 | 0.32 | 0.042 | semantic | PMark | .855 | .41 | 13.6 |
| OPT-2.7B | 0.138 | 0.206 | 291 | 11.2 | 0.46 | 0.039 | semantic | PMark | .853 | .61 | 11.8 |
| WM-removal | 0.165 | 0.208 | 300 | 11.2 | 0.49 | 0.037 | semantic | PMark | .879 | .57 | 11.6 |
| Synonym | 0.157 | 0.084 | 289 | 11.1 | 0.97 | 0.039 | semantic | PMark | .969 | .85 | 21.6 |
| Back-trans. | 0.392 | 0.260 | 189 | 9.3 | 0.62 | 0.049 | semantic | PMark | .866 | .63 | 12.2 |
