# Hybrid selection results

Each row gives the selected watermark method and its detection metrics. TPR is measured at a 1% false-positive rate. Keyless z is the reported keyless detection statistic.


## Llama-2-7B: low-entropy prompts

| Condition | Selected method | AUROC | TPR at 1% FPR | Keyless z |
| --- | --- | --- | --- | --- |
| Clean | CGW | 0.972 | 0.91 | 11.2 |
| DIPPER | PMark | 0.846 | 0.23 | 11.4 |
| OPT-2.7B | PMark | 0.888 | 0.63 | 11.0 |
| WM-removal | PMark | 0.842 | 0.59 | 11.1 |
| Synonym | PMark | 0.957 | 0.73 | 18.4 |
| Back-trans. | PMark | 0.856 | 0.61 | 11.7 |

## Llama-2-7B: high-entropy prompts

| Condition | Selected method | AUROC | TPR at 1% FPR | Keyless z |
| --- | --- | --- | --- | --- |
| Clean | CGW | 0.993 | 0.95 | 3.8 |
| DIPPER | PMark | 0.862 | 0.51 | 9.8 |
| OPT-2.7B | PMark | 0.918 | 0.74 | 8.2 |
| WM-removal | PMark | 0.917 | 0.73 | 8.6 |
| Synonym | PMark | 0.956 | 0.84 | 16.9 |
| Back-trans. | PMark | 0.909 | 0.59 | 9.6 |

## Mistral-7B: low-entropy prompts

| Condition | Selected method | AUROC | TPR at 1% FPR | Keyless z |
| --- | --- | --- | --- | --- |
| Clean | CGW | 0.974 | 0.89 | 9.7 |
| DIPPER | PMark | 0.822 | 0.25 | 14.2 |
| OPT-2.7B | PMark | 0.854 | 0.60 | 13.5 |
| WM-removal | PMark | 0.839 | 0.49 | 13.1 |
| Synonym | PMark | 0.944 | 0.70 | 21.6 |
| Back-trans. | PMark | 0.872 | 0.51 | 14.5 |

## Mistral-7B: high-entropy prompts

| Condition | Selected method | AUROC | TPR at 1% FPR | Keyless z |
| --- | --- | --- | --- | --- |
| Clean | CGW | 0.991 | 0.95 | 5.4 |
| DIPPER | PMark | 0.855 | 0.41 | 13.6 |
| OPT-2.7B | PMark | 0.853 | 0.61 | 11.8 |
| WM-removal | PMark | 0.879 | 0.57 | 11.6 |
| Synonym | PMark | 0.969 | 0.85 | 21.6 |
| Back-trans. | PMark | 0.866 | 0.63 | 12.2 |
