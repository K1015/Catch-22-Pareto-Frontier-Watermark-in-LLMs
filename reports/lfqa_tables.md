# Watermark detection results

The tables show AUROC for each method and edit condition. The Hybrid row uses the method selected for that condition.

See [hybrid selection results](hybrid_selection.md) for the selected methods, TPR at 1% FPR, and keyless z.


## Llama-2-7B: low-entropy prompts

| Method | Clean | DIPPER | OPT-2.7B | WM-removal | Synonym | Back-trans. |
| --- | --- | --- | --- | --- | --- | --- |
| KGW | 0.986 | 0.965 | 0.980 | 0.980 | 0.976 | 0.960 |
| Unigram | 0.997 | 0.990 | 0.994 | 0.993 | 0.995 | 0.982 |
| HCW | 1.000 | 0.824 | 0.992 | 0.990 | 0.731 | 0.836 |
| SimplexWater | 0.993 | 0.984 | 0.993 | 0.993 | 0.988 | 0.986 |
| PMark | 0.976 | 0.846 | 0.888 | 0.842 | 0.957 | 0.856 |
| CGW | 0.972 | 0.331 | 0.408 | 0.428 | 0.318 | 0.376 |
| **Hybrid** | 0.972 | 0.846 | 0.888 | 0.842 | 0.957 | 0.856 |

## Llama-2-7B: high-entropy prompts

| Method | Clean | DIPPER | OPT-2.7B | WM-removal | Synonym | Back-trans. |
| --- | --- | --- | --- | --- | --- | --- |
| KGW | 0.998 | 0.990 | 0.997 | 0.996 | 0.992 | 0.993 |
| Unigram | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| HCW | 1.000 | 0.953 | 0.997 | 0.997 | 0.945 | 0.948 |
| SimplexWater | 0.999 | 0.999 | 0.999 | 0.999 | 0.996 | 0.994 |
| PMark | 0.977 | 0.862 | 0.918 | 0.917 | 0.956 | 0.909 |
| CGW | 0.993 | 0.654 | 0.748 | 0.778 | 0.686 | 0.669 |
| **Hybrid** | 0.993 | 0.862 | 0.918 | 0.917 | 0.956 | 0.909 |

## Mistral-7B: low-entropy prompts

| Method | Clean | DIPPER | OPT-2.7B | WM-removal | Synonym | Back-trans. |
| --- | --- | --- | --- | --- | --- | --- |
| KGW | 1.000 | 0.998 | 1.000 | 1.000 | 1.000 | 0.993 |
| Unigram | 1.000 | 0.998 | 1.000 | 1.000 | 1.000 | 0.995 |
| HCW | 1.000 | 0.818 | 0.992 | 0.993 | 0.715 | 0.785 |
| SimplexWater | 0.999 | 0.992 | 0.995 | 0.997 | 0.996 | 0.989 |
| PMark | 0.977 | 0.822 | 0.854 | 0.839 | 0.944 | 0.872 |
| CGW | 0.974 | 0.356 | 0.386 | 0.426 | 0.361 | 0.398 |
| **Hybrid** | 0.974 | 0.822 | 0.854 | 0.839 | 0.944 | 0.872 |

## Mistral-7B: high-entropy prompts

| Method | Clean | DIPPER | OPT-2.7B | WM-removal | Synonym | Back-trans. |
| --- | --- | --- | --- | --- | --- | --- |
| KGW | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 |
| Unigram | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| HCW | 1.000 | 0.967 | 1.000 | 1.000 | 0.962 | 0.962 |
| SimplexWater | 0.999 | 0.999 | 0.998 | 0.998 | 0.997 | 0.996 |
| PMark | 0.991 | 0.855 | 0.853 | 0.879 | 0.969 | 0.866 |
| CGW | 0.991 | 0.689 | 0.804 | 0.763 | 0.712 | 0.665 |
| **Hybrid** | 0.991 | 0.855 | 0.853 | 0.879 | 0.969 | 0.866 |
