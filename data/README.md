# LFQA data

| Path | Data |
| --- | --- |
| `lfqa/inputs.jsonl` | Main pool of 2,758 prompts |
| `LFQA_v2/reserve.jsonl` | Reserve pool of 487 prompts |
| `LFQA_entropy/low.jsonl` and `high.jsonl` | Llama-2 low- and high-entropy groups, 150 prompts each |
| `LFQA_entropy_mistral/low.jsonl` and `high.jsonl` | Mistral low- and high-entropy groups, 150 prompts each |

`prefix` is the model prompt. `gold_completion` is the reference answer.
Identifiers and split fields match records across experiment stages.

Experiment manifests use paths relative to their own directories, such as
`../../data/lfqa/inputs.jsonl`.
