# LFQA prompt pool

`inputs.jsonl` contains 2,758 prompts. The experiment manifest sets the number
of prompts used for a run.

| Field | Data |
| --- | --- |
| `prefix` | Model prompt |
| `gold_completion` | Reference answer |
| `q_id` | Question identifier |
| `category` | Topic |

The shared reader accepts `prefix`, `question`, or `prompt` as the input field.
