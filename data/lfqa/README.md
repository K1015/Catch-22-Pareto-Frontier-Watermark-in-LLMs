# LFQA input prompts

`inputs.jsonl` contains 2,758 records from the original prompt pool. Model runs
sample the number of records specified by their experiment manifest.

| Field | Purpose |
| --- | --- |
| `prefix` | Exact prompt supplied to the model |
| `gold_completion` | Reference answer with social-profile mentions redacted |
| `q_id` | Public question identifier used to match records |
| `category` | Topic grouping |

Unused discussion metadata is excluded. Model prompt text is unchanged. Social-profile mentions in optional reference
answers are redacted. The shared reader also accepts a `question` or `prompt` field when
using a different dataset. See the experiment guide for generation commands.
