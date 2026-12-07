# LFQA prompt files

`lfqa/inputs.jsonl` supplies the original prompt pool. `LFQA_v2/reserve.jsonl`
contains the 487 reserve prompts. `LFQA_entropy/` and
`LFQA_entropy_mistral/` contain the fixed 150-prompt low/high groups.

The model input is the `prefix` field. `gold_completion` retains the reference
answer. Experiment identifiers and split fields support matching across runs.
Unused discussion comments, post URLs, titles, author-facing metadata, and
source filenames are removed from the public view. Model prompt text is unchanged. Social-profile mentions in optional reference
answers are redacted; the original answers remain in private audit storage.

All manifest dataset paths are relative to their manifest files, for example
`../../data/lfqa/inputs.jsonl`. The source and split manifests record both the
original source hashes and hashes of this metadata-minimized public view.
