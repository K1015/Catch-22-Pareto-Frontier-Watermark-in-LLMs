# Public hybrid replay: validation and privacy review

Validated locally on December 7, 2026. The public package replays the prepared
hybrid-selection experiment from numeric inputs. Original answers and private
experiment records are retained outside the distribution.

## Result bundle

- Archive: `catch22-hybrid-replay-v2.tar.gz`
- Archive size: 841,501 bytes
- Payload files: 162, plus the manifest
- Archive SHA-256:
  `d12c6e7c50eca55cefbb4f3106429ab0ad7e584905d77cd11465dc501133da6e`
- Original experiment commit: `f7e599c46b672bffaeae03cd1b33c74564dc35e9`

The bundle contains per-row detector scores and surprisal measurements,
calibration statistics, measured edit and semantic-flip rates, evaluation
metrics, and reference reports. It contains no prompts, generated answers,
discussion metadata, tokenizer files, model weights, or credentials.

## Completed checks

The CPU image was built from `docker/Dockerfile.replay` and run on Linux ARM64
with networking disabled. The newly extracted bundle was mounted read-only.
The image ID was
`sha256:8a4b142c5f3f1e25de15e0dea90bc5b9adb0abfec6a22bab8a14b85cb83713f8`.

| Check | Result |
| --- | --- |
| Payload file hashes and cohort structure | All 162 files passed |
| Numeric records | 45,000 rows across 150 evaluations |
| Full-set AUROC and keyless statistics recomputed from numeric inputs | 150 / 150 matched |
| Hybrid selections and their full/split metrics | 24 / 24 matched at tolerance `1e-9` |
| Regenerated reports | All three byte-identical to the original references |
| Existing CPU unit suite | 90 tests run: 86 passed, 4 skipped |
| Current Git diff formatting check | Passed |

## Privacy and paths

The current public release files and every archive member were scanned for
local account, institution, and cluster identifiers; personal filesystem
paths; email addresses; phone numbers; and social-profile references. No such
private identifiers or contact details remained in the reviewed public files.
The scientific figure was also inspected; its metadata contains pixel
dimensions only.

Unused discussion metadata was removed from the public prompt files. All model
prompt strings were compared with private originals and were unchanged.
Twelve social-profile mentions were redacted from optional reference answers.
The source/split manifests record the original and public-view checksums.

All stored paths in the public bundle are relative. Host locations are resolved
from the current checkout or supplied through configuration. Standard system
interpreters and Docker's internal mount locations remain absolute, as required
by those tools. They contain no personal host information.

Paper citations and upstream credits are retained. A few source prompts mention
a web browser; those are benchmark text, not compute-cluster references. The
review covers the current release file tree and v2 distribution. Private raw
records, earlier raw-text archives, and existing Git history were not rewritten.

## Replay scope

Replay starts from published numeric measurements. It independently recomputes
selection scores, choices, and split metrics. Tokenizer scoring, answer
generation, and attacks are separate parts of the original experiment. The
original tables and the PMark setting used by the prepared rule are unchanged.

These checks were completed locally before publication. The replay code and
matching bundle are distributed together in the `hybrid-replay-v2` release.
