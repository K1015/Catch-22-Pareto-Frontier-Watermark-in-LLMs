# Scripts

For hybrid selection, follow the [CPU Docker instructions](../docs/hybrid_replay.md).

| Script | Task |
| --- | --- |
| `hybrid_replay_bundle.py` | Build data bundles and run hybrid selection |
| `render_lfqa_tables.py` | Write Markdown and LaTeX result tables |
| `run_hybrid_experiment.sh` | Compute hybrid selections from experiment results |
| `run_strata_pipeline.sh` | Run generation, edits, scoring, evaluation, and selection for a prompt group |
| `select_entropy_strata.py` | Select low- and high-entropy prompt groups |
| `verify_evaluations.py` | Recompute metrics from scored outputs |
| `verify_rescoring.py` | Score saved model outputs |
| `setup_env.sh` | Install experiment dependencies and download method implementations |
| `fetch_external.sh` | Download the method implementations at their specified revisions |
| `sync_to_cluster.sh` | Transfer code and experiment settings with rsync |

## Set up model experiments

```bash
cp env.example.sh env.sh
# Set the values for your environment in env.sh.
source env.sh
scripts/setup_env.sh
```

The [experiment guide](../docs/reproduce_lfqa.md) gives the commands for each
stage. Experiment results are written to the configured results directory.
