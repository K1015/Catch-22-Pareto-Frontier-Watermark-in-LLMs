from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from common.manifests import TableSpec
from common.render_tables import _method_condition_rows
from common.validate_experiment import _checks_for_manifest


ROOT = Path(__file__).resolve().parents[1]


class HybridPipelineTests(unittest.TestCase):
    def test_renderer_reads_the_method_selected_for_each_condition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = {}
            for condition, method, auroc in [("none", "unigram", 0.97), ("dipper", "pmark", 0.84)]:
                path = root / method / "evaluations" / f"{condition}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                record = {"auroc": auroc, "tpr_at_1_fpr": 0.5, "table_keyless_z": 4.0,
                          "num_positive": 150, "auroc_bootstrap_ci_lower": auroc - 0.02}
                path.write_text(json.dumps(record))
                expected[condition] = {**record, "selected_method": method}
            (root / "hybrid").mkdir()
            (root / "hybrid/paper_rule.json").write_text(json.dumps({"conditions": {
                "none": {"hybrid": {"scheme": "unigram"}},
                "dipper": {"hybrid": {"scheme": "pmark"}},
            }}))
            manifest = SimpleNamespace(methods=["unigram", "pmark", "hybrid"], attacks=["none", "dipper"])
            rows = _method_condition_rows(manifest, root)
            self.assertEqual(rows[-1]["conditions"], expected)
            self.assertFalse((root / "hybrid/raw").exists())

    def test_validator_checks_selection_and_results_directory(self):
        root = Path("results/example")
        manifest = SimpleNamespace(methods=["unigram", "hybrid"], attacks=["none"],
                                   num_samples=150, extras={}, manifest_path=Path("experiments/example/manifest.json"),
                                   table=TableSpec("tab:test", "Test", "rendered/table.tex", "rendered/table.json"))
        checks = _checks_for_manifest(root, manifest)
        hybrid = [check.path for check in checks if "hybrid" in check.path.parts]
        self.assertEqual(hybrid, [root / "hybrid/paper_rule.json"])
        self.assertIn((root / "rendered/table.tex").resolve(), [check.path for check in checks])

    def test_table_cli_writes_under_the_selected_results_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs.jsonl").write_text('{"prefix":"Example"}\n')
            manifest = {"track_name": "example", "description": "Example", "dataset_path": "inputs.jsonl",
                        "model_name": "example/model", "results_subdir": "example", "methods": ["unigram"],
                        "attacks": ["none"], "num_samples": 1, "max_new_tokens": 10,
                        "table": {"label": "tab:test", "caption": "Test", "output_tex": "rendered/table.tex",
                                  "output_json": "rendered/table.json"}}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            result = subprocess.run([sys.executable, str(ROOT / "common/render_tables.py"), "--manifest", str(path),
                                     "--results-root", str(root / "run")], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "run/rendered/table.tex").is_file())
            self.assertTrue((root / "run/rendered/table.json").is_file())
            self.assertFalse((root / "rendered").exists())

    def test_launcher_submits_generators_then_selection_with_site_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "common").symlink_to(ROOT / "common", target_is_directory=True)
            (root / "manifest.json").write_text(json.dumps({"results_subdir": "example", "dataset_path": "inputs.jsonl",
                "model_name": "example/model", "methods": ["kgw", "unigram", "pmark", "hybrid"],
                "attacks": ["none", "dipper"]}))
            tools = root / "bin"
            tools.mkdir()
            sbatch = tools / "sbatch"
            sbatch.write_text(f'#!{sys.executable}\n' +
                'import json, os, pathlib, sys\n'
                'p = pathlib.Path(os.environ["JOB_LOG"])\n'
                'job_id = len(p.read_text().splitlines()) + 1 if p.exists() else 1\n'
                'with p.open("a") as f: f.write(json.dumps({"id": str(job_id), "args": sys.argv[1:], '
                '"methods": os.environ.get("METHODS")}) + "\\n")\n'
                'print(job_id)\n')
            sbatch.chmod(0o755)
            squeue = tools / "squeue"
            squeue.write_text('#!/bin/sh\nexit 0\n')
            squeue.chmod(0o755)
            env = os.environ.copy()
            for key in ("METHODS", "ATTACKS", "RESULTS_ROOT", "MODEL_NAME"):
                env.pop(key, None)
            env.update(PATH=str(tools) + os.pathsep + env["PATH"], JOB_LOG=str(root / "jobs.jsonl"),
                       CATCH22_ROOT=str(root), MANIFEST_REL="manifest.json", CATCH22_RESULTS_DIR=str(root / "custom-results"),
                       CATCH22_LOG_DIR=str(root / "custom-logs"), CATCH22_SLURM_GPU_PARTITION="compute",
                       CATCH22_SLURM_GPU_SHORT_PARTITION="quick", CATCH22_SLURM_CPU_PARTITION="cpu",
                       CATCH22_SLURM_ACCOUNT="example", CATCH22_SLURM_GPU_TIME="08:00:00",
                       CATCH22_SLURM_GPU_SHORT_TIME="02:00:00", CATCH22_SLURM_CPU_TIME="08:00:00")
            result = subprocess.run(["bash", str(ROOT / "common/slurm/submit_lfqa_track.sh")], env=env,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            jobs = [json.loads(line) for line in (root / "jobs.jsonl").read_text().splitlines()]
            for job in jobs:
                self.assertNotIn("METHOD=hybrid", " ".join(job["args"]))
                self.assertIn("--account=example", job["args"])
                self.assertTrue(any(arg in {"--partition=compute", "--partition=quick", "--partition=cpu"}
                                    for arg in job["args"]))
            preflight = next(job for job in jobs if job["args"][-1].endswith("run_preflight_gpu_short.sh"))
            self.assertEqual(preflight["methods"], "kgw,unigram,pmark")
            exports = next(arg for arg in preflight["args"] if arg.startswith("--export="))
            self.assertIn(",METHODS", exports)
            self.assertNotIn("METHODS=", exports)
            render = jobs[-1]
            self.assertTrue(render["args"][-1].endswith("run_render_short.sh"))
            self.assertIn("RUN_HYBRID=1", " ".join(render["args"]))
            self.assertIn(str(root / "custom-results/example"), " ".join(render["args"]))
            eval_ids = [job["id"] for job in jobs if job["args"][-1].endswith("run_eval_short.sh")]
            self.assertEqual(len(eval_ids), 6)
            self.assertIn("--dependency=afterok:" + ":".join(eval_ids), render["args"])

    def test_render_job_runs_selection_before_table_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "common").symlink_to(ROOT / "common", target_is_directory=True)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"results_subdir": "example", "model_name": "example/model",
                                            "methods": ["unigram", "pmark", "hybrid"],
                                            "attacks": ["none", "dipper", "synonym"], "num_samples": 150}))
            tools = root / "bin"
            tools.mkdir()
            python = tools / "python3"
            python.write_text(f'#!{sys.executable}\n' +
                'import json, os, pathlib, sys\n'
                'if sys.argv[1] == "-c": os.execv(sys.executable, [sys.executable] + sys.argv[1:])\n'
                'with pathlib.Path(os.environ["COMMAND_LOG"]).open("a") as f: '
                'f.write(json.dumps(sys.argv[1:]) + "\\n")\n')
            python.chmod(0o755)
            env = os.environ.copy()
            for key in ("RESULTS_ROOT", "RUN_HYBRID", "MODEL_NAME", "OUTPUT_TEX", "OUTPUT_JSON"):
                env.pop(key, None)
            env.update(PATH=str(tools) + os.pathsep + env["PATH"], COMMAND_LOG=str(root / "commands.jsonl"),
                       CATCH22_ROOT=str(root), CATCH22_RESULTS_DIR=str(root / "results"), MANIFEST=str(manifest),
                       ATTACKS="none,dipper", NUM_SAMPLES="50")
            result = subprocess.run(["bash", str(ROOT / "common/slurm/run_render_short.sh")], env=env,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            commands = [json.loads(line) for line in (root / "commands.jsonl").read_text().splitlines()]
            self.assertEqual([Path(command[0]).name for command in commands],
                             ["paper_hybrid_rule.py", "render_tables.py"])
            self.assertIn("none,dipper", commands[0])
            self.assertNotIn("none,dipper,synonym", commands[0])
            self.assertEqual(commands[0][commands[0].index("--split") + 1], "25")
            self.assertIn(str(root / "results/example/hybrid/paper_rule.json"), commands[0])

    def test_queue_caps_use_the_configured_values_and_hard_limits(self):
        env = os.environ.copy()
        env.update(CATCH22_SLURM_MAX_GPU_JOBS="2", CATCH22_SLURM_MAX_GPU_SHORT_JOBS="1",
                   CATCH22_SLURM_MAX_CPU_JOBS="3")
        script = f'source "{ROOT}/common/slurm/slurm_queue_lib.sh"\ngpu_partition_cap\ngpu_short_partition_cap\nshort_partition_cap'
        result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.splitlines(), ["2", "1", "3"])
        env.update(CATCH22_SLURM_MAX_GPU_JOBS="20", CATCH22_SLURM_MAX_GPU_SHORT_JOBS="20",
                   CATCH22_SLURM_MAX_CPU_JOBS="20")
        result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.splitlines(), ["4", "2", "8"])


if __name__ == "__main__":
    unittest.main()
