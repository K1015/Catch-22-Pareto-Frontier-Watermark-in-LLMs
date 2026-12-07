from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from common.run_generation import main


COMMIT = "c" * 40


class DummyModel:
    config = SimpleNamespace(_commit_hash=COMMIT)


class DummyTokenizer:
    init_kwargs = {"_commit_hash": COMMIT}


class DummyAdapter:
    def __init__(self, **_kwargs):
        self.model = DummyModel()
        self.tokenizer = DummyTokenizer()
        self.method_kwargs = {}

    def generate(self, **_kwargs):
        return SimpleNamespace(
            text="generated answer",
            detection={"score": 0.0, "is_watermarked": False},
            metadata={"backend": "dummy"},
            avg_entropy_bits=None,
            avg_top1_prob=None,
        )


class GenerationRunIdentityTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path, Path]:
        dataset = root / "data.jsonl"
        dataset.write_text(
            json.dumps({"prefix": "Why?", "gold_completion": "Because."}) + "\n",
            encoding="utf-8",
        )
        manifest = root / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "track_name": "unit",
                    "description": "unit",
                    "dataset_path": "data.jsonl",
                    "model_name": "org/model",
                    "results_subdir": "unit",
                    "methods": ["vanilla"],
                    "attacks": ["none"],
                    "num_samples": 1,
                    "max_new_tokens": 8,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "top_k": 50,
                    "load_in_4bit": False,
                    "extras": {"protocol_id": "unit-v1"},
                }
            ),
            encoding="utf-8",
        )
        return manifest, dataset, root / "out.jsonl", root / "summary.json"

    def _run(self, manifest: Path, output: Path, summary: Path, *extra: str) -> None:
        argv = [
            "run_generation.py",
            "--manifest",
            str(manifest),
            "--method",
            "vanilla",
            "--output-file",
            str(output),
            "--summary-file",
            str(summary),
            "--seed",
            "7",
            "--require-hf-model-revisions",
            *extra,
        ]
        with patch("common.run_generation.WatermarkExperimentAdapter", DummyAdapter), patch.object(
            sys, "argv", argv
        ):
            main()

    def test_writes_revision_bound_sidecar_and_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, _dataset, output, summary = self._fixture(Path(directory))
            self._run(manifest, output, summary)

            identity = json.loads(
                output.with_name(output.name + ".run.json").read_text(encoding="utf-8")
            )
            self.assertEqual(identity["schema_version"], "generation_run_identity_v1")
            self.assertEqual(identity["num_samples"], 1)
            self.assertEqual(
                identity["model_provenance"]["source_model"]["resolved_commit"],
                COMMIT,
            )
            row = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(row["model_revision"], COMMIT)
            self.assertEqual(row["generation_run_fingerprint"], identity["run_fingerprint"])
            self.assertEqual(
                json.loads(summary.read_text(encoding="utf-8"))["config"]["run_fingerprint"],
                identity["run_fingerprint"],
            )

    def test_resume_requires_matching_sidecar_even_for_empty_legacy_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, _dataset, output, summary = self._fixture(Path(directory))
            output.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "without run identity"):
                self._run(manifest, output, summary, "--resume")

    def test_resume_rejects_configuration_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, _dataset, output, summary = self._fixture(Path(directory))
            self._run(manifest, output, summary)
            argv = [
                "run_generation.py",
                "--manifest",
                str(manifest),
                "--method",
                "vanilla",
                "--output-file",
                str(output),
                "--summary-file",
                str(summary),
                "--seed",
                "8",
                "--require-hf-model-revisions",
                "--resume",
            ]
            with patch("common.run_generation.WatermarkExperimentAdapter", DummyAdapter), patch.object(
                sys, "argv", argv
            ), self.assertRaisesRegex(RuntimeError, "different input/model revision"):
                main()


if __name__ == "__main__":
    unittest.main()
