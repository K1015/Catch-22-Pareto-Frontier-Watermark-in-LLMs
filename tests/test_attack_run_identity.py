from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from common.run_attack_suite import main


COMMIT = "d" * 40


class DummyTokenizer:
    init_kwargs = {"_commit_hash": COMMIT}

    def encode(self, text: str, add_special_tokens: bool = False):
        del add_special_tokens
        return [sum(token.encode("utf-8")) for token in text.split()]


class AttackRunIdentityTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path, Path]:
        input_path = root / "input.jsonl"
        input_path.write_text(
            json.dumps(
                {
                    "sample_index": 0,
                    "prefix": "Why?",
                    "gen_completion": ["generated answer"],
                    "model_name": "org/model",
                    "model_revision": COMMIT,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        manifest = root / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "track_name": "unit",
                    "description": "unit",
                    "dataset_path": None,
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
        return manifest, input_path, root / "attacked.jsonl", root / "summary.json"

    def _run(
        self,
        manifest: Path,
        input_path: Path,
        output: Path,
        summary: Path,
        *,
        seed: int = 7,
    ) -> None:
        argv = [
            "run_attack_suite.py",
            "--manifest",
            str(manifest),
            "--attack-name",
            "none",
            "--input-file",
            str(input_path),
            "--output-file",
            str(output),
            "--summary-file",
            str(summary),
            "--source-model",
            "org/model",
            "--num-samples",
            "1",
            "--seed",
            str(seed),
            "--require-hf-model-revisions",
        ]
        with patch(
            "common.run_attack_suite.load_tokenizer_with_fallback",
            return_value=DummyTokenizer(),
        ), patch.object(sys, "argv", argv):
            main()

    def test_identity_attack_is_revision_bound_and_resume_checked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, input_path, output, summary = self._fixture(Path(directory))
            self._run(manifest, input_path, output, summary)
            identity_path = output.with_name(output.name + ".run.json")
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
            self.assertEqual(
                identity["model_provenance"]["source_model"]["resolved_commit"],
                COMMIT,
            )
            self.assertTrue(identity["strict_hf_model_revisions"])
            row = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                row["attack_stats"]["attack_run_fingerprint"],
                identity["run_fingerprint"],
            )

            self._run(manifest, input_path, output, summary)
            with self.assertRaisesRegex(RuntimeError, "different input/model revision"):
                self._run(manifest, input_path, output, summary, seed=8)

    def test_existing_identity_attack_output_requires_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, input_path, output, summary = self._fixture(Path(directory))
            output.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "without run identity"):
                self._run(manifest, input_path, output, summary)

    def test_strict_attack_rejects_source_revision_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, input_path, output, summary = self._fixture(Path(directory))
            row = json.loads(input_path.read_text(encoding="utf-8"))
            row["model_revision"] = "e" * 40
            input_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "input row's model_revision"):
                self._run(manifest, input_path, output, summary)


if __name__ == "__main__":
    unittest.main()
