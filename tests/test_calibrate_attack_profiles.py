from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.calibrate_attack_profiles import (  # noqa: E402
    CalibrationError,
    INPUT_SCHEMA_VERSION,
    SELECTOR_VERSION,
    build_attack_profile,
    build_frozen_attack_profile,
    select_attack_profiles,
    write_immutable_frozen_profile,
)


class AttackProfileSelectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write_json(self, relative_path: str, value: object) -> Path:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
        return path

    def _candidate(self, name: str, edit_rate: float, bertscore: float, config: dict | None = None) -> dict:
        summary_path = self._write_json(
            f"candidates/{name}.summary.json",
            {
                "schema_version": 1,
                "split": "dev",
                "dev_mean_edit_rate": edit_rate,
                "dev_mean_bertscore": bertscore,
            },
        )
        config_path = self._write_json(
            f"candidates/{name}.config.json",
            config if config is not None else {"candidate": name},
        )
        return {
            "summary_path": str(summary_path.relative_to(self.root)),
            "config_path": str(config_path.relative_to(self.root)),
        }

    def _manifest(self, candidates: list[dict], **overrides: float) -> Path:
        attack = {
            "target": 0.25,
            "tolerance": 0.05,
            "min_bertscore": 0.85,
            "candidates": candidates,
        }
        attack.update(overrides)
        return self._write_json(
            "calibration.json",
            {"schema_version": INPUT_SCHEMA_VERSION, "attacks": {"dipper": attack}},
        )

    def test_selects_rate_closest_candidate_after_bertscore_floor(self) -> None:
        below_quality = self._candidate("closest_but_low_quality", 0.251, 0.84)
        selected = self._candidate("selected", 0.26, 0.90, {"lexical_diversity": 20})
        farther = self._candidate("farther", 0.28, 0.99)
        manifest_path = self._manifest([below_quality, farther, selected], tolerance=0.01)
        output_path = self.root / "profile.json"

        profile = select_attack_profiles(manifest_path, output_path)

        attack = profile["attacks"]["dipper"]
        self.assertEqual(attack["selected_candidate"]["config"], {"lexical_diversity": 20})
        self.assertAlmostEqual(attack["selected_candidate"]["absolute_edit_rate_error"], 0.01)
        self.assertEqual(profile["selector"]["version"], SELECTOR_VERSION)
        self.assertEqual(len(profile["input_manifest"]["sha256"]), 64)
        self.assertEqual(len(attack["selected_candidate"]["summary_sha256"]), 64)
        self.assertEqual(len(attack["selected_candidate"]["config_sha256"]), 64)
        self.assertEqual(json.loads(output_path.read_text(encoding="utf-8")), profile)

    def test_selected_profile_preserves_controller_settings_separately(self) -> None:
        selected = self._candidate(
            "controlled",
            0.25,
            0.90,
            {
                "edit_rate_control": "token-hunks",
                "target_edit_rate": 0.30,
                "edit_rate_tolerance": 0.02,
            },
        )
        profile = build_attack_profile(self._manifest([selected], tolerance=0.01))
        parameters = profile["profiles"]["dipper"]["parameters"]
        self.assertEqual(parameters["target_edit_rate"], 0.25)
        self.assertEqual(parameters["edit_rate_tolerance"], 0.01)
        self.assertEqual(parameters["controller_target_edit_rate"], 0.30)
        self.assertEqual(parameters["controller_edit_rate_tolerance"], 0.02)

    def test_selector_rejects_candidate_with_output_integrity_failure(self) -> None:
        malformed = self._candidate("malformed", 0.25, 0.99)
        summary_path = self.root / malformed["summary_path"]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["malformed_output_rate"] = 0.02
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaisesRegex(CalibrationError, "No eligible candidate"):
            build_attack_profile(self._manifest([malformed]))

    def test_tie_break_is_content_hash_based_and_independent_of_input_order(self) -> None:
        first = self._candidate("first", 0.25, 0.90, {"strength": 1})
        second = self._candidate("second", 0.25, 0.99, {"strength": 2})
        first_hash = hashlib.sha256((self.root / first["config_path"]).read_bytes()).hexdigest()
        second_hash = hashlib.sha256((self.root / second["config_path"]).read_bytes()).hexdigest()
        expected_hash = min(first_hash, second_hash)

        profile_forward = build_attack_profile(self._manifest([first, second]))
        reverse_manifest = self._write_json(
            "calibration_reverse.json",
            {
                "schema_version": INPUT_SCHEMA_VERSION,
                "attacks": {
                    "dipper": {
                        "target": 0.25,
                        "tolerance": 0.05,
                        "min_bertscore": 0.85,
                        "candidates": [second, first],
                    }
                },
            },
        )
        profile_reverse = build_attack_profile(reverse_manifest)

        self.assertEqual(
            profile_forward["attacks"]["dipper"]["selected_candidate"]["config_sha256"], expected_hash
        )
        self.assertEqual(
            profile_reverse["attacks"]["dipper"]["selected_candidate"]["config_sha256"], expected_hash
        )

    def test_rejects_forbidden_watermark_outcome_keys_recursively(self) -> None:
        forbidden_keys = ["AUC", "TPR", "z", "detection_stats", "watermark_metric"]
        for index, forbidden_key in enumerate(forbidden_keys):
            with self.subTest(forbidden_key=forbidden_key):
                candidate = self._candidate(f"forbidden_{index}", 0.25, 0.90)
                summary_path = self.root / candidate["summary_path"]
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                summary["nested"] = {forbidden_key: 0.99}
                summary_path.write_text(json.dumps(summary), encoding="utf-8")
                manifest = self._manifest([candidate])
                with self.assertRaisesRegex(CalibrationError, "Forbidden watermark-outcome key"):
                    build_attack_profile(manifest)

        config_candidate = self._candidate("forbidden_config", 0.25, 0.90)
        config_path = self.root / config_candidate["config_path"]
        config_path.write_text(json.dumps({"nested": {"keyless_z_score": 2.0}}), encoding="utf-8")
        with self.assertRaisesRegex(CalibrationError, "Forbidden watermark-outcome key"):
            build_attack_profile(self._manifest([config_candidate]))

    def test_rejects_sealed_test_candidate_and_output_paths(self) -> None:
        candidate = self._candidate("safe", 0.25, 0.90)
        sealed_summary = self._write_json(
            "sealed_test/safe.summary.json",
            {"split": "dev", "dev_mean_edit_rate": 0.25, "dev_mean_bertscore": 0.90},
        )
        candidate["summary_path"] = str(sealed_summary.relative_to(self.root))
        manifest = self._manifest([candidate])
        with self.assertRaisesRegex(CalibrationError, "sealed_test"):
            build_attack_profile(manifest)

        safe_manifest = self._manifest([self._candidate("output_check", 0.25, 0.90)])
        with self.assertRaisesRegex(CalibrationError, "sealed_test"):
            select_attack_profiles(safe_manifest, self.root / "sealed_test" / "profile.json")

    def test_rejects_non_dev_summary_and_infeasible_candidates(self) -> None:
        non_dev = self._candidate("non_dev", 0.25, 0.90)
        non_dev_summary = self.root / non_dev["summary_path"]
        value = json.loads(non_dev_summary.read_text(encoding="utf-8"))
        value["split"] = "test"
        non_dev_summary.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaisesRegex(CalibrationError, "split='dev'"):
            build_attack_profile(self._manifest([non_dev]))

        infeasible = self._candidate("infeasible", 0.40, 0.99)
        with self.assertRaisesRegex(CalibrationError, "No eligible candidate"):
            build_attack_profile(self._manifest([infeasible], tolerance=0.01))

    def test_freeze_rehashes_selected_artifacts_and_is_immutable(self) -> None:
        candidate = self._candidate("selected", 0.25, 0.91, {"sentence_coverage": 0.5})
        selected_path = self.root / "selected.json"
        select_attack_profiles(self._manifest([candidate]), selected_path)

        frozen = build_frozen_attack_profile(
            selected_path,
            protocol_id="test_protocol_v1",
            source_model="test/model",
        )
        frozen_path = self.root / "frozen.json"
        write_immutable_frozen_profile(frozen, frozen_path)
        write_immutable_frozen_profile(frozen, frozen_path)

        self.assertEqual(frozen["status"], "frozen")
        self.assertEqual(frozen["protocol_id"], "test_protocol_v1")
        self.assertEqual(frozen["source_model"], "test/model")
        self.assertEqual(
            frozen["profiles"]["dipper"]["parameters"]["target_edit_rate"], 0.25
        )

        changed = dict(frozen)
        changed["protocol_id"] = "different_protocol"
        with self.assertRaisesRegex(CalibrationError, "already exists with different contents"):
            write_immutable_frozen_profile(changed, frozen_path)

        summary_path = self.root / candidate["summary_path"]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["dev_mean_bertscore"] = 0.99
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaisesRegex(CalibrationError, "summary SHA-256 changed"):
            build_frozen_attack_profile(
                selected_path,
                protocol_id="test_protocol_v1",
                source_model="test/model",
            )

    def test_attack_bound_candidate_requires_matching_name_and_profile_hash(self) -> None:
        candidate = self._candidate("bound", 0.25, 0.91)
        config_path = self.root / candidate["config_path"]
        config_path.write_text(
            json.dumps(
                {
                    "attack_name": "dipper",
                    "profile_version": "candidate_config_v1",
                    "parameters": {"sentence_coverage": 0.5},
                }
            ),
            encoding="utf-8",
        )
        summary_path = self.root / candidate["summary_path"]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["attack_name"] = "dipper"
        summary["attack_profile_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

        profile = build_attack_profile(self._manifest([candidate]))
        self.assertEqual(
            profile["profiles"]["dipper"]["parameters"]["sentence_coverage"], 0.5
        )

        summary["attack_name"] = "synonym"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaisesRegex(CalibrationError, "attack_name does not match"):
            build_attack_profile(self._manifest([candidate]))

    def test_strict_provenance_binds_registered_split_and_input_artifacts(self) -> None:
        source = self.root / "source.jsonl"
        attacked = self.root / "attacked.jsonl"
        source_identity = {
            "schema_version": "generation_run_identity_v1",
            "strict_hf_model_revisions": True,
            "exact_stack_sha256": "f" * 64,
            "model_provenance": {
                "source_model": {
                    "requested_identifier": "model-v1",
                    "resolved_commit": "d" * 40,
                }
            },
        }
        source_identity["run_fingerprint"] = hashlib.sha256(
            json.dumps(source_identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        attacked_identity = {
            "schema_version": "attack_run_identity_v1",
            "strict_hf_model_revisions": True,
            "exact_stack_sha256": "f" * 64,
            "model_provenance": {
                "source_model": {
                    "requested_identifier": "model-v1",
                    "resolved_commit": "d" * 40,
                },
                "attack_model": {
                    "requested_identifier": "attack-model-v1",
                    "resolved_commit": "e" * 40,
                },
            },
        }
        attacked_identity["run_fingerprint"] = hashlib.sha256(
            json.dumps(attacked_identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        source_run = self._write_json("source.jsonl.run.json", source_identity)
        attacked_run = self._write_json("attacked.jsonl.run.json", attacked_identity)
        attack_summary = self._write_json(
            "attack.summary.json",
            {
                "total_samples": 1,
                "malformed_output_rate": 0.0,
                "blank_output_rate": 0.0,
                "config": {
                    "strict_hf_model_revisions": True,
                    "model_provenance": attacked_identity["model_provenance"],
                    "run_fingerprint": attacked_identity["run_fingerprint"],
                },
            },
        )
        source.write_text('{"q_id":"q1","gen_completion":["source"]}\n', encoding="utf-8")
        attacked.write_text('{"q_id":"q1","gen_completion":["changed"]}\n', encoding="utf-8")
        candidate = self._candidate(
            "strict",
            0.25,
            0.91,
            {
                "attack_name": "dipper",
                "profile_version": "candidate_config_v1",
                "parameters": {"sentence_coverage": 0.5},
            },
        )
        config_path = self.root / candidate["config_path"]
        summary_path = self.root / candidate["summary_path"]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.update(
            {
                "attack_name": "dipper",
                "attack_profile_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "protocol_id": "protocol-v1",
                "source_model": "model-v1",
                "num_pairs": 1,
                "calibration_split_sha256": "a" * 64,
                "qid_sha256": "b" * 64,
                "bertscore_model": "roberta-large",
                "bertscore_model_provenance": {
                    "requested_identifier": "roberta-large",
                    "resolved_commit": "c" * 40,
                },
                "exact_stack_sha256": "f" * 64,
                "input_sha256": {
                    "source": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "source_run": hashlib.sha256(source_run.read_bytes()).hexdigest(),
                    "attacked": hashlib.sha256(attacked.read_bytes()).hexdigest(),
                    "attacked_run": hashlib.sha256(attacked_run.read_bytes()).hexdigest(),
                    "attack_summary": hashlib.sha256(attack_summary.read_bytes()).hexdigest(),
                },
            }
        )
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        candidate.update(
            {
                "source_path": str(source.relative_to(self.root)),
                "source_run_path": str(source_run.relative_to(self.root)),
                "attacked_path": str(attacked.relative_to(self.root)),
                "attacked_run_path": str(attacked_run.relative_to(self.root)),
                "attack_summary_path": str(attack_summary.relative_to(self.root)),
            }
        )
        manifest = json.loads(self._manifest([candidate]).read_text(encoding="utf-8"))
        manifest.update(
            {
                "protocol_id": "protocol-v1",
                "source_model": "model-v1",
                "calibration_num_pairs": 1,
                "calibration_split_sha256": "a" * 64,
                "calibration_qid_sha256": "b" * 64,
            }
        )
        manifest_path = self._write_json("strict_manifest.json", manifest)

        profile = build_attack_profile(manifest_path)
        self.assertEqual(profile["calibration_provenance"]["calibration_num_pairs"], 1)
        selected_path = self.root / "strict_selected.json"
        select_attack_profiles(manifest_path, selected_path)
        frozen = build_frozen_attack_profile(
            selected_path,
            protocol_id="protocol-v1",
            source_model="model-v1",
        )
        self.assertEqual(
            frozen["verification"]["dipper"]["model_provenance"]["attack_model"][
                "resolved_commit"
            ],
            "e" * 40,
        )

        attacked.write_text('{"q_id":"q1","gen_completion":["tampered"]}\n', encoding="utf-8")
        with self.assertRaisesRegex(CalibrationError, "input hashes do not match"):
            build_attack_profile(manifest_path)


if __name__ == "__main__":
    unittest.main()
