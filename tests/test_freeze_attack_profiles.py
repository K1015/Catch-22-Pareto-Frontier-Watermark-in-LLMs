from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from common.calibrate_attack_profiles import CalibrationError
from common.freeze_attack_profiles import build_frozen_profile, file_sha256


class AttackProfileLockTests(unittest.TestCase):
    def _fixture(
        self,
        root: Path,
        *,
        qid_hash: str | None = None,
        summary_overrides: dict | None = None,
    ) -> Path:
        lock_split = root / "attack_calibration_lock.jsonl"
        lock_split.write_text(
            json.dumps({"q_id": "a", "source_q_id": "a"}) + "\n"
            + json.dumps({"q_id": "b", "source_q_id": "b"}) + "\n",
            encoding="utf-8",
        )
        selected = root / "selected.json"
        selected.write_text(
            json.dumps(
                {
                    "status": "development_selected",
                    "profiles": {
                        "synonym": {
                            "attack_name": "synonym",
                            "parameters": {"target_edit_rate": 0.15, "edit_rate_tolerance": 0.02},
                        }
                    },
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        expected_qid_hash = hashlib.sha256(b"a\nb\n").hexdigest()
        lock_split_hash = file_sha256(lock_split)
        summary = root / "synonym.summary.json"
        summary_payload = {
            "split": "attack_calibration_lock",
            "num_pairs": 2,
            "qid_sha256": qid_hash or expected_qid_hash,
            "calibration_split_sha256": lock_split_hash,
            "protocol_id": "test",
            "source_model": "model",
            "attack_name": "synonym",
            "attack_profile_sha256": file_sha256(selected),
            "mean_realized_edit_rate": 0.15,
            "edit_rate_ci95": 0.01,
            "lock_mean_bertscore": 0.95,
            "malformed_output_rate": 0.0,
            "blank_output_rate": 0.0,
            "config": {"attack_profile_sha256": file_sha256(selected)},
        }
        summary_payload.update(summary_overrides or {})
        summary.write_text(
            json.dumps(summary_payload),
            encoding="utf-8",
        )
        manifest = root / "lock_evidence.json"
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "protocol_id": "test",
                    "source_model": "model",
                    "selected_profile_path": str(selected),
                    "lock_split_path": str(lock_split),
                    "lock_split_sha256": lock_split_hash,
                    "attacks": {
                        "synonym": {"summary_path": str(summary), "min_bertscore": 0.90}
                    },
                }
            ),
            encoding="utf-8",
        )
        return manifest

    def test_freeze_binds_quality_summary_to_exact_lock_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            profile = build_frozen_profile(self._fixture(Path(temporary)))
        self.assertEqual(profile["status"], "frozen")
        self.assertEqual(profile["lock_split"]["num_pairs"], 2)
        self.assertEqual(profile["profiles"]["synonym"]["profile_version"], "frozen-lock-v1")

    def test_freeze_rejects_mislabeled_non_lock_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = self._fixture(Path(temporary), qid_hash="0" * 64)
            with self.assertRaisesRegex(CalibrationError, "IDs do not match"):
                build_frozen_profile(manifest)

    def test_freeze_rejects_wrong_lock_provenance(self) -> None:
        cases = (
            ({"protocol_id": "other"}, "protocol ID"),
            ({"source_model": "other/model"}, "source model"),
            ({"calibration_split_sha256": "0" * 64}, "lock split hash"),
            ({"attack_name": "other"}, "wrong attack name"),
        )
        for overrides, message in cases:
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as temporary:
                manifest = self._fixture(Path(temporary), summary_overrides=overrides)
                with self.assertRaisesRegex(CalibrationError, message):
                    build_frozen_profile(manifest)


if __name__ == "__main__":
    unittest.main()
