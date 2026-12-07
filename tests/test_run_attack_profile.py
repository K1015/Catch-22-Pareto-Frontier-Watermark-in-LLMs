from __future__ import annotations

import json
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.run_attack_suite import (  # noqa: E402
    load_attack_profile,
    resolve_controller_edit_rate_settings,
)


class FrozenAttackProfileLoadingTests(unittest.TestCase):
    def test_controller_budget_is_separate_from_selection_gate(self) -> None:
        profile = {
            "parameters": {
                "controller_target_edit_rate": 0.17,
                "controller_edit_rate_tolerance": 0.01,
            }
        }
        self.assertEqual(
            resolve_controller_edit_rate_settings(
                profile,
                selection_target=0.15,
                selection_tolerance=0.02,
            ),
            (0.17, 0.01),
        )
        self.assertEqual(
            resolve_controller_edit_rate_settings(
                {},
                selection_target=0.15,
                selection_tolerance=0.02,
            ),
            (0.15, 0.02),
        )

    def test_required_frozen_profile_cannot_be_omitted(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires --attack-profile-file"):
            load_attack_profile(None, "synonym", require_frozen=True)

    def test_required_frozen_profile_must_be_verified_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "frozen",
                        "protocol_id": "protocol-v1",
                        "source_model": "test/model",
                        "attack_name": "synonym",
                        "parameters": {"requested_edit_rate": 0.1},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "top-level profiles object"):
                load_attack_profile(str(path), "synonym", require_frozen=True)

    def test_verified_frozen_bundle_loads_declared_protocol_and_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "frozen",
                        "protocol_id": "protocol-v1",
                        "source_model": "test/model",
                        "profiles": {
                            "synonym": {
                                "attack_name": "synonym",
                                "parameters": {"requested_edit_rate": 0.1},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            profile, profile_hash = load_attack_profile(
                str(path), "synonym", require_frozen=True
            )
            self.assertEqual(profile["bundle_protocol_id"], "protocol-v1")
            self.assertEqual(profile["bundle_source_model"], "test/model")
            self.assertEqual(len(str(profile_hash)), 64)

    def test_lock_accepted_bundle_resolves_hash_bound_model_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "quality_summary.json"
            summary.write_text(
                json.dumps(
                    {
                        "config": {
                            "attack_name": "opt",
                            "strict_hf_model_revisions": True,
                            "model_provenance": {
                                "source_model": {
                                    "requested_identifier": "test/model",
                                    "resolved_commit": "a" * 40,
                                },
                                "attack_model": {
                                    "requested_identifier": "test/attack",
                                    "resolved_commit": "b" * 40,
                                },
                            },
                        }
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            summary_hash = hashlib.sha256(summary.read_bytes()).hexdigest()
            profile_path = root / "profile.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "status": "frozen",
                        "protocol_id": "protocol-v1",
                        "source_model": "test/model",
                        "profiles": {
                            "opt": {"attack_name": "opt", "parameters": {}}
                        },
                        "lock_audit": {
                            "opt": {
                                "summary_path": str(summary),
                                "summary_sha256": summary_hash,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            profile, _ = load_attack_profile(
                str(profile_path), "opt", require_frozen=True
            )
            self.assertEqual(
                profile["bundle_model_provenance"]["attack_model"]["resolved_commit"],
                "b" * 40,
            )

            summary.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed or disappeared"):
                load_attack_profile(str(profile_path), "opt", require_frozen=True)


if __name__ == "__main__":
    unittest.main()
