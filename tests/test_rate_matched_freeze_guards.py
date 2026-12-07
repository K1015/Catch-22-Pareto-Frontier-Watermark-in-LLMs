from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.freeze_rate_matched_protocol import (  # noqa: E402
    EXPECTED_REFERENCE_ROWS,
    PROTOCOL_ID,
    SOURCE_MODEL,
    canonical_sha256,
    validate_attacked_rows_against_raw,
    validate_generation_rows,
    validate_run_identity,
)


class RateMatchedFreezeGuardTests(unittest.TestCase):
    commit = "a" * 40
    generation_fingerprint = "b" * 64

    def _source_rows(self) -> list[dict]:
        return [
            {
                "source_q_id": f"q{index}",
                "q_id": f"q{index}",
                "split": "keyless_null",
                "split_index": index,
                "source_index": 1000 + index,
                "source_file_sha256": "c" * 64,
                "source_row_sha256": hashlib.sha256(f"row-{index}".encode()).hexdigest(),
                "prefix": f"Q: question {index}?\nA:",
            }
            for index in range(EXPECTED_REFERENCE_ROWS)
        ]

    def _generated_rows(self, source_rows: list[dict]) -> list[dict]:
        return [
            {
                "protocol_id": PROTOCOL_ID,
                "protocol_sample_id": row["source_q_id"],
                "protocol_split": "keyless_null",
                "protocol_index": row["split_index"],
                "source_row_index": row["source_index"],
                "source_dataset_sha256": row["source_file_sha256"],
                "source_row_sha256": row["source_row_sha256"],
                "prompt_sha256": hashlib.sha256(row["prefix"].encode()).hexdigest(),
                "prefix": row["prefix"],
                "gold_completion": "gold",
                "gen_completion": [f"generated answer {row['split_index']}"],
                "method": "vanilla",
                "model_name": SOURCE_MODEL,
                "model_revision": self.commit,
                "model_revisions": {"source_model": self.commit},
                "generation_run_fingerprint": self.generation_fingerprint,
                "generation_seed": 5001 + row["split_index"] * 1009,
                "generation_params": {
                    "max_new_tokens": 1000,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "top_k": 50,
                },
            }
            for row in source_rows
        ]

    def test_generation_rows_bind_prompt_seed_and_model_revision(self) -> None:
        source_rows = self._source_rows()
        generated_rows = self._generated_rows(source_rows)
        validate_generation_rows(
            generated_rows,
            source_rows,
            label="fixture",
            split_name="keyless_null",
            seed=5001,
            run_fingerprint=self.generation_fingerprint,
            model_revision=self.commit,
        )

        tampered = copy.deepcopy(generated_rows)
        tampered[3]["generation_seed"] += 1
        with self.assertRaisesRegex(ValueError, "generation_seed"):
            validate_generation_rows(
                tampered,
                source_rows,
                label="fixture",
                split_name="keyless_null",
                seed=5001,
                run_fingerprint=self.generation_fingerprint,
                model_revision=self.commit,
            )

    def test_attacked_rows_preserve_raw_provenance_and_attack_identity(self) -> None:
        raw_rows = self._generated_rows(self._source_rows())
        attack_fingerprint = "d" * 64
        attacked_rows = copy.deepcopy(raw_rows)
        for row in attacked_rows:
            row["gen_completion"] = [row["gen_completion"][0] + " changed"]
            row["attack_stats"] = {
                "attack_name": "synonym",
                "attack_profile_sha256": "e" * 64,
                "attack_run_fingerprint": attack_fingerprint,
                "model_revisions": {"source_model": self.commit},
            }
        validate_attacked_rows_against_raw(
            attacked_rows,
            raw_rows,
            attack="synonym",
            replicate="a",
            profile_hash="e" * 64,
            run_fingerprint=attack_fingerprint,
            model_revisions={"source_model": self.commit},
        )

        attacked_rows[0]["prompt_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "prompt_sha256"):
            validate_attacked_rows_against_raw(
                attacked_rows,
                raw_rows,
                attack="synonym",
                replicate="a",
                profile_hash="e" * 64,
                run_fingerprint=attack_fingerprint,
                model_revisions={"source_model": self.commit},
            )

    def test_run_sidecar_requires_canonical_fingerprint_and_immutable_revision(self) -> None:
        identity = {
            "schema_version": "generation_run_identity_v1",
            "model_provenance": {
                "source_model": {
                    "requested_identifier": SOURCE_MODEL,
                    "resolved_commit": self.commit,
                }
            },
            "strict_hf_model_revisions": True,
        }
        identity["run_fingerprint"] = canonical_sha256(identity)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.jsonl.run.json"
            path.write_text(json.dumps(identity), encoding="utf-8")
            spec = validate_run_identity(
                path,
                {"schema_version": "generation_run_identity_v1"},
                "fixture",
                expected_model_roles={"source_model": SOURCE_MODEL},
            )
            self.assertEqual(spec["model_revisions"]["source_model"], self.commit)

            identity["model_provenance"]["source_model"]["resolved_commit"] = "mutable-main"
            identity["run_fingerprint"] = canonical_sha256(
                {key: value for key, value in identity.items() if key != "run_fingerprint"}
            )
            path.write_text(json.dumps(identity), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not an immutable commit"):
                validate_run_identity(
                    path,
                    {"schema_version": "generation_run_identity_v1"},
                    "fixture",
                    expected_model_roles={"source_model": SOURCE_MODEL},
                )


if __name__ == "__main__":
    unittest.main()
