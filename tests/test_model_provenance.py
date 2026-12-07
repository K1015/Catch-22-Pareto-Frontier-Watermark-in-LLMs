from __future__ import annotations

import unittest

from common.model_provenance import (
    canonical_sha256,
    compact_model_revisions,
    require_complete_revisions,
    resolve_hf_model_revision,
    validate_run_identity_fingerprint,
)


COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


class DummyConfig:
    def __init__(self, commit: str | None):
        self._commit_hash = commit


class DummyModel:
    def __init__(self, commit: str | None):
        self.config = DummyConfig(commit)


class DummyTokenizer:
    def __init__(self, commit: str | None):
        self.init_kwargs = {"_commit_hash": commit}


class ModelProvenanceTests(unittest.TestCase):
    def test_resolves_matching_model_and_tokenizer_commit(self) -> None:
        observed = resolve_hf_model_revision(
            "org/model",
            DummyModel(COMMIT_A),
            DummyTokenizer(COMMIT_A.upper()),
            require_immutable=True,
            role="source model",
        )
        self.assertEqual(
            observed,
            {"requested_identifier": "org/model", "resolved_commit": COMMIT_A},
        )

    def test_resolves_snapshot_path_without_component_metadata(self) -> None:
        observed = resolve_hf_model_revision(
            f"/cache/models--org--model/snapshots/{COMMIT_B}/weights",
            require_immutable=True,
        )
        self.assertEqual(observed["resolved_commit"], COMMIT_B)

    def test_conflicting_components_always_fail(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Conflicting immutable"):
            resolve_hf_model_revision(
                "org/model",
                DummyModel(COMMIT_A),
                DummyTokenizer(COMMIT_B),
            )

    def test_missing_commit_is_legacy_optional_but_strictly_rejected(self) -> None:
        observed = resolve_hf_model_revision("org/model", DummyModel(None))
        self.assertIsNone(observed["resolved_commit"])
        with self.assertRaisesRegex(RuntimeError, "strict model provenance"):
            resolve_hf_model_revision(
                "org/model",
                DummyModel(None),
                require_immutable=True,
            )

    def test_compact_and_complete_revision_checks(self) -> None:
        provenance = {
            "source_model": {
                "requested_identifier": "org/source",
                "resolved_commit": COMMIT_A,
            },
            "attack_model": {
                "requested_identifier": "org/attack",
                "resolved_commit": COMMIT_B,
            },
        }
        require_complete_revisions(provenance, ("source_model", "attack_model"))
        self.assertEqual(
            compact_model_revisions(provenance),
            {"attack_model": COMMIT_B, "source_model": COMMIT_A},
        )
        with self.assertRaisesRegex(RuntimeError, "translation_model"):
            require_complete_revisions(provenance, ("source_model", "translation_model"))

    def test_canonical_fingerprint_is_key_order_independent(self) -> None:
        self.assertEqual(
            canonical_sha256({"b": 2, "a": 1}),
            canonical_sha256({"a": 1, "b": 2}),
        )

    def test_resume_identity_rejects_tampering_and_config_drift(self) -> None:
        payload = {"schema_version": "generation_run_identity_v1", "seed": 7}
        fingerprint = canonical_sha256(payload)
        identity = {**payload, "run_fingerprint": fingerprint}
        validate_run_identity_fingerprint(identity, fingerprint, label="Generation")

        tampered = {**identity, "seed": 8}
        with self.assertRaisesRegex(RuntimeError, "internally inconsistent"):
            validate_run_identity_fingerprint(tampered, fingerprint, label="Generation")

        other_payload = {**payload, "seed": 9}
        other_fingerprint = canonical_sha256(other_payload)
        with self.assertRaisesRegex(RuntimeError, "different input/model revision"):
            validate_run_identity_fingerprint(identity, other_fingerprint, label="Generation")


if __name__ == "__main__":
    unittest.main()
