from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from common.exact_stack import (
    ExactStackError,
    build_exact_stack_lock,
    path_sha256,
    resolve_cached_snapshot,
    resolve_model_reference,
    validate_exact_stack_file,
    validate_runtime_versions,
)


COMMIT_A = "a" * 40
COMMIT_B = "b" * 40
SCHEMA = "catch22_hf_exact_stack_v1"


class ExactStackTests(unittest.TestCase):
    def _spec(self, root: Path) -> Path:
        path = root / "spec.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": SCHEMA,
                    "runtime_packages": ["example-package"],
                    "nltk_resources": {"punkt": ["tokenizers/punkt"]},
                    "models": [
                        {"repo_id": "org/model", "purposes": ["unit test"]},
                    ],
                }
            ),
            encoding="utf-8",
        )
        return path

    def _snapshot(self, cache: Path, commit: str = COMMIT_A, *, add_ref: bool = True) -> Path:
        repo = cache / "models--org--model"
        snapshot = repo / "snapshots" / commit
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}\n", encoding="utf-8")
        if add_ref:
            (repo / "refs").mkdir(parents=True)
            (repo / "refs" / "main").write_text(commit + "\n", encoding="utf-8")
        return snapshot.resolve()

    def test_builds_and_resolves_one_offline_snapshot(self) -> None:
        with tempfile.TemporaryDirectory(prefix="exact_stack_") as temporary:
            root = Path(temporary)
            cache = root / "cache"
            snapshot = self._snapshot(cache)
            spec = self._spec(root)
            runtime = {
                "python": {"implementation": "CPython", "version": "test"},
                "packages": {"example-package": "1.2.3"},
            }
            nltk = {"punkt": {"path": str(root / "punkt"), "sha256": "f" * 64}}
            with patch("common.exact_stack.resolve_runtime_versions", return_value=runtime), patch(
                "common.exact_stack.resolve_nltk_resources", return_value=nltk
            ):
                payload = build_exact_stack_lock(spec, cache)
            lock = root / "exact_stack.lock.json"
            lock.write_text(json.dumps(payload), encoding="utf-8")

            report = validate_exact_stack_file(lock, spec_path=spec)
            self.assertEqual(COMMIT_A, report["models"]["org/model"]["revision"])
            self.assertEqual(
                str(snapshot),
                resolve_model_reference("org/model", lock_path=lock, required=False),
            )

    def test_does_not_guess_between_multiple_snapshots(self) -> None:
        with tempfile.TemporaryDirectory(prefix="exact_stack_") as temporary:
            cache = Path(temporary) / "cache"
            self._snapshot(cache, COMMIT_A, add_ref=False)
            self._snapshot(cache, COMMIT_B, add_ref=False)
            with self.assertRaisesRegex(ExactStackError, "Multiple cached snapshots"):
                resolve_cached_snapshot(cache, "org/model")

    def test_duplicate_revision_prefers_more_complete_snapshot(self) -> None:
        with tempfile.TemporaryDirectory(prefix="exact_stack_") as temporary:
            cache = Path(temporary) / "cache"
            complete = self._snapshot(cache)
            (complete / "tokenizer.json").write_text("{}\n", encoding="utf-8")

            incomplete = cache / "hub" / "models--org--model"
            snapshot = incomplete / "snapshots" / COMMIT_A
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}\n", encoding="utf-8")
            (incomplete / "refs").mkdir(parents=True)
            (incomplete / "refs" / "main").write_text(COMMIT_A + "\n", encoding="utf-8")

            resolved, revision = resolve_cached_snapshot(cache, "org/model")
            self.assertEqual(COMMIT_A, revision)
            self.assertEqual(complete, resolved)

    def test_equal_duplicate_revision_preserves_cache_root_priority(self) -> None:
        with tempfile.TemporaryDirectory(prefix="exact_stack_") as temporary:
            cache = Path(temporary) / "cache"
            preferred = self._snapshot(cache)

            duplicate = cache / "hub" / "models--org--model"
            snapshot = duplicate / "snapshots" / COMMIT_A
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}\n", encoding="utf-8")
            (duplicate / "refs").mkdir(parents=True)
            (duplicate / "refs" / "main").write_text(COMMIT_A + "\n", encoding="utf-8")

            resolved, revision = resolve_cached_snapshot(cache, "org/model")
            self.assertEqual(COMMIT_A, revision)
            self.assertEqual(preferred, resolved)

    def test_strict_resolution_rejects_unbound_alias(self) -> None:
        with tempfile.TemporaryDirectory(prefix="exact_stack_") as temporary:
            root = Path(temporary)
            cache = root / "cache"
            self._snapshot(cache)
            spec = self._spec(root)
            runtime = {
                "python": {"implementation": "CPython", "version": "test"},
                "packages": {"example-package": "1.2.3"},
            }
            nltk = {"punkt": {"path": str(root / "punkt"), "sha256": "f" * 64}}
            with patch("common.exact_stack.resolve_runtime_versions", return_value=runtime), patch(
                "common.exact_stack.resolve_nltk_resources", return_value=nltk
            ):
                payload = build_exact_stack_lock(spec, cache)
            lock = root / "lock.json"
            lock.write_text(json.dumps(payload), encoding="utf-8")
            with patch("common.exact_stack.validate_runtime_versions"), patch(
                "common.exact_stack.validate_nltk_resources"
            ):
                with self.assertRaisesRegex(ExactStackError, "not bound"):
                    resolve_model_reference("org/other", lock_path=lock, required=True)

    def test_runtime_version_drift_fails_closed(self) -> None:
        expected = {
            "python": {"implementation": "CPython", "version": "1"},
            "packages": {"package": "1"},
        }
        observed = {
            "python": {"implementation": "CPython", "version": "2"},
            "packages": {"package": "1"},
        }
        with patch("common.exact_stack.resolve_runtime_versions", return_value=observed):
            with self.assertRaisesRegex(ExactStackError, "runtime differs"):
                validate_runtime_versions(expected)

    def test_directory_hash_detects_resource_change(self) -> None:
        with tempfile.TemporaryDirectory(prefix="exact_stack_resource_") as temporary:
            resource = Path(temporary) / "punkt"
            resource.mkdir()
            file = resource / "english.pickle"
            file.write_bytes(b"first")
            before = path_sha256(resource)
            file.write_bytes(b"second")
            self.assertNotEqual(before, path_sha256(resource))


if __name__ == "__main__":
    unittest.main()
