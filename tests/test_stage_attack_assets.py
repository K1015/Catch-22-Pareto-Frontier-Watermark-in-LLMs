from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from common.stage_attack_assets import _require_nltk_resource


class StageAttackAssetsTests(unittest.TestCase):
    @staticmethod
    def _nltk(root: str):
        return types.SimpleNamespace(data=types.SimpleNamespace(path=[root]))

    def test_accepts_staged_directory_without_nltk_find(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resource = Path(tmp) / "tokenizers" / "punkt_tab"
            resource.mkdir(parents=True)
            with mock.patch(
                "common.stage_attack_assets._load_nltk",
                return_value=self._nltk(tmp),
            ):
                _require_nltk_resource(
                    "punkt_tab",
                    ("tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"),
                )

    def test_accepts_staged_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resource = Path(tmp) / "tokenizers" / "punkt_tab.zip"
            resource.parent.mkdir(parents=True)
            resource.write_bytes(b"fixture")
            with mock.patch(
                "common.stage_attack_assets._load_nltk",
                return_value=self._nltk(tmp),
            ):
                _require_nltk_resource(
                    "punkt_tab",
                    ("tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"),
                )

    def test_rejects_missing_resource(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch(
                "common.stage_attack_assets._load_nltk",
                return_value=self._nltk(tmp),
            ):
                with self.assertRaisesRegex(RuntimeError, "punkt_tab"):
                    _require_nltk_resource(
                        "punkt_tab",
                        ("tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"),
                    )


if __name__ == "__main__":
    unittest.main()
