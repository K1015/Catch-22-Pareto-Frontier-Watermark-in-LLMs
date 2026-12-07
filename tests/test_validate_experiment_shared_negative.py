from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

from common.validate_experiment import _checks_for_manifest


class SharedNegativeLayoutTests(unittest.TestCase):
    def _manifest(self, *, shared: bool) -> SimpleNamespace:
        return SimpleNamespace(
            attacks=["none", "dipper", "synonym"],
            methods=["kgw", "unigram"],
            num_samples=100,
            extras={
                "share_vanilla_attacks": shared,
                "shared_negative_attack_root": "shared_negative/attacks",
            },
            table=None,
        )

    def test_shared_layout_checks_each_negative_attack_once(self) -> None:
        root = Path("/tmp/catch22-shared-negative-test")
        checks = _checks_for_manifest(root, self._manifest(shared=True))
        paths = [check.path for check in checks]
        for attack in ("dipper", "synonym"):
            shared = root / "shared_negative" / "attacks" / attack
            self.assertEqual(1, paths.count(shared / "negative_attacked.jsonl"))
            self.assertEqual(1, paths.count(shared / "negative_summary.json"))
        self.assertFalse(
            any(
                check.path.name == "negative_attacked.jsonl"
                and "shared_negative" not in check.path.parts
                for check in checks
            )
        )

    def test_unshared_layout_keeps_method_local_negative_attacks(self) -> None:
        root = Path("/tmp/catch22-unshared-negative-test")
        checks = _checks_for_manifest(root, self._manifest(shared=False))
        paths = [check.path for check in checks]
        for method in ("kgw", "unigram"):
            for attack in ("dipper", "synonym"):
                method_root = root / method / "attacks" / attack
                self.assertIn(method_root / "negative_attacked.jsonl", paths)
                self.assertIn(method_root / "negative_summary.json", paths)
        self.assertFalse(any("shared_negative" in check.path.parts for check in checks))


if __name__ == "__main__":
    unittest.main(verbosity=2)
