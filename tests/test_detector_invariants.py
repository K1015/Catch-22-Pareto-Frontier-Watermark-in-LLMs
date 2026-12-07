"""Detector invariants: detection is a function of (prompt, text, key) only, keys
are fixed across processes, and both classes are scored with the same statistic."""
from __future__ import annotations

import ast
import random
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WM = ROOT / "Llama2-Watermark"


def method_source(path: Path, cls: str, name: str) -> str:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return ast.get_source_segment(path.read_text(), item)
    raise AssertionError(f"{cls}.{name} not found in {path.name}")


class ScoringChannel(unittest.TestCase):
    def test_text_bound_metadata_is_stripped_for_every_condition(self):
        from common.score_outputs import TEXT_BOUND_METADATA_KEYS, scoring_metadata

        stored = {k: ["stored"] for k in TEXT_BOUND_METADATA_KEYS}
        for attack in (None, "none", "dipper"):
            row = {"generation_metadata": dict(stored, temperature=0.7),
                   "attack_stats": {"attack_name": attack} if attack else {}}
            meta = scoring_metadata(row)
            self.assertFalse(TEXT_BOUND_METADATA_KEYS & set(meta), attack)
            self.assertEqual(meta["temperature"], 0.7)

    def test_semantic_detectors_ignore_stored_sentences(self):
        for path, cls, key in [
            (WM / "llama2_SemStamp_inference_LFQA.py", None, "semstamp_sentences"),
            (WM / "llama2_SimMark_inference_LFQA.py", None, "simmark_sentences"),
        ]:
            tree = ast.parse(path.read_text())
            detect = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "detect_with_prompt"]
            self.assertTrue(detect, path.name)
            src = ast.get_source_segment(path.read_text(), detect[0])
            self.assertNotIn(f'"{key}"', src, f"{path.name} detector reads generation-time sentences")


class Keys(unittest.TestCase):
    def test_unigram_key_is_pinned(self):
        from common.method_registry import METHOD_SPECS

        self.assertEqual(METHOD_SPECS["unigram"].method_kwargs.get("watermark_key"), "catch22-unigram-key-v1")

    def test_hcw_key_is_independent_of_numpy_rng_state(self):
        src = method_source(WM / "llama2_HCW_inference_LFQA.py", "UnbiasedWatermark", "_generate_key")
        code = "\n".join(line.split("#", 1)[0] for line in src.splitlines())
        self.assertNotIn("np.random", code)
        ns: dict = {}
        exec("import hashlib\nfrom typing import List\nclass K:\n    DEFAULT_KEY_ID = 'catch22-hcw-key-v1'\n"
             + "\n".join("    " + line for line in src.splitlines()), ns)
        np.random.seed(1)
        k1 = ns["K"]()._generate_key()
        np.random.seed(999); random.seed(5)
        k2 = ns["K"]()._generate_key()
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 1024)


class NegativeScoring(unittest.TestCase):
    def test_gaussmark_scores_unkeyed_rows_with_the_run_key(self):
        src = method_source(WM / "llama2_GaussMark_inference_LFQA.py", "GaussMarkWatermarker", "detect_with_prompt")
        self.assertNotIn("missing_gaussmark_key_seed", src)
        self.assertIn("key_seed = 1234", src)

    def test_kuditipudi_retokenizes_attacked_text(self):
        text = (WM / "llama2_Kuditipudi_inference_LFQA.py").read_text()
        self.assertIn("token_ids = self.tokenizer.encode(generated_text, add_special_tokens=False)", text)

    def test_dipmark_uses_green_membership_statistic(self):
        text = (ROOT / "common" / "watermark_adapters.py").read_text()
        branch = text.split('elif self.method == "dipmark":', 2)[-1].split("elif self.method", 1)[0]
        self.assertIn("self._detect_dipmark(prompt, text)", branch)

    def test_no_generation_time_hybrid(self):
        self.assertFalse((WM / "llama2_Hybrid_inference_LFQA.py").exists())
        self.assertNotIn("HybridWatermarkedLLM", (ROOT / "common" / "watermark_adapters.py").read_text())


if __name__ == "__main__":
    unittest.main()
