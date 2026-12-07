"""PMark hard token cap (no GPU, no model load).

Stubs the sentence sampler so the budget logic in generate_watermarked is
exercised directly, including a single sentence longer than the budget.
Requires the patched PMark checkout (scripts/fetch_external.sh) and the
Llama-2 tokenizer files.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = Path(os.environ.get("CATCH22_EXTERNAL_DIR", ROOT / "external"))
TOKENIZER = os.environ.get("CATCH22_TEST_TOKENIZER", "meta-llama/Llama-2-7b-hf")
CAP = 300


def _load():
    sys.path.insert(0, str(ROOT / "Llama2-Watermark"))
    sys.path.insert(0, str(EXTERNAL / "PMark"))
    from transformers import AutoTokenizer

    import llama2_PMark_inference_LFQA as pm

    return pm, AutoTokenizer.from_pretrained(TOKENIZER)


@unittest.skipUnless((EXTERNAL / "PMark").is_dir(), "patched PMark checkout not found (run scripts/fetch_external.sh)")
class PMarkTokenCapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pm, cls.tok = _load()

    def _build(self, sentences):
        pm = self.pm
        obj = object.__new__(pm.Llama2PMarkLFQA)
        obj.tokenizer = self.tok
        obj.model = None
        obj.embedder = None
        obj.model_name = "stub"
        obj.config = pm.PMarkConfig()
        obj.last_completion_token_ids = []
        obj.last_generation_metadata = {}
        seq = list(sentences)

        def fake_sampler(**kwargs):
            return {"text": seq.pop(0), "rand_flag": 0, "select_num": 1, "total_num": 16} if seq else None

        pm.sample_next_sentence_msignal = fake_sampler
        return obj

    def _check(self, sentences):
        obj = self._build(sentences)
        text = obj.generate_watermarked("Explain cellular respiration.", max_new_tokens=CAP)
        n = len(self.tok.encode(text, add_special_tokens=False))
        self.assertGreater(n, 0)
        self.assertLessEqual(n, CAP + 10)
        for s in obj.last_generation_metadata["pmark_sentence_logs"]:
            if not s.get("truncated_to_budget"):
                self.assertIn(s["text"], text)

    sentence = "The mitochondria produce energy for the cell through respiration. " * 3
    long_sentence = "and then " * 2500

    def test_many_normal_sentences_stop_at_budget(self):
        self._check([self.sentence] * 12)

    def test_long_first_sentence_is_truncated(self):
        self._check([self.long_sentence] + [self.sentence] * 5)

    def test_long_sentence_after_short_one_stops(self):
        self._check([self.sentence, self.long_sentence, self.sentence])

    def test_short_text_passes_through(self):
        self._check([self.sentence])


if __name__ == "__main__":
    unittest.main()
