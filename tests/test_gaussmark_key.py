"""GaussMark key: device-independent default, fingerprint, and key-mode checks (no model load)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Llama2-Watermark"))

import llama2_GaussMark_inference_LFQA as gm  # noqa: E402


def stub(key_device: str | None = None, shape=(64, 32)) -> gm.GaussMarkWatermarker:
    obj = object.__new__(gm.GaussMarkWatermarker)
    obj.config = gm.GaussMarkConfig()
    obj.key_device = gm.resolve_key_device(key_device)
    obj._key_cache = {}
    obj._key_sha = {}
    obj.target_weight = torch.nn.Parameter(torch.zeros(shape, dtype=torch.float16), requires_grad=False)
    return obj


class KeyGeneration(unittest.TestCase):
    def test_default_mode_is_cpu(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GAUSSMARK_KEY_DEVICE", None)
            self.assertEqual(gm.resolve_key_device(), "cpu")
        with mock.patch.dict(os.environ, {"GAUSSMARK_KEY_DEVICE": "cuda"}):
            self.assertEqual(gm.resolve_key_device(), "cuda")
        with self.assertRaises(ValueError):
            gm.resolve_key_device("tpu")

    def test_cpu_key_matches_seeded_cpu_draw(self):
        obj = stub("cpu")
        g = torch.Generator(device="cpu")
        g.manual_seed(1234)
        expected = (torch.randn((64, 32), generator=g, dtype=torch.float32) * obj.config.sigma).to(torch.float16)
        self.assertTrue(torch.equal(obj.generate_key(1234), expected))

    def test_key_is_cached_and_fingerprinted(self):
        obj = stub("cpu")
        k1, k2 = obj.generate_key(7), obj.generate_key(7)
        self.assertIs(k1, k2)
        self.assertEqual(obj.key_sha256(7), gm.key_fingerprint(k1))
        self.assertNotEqual(obj.key_sha256(7), obj.key_sha256(8))

    def test_only_the_current_key_tensor_is_kept(self):
        obj = stub("cpu")
        for seed in range(1234, 1244):
            obj.generate_key(seed)
        self.assertEqual(list(obj._key_cache), [1243])
        self.assertEqual(len(obj._key_sha), 10)
        k = obj.generate_key(1234)  # regenerated deterministically
        self.assertEqual(gm.key_fingerprint(k), obj.key_sha256(1234))


class DetectionKeyChecks(unittest.TestCase):
    def detect(self, obj, metadata):
        return obj.detect_with_prompt("prompt", "text", generation_metadata=metadata)

    def test_row_without_key_mode_requires_cuda_mode(self):
        with self.assertRaisesRegex(ValueError, "GAUSSMARK_KEY_DEVICE=cuda"):
            self.detect(stub("cpu"), {"gaussmark_key_seed": 1234})

    def test_key_mode_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "key mode 'cuda'"):
            self.detect(stub("cpu"), {"gaussmark_key_seed": 1234, "gaussmark_key_device": "cuda"})

    def test_fingerprint_mismatch_is_rejected(self):
        obj = stub("cpu")
        obj.tokenizer = mock.Mock(encode=lambda text, add_special_tokens=False: [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            self.detect(obj, {"gaussmark_key_seed": 1234, "gaussmark_key_device": "cpu",
                              "gaussmark_key_sha256": "0" * 64})


if __name__ == "__main__":
    unittest.main()
