"""Checks of common/paper_hybrid_rule.py against the paper's definitions and printed values."""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

from common import paper_hybrid_rule as phr


def args(**kw):
    base = dict(beta=0.01, dp_survival_fraction=0.9, tau=None, tau_s=None, M=1.0, M_s=1.0)
    base.update(kw)
    return SimpleNamespace(**base)


class StageTwoScore(unittest.TestCase):
    def test_reproduces_paper_appendix_scores(self):
        # (AUC, z) -> S as printed in the paper's stage-2 table.
        table = {
            "HCW": (0.910, 3.40, 1.137), "DiPMark": (0.900, 3.90, 1.104),
            "HeavyWater": (0.880, 4.20, 1.072), "SimplexWater": (0.870, 4.50, 1.052),
            "Unigram": (0.880, 8.80, 0.982), "KGW": (0.860, 9.60, 0.954),
            "PMark": (0.850, 1.20, 1.305), "SemStamp": (0.820, 1.50, 1.220),
            "SimMark": (0.800, 1.70, 1.170), "CGW": (0.990, -5.80, 1.990),
        }
        for name, (auc, z, s) in table.items():
            self.assertAlmostEqual(phr.s_score(auc, z), s, places=3, msg=name)


class RequiredBudget(unittest.TestCase):
    def test_corollary_example_tolerable_edit_rate(self):
        # Paper: T = 500, D0 = 0.02 bits/token, beta = 0.01 -> eps_tok ~ 0.18.
        eps = 1 - math.sqrt(math.log2(100) / (500 * 0.02))
        self.assertAlmostEqual(eps, 0.185, places=3)
        self.assertAlmostEqual(phr.d_req_tok(0.01, 500, eps), 0.02, places=9)

    def test_semantic_budget_diverges_at_half_flip_rate(self):
        self.assertTrue(math.isinf(phr.d_req_sem(0.01, 12, 0.5)))

    def test_pinsker_cap(self):
        self.assertAlmostEqual(phr.d_stealth(0.1, 1.0), 2 * 0.01 / math.log(2))


class FamilySelection(unittest.TestCase):
    def test_dp_selected_without_edits_only(self):
        self.assertEqual(phr.select_family(0.0, 0.0, 300, 12, args())["family"], "dp")
        self.assertNotEqual(phr.select_family(0.15, 0.05, 300, 12, args())["family"], "dp")

    def test_exact_binomial_is_implied_by_hoeffding_condition(self):
        K, beta, frac = 300, 0.01, 0.8
        eps = 1 - (frac + math.sqrt(math.log(1 / beta) / (2 * K)))  # Algorithm 1, line 3 holds with equality
        out = phr.select_family(eps - 1e-9, 0.0, K, 12, args(dp_survival_fraction=frac))
        self.assertEqual(out["family"], "dp")

    def test_eq6_selects_semantic_when_it_retains_more_capacity(self):
        # retention ratio (1-2*.05)^2/(1-.25)^2 = 1.44 > T_s/T = 12/300
        out = phr.select_family(0.25, 0.05, 300, 12, args())
        self.assertEqual(out["family"], "semantic")
        self.assertEqual(out["basis"], "(iii) eq. (6)")

    def test_eq6_selects_token_when_semantic_signal_is_lost(self):
        # eps_s close to 1/2 leaves almost no semantic capacity
        out = phr.select_family(0.25, 0.49, 300, 12, args())
        self.assertEqual(out["family"], "token")

    def test_stealth_caps_decide_feasibility(self):
        out = phr.select_family(0.25, 0.10, 280, 12, args(tau=0.2, tau_s=0.1))
        self.assertTrue(out["feasible_tok"])
        self.assertFalse(out["feasible_sem"])
        self.assertEqual(out["family"], "token")
        out = phr.select_family(0.25, 0.10, 280, 12, args(tau=0.2, tau_s=0.9))
        self.assertTrue(out["feasible_tok"] and out["feasible_sem"])
        self.assertEqual(out["family"], "semantic")


class FlipRateAlignment(unittest.TestCase):
    def bits(self, *pairs):
        return [(set(phr.WORD.findall(t.lower())), b) for t, b in pairs]

    def test_identical_sentences_align_one_to_one(self):
        a = self.bits(("the cat sat on the mat", 1), ("dogs bark loudly at night", 1))
        self.assertEqual(phr._align(a, a, 0.3), [(0, 0), (1, 1)])

    def test_dropped_sentence_is_unaligned(self):
        a = self.bits(("the cat sat on the mat", 1), ("dogs bark loudly at night", 1), ("rain fell all day", 0))
        b = self.bits(("the cat sat on a mat", 1), ("rain fell the whole day", 0))
        pairs = phr._align(a, b, 0.3)
        self.assertEqual([i for i, _ in pairs], [0, 2])


if __name__ == "__main__":
    unittest.main()
