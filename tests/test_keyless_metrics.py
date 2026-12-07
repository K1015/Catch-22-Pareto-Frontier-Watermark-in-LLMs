from __future__ import annotations

import math
import unittest

from scipy import stats

from common.keyless_metrics import compute_attack_conditioned_paired_unigram_z


class DummyTokenizer:
    token_ids = {"a": 1, "b": 2, "c": 3, "d": 4}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [self.token_ids[token] for token in text.split()]


def make_row(q_id: str, text: str, attack_name: str = "dipper") -> dict:
    return {
        "q_id": q_id,
        "gen_completion": [text],
        "attack_stats": {"attack_name": attack_name},
    }


class AttackConditionedPairedUnigramZTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = DummyTokenizer()
        self.calibration = {
            "token_counts": {1: 80, 2: 20, 3: 5, 4: 1},
            "denominator": 200,
        }

    def compute(self, **overrides):
        inputs = {
            "watermarked_rows": [
                make_row("eval-1", "c"),
                make_row("eval-2", "b"),
                make_row("eval-3", "c"),
            ],
            "vanilla_rows": [
                make_row("eval-3", "b"),
                make_row("eval-1", "a"),
                make_row("eval-2", "a"),
            ],
            "null_vanilla_a_rows": [
                make_row("null-1", "b"),
                make_row("null-2", "a"),
                make_row("null-3", "c"),
            ],
            "null_vanilla_b_rows": [
                make_row("null-3", "b"),
                make_row("null-1", "a"),
                make_row("null-2", "a"),
            ],
            "tokenizer": self.tokenizer,
            "calibration": self.calibration,
            "attack_name": "dipper",
        }
        inputs.update(overrides)
        return compute_attack_conditioned_paired_unigram_z(**inputs)

    def token_surprisal(self, token: str) -> float:
        token_id = self.tokenizer.token_ids[token]
        return -math.log(
            (self.calibration["token_counts"][token_id] + 1) / self.calibration["denominator"]
        )

    @staticmethod
    def sample_variance(values: list[float], mean: float) -> float:
        return sum((value - mean) ** 2 for value in values) / (len(values) - 1)

    def test_matches_paired_welch_formula_and_reports_auditable_fields(self) -> None:
        result = self.compute()

        a = self.token_surprisal("a")
        b = self.token_surprisal("b")
        c = self.token_surprisal("c")
        eval_differences = [c - a, b - a, c - b]
        null_differences = [b - a, a - a, c - b]
        eval_mean = sum(eval_differences) / len(eval_differences)
        null_mean = sum(null_differences) / len(null_differences)
        eval_variance = self.sample_variance(eval_differences, eval_mean)
        null_variance = self.sample_variance(null_differences, null_mean)
        standard_error = math.sqrt(eval_variance / 3 + null_variance / 3)
        expected_z = (eval_mean - null_mean) / standard_error
        pooled_sd = math.sqrt((2 * eval_variance + 2 * null_variance) / 4)
        eval_se_variance = eval_variance / 3
        null_se_variance = null_variance / 3
        welch_df = standard_error**4 / (
            eval_se_variance**2 / 2 + null_se_variance**2 / 2
        )
        ci_critical = stats.t.ppf(0.975, df=welch_df)

        self.assertEqual(result["metric_name"], "attack_conditioned_paired_unigram_z")
        self.assertEqual(result["metric_version"], 1)
        self.assertEqual(result["attack_name"], "dipper")
        self.assertEqual(result["num_eval_pairs"], 3)
        self.assertEqual(result["num_null_pairs"], 3)
        self.assertAlmostEqual(result["signed_z"], expected_z, places=12)
        self.assertAlmostEqual(result["abs_z"], abs(expected_z), places=12)
        self.assertAlmostEqual(
            result["two_sided_p_value"],
            math.erfc(abs(expected_z) / math.sqrt(2)),
            places=12,
        )
        self.assertEqual(result["p_value_method"], "standard_normal_two_sided")
        self.assertAlmostEqual(result["welch_degrees_of_freedom"], welch_df, places=12)
        self.assertAlmostEqual(
            result["welch_two_sided_p_value"],
            2.0 * stats.t.sf(abs(expected_z), df=welch_df),
            places=12,
        )
        self.assertAlmostEqual(
            result["log_two_sided_p_value"],
            math.log(result["two_sided_p_value"]),
            places=12,
        )
        self.assertEqual(result["effect_size_method"], "cohen_d_pooled_paired_differences")
        self.assertAlmostEqual(
            result["effect_size"],
            (eval_mean - null_mean) / pooled_sd,
            places=12,
        )
        self.assertAlmostEqual(result["mean_shift"], eval_mean - null_mean, places=12)
        self.assertAlmostEqual(
            result["mean_shift_ci95_lower"],
            eval_mean - null_mean - ci_critical * standard_error,
            places=12,
        )
        self.assertAlmostEqual(
            result["mean_shift_ci95_upper"],
            eval_mean - null_mean + ci_critical * standard_error,
            places=12,
        )
        self.assertEqual(result["mean_shift_ci_method"], "welch_satterthwaite_t_95pct")
        self.assertAlmostEqual(result["eval_mean_paired_difference"], eval_mean, places=12)
        self.assertAlmostEqual(result["null_mean_paired_difference"], null_mean, places=12)
        self.assertAlmostEqual(result["standard_error"], standard_error, places=12)

    def test_rejects_duplicate_and_mismatched_pair_ids(self) -> None:
        duplicate = [make_row("eval-1", "c"), make_row("eval-1", "b")]
        with self.assertRaisesRegex(ValueError, "duplicate q_id"):
            self.compute(watermarked_rows=duplicate)

        mismatched_vanilla = [
            make_row("eval-1", "a"),
            make_row("eval-2", "a"),
            make_row("eval-X", "b"),
        ]
        with self.assertRaisesRegex(ValueError, "q_id mismatch"):
            self.compute(vanilla_rows=mismatched_vanilla)

    def test_rejects_overlapping_evaluation_and_null_splits(self) -> None:
        overlapping_null_a = [
            make_row("eval-1", "b"),
            make_row("null-2", "a"),
            make_row("null-3", "c"),
        ]
        overlapping_null_b = [
            make_row("eval-1", "a"),
            make_row("null-2", "a"),
            make_row("null-3", "b"),
        ]
        with self.assertRaisesRegex(ValueError, "Evaluation and null splits overlap"):
            self.compute(
                null_vanilla_a_rows=overlapping_null_a,
                null_vanilla_b_rows=overlapping_null_b,
            )

    def test_rejects_attack_mismatch(self) -> None:
        mismatched = [
            make_row("null-1", "b"),
            make_row("null-2", "a", attack_name="synonym"),
            make_row("null-3", "c"),
        ]
        with self.assertRaisesRegex(ValueError, "expected 'dipper'"):
            self.compute(null_vanilla_a_rows=mismatched)

    def test_rejects_zero_standard_error(self) -> None:
        watermarked = [make_row(f"eval-{idx}", "b") for idx in range(3)]
        vanilla = [make_row(f"eval-{idx}", "a") for idx in range(3)]
        null_a = [make_row(f"null-{idx}", "a") for idx in range(3)]
        null_b = [make_row(f"null-{idx}", "a") for idx in range(3)]

        with self.assertRaisesRegex(ValueError, "zero or non-finite standard error"):
            self.compute(
                watermarked_rows=watermarked,
                vanilla_rows=vanilla,
                null_vanilla_a_rows=null_a,
                null_vanilla_b_rows=null_b,
            )

    def test_large_z_keeps_a_finite_log_tail_after_probability_underflow(self) -> None:
        count = 1000
        watermarked = [make_row(f"eval-{idx}", "c" if idx else "b") for idx in range(count)]
        vanilla = [make_row(f"eval-{idx}", "a") for idx in range(count)]
        null_a = [make_row(f"null-{idx}", "b" if idx == 0 else "a") for idx in range(count)]
        null_b = [make_row(f"null-{idx}", "b" if idx == 1 else "a") for idx in range(count)]

        result = self.compute(
            watermarked_rows=watermarked,
            vanilla_rows=vanilla,
            null_vanilla_a_rows=null_a,
            null_vanilla_b_rows=null_b,
        )

        self.assertGreater(result["abs_z"], 38.0)
        self.assertEqual(result["two_sided_p_value"], 0.0)
        self.assertTrue(math.isfinite(result["log_two_sided_p_value"]))
        self.assertLess(result["log_two_sided_p_value"], -700.0)


if __name__ == "__main__":
    unittest.main()
