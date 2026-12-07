from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from common import evaluate_outputs
from common.io_utils import (
    compute_auroc_tpr,
    compute_roc_operating_point,
    exact_binomial_interval,
    paired_bootstrap_auroc_tpr,
)


class RocUncertaintyTest(unittest.TestCase):
    @staticmethod
    def scored_row(q_id: str, text: str, score: float) -> dict:
        return {
            "q_id": q_id,
            "gen_completion": [text],
            "detection_stats": {
                "score": score,
                "num_tokens": len(text.split()),
                "is_watermarked": score >= 0.5,
            },
            "attack_stats": {"attack_name": "none", "realized_edit_rate": 0.0},
        }

    @staticmethod
    def write_jsonl(path: Path, rows: list[dict]) -> None:
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_operating_point_preserves_historical_point_definition(self) -> None:
        positive = [0.95, 0.85, 0.55, 0.25]
        negative = [0.75, 0.65, 0.35, 0.15]

        expected_auc, expected_tpr = compute_auroc_tpr(
            positive,
            negative,
            target_fpr=0.25,
        )
        operating_point = compute_roc_operating_point(
            positive,
            negative,
            target_fpr=0.25,
        )

        self.assertEqual(operating_point["auroc"], expected_auc)
        self.assertEqual(operating_point["achieved_tpr"], expected_tpr)
        self.assertLessEqual(operating_point["achieved_fpr"], 0.25)
        self.assertEqual(
            operating_point["exact_interval_method"],
            "clopper_pearson_conditional_on_selected_threshold",
        )
        self.assertEqual(operating_point["threshold_selection_scope"], "same_evaluation_scores")

    def test_exact_binomial_interval_matches_one_false_positive_in_one_hundred(self) -> None:
        lower, upper = exact_binomial_interval(1, 100)

        self.assertAlmostEqual(lower, 0.00025314603297742064, places=14)
        self.assertAlmostEqual(upper, 0.054459385392080645, places=14)

    def test_paired_bootstrap_is_deterministic_and_row_order_invariant(self) -> None:
        pair_ids = [f"prompt-{index}" for index in range(12)]
        positive = [0.95, 0.87, 0.81, 0.73, 0.69, 0.62, 0.58, 0.49, 0.43, 0.34, 0.28, 0.12]
        negative = [0.79, 0.71, 0.66, 0.61, 0.55, 0.50, 0.44, 0.39, 0.31, 0.25, 0.18, 0.08]

        first = paired_bootstrap_auroc_tpr(
            positive,
            negative,
            pair_ids,
            target_fpr=0.10,
            num_resamples=300,
        )
        permutation = [7, 0, 11, 3, 9, 1, 5, 10, 2, 8, 6, 4]
        reordered = paired_bootstrap_auroc_tpr(
            [positive[index] for index in permutation],
            [negative[index] for index in permutation],
            [pair_ids[index] for index in permutation],
            target_fpr=0.10,
            num_resamples=300,
        )

        self.assertEqual(first, reordered)
        self.assertEqual(first["method"], "paired_prompt_id_percentile_bootstrap_v1")
        self.assertEqual(first["num_pairs"], 12)
        self.assertEqual(first["num_resamples"], 300)
        self.assertGreaterEqual(first["auroc_ci_lower"], 0.0)
        self.assertLessEqual(first["auroc_ci_upper"], 1.0)
        self.assertGreaterEqual(first["tpr_ci_lower"], 0.0)
        self.assertLessEqual(first["tpr_ci_upper"], 1.0)

    def test_paired_resampling_keeps_identical_score_vectors_identical(self) -> None:
        pair_ids = [f"prompt-{index}" for index in range(10)]
        scores = [float(index) for index in range(10)]

        result = paired_bootstrap_auroc_tpr(
            scores,
            scores,
            pair_ids,
            target_fpr=0.10,
            num_resamples=100,
        )

        self.assertAlmostEqual(result["auroc_ci_lower"], 0.5, places=14)
        self.assertAlmostEqual(result["auroc_ci_upper"], 0.5, places=14)
        self.assertGreaterEqual(result["tpr_ci_lower"], 0.0)
        self.assertLessEqual(result["tpr_ci_upper"], 0.10)

    def test_bootstrap_rejects_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "pair_ids must be unique"):
            paired_bootstrap_auroc_tpr(
                [0.9, 0.8],
                [0.2, 0.1],
                ["same", "same"],
                num_resamples=10,
            )

    def test_evaluator_adds_uncertainty_fields_without_changing_points(self) -> None:
        positive = [
            self.scored_row("p0", "d d", 0.95),
            self.scored_row("p1", "c d", 0.82),
            self.scored_row("p2", "b d", 0.71),
            self.scored_row("p3", "c c", 0.59),
            self.scored_row("p4", "d a", 0.44),
            self.scored_row("p5", "c b", 0.31),
        ]
        negative = [
            self.scored_row("p5", "a a", 0.12),
            self.scored_row("p3", "a c", 0.38),
            self.scored_row("p1", "a b", 0.64),
            self.scored_row("p4", "b a", 0.27),
            self.scored_row("p0", "a a", 0.76),
            self.scored_row("p2", "b b", 0.51),
        ]
        calibration = [
            {"q_id": "c0", "gen_completion": ["a a"]},
            {"q_id": "c1", "gen_completion": ["a b"]},
            {"q_id": "c2", "gen_completion": ["b c"]},
            {"q_id": "c3", "gen_completion": ["a c"]},
            {"q_id": "c4", "gen_completion": ["d a"]},
            {"q_id": "c5", "gen_completion": ["d d"]},
        ]
        expected_auc, expected_tpr = compute_auroc_tpr(
            [row["detection_stats"]["score"] for row in positive],
            [row["detection_stats"]["score"] for row in negative],
            target_fpr=0.20,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            positive_path = root / "positive.jsonl"
            negative_path = root / "negative.jsonl"
            calibration_path = root / "calibration.jsonl"
            output_path = root / "summary.json"
            self.write_jsonl(positive_path, positive)
            self.write_jsonl(negative_path, negative)
            self.write_jsonl(calibration_path, calibration)

            argv = [
                "evaluate_outputs.py",
                "--positive-file",
                str(positive_path),
                "--negative-file",
                str(negative_path),
                "--keyless-calibration-file",
                str(calibration_path),
                "--tokenizer-model",
                "regex",
                "--output-json",
                str(output_path),
                "--condition-label",
                "none",
                "--target-fpr",
                "0.20",
                "--roc-bootstrap-resamples",
                "50",
            ]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                evaluate_outputs.main()
            summary = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(summary["auroc"], expected_auc)
        self.assertEqual(summary["tpr_at_1_fpr"], expected_tpr)
        self.assertEqual(summary["roc_bootstrap_resamples"], 50)
        self.assertEqual(summary["roc_bootstrap_method"], "paired_prompt_id_percentile_bootstrap_v1")
        self.assertEqual(
            summary["roc_exact_interval_method"],
            "clopper_pearson_conditional_on_selected_threshold",
        )
        self.assertIn("auroc_bootstrap_ci_lower", summary)
        self.assertIn("auroc_bootstrap_ci_upper", summary)
        self.assertIn("tpr_at_target_fpr_bootstrap_ci_lower", summary)
        self.assertIn("tpr_at_target_fpr_bootstrap_ci_upper", summary)
        self.assertIn("roc_fpr_exact_ci_lower", summary)
        self.assertIn("roc_tpr_exact_ci_upper", summary)
        self.assertIsNone(summary["attack_conditioned_keyless_mean_shift"])
        self.assertIsNone(summary["attack_conditioned_keyless_standardized_effect"])


if __name__ == "__main__":
    unittest.main()
