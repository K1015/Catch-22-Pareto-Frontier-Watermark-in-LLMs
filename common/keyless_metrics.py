"""Strict, attack-conditioned keyless metrics for LFQA experiments.

This module intentionally does not select or render a paper-facing metric.  It
provides the versioned statistic that an evaluator can call after the scoring
reference, evaluation split, and null split have been frozen independently.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import special, stats

METRIC_NAME = "attack_conditioned_paired_unigram_z"
METRIC_VERSION = 1


def _sample_variance(values: Sequence[float], mean: float) -> float:
    if len(values) < 2:
        raise ValueError("At least two pairs are required to estimate a sample variance.")
    return math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)


def _format_ids(ids: set[Hashable]) -> str:
    ordered = sorted((repr(value) for value in ids))
    preview = ordered[:5]
    suffix = ", ..." if len(ordered) > len(preview) else ""
    return ", ".join(preview) + suffix


def _index_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
    id_key: str,
) -> dict[Hashable, Mapping[str, Any]]:
    if not rows:
        raise ValueError(f"{label} must contain at least one row.")

    indexed: dict[Hashable, Mapping[str, Any]] = {}
    for row_index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} row {row_index} is not a mapping.")
        if id_key not in row:
            raise ValueError(f"{label} row {row_index} is missing required id key {id_key!r}.")
        q_id = row[id_key]
        if q_id is None or q_id == "":
            raise ValueError(f"{label} row {row_index} has an empty {id_key!r}.")
        if not isinstance(q_id, Hashable):
            raise ValueError(f"{label} row {row_index} has an unhashable {id_key!r}.")
        if q_id in indexed:
            raise ValueError(f"{label} contains duplicate {id_key} {q_id!r}.")
        indexed[q_id] = row
    return indexed


def _require_matching_ids(
    left: Mapping[Hashable, Mapping[str, Any]],
    right: Mapping[Hashable, Mapping[str, Any]],
    *,
    left_label: str,
    right_label: str,
    id_key: str,
) -> None:
    left_ids = set(left)
    right_ids = set(right)
    if left_ids == right_ids:
        return

    missing_from_right = left_ids - right_ids
    missing_from_left = right_ids - left_ids
    details: list[str] = []
    if missing_from_right:
        details.append(f"missing from {right_label}: {_format_ids(missing_from_right)}")
    if missing_from_left:
        details.append(f"missing from {left_label}: {_format_ids(missing_from_left)}")
    raise ValueError(f"{id_key} mismatch between {left_label} and {right_label} ({'; '.join(details)}).")


def _observed_attack_name(row: Mapping[str, Any]) -> str:
    attack_stats = row.get("attack_stats")
    if attack_stats is None:
        return "none"
    if not isinstance(attack_stats, Mapping):
        raise ValueError("attack_stats must be a mapping when present.")
    attack_name = attack_stats.get("attack_name", "none")
    return str(attack_name)


def _extract_generated_text(row: Mapping[str, Any]) -> str:
    completions = row.get("gen_completion", [])
    if isinstance(completions, list) and completions:
        return str(completions[0])
    if isinstance(completions, str):
        return completions
    return str(row.get("text", ""))


def _compute_unigram_surprisal(
    text: str,
    *,
    tokenizer: Any,
    calibration: Mapping[str, Any],
) -> float:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return 0.0
    counter = calibration["token_counts"]
    denominator = float(calibration["denominator"])
    log_probabilities = [
        math.log((counter.get(token_id, counter.get(str(token_id), 0)) + 1) / denominator)
        for token_id in token_ids
    ]
    return -math.fsum(log_probabilities) / len(log_probabilities)


def _require_attack(
    indexed_rows: Mapping[Hashable, Mapping[str, Any]],
    *,
    label: str,
    attack_name: str,
    id_key: str,
) -> None:
    for q_id, row in indexed_rows.items():
        observed = _observed_attack_name(row)
        if observed != attack_name:
            raise ValueError(
                f"{label} row {id_key}={q_id!r} has attack {observed!r}; expected {attack_name!r}."
            )


def _score_rows(
    indexed_rows: Mapping[Hashable, Mapping[str, Any]],
    *,
    label: str,
    tokenizer: Any,
    calibration: Mapping[str, Any],
) -> dict[Hashable, float]:
    scores: dict[Hashable, float] = {}
    for q_id, row in indexed_rows.items():
        text = _extract_generated_text(row)
        if not str(text).strip():
            raise ValueError(f"{label} row q_id={q_id!r} has no generated text.")
        score = float(
            _compute_unigram_surprisal(str(text), tokenizer=tokenizer, calibration=calibration)
        )
        if not math.isfinite(score):
            raise ValueError(f"{label} row q_id={q_id!r} produced a non-finite unigram surprisal.")
        scores[q_id] = score
    return scores


def _paired_differences(
    left_scores: Mapping[Hashable, float],
    right_scores: Mapping[Hashable, float],
) -> list[float]:
    ordered_ids = sorted(left_scores, key=lambda value: (type(value).__name__, repr(value)))
    return [left_scores[q_id] - right_scores[q_id] for q_id in ordered_ids]


def compute_attack_conditioned_paired_unigram_z(
    *,
    watermarked_rows: Sequence[Mapping[str, Any]],
    vanilla_rows: Sequence[Mapping[str, Any]],
    null_vanilla_a_rows: Sequence[Mapping[str, Any]],
    null_vanilla_b_rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    calibration: Mapping[str, Any],
    attack_name: str,
    id_key: str = "q_id",
) -> dict[str, float | int | str]:
    """Compute a strict attack-conditioned paired unigram z statistic.

    The evaluation differences are per-prompt unigram-surprisal differences
    between attacked watermarked and attacked vanilla outputs.  The null
    differences are per-prompt differences between two independent attacked
    vanilla replicates on a disjoint prompt split.  The returned statistic is
    the Welch-standardized difference between the two sets of paired
    differences::

        z = (mean(d_eval) - mean(d_null)) /
            sqrt(var(d_eval) / n_eval + var(d_null) / n_null)

    All four inputs must have unique identifiers, each pair must have exactly
    matching identifier sets, and the evaluation and null splits must be
    disjoint.  A missing attack label is interpreted as ``none`` only.
    """

    if not attack_name:
        raise ValueError("attack_name must be a non-empty string.")
    if "token_counts" not in calibration or "denominator" not in calibration:
        raise ValueError("calibration must contain token_counts and denominator.")
    denominator = float(calibration["denominator"])
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("calibration denominator must be finite and positive.")

    indexed = {
        "watermarked": _index_rows(watermarked_rows, label="watermarked_rows", id_key=id_key),
        "vanilla": _index_rows(vanilla_rows, label="vanilla_rows", id_key=id_key),
        "null_a": _index_rows(null_vanilla_a_rows, label="null_vanilla_a_rows", id_key=id_key),
        "null_b": _index_rows(null_vanilla_b_rows, label="null_vanilla_b_rows", id_key=id_key),
    }

    _require_matching_ids(
        indexed["watermarked"],
        indexed["vanilla"],
        left_label="watermarked_rows",
        right_label="vanilla_rows",
        id_key=id_key,
    )
    _require_matching_ids(
        indexed["null_a"],
        indexed["null_b"],
        left_label="null_vanilla_a_rows",
        right_label="null_vanilla_b_rows",
        id_key=id_key,
    )

    split_overlap = set(indexed["watermarked"]) & set(indexed["null_a"])
    if split_overlap:
        raise ValueError(
            f"Evaluation and null splits overlap on {id_key}: {_format_ids(split_overlap)}."
        )

    for label, rows in indexed.items():
        _require_attack(rows, label=label, attack_name=attack_name, id_key=id_key)

    scores = {
        label: _score_rows(rows, label=label, tokenizer=tokenizer, calibration=calibration)
        for label, rows in indexed.items()
    }
    eval_differences = _paired_differences(scores["watermarked"], scores["vanilla"])
    null_differences = _paired_differences(scores["null_a"], scores["null_b"])

    eval_mean = math.fsum(eval_differences) / len(eval_differences)
    null_mean = math.fsum(null_differences) / len(null_differences)
    eval_variance = _sample_variance(eval_differences, eval_mean)
    null_variance = _sample_variance(null_differences, null_mean)

    num_eval_pairs = len(eval_differences)
    num_null_pairs = len(null_differences)
    standard_error = math.sqrt(eval_variance / num_eval_pairs + null_variance / num_null_pairs)
    if not math.isfinite(standard_error) or standard_error <= 0.0:
        raise ValueError("Paired unigram statistic has zero or non-finite standard error.")

    mean_shift = eval_mean - null_mean
    signed_z = mean_shift / standard_error
    abs_z = abs(signed_z)
    two_sided_p_value = math.erfc(abs_z / math.sqrt(2.0))
    log_two_sided_p_value = float(math.log(2.0) + special.log_ndtr(-abs_z))
    if log_two_sided_p_value <= math.log(np.finfo(float).tiny):
        two_sided_p_value = 0.0

    eval_se_variance = eval_variance / num_eval_pairs
    null_se_variance = null_variance / num_null_pairs
    welch_df_denominator = (
        eval_se_variance**2 / (num_eval_pairs - 1)
        + null_se_variance**2 / (num_null_pairs - 1)
    )
    welch_degrees_of_freedom = standard_error**4 / welch_df_denominator
    if not math.isfinite(welch_degrees_of_freedom) or welch_degrees_of_freedom <= 0.0:
        raise ValueError("Paired unigram statistic has invalid Welch degrees of freedom.")
    welch_two_sided_p_value = float(
        2.0 * stats.t.sf(abs_z, df=welch_degrees_of_freedom)
    )
    ci_critical = float(stats.t.ppf(0.975, df=welch_degrees_of_freedom))
    mean_shift_ci95_lower = mean_shift - ci_critical * standard_error
    mean_shift_ci95_upper = mean_shift + ci_critical * standard_error

    pooled_variance_numerator = (
        (num_eval_pairs - 1) * eval_variance + (num_null_pairs - 1) * null_variance
    )
    pooled_variance_denominator = num_eval_pairs + num_null_pairs - 2
    pooled_standard_deviation = math.sqrt(pooled_variance_numerator / pooled_variance_denominator)
    if not math.isfinite(pooled_standard_deviation) or pooled_standard_deviation <= 0.0:
        raise ValueError("Paired unigram statistic has zero or non-finite pooled standard deviation.")
    effect_size = mean_shift / pooled_standard_deviation

    return {
        "metric_name": METRIC_NAME,
        "metric_version": METRIC_VERSION,
        "attack_name": attack_name,
        "signed_z": float(signed_z),
        "abs_z": float(abs_z),
        "two_sided_p_value": float(two_sided_p_value),
        "log_two_sided_p_value": log_two_sided_p_value,
        "p_value_method": "standard_normal_two_sided",
        "welch_two_sided_p_value": welch_two_sided_p_value,
        "welch_degrees_of_freedom": float(welch_degrees_of_freedom),
        "effect_size": float(effect_size),
        "effect_size_method": "cohen_d_pooled_paired_differences",
        "num_eval_pairs": num_eval_pairs,
        "num_null_pairs": num_null_pairs,
        "eval_mean_paired_difference": float(eval_mean),
        "null_mean_paired_difference": float(null_mean),
        "mean_shift": float(mean_shift),
        "mean_shift_ci95_lower": float(mean_shift_ci95_lower),
        "mean_shift_ci95_upper": float(mean_shift_ci95_upper),
        "mean_shift_ci_method": "welch_satterthwaite_t_95pct",
        "standard_error": float(standard_error),
    }
