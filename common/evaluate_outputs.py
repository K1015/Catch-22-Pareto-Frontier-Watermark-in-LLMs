from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.io_utils import (
    build_unigram_calibration,
    compute_auroc_tpr,
    compute_roc_operating_point,
    compute_unigram_surprisal,
    condition_level_z,
    extract_generated_text,
    mean_standardized_z,
    mean_confidence_interval,
    paired_studentized_z,
    paired_normal_equivalent_z,
    paired_bootstrap_auroc_tpr,
    regex_tokenize,
    read_jsonl,
    safe_mean,
    write_csv_row,
)
from common.dawa_utils import ensure_dir
from common.exact_stack import resolve_model_reference
from common.keyless_metrics import compute_attack_conditioned_paired_unigram_z


def load_tokenizer_with_fallback(model_name: str):
    from transformers import AutoTokenizer

    resolved_model_name = resolve_model_reference(model_name)
    load_kwargs = {"local_files_only": resolved_model_name != model_name}
    if "mistral" in model_name.lower():
        print(f"Using slow tokenizer for {model_name}.", file=sys.stderr)
        # legacy=True keeps the slow Mistral tokenization identical across transformers
        # releases (it matches transformers 4.36).
        return AutoTokenizer.from_pretrained(resolved_model_name, use_fast=False, legacy=True, **load_kwargs)
    try:
        return AutoTokenizer.from_pretrained(resolved_model_name, use_fast=True, **load_kwargs)
    except Exception as exc:
        print(f"Fast tokenizer load failed for {model_name}; retrying with use_fast=False: {exc}", file=sys.stderr)
        return AutoTokenizer.from_pretrained(resolved_model_name, use_fast=False, **load_kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate scored outputs against vanilla controls.")
    parser.add_argument("--positive-file", required=True)
    parser.add_argument("--negative-file", required=True)
    parser.add_argument("--keyless-calibration-file", required=True)
    parser.add_argument("--keyless-null-a-file", default=None)
    parser.add_argument("--keyless-null-b-file", default=None)
    parser.add_argument("--tokenizer-model", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--condition-label", default=None)
    parser.add_argument("--target-fpr", type=float, default=0.01)
    parser.add_argument(
        "--roc-bootstrap-resamples",
        type=int,
        default=2000,
        help="Deterministic paired-ID bootstrap replicates for AUROC/TPR uncertainty.",
    )
    parser.add_argument(
        "--roc-confidence-level",
        type=float,
        default=0.95,
        help="Confidence level for paired bootstrap and exact binomial intervals.",
    )
    parser.add_argument(
        "--z-score-definition",
        default="mean-standardized",
        choices=["mean-standardized", "condition-level", "paired-studentized", "paired-normal-equivalent"],
    )
    parser.add_argument("--require-disjoint-calibration", action="store_true")
    parser.add_argument(
        "--require-protocol-sample-ids",
        action="store_true",
        help="Reject legacy row-index/sample-index pairing and require protocol_sample_id on all rows.",
    )
    parser.add_argument("--multiplicity-tests", type=int, default=1)
    parser.add_argument(
        "--keyless-metric",
        default="legacy-unigram",
        choices=["legacy-unigram", "attack-conditioned-paired-unigram-v1"],
        help="Use the legacy statistic or the frozen attack-conditioned paired LFQA statistic.",
    )
    return parser.parse_args()


def attack_name(rows: list[dict], fallback: str | None) -> str:
    if fallback:
        return fallback
    for row in rows:
        stats = row.get("attack_stats", {})
        if stats.get("attack_name"):
            return str(stats["attack_name"])
    return "none"


def attack_metric(rows: list[dict], key: str) -> list[float]:
    return [float(row.get("attack_stats", {}).get(key, 0.0)) for row in rows]


def pair_key(row: dict, fallback_index: int) -> tuple[str, str]:
    for key in ("protocol_sample_id", "q_id", "sample_index"):
        if key in row:
            return key, str(row[key])
    return "row_index", str(fallback_index)


def common_pair_key(positive_rows: list[dict], negative_rows: list[dict]) -> str | None:
    """Pick one id field present in EVERY row of both sets.

    Per-row key preference breaks when the two files come from different
    pipeline eras (e.g. regenerated positives carry q_id while the archived
    vanilla negatives only carry sample_index): each side then pairs on a
    different field and the exact-pairing check sees zero overlap.
    """
    for key in ("protocol_sample_id", "q_id", "sample_index"):
        if all(key in row for row in positive_rows) and all(key in row for row in negative_rows):
            return key
    return None


def explicit_sample_id(row: dict) -> str | None:
    for key in ("protocol_sample_id", "q_id"):
        if key in row:
            return str(row[key])
    return None


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def align_paired_scores_with_ids(
    positive_rows: list[dict],
    positive_scores: list[float],
    negative_rows: list[dict],
    negative_scores: list[float],
    *,
    require_protocol_sample_ids: bool = False,
) -> tuple[list[float], list[float], str, list[tuple[str, str]]]:
    if require_protocol_sample_ids:
        for label, rows in (("positive", positive_rows), ("negative", negative_rows)):
            missing = [index for index, row in enumerate(rows) if "protocol_sample_id" not in row]
            if missing:
                raise ValueError(
                    f"{label} rows require protocol_sample_id; missing at row indices {missing[:5]}"
                )
    shared_key = common_pair_key(positive_rows, negative_rows)
    if shared_key is not None:
        positive_map = {(shared_key, str(row[shared_key])): score for row, score in zip(positive_rows, positive_scores)}
        negative_map = {(shared_key, str(row[shared_key])): score for row, score in zip(negative_rows, negative_scores)}
    else:
        positive_map = {pair_key(row, index): score for index, (row, score) in enumerate(zip(positive_rows, positive_scores))}
        negative_map = {pair_key(row, index): score for index, (row, score) in enumerate(zip(negative_rows, negative_scores))}
    if len(positive_map) != len(positive_rows) or len(negative_map) != len(negative_rows):
        raise ValueError("Pair keys must be unique within positive and negative evaluation files.")
    if set(positive_map) != set(negative_map):
        missing_positive = sorted(set(negative_map) - set(positive_map))[:5]
        missing_negative = sorted(set(positive_map) - set(negative_map))[:5]
        raise ValueError(
            "Positive and negative evaluation rows are not exactly paired: "
            f"missing_positive={missing_positive}, missing_negative={missing_negative}"
        )
    keys = sorted(positive_map)
    key_names = sorted({key[0] for key in keys})
    return (
        [float(positive_map[key]) for key in keys],
        [float(negative_map[key]) for key in keys],
        ",".join(key_names),
        keys,
    )


def align_paired_scores(
    positive_rows: list[dict],
    positive_scores: list[float],
    negative_rows: list[dict],
    negative_scores: list[float],
    *,
    require_protocol_sample_ids: bool = False,
) -> tuple[list[float], list[float], str]:
    """Backward-compatible three-field wrapper around strict ID alignment."""

    paired_positive, paired_negative, key_names, _ = align_paired_scores_with_ids(
        positive_rows,
        positive_scores,
        negative_rows,
        negative_scores,
        require_protocol_sample_ids=require_protocol_sample_ids,
    )
    return paired_positive, paired_negative, key_names


def main() -> None:
    args = parse_args()
    ensure_dir(Path(args.output_json).parent)
    if args.output_csv:
        ensure_dir(Path(args.output_csv).parent)

    positive_rows = read_jsonl(args.positive_file)
    negative_rows = read_jsonl(args.negative_file)
    calibration_rows = read_jsonl(args.keyless_calibration_file)
    null_a_rows = read_jsonl(args.keyless_null_a_file) if args.keyless_null_a_file else []
    null_b_rows = read_jsonl(args.keyless_null_b_file) if args.keyless_null_b_file else []

    if not positive_rows or not negative_rows:
        raise RuntimeError("Positive and negative files must both contain scored rows.")
    if args.multiplicity_tests <= 0:
        raise ValueError("--multiplicity-tests must be positive.")
    if args.roc_bootstrap_resamples <= 0:
        raise ValueError("--roc-bootstrap-resamples must be positive.")
    if not 0.0 < args.roc_confidence_level < 1.0:
        raise ValueError("--roc-confidence-level must be strictly between zero and one.")
    if args.keyless_metric == "attack-conditioned-paired-unigram-v1":
        if not args.keyless_null_a_file or not args.keyless_null_b_file:
            raise ValueError(
                "The attack-conditioned paired metric requires --keyless-null-a-file and "
                "--keyless-null-b-file."
            )
        if not args.require_disjoint_calibration or not args.require_protocol_sample_ids:
            raise ValueError(
                "The attack-conditioned paired metric requires both "
                "--require-disjoint-calibration and --require-protocol-sample-ids."
            )
    if args.require_disjoint_calibration:
        calibration_ids = {identifier for row in calibration_rows if (identifier := explicit_sample_id(row)) is not None}
        evaluation_ids = {
            identifier
            for row in positive_rows + negative_rows + null_a_rows + null_b_rows
            if (identifier := explicit_sample_id(row)) is not None
        }
        if len(calibration_ids) != len(calibration_rows):
            raise ValueError("Disjoint calibration requires protocol_sample_id or q_id on every calibration row.")
        if not evaluation_ids:
            raise ValueError("Disjoint calibration requires protocol_sample_id or q_id on evaluation rows.")
        overlap = calibration_ids & evaluation_ids
        if overlap:
            raise ValueError(f"Calibration/evaluation sample overlap detected: {sorted(overlap)[:5]}")
    if args.require_protocol_sample_ids:
        for label, rows in (
            ("calibration", calibration_rows),
            ("positive", positive_rows),
            ("negative", negative_rows),
            ("keyless null A", null_a_rows),
            ("keyless null B", null_b_rows),
        ):
            missing = [index for index, row in enumerate(rows) if "protocol_sample_id" not in row]
            if missing:
                raise ValueError(
                    f"Protocol evaluation requires protocol_sample_id on {label} rows; "
                    f"missing at row indices {missing[:5]}"
                )

    positive_scores = [row["detection_stats"]["score"] for row in positive_rows]
    negative_scores = [row["detection_stats"]["score"] for row in negative_rows]
    auroc, tpr_at_1 = compute_auroc_tpr(positive_scores, negative_scores, target_fpr=args.target_fpr)
    (
        paired_positive_detection_scores,
        paired_negative_detection_scores,
        detection_pair_key,
        detection_pair_ids,
    ) = align_paired_scores_with_ids(
        positive_rows,
        positive_scores,
        negative_rows,
        negative_scores,
        require_protocol_sample_ids=args.require_protocol_sample_ids,
    )
    roc_bootstrap = paired_bootstrap_auroc_tpr(
        paired_positive_detection_scores,
        paired_negative_detection_scores,
        detection_pair_ids,
        target_fpr=args.target_fpr,
        confidence_level=args.roc_confidence_level,
        num_resamples=args.roc_bootstrap_resamples,
    )
    roc_operating_point = compute_roc_operating_point(
        paired_positive_detection_scores,
        paired_negative_detection_scores,
        target_fpr=args.target_fpr,
        confidence_level=args.roc_confidence_level,
    )
    if not np.isclose(float(roc_operating_point["auroc"]), auroc):
        raise RuntimeError("ID alignment unexpectedly changed the AUROC point estimate.")
    if not np.isclose(float(roc_operating_point["achieved_tpr"]), tpr_at_1):
        raise RuntimeError("ID alignment unexpectedly changed the TPR point estimate.")

    if args.tokenizer_model == "regex":
        class RegexTokenizer:
            vocab_size = 50000

            @staticmethod
            def encode(text: str, add_special_tokens: bool = False):
                del add_special_tokens
                return regex_tokenize(text)

        tokenizer = RegexTokenizer()
    else:
        tokenizer = load_tokenizer_with_fallback(args.tokenizer_model)
    calibration = build_unigram_calibration(calibration_rows, tokenizer)
    positive_surprisals = [compute_unigram_surprisal(extract_generated_text(row), tokenizer, calibration) for row in positive_rows]
    negative_surprisals = [compute_unigram_surprisal(extract_generated_text(row), tokenizer, calibration) for row in negative_rows]
    keyless_mean_z = mean_standardized_z(positive_surprisals, calibration["null_mean"], calibration["null_std"])
    keyless_condition_z = condition_level_z(positive_surprisals, calibration["null_mean"], calibration["null_std"])
    paired_positive_surprisals, paired_negative_surprisals, paired_key = align_paired_scores(
        positive_rows,
        positive_surprisals,
        negative_rows,
        negative_surprisals,
        require_protocol_sample_ids=args.require_protocol_sample_ids,
    )
    # These are retained only as legacy diagnostics.  A constant non-zero
    # evaluation difference makes the legacy paired statistic unbounded, but
    # it must not abort the new attack-conditioned statistic because the
    # independent null replicate can still provide a finite standard error.
    try:
        keyless_paired_z = paired_studentized_z(
            paired_positive_surprisals, paired_negative_surprisals
        )
        paired_normal = paired_normal_equivalent_z(
            paired_positive_surprisals, paired_negative_surprisals
        )
    except ValueError:
        if args.keyless_metric != "attack-conditioned-paired-unigram-v1":
            raise
        keyless_paired_z = None
        paired_normal = {
            "z": None,
            "abs_z": None,
            "t": None,
            "p_two_sided": None,
            "log_p_two_sided": None,
            "degrees_of_freedom": len(paired_positive_surprisals) - 1,
        }
    paired_differences = np.asarray(paired_positive_surprisals) - np.asarray(paired_negative_surprisals)
    paired_difference_mean, paired_difference_ci = mean_confidence_interval(paired_differences.tolist())

    selected_z = {
        "mean-standardized": keyless_mean_z,
        "condition-level": keyless_condition_z,
        "paired-studentized": keyless_paired_z,
        "paired-normal-equivalent": paired_normal["z"],
    }[args.z_score_definition]

    positive_edit_rates = [row.get("attack_stats", {}).get("realized_edit_rate", 0.0) for row in positive_rows]
    negative_edit_rates = [row.get("attack_stats", {}).get("realized_edit_rate", 0.0) for row in negative_rows]
    positive_edit_mean, positive_edit_ci = mean_confidence_interval(positive_edit_rates)
    negative_edit_mean, negative_edit_ci = mean_confidence_interval(negative_edit_rates)
    positive_run_lengths = attack_metric(positive_rows, "mean_edited_run_length")
    negative_run_lengths = attack_metric(negative_rows, "mean_edited_run_length")
    positive_max_run_lengths = attack_metric(positive_rows, "max_edited_run_length")
    negative_max_run_lengths = attack_metric(negative_rows, "max_edited_run_length")
    positive_num_runs = attack_metric(positive_rows, "num_edited_runs")
    negative_num_runs = attack_metric(negative_rows, "num_edited_runs")

    positive_tokens = [row["detection_stats"]["num_tokens"] for row in positive_rows]
    negative_tokens = [row["detection_stats"]["num_tokens"] for row in negative_rows]
    positive_detected = [float(row["detection_stats"]["is_watermarked"]) for row in positive_rows]
    negative_detected = [float(row["detection_stats"]["is_watermarked"]) for row in negative_rows]

    condition = attack_name(positive_rows, args.condition_label)
    paired_attack_conditioned_metric = None
    if args.keyless_metric == "attack-conditioned-paired-unigram-v1":
        paired_attack_conditioned_metric = compute_attack_conditioned_paired_unigram_z(
            watermarked_rows=positive_rows,
            vanilla_rows=negative_rows,
            null_vanilla_a_rows=null_a_rows,
            null_vanilla_b_rows=null_b_rows,
            tokenizer=tokenizer,
            calibration=calibration,
            attack_name=condition,
            id_key="protocol_sample_id" if args.require_protocol_sample_ids else "q_id",
        )
        raw_log_p = float(paired_attack_conditioned_metric["log_two_sided_p_value"])
        corrected_log_p = float(min(0.0, raw_log_p + np.log(args.multiplicity_tests)))
        corrected_p = (
            0.0
            if corrected_log_p <= np.log(np.finfo(float).tiny)
            else float(np.exp(corrected_log_p))
        )
        paired_attack_conditioned_metric.update(
            {
                "multiplicity_tests": int(args.multiplicity_tests),
                "multiplicity_method": "bonferroni",
                "bonferroni_two_sided_p_value": corrected_p,
                "bonferroni_log_two_sided_p_value": corrected_log_p,
            }
        )
        selected_z = float(paired_attack_conditioned_metric["signed_z"])
    summary = {
        "condition": condition,
        "positive_file": args.positive_file,
        "negative_file": args.negative_file,
        "keyless_calibration_file": args.keyless_calibration_file,
        "num_positive": len(positive_rows),
        "num_negative": len(negative_rows),
        "auroc": float(auroc),
        "tpr_at_1_fpr": float(tpr_at_1),
        "target_fpr": float(args.target_fpr),
        "auroc_bootstrap_ci_lower": float(roc_bootstrap["auroc_ci_lower"]),
        "auroc_bootstrap_ci_upper": float(roc_bootstrap["auroc_ci_upper"]),
        "tpr_at_target_fpr_bootstrap_ci_lower": float(roc_bootstrap["tpr_ci_lower"]),
        "tpr_at_target_fpr_bootstrap_ci_upper": float(roc_bootstrap["tpr_ci_upper"]),
        "roc_bootstrap_method": str(roc_bootstrap["method"]),
        "roc_bootstrap_confidence_level": float(roc_bootstrap["confidence_level"]),
        "roc_bootstrap_resamples": int(roc_bootstrap["num_resamples"]),
        "roc_bootstrap_seed": int(roc_bootstrap["seed"]),
        "roc_bootstrap_pair_key": detection_pair_key,
        "roc_selected_threshold": (
            float(roc_operating_point["selected_threshold"])
            if np.isfinite(float(roc_operating_point["selected_threshold"]))
            else None
        ),
        "roc_selected_threshold_is_infinite": bool(
            not np.isfinite(float(roc_operating_point["selected_threshold"]))
        ),
        "roc_achieved_tpr": float(roc_operating_point["achieved_tpr"]),
        "roc_achieved_fpr": float(roc_operating_point["achieved_fpr"]),
        "roc_true_positives": int(roc_operating_point["true_positives"]),
        "roc_false_positives": int(roc_operating_point["false_positives"]),
        "roc_tpr_exact_ci_lower": float(roc_operating_point["tpr_exact_ci_lower"]),
        "roc_tpr_exact_ci_upper": float(roc_operating_point["tpr_exact_ci_upper"]),
        "roc_fpr_exact_ci_lower": float(roc_operating_point["fpr_exact_ci_lower"]),
        "roc_fpr_exact_ci_upper": float(roc_operating_point["fpr_exact_ci_upper"]),
        "roc_exact_interval_method": str(roc_operating_point["exact_interval_method"]),
        "roc_threshold_selection_scope": str(roc_operating_point["threshold_selection_scope"]),
        "positive_mean_score": safe_mean(positive_scores),
        "positive_std_score": float(np.std(positive_scores)),
        "negative_mean_score": safe_mean(negative_scores),
        "negative_std_score": float(np.std(negative_scores)),
        "mean_score_gap": safe_mean(positive_scores) - safe_mean(negative_scores),
        "positive_mean_tokens": safe_mean(positive_tokens),
        "negative_mean_tokens": safe_mean(negative_tokens),
        "positive_detection_rate": safe_mean(positive_detected),
        "negative_detection_rate": safe_mean(negative_detected),
        "positive_mean_edit_rate": positive_edit_mean,
        "positive_edit_rate_ci95": positive_edit_ci,
        "negative_mean_edit_rate": negative_edit_mean,
        "negative_edit_rate_ci95": negative_edit_ci,
        "positive_mean_num_edited_runs": safe_mean(positive_num_runs),
        "negative_mean_num_edited_runs": safe_mean(negative_num_runs),
        "positive_mean_edited_run_length": safe_mean(positive_run_lengths),
        "negative_mean_edited_run_length": safe_mean(negative_run_lengths),
        "positive_mean_max_edited_run_length": safe_mean(positive_max_run_lengths),
        "negative_mean_max_edited_run_length": safe_mean(negative_max_run_lengths),
        "external_keyless_mean_surprisal": safe_mean(positive_surprisals),
        "external_keyless_z": float(keyless_mean_z),
        "external_keyless_condition_z": float(keyless_condition_z),
        "external_keyless_paired_z": (
            None if keyless_paired_z is None else float(keyless_paired_z)
        ),
        "external_keyless_paired_normal_z": (
            None if paired_normal["z"] is None else float(paired_normal["z"])
        ),
        "external_keyless_paired_normal_abs_z": (
            None if paired_normal["abs_z"] is None else float(paired_normal["abs_z"])
        ),
        "external_keyless_paired_t": (
            None if paired_normal["t"] is None else float(paired_normal["t"])
        ),
        "external_keyless_paired_p_two_sided": (
            None
            if paired_normal["p_two_sided"] is None
            else float(paired_normal["p_two_sided"])
        ),
        "external_keyless_paired_log_p_two_sided": (
            None
            if paired_normal["log_p_two_sided"] is None
            else float(paired_normal["log_p_two_sided"])
        ),
        "external_keyless_paired_p_bonferroni": (
            None
            if paired_normal["p_two_sided"] is None
            else float(min(1.0, paired_normal["p_two_sided"] * args.multiplicity_tests))
        ),
        "external_keyless_paired_log_p_bonferroni": (
            None
            if paired_normal["log_p_two_sided"] is None
            else float(
                min(0.0, paired_normal["log_p_two_sided"] + np.log(args.multiplicity_tests))
            )
        ),
        "external_keyless_paired_degrees_of_freedom": int(paired_normal["degrees_of_freedom"]),
        "table_keyless_z": float(keyless_condition_z),
        "table_keyless_z_mean_standardized": float(keyless_mean_z),
        "table_keyless_z_selected": float(selected_z),
        "table_keyless_z_definition": (
            "attack-conditioned-paired-unigram-v1"
            if args.keyless_metric == "attack-conditioned-paired-unigram-v1"
            else args.z_score_definition
        ),
        "table_keyless_z_metric_version": (
            "attack_conditioned_paired_unigram_z_v1"
            if args.keyless_metric == "attack-conditioned-paired-unigram-v1"
            else {
                "paired-normal-equivalent": "paired_unigram_normal_equivalent_v1",
                "paired-studentized": "paired_unigram_studentized_v1",
                "condition-level": "legacy_unigram_condition_v1",
                "mean-standardized": "legacy_unigram_effect_size_v1",
            }[args.z_score_definition]
        ),
        "keyless_metric_definition": args.keyless_metric,
        "keyless_metric": paired_attack_conditioned_metric,
        "attack_conditioned_keyless_mean_shift": (
            float(paired_attack_conditioned_metric["mean_shift"])
            if paired_attack_conditioned_metric is not None
            else None
        ),
        "attack_conditioned_keyless_standardized_effect": (
            float(paired_attack_conditioned_metric["effect_size"])
            if paired_attack_conditioned_metric is not None
            else None
        ),
        "attack_conditioned_keyless_effect_size_method": (
            str(paired_attack_conditioned_metric["effect_size_method"])
            if paired_attack_conditioned_metric is not None
            else None
        ),
        "table_keyless_two_sided_p_value": (
            float(paired_attack_conditioned_metric["two_sided_p_value"])
            if paired_attack_conditioned_metric is not None
            else float(paired_normal["p_two_sided"])
        ),
        "table_keyless_bonferroni_p_value": (
            float(paired_attack_conditioned_metric["bonferroni_two_sided_p_value"])
            if paired_attack_conditioned_metric is not None
            else float(min(1.0, paired_normal["p_two_sided"] * args.multiplicity_tests))
        ),
        "table_keyless_z_sign_semantics": (
            "positive means the mean attacked watermarked-minus-vanilla surprisal difference "
            "exceeds the independent attacked vanilla-A-minus-vanilla-B null difference"
            if paired_attack_conditioned_metric is not None
            else "positive means watermarked outputs have higher unigram surprisal than matched controls"
        ),
        "table_keyless_abs_z_interpretation": "absolute z measures keyless separation; sign records direction",
        "multiplicity_tests": args.multiplicity_tests,
        "paired_key": paired_key,
        "paired_count": len(paired_differences),
        "paired_mean_surprisal_difference": float(paired_difference_mean),
        "paired_mean_surprisal_difference_ci95": float(paired_difference_ci),
        "null_surprisal_mean": float(calibration["null_mean"]),
        "null_surprisal_std": float(calibration["null_std"]),
        "null_calibration_num_texts": int(calibration["num_texts"]),
        "input_sha256": {
            "positive": file_sha256(args.positive_file),
            "negative": file_sha256(args.negative_file),
            "keyless_calibration": file_sha256(args.keyless_calibration_file),
            "keyless_null_a": file_sha256(args.keyless_null_a_file) if args.keyless_null_a_file else None,
            "keyless_null_b": file_sha256(args.keyless_null_b_file) if args.keyless_null_b_file else None,
        },
        "disjoint_calibration_required": bool(args.require_disjoint_calibration),
        "protocol_sample_ids_required": bool(args.require_protocol_sample_ids),
    }

    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    if args.output_csv:
        write_csv_row(args.output_csv, summary)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
