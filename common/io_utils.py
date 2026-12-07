from __future__ import annotations

import csv
import difflib
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy import special, stats
from sklearn.metrics import roc_auc_score, roc_curve


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
TEXT_BOUND_METADATA_KEYS = {
    "completion_token_ids",
    "last_completion_token_ids",
    "pmark_sentences",
    "pmark_sentence_logs",
}


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, "r") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, rows: Sequence[dict]) -> None:
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def append_jsonl(path: str | Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    with open(path, "a") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def validate_protocol_sample_ids(
    rows: Sequence[dict],
    *,
    expected_rows: Sequence[dict] | None = None,
) -> list[str]:
    """Validate unique protocol IDs and optionally an exact expected ID set."""

    missing = [index for index, row in enumerate(rows) if "protocol_sample_id" not in row]
    if missing:
        raise ValueError(f"Missing protocol_sample_id at row indices {missing[:5]}.")
    identifiers = [str(row["protocol_sample_id"]) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        duplicates = sorted(identifier for identifier, count in Counter(identifiers).items() if count > 1)
        raise ValueError(f"Duplicate protocol_sample_id values: {duplicates[:5]}")

    if expected_rows is not None:
        expected_missing = [index for index, row in enumerate(expected_rows) if "protocol_sample_id" not in row]
        if expected_missing:
            raise ValueError(f"Expected rows are missing protocol_sample_id at indices {expected_missing[:5]}.")
        expected_identifiers = [str(row["protocol_sample_id"]) for row in expected_rows]
        if len(set(expected_identifiers)) != len(expected_identifiers):
            raise ValueError("Expected rows contain duplicate protocol_sample_id values.")
        actual_set = set(identifiers)
        expected_set = set(expected_identifiers)
        if actual_set != expected_set:
            raise ValueError(
                "Merged protocol IDs do not match the expected split: "
                f"missing={sorted(expected_set - actual_set)[:5]}, "
                f"unexpected={sorted(actual_set - expected_set)[:5]}"
            )
    return identifiers


def write_csv_row(path: str | Path, row: dict) -> None:
    path = Path(path)
    fieldnames = list(row.keys())
    write_header = not path.exists()
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def extract_prompt(sample: dict) -> str:
    return sample.get("prefix") or sample.get("question") or sample.get("prompt") or ""


def extract_generated_text(sample: dict) -> str:
    completions = sample.get("gen_completion", [])
    if isinstance(completions, list) and completions:
        return str(completions[0])
    if isinstance(completions, str):
        return completions
    return sample.get("text", "")


def extract_gold_completion(sample: dict) -> str:
    if "gold_completion" in sample:
        return str(sample["gold_completion"])
    targets = sample.get("targets")
    if isinstance(targets, list) and targets:
        return str(targets[0])
    if targets is not None:
        return str(targets)
    return ""


def shallow_copy_with_completion(sample: dict, attacked_text: str, attack_name: str, attack_stats: dict) -> dict:
    output = dict(sample)
    output["gen_completion"] = [attacked_text]
    if attack_name != "none" and isinstance(output.get("generation_metadata"), dict):
        metadata = dict(output["generation_metadata"])
        for key in TEXT_BOUND_METADATA_KEYS:
            metadata.pop(key, None)
        output["generation_metadata"] = metadata
    output["attack_stats"] = {
        "attack_name": attack_name,
        **attack_stats,
    }
    return output


def regex_tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


def _tokenize_for_edit_stats(text: str, tokenizer=None) -> list:
    if tokenizer is not None:
        return tokenizer.encode(text, add_special_tokens=False)
    return regex_tokenize(text)


def levenshtein_distance(seq_a: Sequence, seq_b: Sequence) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    previous = list(range(len(seq_b) + 1))
    for i, token_a in enumerate(seq_a, start=1):
        current = [i]
        for j, token_b in enumerate(seq_b, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (token_a != token_b)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def _edited_run_lengths(original_tokens: Sequence, attacked_tokens: Sequence) -> list[int]:
    if not original_tokens:
        return [len(attacked_tokens)] if attacked_tokens else []

    matcher = difflib.SequenceMatcher(a=original_tokens, b=attacked_tokens, autojunk=False)
    edited_flags = [False] * len(original_tokens)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i1 != i2:
            for idx in range(i1, i2):
                edited_flags[idx] = True
        elif j1 != j2:
            anchor = min(max(i1 - 1, 0), len(edited_flags) - 1)
            edited_flags[anchor] = True

    run_lengths: list[int] = []
    current_run = 0
    for edited in edited_flags:
        if edited:
            current_run += 1
        elif current_run:
            run_lengths.append(current_run)
            current_run = 0
    if current_run:
        run_lengths.append(current_run)
    return run_lengths


def compute_token_edit_stats(original: str, attacked: str, tokenizer=None) -> dict:
    original_tokens = _tokenize_for_edit_stats(original, tokenizer=tokenizer)
    attacked_tokens = _tokenize_for_edit_stats(attacked, tokenizer=tokenizer)
    distance = levenshtein_distance(original_tokens, attacked_tokens)
    normalizer = max(len(original_tokens), len(attacked_tokens), 1)
    run_lengths = _edited_run_lengths(original_tokens, attacked_tokens)
    return {
        "edit_distance": int(distance),
        "edit_normalizer": int(normalizer),
        "realized_edit_rate": float(distance / normalizer),
        "num_edited_runs": int(len(run_lengths)),
        "mean_edited_run_length": float(np.mean(run_lengths)) if run_lengths else 0.0,
        "max_edited_run_length": int(max(run_lengths)) if run_lengths else 0,
    }


def compute_token_edit_rate(original: str, attacked: str, tokenizer=None) -> tuple[int, int, float]:
    stats = compute_token_edit_stats(original, attacked, tokenizer=tokenizer)
    return stats["edit_distance"], stats["edit_normalizer"], stats["realized_edit_rate"]


def mean_confidence_interval(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    if len(array) == 1:
        return mean, 0.0
    half_width = 1.96 * float(array.std(ddof=1)) / math.sqrt(len(array))
    return mean, half_width


def compute_auroc_tpr(positive_scores: Sequence[float], negative_scores: Sequence[float], target_fpr: float = 0.01) -> tuple[float, float]:
    """Return the historical paper-facing AUROC and TPR point estimates.

    Keep this definition stable: TPR is the largest empirical ROC TPR whose
    empirical FPR does not exceed ``target_fpr``.  Uncertainty helpers below
    call this function rather than replacing or smoothing the point estimate.
    """

    labels = np.array([1] * len(positive_scores) + [0] * len(negative_scores), dtype=int)
    scores = np.array(list(positive_scores) + list(negative_scores), dtype=float)
    auc = float(roc_auc_score(labels, scores))
    fpr, tpr, _ = roc_curve(labels, scores)
    eligible = tpr[fpr <= target_fpr]
    best_tpr = float(np.max(eligible)) if len(eligible) else 0.0
    return auc, best_tpr


def exact_binomial_interval(
    successes: int,
    trials: int,
    *,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Return a two-sided Clopper-Pearson interval for a binomial rate."""

    if trials <= 0:
        raise ValueError("trials must be positive.")
    if successes < 0 or successes > trials:
        raise ValueError("successes must be between zero and trials.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be strictly between zero and one.")

    alpha = 1.0 - confidence_level
    lower = (
        0.0
        if successes == 0
        else float(stats.beta.ppf(alpha / 2.0, successes, trials - successes + 1))
    )
    upper = (
        1.0
        if successes == trials
        else float(stats.beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes))
    )
    return lower, upper


def compute_roc_operating_point(
    positive_scores: Sequence[float],
    negative_scores: Sequence[float],
    *,
    target_fpr: float = 0.01,
    confidence_level: float = 0.95,
) -> dict[str, float | int | str]:
    """Describe the empirical ROC point underlying ``compute_auroc_tpr``.

    When several thresholds have the same best eligible TPR, the threshold
    with the lowest achieved FPR is retained.  The exact binomial intervals
    are conditional on this empirically selected threshold; they do not undo
    the same-sample threshold-selection uncertainty.
    """

    if len(positive_scores) == 0 or len(negative_scores) == 0:
        raise ValueError("positive_scores and negative_scores must both be non-empty.")
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError("target_fpr must be between zero and one.")

    positive = np.asarray(positive_scores, dtype=float)
    negative = np.asarray(negative_scores, dtype=float)
    if not np.all(np.isfinite(positive)) or not np.all(np.isfinite(negative)):
        raise ValueError("ROC scores must be finite.")

    labels = np.concatenate(
        [np.ones(len(positive), dtype=int), np.zeros(len(negative), dtype=int)]
    )
    scores = np.concatenate([positive, negative])
    auroc = float(roc_auc_score(labels, scores))
    false_positive_rates, true_positive_rates, thresholds = roc_curve(labels, scores)
    eligible_indices = np.flatnonzero(false_positive_rates <= target_fpr)
    if len(eligible_indices) == 0:
        raise RuntimeError("The empirical ROC curve has no point at or below target_fpr.")

    best_tpr = float(np.max(true_positive_rates[eligible_indices]))
    best_indices = eligible_indices[true_positive_rates[eligible_indices] == best_tpr]
    selected_index = int(best_indices[np.argmin(false_positive_rates[best_indices])])
    selected_threshold = float(thresholds[selected_index])
    achieved_tpr = float(true_positive_rates[selected_index])
    achieved_fpr = float(false_positive_rates[selected_index])

    true_positives = int(round(achieved_tpr * len(positive)))
    false_positives = int(round(achieved_fpr * len(negative)))
    tpr_lower, tpr_upper = exact_binomial_interval(
        true_positives,
        len(positive),
        confidence_level=confidence_level,
    )
    fpr_lower, fpr_upper = exact_binomial_interval(
        false_positives,
        len(negative),
        confidence_level=confidence_level,
    )

    return {
        "auroc": auroc,
        "target_fpr": float(target_fpr),
        "selected_threshold": selected_threshold,
        "achieved_tpr": achieved_tpr,
        "achieved_fpr": achieved_fpr,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "num_positive": len(positive),
        "num_negative": len(negative),
        "tpr_exact_ci_lower": tpr_lower,
        "tpr_exact_ci_upper": tpr_upper,
        "fpr_exact_ci_lower": fpr_lower,
        "fpr_exact_ci_upper": fpr_upper,
        "exact_interval_method": "clopper_pearson_conditional_on_selected_threshold",
        "threshold_selection_scope": "same_evaluation_scores",
    }


def _paired_bootstrap_seed(pair_ids: Sequence[object]) -> int:
    digest = hashlib.sha256(b"catch22_paired_prompt_roc_bootstrap_v1\0")
    for pair_id in pair_ids:
        encoded = f"{type(pair_id).__name__}:{pair_id!r}".encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest()[:8], "big", signed=False)


def paired_bootstrap_auroc_tpr(
    positive_scores: Sequence[float],
    negative_scores: Sequence[float],
    pair_ids: Sequence[object],
    *,
    target_fpr: float = 0.01,
    confidence_level: float = 0.95,
    num_resamples: int = 2000,
) -> dict[str, float | int | str]:
    """Deterministically bootstrap paired prompt IDs for AUROC and TPR.

    The same sampled prompt indices are applied to the watermarked and vanilla
    scores on every replicate.  Sorting by ID makes the result invariant to
    input row order, and deriving the random seed from IDs makes repeated runs
    reproducible without consulting detector outcomes.
    """

    if len(positive_scores) != len(negative_scores) or len(positive_scores) != len(pair_ids):
        raise ValueError("positive_scores, negative_scores, and pair_ids must have equal lengths.")
    if len(pair_ids) < 2:
        raise ValueError("Paired ROC bootstrap requires at least two prompt pairs.")
    if len({(type(pair_id).__name__, repr(pair_id)) for pair_id in pair_ids}) != len(pair_ids):
        raise ValueError("pair_ids must be unique before bootstrap resampling.")
    if num_resamples <= 0:
        raise ValueError("num_resamples must be positive.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be strictly between zero and one.")

    ordered = sorted(
        zip(pair_ids, positive_scores, negative_scores),
        key=lambda item: (type(item[0]).__name__, repr(item[0])),
    )
    ordered_ids = [item[0] for item in ordered]
    positive = np.asarray([item[1] for item in ordered], dtype=float)
    negative = np.asarray([item[2] for item in ordered], dtype=float)
    if not np.all(np.isfinite(positive)) or not np.all(np.isfinite(negative)):
        raise ValueError("ROC scores must be finite.")

    seed = _paired_bootstrap_seed(ordered_ids)
    generator = np.random.default_rng(seed)
    auroc_samples = np.empty(num_resamples, dtype=float)
    tpr_samples = np.empty(num_resamples, dtype=float)
    for replicate in range(num_resamples):
        indices = generator.integers(0, len(ordered_ids), size=len(ordered_ids))
        replicate_auroc, replicate_tpr = compute_auroc_tpr(
            positive[indices],
            negative[indices],
            target_fpr=target_fpr,
        )
        auroc_samples[replicate] = replicate_auroc
        tpr_samples[replicate] = replicate_tpr

    alpha = 1.0 - confidence_level
    quantiles = [alpha / 2.0, 1.0 - alpha / 2.0]
    auroc_lower, auroc_upper = np.quantile(auroc_samples, quantiles, method="linear")
    tpr_lower, tpr_upper = np.quantile(tpr_samples, quantiles, method="linear")
    return {
        "auroc_ci_lower": float(auroc_lower),
        "auroc_ci_upper": float(auroc_upper),
        "tpr_ci_lower": float(tpr_lower),
        "tpr_ci_upper": float(tpr_upper),
        "confidence_level": float(confidence_level),
        "num_resamples": int(num_resamples),
        "seed": seed,
        "num_pairs": len(ordered_ids),
        "method": "paired_prompt_id_percentile_bootstrap_v1",
    }


def ensure_nltk_resource(name: str) -> None:
    import nltk

    resource_map = {
        "punkt": "tokenizers/punkt",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }
    try:
        nltk.data.find(resource_map.get(name, name))
    except LookupError:
        nltk.download(name, quiet=True)


def sent_tokenize(text: str) -> list[str]:
    import nltk

    ensure_nltk_resource("punkt")
    sentences = [segment.strip() for segment in nltk.sent_tokenize(text) if segment.strip()]
    return sentences if sentences else [text.strip()]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def safe_mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def build_unigram_calibration(rows: Sequence[dict], tokenizer) -> dict:
    counter: Counter[int] = Counter()
    total_tokens = 0
    per_text_scores: list[float] = []
    texts = [extract_generated_text(row) for row in rows]
    tokenized_texts = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    for token_ids in tokenized_texts:
        counter.update(token_ids)
        total_tokens += len(token_ids)

    vocab_size = max(tokenizer.vocab_size, 1)
    denominator = total_tokens + vocab_size

    def per_text_surprisal(token_ids: Sequence[int]) -> float:
        if not token_ids:
            return 0.0
        log_probs = [math.log((counter[token_id] + 1) / denominator) for token_id in token_ids]
        return -float(np.mean(log_probs))

    for token_ids in tokenized_texts:
        per_text_scores.append(per_text_surprisal(token_ids))

    std = float(np.std(per_text_scores, ddof=1)) if len(per_text_scores) > 1 else 1.0
    return {
        "token_counts": dict(counter),
        "vocab_size": vocab_size,
        "denominator": denominator,
        "null_mean": float(np.mean(per_text_scores)) if per_text_scores else 0.0,
        "null_std": std if std > 1e-8 else 1.0,
        "num_texts": len(per_text_scores),
    }


def compute_unigram_surprisal(text: str, tokenizer, calibration: dict) -> float:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return 0.0
    counter = calibration["token_counts"]
    denominator = calibration["denominator"]
    log_probs = [
        math.log((counter.get(token_id, counter.get(str(token_id), 0)) + 1) / denominator)
        for token_id in token_ids
    ]
    return -float(np.mean(log_probs))


def condition_level_z(scores: Sequence[float], null_mean: float, null_std: float) -> float:
    if not scores:
        return 0.0
    scale = null_std / math.sqrt(len(scores))
    if scale <= 1e-8:
        return 0.0
    return float((np.mean(scores) - null_mean) / scale)


def mean_standardized_z(scores: Sequence[float], null_mean: float, null_std: float) -> float:
    if not scores or null_std <= 1e-8:
        return 0.0
    return float((np.mean(scores) - null_mean) / null_std)


def paired_studentized_z(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float:
    """Studentize paired keyless-score differences.

    This is reported as a z statistic under its large-sample normal
    approximation. Pairing must be established by the caller before passing the
    score vectors.
    """

    if len(positive_scores) != len(negative_scores):
        raise ValueError("Paired z-score inputs must have the same length.")
    if len(positive_scores) < 2:
        raise ValueError("Paired z-score requires at least two matched samples.")
    differences = np.asarray(positive_scores, dtype=float) - np.asarray(negative_scores, dtype=float)
    difference_std = float(differences.std(ddof=1))
    if difference_std <= 1e-12:
        if abs(float(differences.mean())) <= 1e-12:
            return 0.0
        raise ValueError("Paired differences are constant and nonzero; the studentized statistic is unbounded.")
    return float(differences.mean() / (difference_std / math.sqrt(len(differences))))


def paired_normal_equivalent_z(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> dict:
    """Return a signed normal-equivalent statistic for a paired t test.

    The tail is evaluated in log space.  This matters for strong effects: the
    ordinary ``t.sf`` call underflows to zero long before the corresponding
    normal-equivalent statistic reaches the scale reported in the paper.
    """

    if len(positive_scores) != len(negative_scores):
        raise ValueError("Paired z-score inputs must have the same length.")
    if len(positive_scores) < 2:
        raise ValueError("Paired z-score requires at least two matched samples.")

    differences = np.asarray(positive_scores, dtype=float) - np.asarray(negative_scores, dtype=float)
    mean_difference = float(differences.mean())
    difference_std = float(differences.std(ddof=1))
    if difference_std <= 1e-12:
        if abs(mean_difference) <= 1e-12:
            return {
                "z": 0.0,
                "abs_z": 0.0,
                "t": 0.0,
                "p_two_sided": 1.0,
                "log_p_two_sided": 0.0,
                "degrees_of_freedom": len(differences) - 1,
            }
        raise ValueError(
            "Paired differences are constant and nonzero; the paired statistic is unbounded."
        )

    t_value = mean_difference / (difference_std / math.sqrt(len(differences)))
    degrees_of_freedom = len(differences) - 1
    log_one_sided_p = float(stats.t.logsf(abs(t_value), df=degrees_of_freedom))
    log_p_two_sided = math.log(2.0) + log_one_sided_p
    p_two_sided = float(math.exp(log_p_two_sided)) if log_p_two_sided > math.log(np.finfo(float).tiny) else 0.0
    abs_z = float(-special.ndtri_exp(log_one_sided_p))
    z_value = math.copysign(abs_z, t_value)
    return {
        "z": z_value,
        "abs_z": abs_z,
        "t": float(t_value),
        "p_two_sided": p_two_sided,
        "log_p_two_sided": log_p_two_sided,
        "degrees_of_freedom": degrees_of_freedom,
    }


def chunked(iterable: Sequence, size: int) -> Iterable[Sequence]:
    for idx in range(0, len(iterable), size):
        yield iterable[idx : idx + size]
