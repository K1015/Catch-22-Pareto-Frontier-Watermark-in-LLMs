#!/usr/bin/env python3
"""Create a watermark-blind development summary for attack calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.io_utils import extract_generated_text, read_jsonl
from common.exact_stack import resolve_model_reference
from common.model_provenance import canonical_sha256, resolve_hf_model_revision


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _index(rows: list[dict], label: str) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for position, row in enumerate(rows):
        q_id = str(row.get("source_q_id") or row.get("q_id") or "")
        if not q_id:
            raise ValueError(f"{label} row {position} has no source_q_id/q_id.")
        if q_id in indexed:
            raise ValueError(f"{label} contains duplicate q_id {q_id!r}.")
        indexed[q_id] = row
    return indexed


def aligned_texts(source_rows: list[dict], attacked_rows: list[dict]) -> tuple[list[str], list[str], list[str]]:
    source = _index(source_rows, "source")
    attacked = _index(attacked_rows, "attacked")
    if set(source) != set(attacked):
        raise ValueError("Source and attacked q_id sets do not match exactly.")
    q_ids = sorted(source)
    references = [extract_generated_text(source[q_id]) for q_id in q_ids]
    candidates = [extract_generated_text(attacked[q_id]) for q_id in q_ids]
    if any(not text.strip() for text in references + candidates):
        raise ValueError("Source and attacked texts must be non-empty.")
    return references, candidates, q_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", required=True)
    parser.add_argument("--attacked-file", required=True)
    parser.add_argument("--attack-summary-file", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--model-type", default="roberta-large")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--expected-ids-file", default=None)
    parser.add_argument("--expected-source-model", default=None)
    parser.add_argument("--expected-protocol-id", default=None)
    parser.add_argument("--expected-num-pairs", type=int, default=None)
    parser.add_argument(
        "--split-role",
        default="dev",
        choices=["dev", "attack_calibration_train", "attack_calibration_lock"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for value in (args.source_file, args.attacked_file, args.attack_summary_file, args.output_json):
        if "sealed_test" in str(value).lower().replace("-", "_"):
            raise ValueError("Attack calibration must not read from or write into sealed_test paths.")

    source_rows = read_jsonl(args.source_file)
    attacked_rows = read_jsonl(args.attacked_file)
    source_run_path = Path(args.source_file).with_name(Path(args.source_file).name + ".run.json")
    attacked_run_path = Path(args.attacked_file).with_name(
        Path(args.attacked_file).name + ".run.json"
    )
    run_identities: dict[str, dict] = {}
    for label, path in (("source", source_run_path), ("attacked", attacked_run_path)):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label} run-identity sidecar: {path}")
        identity = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(identity, dict):
            raise ValueError(f"{label} run identity must be a JSON object.")
        fingerprint = identity.get("run_fingerprint")
        payload = {key: value for key, value in identity.items() if key != "run_fingerprint"}
        if fingerprint != canonical_sha256(payload):
            raise ValueError(f"{label} run identity fingerprint is invalid.")
        if identity.get("strict_hf_model_revisions") is not True:
            raise ValueError(f"{label} run did not require immutable model revisions.")
        run_identities[label] = identity
    if run_identities["attacked"].get("input_file_sha256") != file_sha256(args.source_file):
        raise ValueError("Attacked run identity is not bound to the registered source generation.")
    exact_stack_sha256 = run_identities["source"].get("exact_stack_sha256")
    if (
        not isinstance(exact_stack_sha256, str)
        or len(exact_stack_sha256) != 64
        or run_identities["attacked"].get("exact_stack_sha256") != exact_stack_sha256
    ):
        raise ValueError(
            "Source and attacked run identities must share one non-empty exact-stack hash."
        )
    source_run_fingerprint = run_identities["source"]["run_fingerprint"]
    attacked_run_fingerprint = run_identities["attacked"]["run_fingerprint"]
    if any(row.get("generation_run_fingerprint") != source_run_fingerprint for row in source_rows):
        raise ValueError("Source rows do not match the source generation run identity.")
    if any(row.get("generation_run_fingerprint") != source_run_fingerprint for row in attacked_rows):
        raise ValueError("Attacked rows do not preserve the source generation run identity.")
    if any(
        row.get("attack_stats", {}).get("attack_run_fingerprint") != attacked_run_fingerprint
        for row in attacked_rows
    ):
        raise ValueError("Attacked rows do not match the attack run identity.")
    references, candidates, q_ids = aligned_texts(source_rows, attacked_rows)
    if args.expected_num_pairs is not None and len(q_ids) != args.expected_num_pairs:
        raise ValueError(
            f"Attack quality has {len(q_ids)} pairs; expected {args.expected_num_pairs}."
        )
    expected_split_sha256 = None
    if args.expected_ids_file:
        expected_rows = read_jsonl(args.expected_ids_file)
        expected_ids = {
            str(row.get("source_q_id") or row.get("q_id") or "") for row in expected_rows
        }
        if "" in expected_ids or len(expected_ids) != len(expected_rows):
            raise ValueError("Expected calibration split has missing or duplicate q_ids.")
        if set(q_ids) != expected_ids:
            raise ValueError("Attack quality q_ids do not match the registered calibration split.")
        expected_split_sha256 = file_sha256(args.expected_ids_file)
    if args.expected_source_model:
        if any(str(row.get("model_name") or "") != args.expected_source_model for row in source_rows):
            raise ValueError("Source generations do not match the expected source model.")
        if any(str(row.get("model_name") or "") != args.expected_source_model for row in attacked_rows):
            raise ValueError("Attacked generations do not match the expected source model.")
    if args.expected_protocol_id:
        if any(str(row.get("protocol_id") or "") != args.expected_protocol_id for row in source_rows):
            raise ValueError("Source generations do not match the expected protocol_id.")
        if any(str(row.get("protocol_id") or "") != args.expected_protocol_id for row in attacked_rows):
            raise ValueError("Attacked generations do not match the expected protocol_id.")
    attack_summary = json.loads(Path(args.attack_summary_file).read_text(encoding="utf-8"))
    attack_config = attack_summary.get("config", {})
    attack_name = str(attack_config.get("attack_name") or "")
    attack_profile_sha256 = attack_config.get("attack_profile_sha256")
    if not attack_name or not isinstance(attack_profile_sha256, str) or len(attack_profile_sha256) != 64:
        raise ValueError("Attack summary must bind attack_name and attack_profile_sha256.")
    mean_edit_rate = float(attack_summary["mean_realized_edit_rate"])
    if not math.isfinite(mean_edit_rate) or not 0.0 <= mean_edit_rate <= 1.0:
        raise ValueError("Attack summary mean_realized_edit_rate must be finite and in [0, 1].")

    try:
        from bert_score import BERTScorer
    except ImportError as exc:  # pragma: no cover - depends on the cluster environment.
        raise RuntimeError("Install bert-score>=0.3.13 to score attack calibration quality.") from exc

    resolved_model_type = resolve_model_reference(args.model_type)
    scorer_kwargs = {
        "model_type": resolved_model_type,
        "lang": "en",
        "device": args.device,
    }
    if resolved_model_type != args.model_type:
        from bert_score.utils import model2layers

        if args.model_type not in model2layers:
            raise RuntimeError(
                f"BERTScore has no frozen layer mapping for {args.model_type!r}."
            )
        scorer_kwargs["num_layers"] = model2layers[args.model_type]
    scorer = BERTScorer(**scorer_kwargs)
    bertscore_model_provenance = resolve_hf_model_revision(
        args.model_type,
        getattr(scorer, "_model", None),
        getattr(scorer, "_tokenizer", None),
        require_immutable=True,
        role="BERTScore model",
    )
    _precision, _recall, f1 = scorer.score(candidates, references, batch_size=args.batch_size)
    values = np.asarray(f1.detach().cpu(), dtype=float)
    mean_bertscore = float(values.mean())
    ci95 = 0.0 if len(values) < 2 else 1.96 * float(values.std(ddof=1)) / math.sqrt(len(values))
    qid_hash = hashlib.sha256(("\n".join(q_ids) + "\n").encode("utf-8")).hexdigest()

    result = {
        "schema_version": 1,
        "split": args.split_role,
        "attack_name": attack_name,
        "attack_profile_sha256": attack_profile_sha256,
        "dev_mean_edit_rate": mean_edit_rate,
        "dev_mean_bertscore": mean_bertscore,
        "dev_bertscore_ci95": ci95,
        "malformed_output_rate": float(attack_summary.get("malformed_output_rate", 0.0)),
        "blank_output_rate": float(attack_summary.get("blank_output_rate", 0.0)),
        "num_pairs": len(q_ids),
        "bertscore_model": args.model_type,
        "bertscore_model_provenance": bertscore_model_provenance,
        "qid_sha256": qid_hash,
        "calibration_split_sha256": expected_split_sha256,
        "source_model": args.expected_source_model,
        "protocol_id": args.expected_protocol_id,
        "exact_stack_sha256": exact_stack_sha256,
        "input_sha256": {
            "source": file_sha256(args.source_file),
            "source_run": file_sha256(source_run_path),
            "attacked": file_sha256(args.attacked_file),
            "attacked_run": file_sha256(attacked_run_path),
            "attack_summary": file_sha256(args.attack_summary_file),
        },
    }
    if args.split_role == "attack_calibration_lock":
        result["mean_realized_edit_rate"] = mean_edit_rate
        result["lock_mean_bertscore"] = mean_bertscore
        result["edit_rate_ci95"] = float(attack_summary.get("edit_rate_ci95", 0.0))
        result["malformed_output_rate"] = float(attack_summary.get("malformed_output_rate", 0.0))
        result["blank_output_rate"] = float(attack_summary.get("blank_output_rate", 0.0))
        result["config"] = dict(attack_summary.get("config", {}))
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
