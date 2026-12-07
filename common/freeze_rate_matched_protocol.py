#!/usr/bin/env python3
"""Create or verify the immutable run lock before sealed LFQA evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.calibrate_attack_profiles import build_frozen_attack_profile
from common.exact_stack import validate_exact_stack_file


ATTACKS = ("none", "dipper", "opt", "wm-removal", "synonym", "backtranslation", "summarization")
PROFILED_ATTACKS = set(ATTACKS) - {"none"}
EXPECTED_REFERENCE_ROWS = 100
PROTOCOL_ID = "catch22_llama2_lfqa_rate_matched_n100_v1"
SOURCE_MODEL = "meta-llama/Llama-2-7b-hf"
DATA_VIEW_REL = Path("data/LFQA_v2_n100")
EXACT_STACK_REL = Path("experiments/llama2_lfqa_rate_matched/exact_stack.lock.json")
EXACT_STACK_SPEC_REL = Path("experiments/llama2_lfqa_rate_matched/exact_stack_spec.json")
GENERATION_SEEDS = {"keyless_fit": 4001, "a": 5001, "b": 6001}
ATTACK_SEEDS = {"a": 7001, "b": 8001}
ATTACK_MODELS = {
    "none": None,
    "dipper": "kalpeshk2011/dipper-paraphraser-xxl",
    "opt": "facebook/opt-2.7b",
    "wm-removal": "facebook/opt-2.7b",
    "synonym": None,
    "backtranslation": None,
    "summarization": "facebook/bart-large-cnn",
}
FORWARD_MODEL = "Helsinki-NLP/opus-mt-en-fr"
BACKWARD_MODEL = "Helsinki-NLP/opus-mt-fr-en"
HF_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sealed-results-root", default=None)
    parser.add_argument("--keyless-fit-file", required=True)
    parser.add_argument("--keyless-fit-summary-file", required=True)
    parser.add_argument("--keyless-null-raw-root", required=True)
    parser.add_argument("--keyless-null-root", required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected a JSON object at {path}:{line_number}")
        rows.append(value)
    return rows


def protocol_ids(rows: list[dict], label: str) -> set[str]:
    values = [str(row.get("protocol_sample_id") or "") for row in rows]
    if any(not value for value in values):
        raise ValueError(f"{label} has rows without protocol_sample_id.")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} contains duplicate protocol_sample_id values.")
    return set(values)


def generated_text(row: dict) -> str:
    completions = row.get("gen_completion", [])
    if isinstance(completions, list) and completions:
        return str(completions[0])
    if isinstance(completions, str):
        return completions
    return str(row.get("text", ""))


def paired_text_sha256(rows: list[dict]) -> str:
    pairs = sorted(
        (str(row.get("protocol_sample_id") or ""), generated_text(row)) for row in rows
    )
    payload = "".join(f"{sample_id}\0{text}\0" for sample_id, text in pairs).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def source_id(row: dict) -> str:
    return str(row.get("source_q_id") or row.get("q_id") or "")


def expected_row_map(rows: list[dict], label: str) -> dict[str, dict]:
    mapping = {source_id(row): row for row in rows}
    if len(mapping) != EXPECTED_REFERENCE_ROWS or "" in mapping:
        raise ValueError(f"{label} must contain {EXPECTED_REFERENCE_ROWS} unique non-empty source IDs.")
    return mapping


def validate_model_provenance(
    identity: dict,
    expected_roles: dict[str, str],
    label: str,
) -> dict[str, str]:
    if identity.get("strict_hf_model_revisions") is not True:
        raise ValueError(f"{label} did not require immutable Hugging Face revisions.")
    provenance = identity.get("model_provenance")
    if not isinstance(provenance, dict) or set(provenance) != set(expected_roles):
        raise ValueError(f"{label} has an incomplete model-provenance role set.")
    revisions: dict[str, str] = {}
    for role, requested_identifier in expected_roles.items():
        details = provenance.get(role)
        if not isinstance(details, dict):
            raise ValueError(f"{label} model provenance for {role} is malformed.")
        if details.get("requested_identifier") != requested_identifier:
            raise ValueError(f"{label} model identifier for {role} is wrong.")
        commit = str(details.get("resolved_commit") or "")
        if not HF_COMMIT_RE.fullmatch(commit):
            raise ValueError(f"{label} model revision for {role} is not an immutable commit.")
        revisions[role] = commit
    return revisions


def validate_run_identity(
    path: Path,
    expected: dict[str, object],
    label: str,
    *,
    expected_model_roles: dict[str, str],
) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} run-identity sidecar: {path}")
    identity = read_json(path)
    fingerprint = identity.get("run_fingerprint")
    fingerprint_payload = {key: value for key, value in identity.items() if key != "run_fingerprint"}
    if fingerprint != canonical_sha256(fingerprint_payload):
        raise ValueError(f"{label} run fingerprint does not match its identity payload.")
    for key, expected_value in expected.items():
        if identity.get(key) != expected_value:
            raise ValueError(
                f"{label} run identity {key}={identity.get(key)!r}; expected {expected_value!r}."
            )
    model_revisions = validate_model_provenance(identity, expected_model_roles, label)
    return {
        "path": str(path),
        "sha256": digest(path),
        "run_fingerprint": str(fingerprint),
        "model_revisions": model_revisions,
    }


def validate_generation_rows(
    rows: list[dict],
    expected_rows: list[dict],
    *,
    label: str,
    split_name: str,
    seed: int,
    run_fingerprint: str,
    model_revision: str,
) -> None:
    if len(rows) != EXPECTED_REFERENCE_ROWS:
        raise ValueError(f"{label} must contain {EXPECTED_REFERENCE_ROWS} rows.")
    expected = expected_row_map(expected_rows, f"frozen {split_name} split")
    if protocol_ids(rows, label) != set(expected):
        raise ValueError(f"{label} IDs do not match the frozen {split_name} split.")
    for row in rows:
        sample_id = str(row["protocol_sample_id"])
        source = expected[sample_id]
        split_index = int(source["split_index"])
        required = {
            "protocol_id": PROTOCOL_ID,
            "protocol_sample_id": sample_id,
            "protocol_split": split_name,
            "protocol_index": split_index,
            "source_row_index": int(source["source_index"]),
            "source_dataset_sha256": str(source["source_file_sha256"]),
            "source_row_sha256": str(source["source_row_sha256"]),
            "prompt_sha256": hashlib.sha256(str(source.get("prefix") or "").encode("utf-8")).hexdigest(),
            "method": "vanilla",
            "model_name": SOURCE_MODEL,
            "model_revision": model_revision,
            "model_revisions": {"source_model": model_revision},
            "generation_run_fingerprint": run_fingerprint,
            "generation_seed": seed + split_index * 1009,
        }
        for key, expected_value in required.items():
            if row.get(key) != expected_value:
                raise ValueError(
                    f"{label} row {sample_id} has {key}={row.get(key)!r}; expected {expected_value!r}."
                )
        params = row.get("generation_params", {})
        expected_params = {
            "max_new_tokens": 1000,
            "temperature": 0.8,
            "top_p": 0.95,
            "top_k": 50,
        }
        if params != expected_params:
            raise ValueError(f"{label} row {sample_id} has unexpected generation parameters.")
        if str(row.get("prefix") or "") != str(source.get("prefix") or ""):
            raise ValueError(f"{label} row {sample_id} prompt differs from the frozen source row.")
        if not generated_text(row).strip():
            raise ValueError(f"{label} row {sample_id} has blank generated text.")


def validate_attacked_rows_against_raw(
    attacked_rows: list[dict],
    raw_rows: list[dict],
    *,
    attack: str,
    replicate: str,
    profile_hash: str,
    run_fingerprint: str,
    model_revisions: dict[str, str],
) -> None:
    raw_by_id = {str(row["protocol_sample_id"]): row for row in raw_rows}
    preserved_keys = (
        "protocol_id",
        "protocol_sample_id",
        "protocol_split",
        "protocol_index",
        "source_row_index",
        "source_dataset_sha256",
        "source_row_sha256",
        "prompt_sha256",
        "prefix",
        "gold_completion",
        "model_name",
        "model_revision",
        "model_revisions",
        "generation_run_fingerprint",
        "generation_seed",
        "generation_params",
    )
    for row in attacked_rows:
        sample_id = str(row["protocol_sample_id"])
        raw = raw_by_id[sample_id]
        for key in preserved_keys:
            if row.get(key) != raw.get(key):
                raise ValueError(
                    f"Keyless null {attack}/{replicate} row {sample_id} changed provenance field {key}."
                )
        stats = row.get("attack_stats", {})
        if stats.get("attack_name", "none") != attack:
            raise ValueError(
                f"Keyless null row declares attack {stats.get('attack_name')!r}; expected {attack!r}."
            )
        expected_profile = profile_hash if attack in PROFILED_ATTACKS else None
        if stats.get("attack_profile_sha256") != expected_profile:
            raise ValueError(
                f"Keyless null row for {attack}/{replicate} has the wrong frozen profile hash."
            )
        if stats.get("attack_run_fingerprint") != run_fingerprint:
            raise ValueError(
                f"Keyless null row for {attack}/{replicate} has the wrong attack run fingerprint."
            )
        if stats.get("model_revisions") != model_revisions:
            raise ValueError(
                f"Keyless null row for {attack}/{replicate} has the wrong model revisions."
            )
        if not generated_text(row).strip():
            raise ValueError(f"Keyless null artifact contains blank text for {attack}/{replicate}.")


def frozen_relative_files(repo: Path) -> list[str]:
    """Return the exact code/data surface sealed by this protocol version."""

    required = {
        "requirements.txt",
        "data/LFQA_v2/split_manifest.json",
        "data/LFQA_v2_n100/split_manifest.json",
        "data/LFQA_v2_n100/attack_calibration.jsonl",
        "data/LFQA_v2_n100/keyless_fit.jsonl",
        "data/LFQA_v2_n100/keyless_null.jsonl",
        "data/LFQA_v2_n100/sealed_test.jsonl",
        "data/LFQA/build_lfqa_v2_n100_views.py",
        str(EXACT_STACK_REL),
        str(EXACT_STACK_SPEC_REL),
        "experiments/llama2_lfqa_main/slurm/submit_remaining_lfqa_main.sh",
    }
    for pattern in (
        "experiments/llama2_lfqa_rate_matched/**/*.json",
        "experiments/llama2_lfqa_rate_matched/**/*.py",
        "experiments/llama2_lfqa_rate_matched/**/*.sh",
        "common/*.py",
        "common/slurm/*.sh",
        "Llama2-Watermark/*.py",
        "external/**/*.py",
    ):
        for path in repo.glob(pattern):
            if path.is_file() and path.name != "frozen_run_lock.json":
                required.add(str(path.relative_to(repo)))
    return sorted(required)


def validate_reference_artifacts(
    *,
    repo: Path,
    fit_file: Path,
    fit_summary_file: Path,
    null_raw_root: Path,
    null_root: Path,
    frozen_profile_path: Path,
) -> dict[str, object]:
    protocol = read_json(repo / "experiments/llama2_lfqa_rate_matched/protocol.json")
    manifest = read_json(repo / "experiments/llama2_lfqa_rate_matched/manifest.json")
    profile = read_json(frozen_profile_path)
    exact_stack_path = repo / EXACT_STACK_REL
    exact_stack = validate_exact_stack_file(
        exact_stack_path,
        spec_path=repo / EXACT_STACK_SPEC_REL,
        validate_runtime=True,
    )
    exact_stack_sha256 = str(exact_stack["lock_sha256"])
    protocol_id = str(protocol.get("protocol_id") or "")
    if profile.get("status") != "frozen":
        raise ValueError("Frozen attack profile must declare status='frozen'.")
    if profile.get("protocol_id") != protocol_id:
        raise ValueError("Frozen attack profile protocol_id does not match protocol.json.")
    if profile.get("source_model") != protocol.get("model"):
        raise ValueError("Frozen attack profile source_model does not match protocol.json.")
    if set(profile.get("profiles", {})) != PROFILED_ATTACKS:
        raise ValueError("Frozen attack profile does not contain exactly the six profiled attacks.")
    for attack in sorted(PROFILED_ATTACKS):
        if (
            profile.get("verification", {}).get(attack, {}).get("exact_stack_sha256")
            != exact_stack_sha256
        ):
            raise ValueError(
                f"Frozen attack profile {attack} was not calibrated on the locked exact stack."
            )
    selected_spec = profile.get("selected_profile")
    if not isinstance(selected_spec, dict):
        raise ValueError("Frozen attack profile is missing selected-profile provenance.")
    selected_path = Path(str(selected_spec.get("path") or "")).expanduser()
    if not selected_path.is_absolute():
        selected_path = frozen_profile_path.parent / selected_path
    selected_path = selected_path.resolve()
    if not selected_path.is_file() or digest(selected_path) != selected_spec.get("sha256"):
        raise ValueError("Frozen attack profile selected-profile provenance does not match.")
    rebuilt_profile = build_frozen_attack_profile(
        selected_path,
        protocol_id=protocol_id,
        source_model=str(protocol.get("model") or ""),
    )
    if rebuilt_profile != profile:
        raise ValueError("Frozen attack profile does not match its verified selected artifacts.")
    expected_protocol_hash = manifest.get("extras", {}).get("protocol_lock_sha256")
    if digest(repo / "experiments/llama2_lfqa_rate_matched/protocol.json") != expected_protocol_hash:
        raise ValueError("manifest.json protocol_lock_sha256 does not match protocol.json.")

    expected_fit_rows = read_jsonl(repo / DATA_VIEW_REL / "keyless_fit.jsonl")
    expected_null_rows = read_jsonl(repo / DATA_VIEW_REL / "keyless_null.jsonl")
    expected_fit_ids = set(expected_row_map(expected_fit_rows, "frozen keyless_fit split"))
    expected_null_ids = set(expected_row_map(expected_null_rows, "frozen keyless_null split"))
    if len(expected_fit_ids) != EXPECTED_REFERENCE_ROWS or len(expected_null_ids) != EXPECTED_REFERENCE_ROWS:
        raise ValueError(
            f"Frozen LFQA-v2 n=100 fit/null splits do not each contain "
            f"{EXPECTED_REFERENCE_ROWS} unique IDs."
        )
    if expected_fit_ids & expected_null_ids:
        raise ValueError("Frozen LFQA-v2 fit and null splits overlap.")

    if not fit_file.is_file():
        raise FileNotFoundError(f"Missing keyless fit artifact: {fit_file}")
    fit_rows = read_jsonl(fit_file)
    protocol_hash = digest(repo / "experiments/llama2_lfqa_rate_matched/protocol.json")
    fit_manifest_path = repo / "experiments/llama2_lfqa_rate_matched/manifests/keyless_fit.json"
    fit_run_spec = validate_run_identity(
        fit_file.with_name(fit_file.name + ".run.json"),
        {
            "schema_version": "generation_run_identity_v1",
            "manifest_sha256": digest(fit_manifest_path),
            "protocol_id": PROTOCOL_ID,
            "protocol_lock_sha256": protocol_hash,
            "run_lock_sha256": None,
            "input_file_sha256": digest(repo / DATA_VIEW_REL / "keyless_fit.jsonl"),
            "method": "vanilla",
            "model_name": SOURCE_MODEL,
            "start_index": 0,
            "num_samples": EXPECTED_REFERENCE_ROWS,
            "seed": GENERATION_SEEDS["keyless_fit"],
            "generation_params": {
                "max_new_tokens": 1000,
                "temperature": 0.8,
                "top_p": 0.95,
                "top_k": 50,
            },
            "exact_stack_sha256": exact_stack_sha256,
        },
        "keyless fit generation",
        expected_model_roles={"source_model": SOURCE_MODEL},
    )
    validate_generation_rows(
        fit_rows,
        expected_fit_rows,
        label="keyless fit artifact",
        split_name="keyless_fit",
        seed=GENERATION_SEEDS["keyless_fit"],
        run_fingerprint=str(fit_run_spec["run_fingerprint"]),
        model_revision=str(fit_run_spec["model_revisions"]["source_model"]),
    )
    if not fit_summary_file.is_file():
        raise FileNotFoundError(f"Missing keyless fit generation summary: {fit_summary_file}")
    fit_summary = read_json(fit_summary_file)
    if fit_summary.get("total_samples") != EXPECTED_REFERENCE_ROWS:
        raise ValueError("Keyless fit generation summary is incomplete.")
    if fit_summary.get("config", {}).get("run_fingerprint") != fit_run_spec["run_fingerprint"]:
        raise ValueError("Keyless fit generation summary/run fingerprint mismatch.")

    profile_hash = digest(frozen_profile_path)
    raw_rows_by_replicate: dict[str, list[dict]] = {}
    raw_artifacts: dict[str, dict[str, object]] = {}
    for replicate in ("a", "b"):
        raw_path = null_raw_root / f"replicate_{replicate}.jsonl"
        if not raw_path.is_file():
            raise FileNotFoundError(f"Missing raw keyless null replicate: {raw_path}")
        raw_rows = read_jsonl(raw_path)
        null_manifest_path = repo / "experiments/llama2_lfqa_rate_matched/manifests/keyless_null.json"
        raw_run_spec = validate_run_identity(
            raw_path.with_name(raw_path.name + ".run.json"),
            {
                "schema_version": "generation_run_identity_v1",
                "manifest_sha256": digest(null_manifest_path),
                "protocol_id": PROTOCOL_ID,
                "protocol_lock_sha256": protocol_hash,
                "run_lock_sha256": None,
                "input_file_sha256": digest(repo / DATA_VIEW_REL / "keyless_null.jsonl"),
                "method": "vanilla",
                "model_name": SOURCE_MODEL,
                "start_index": 0,
                "num_samples": EXPECTED_REFERENCE_ROWS,
                "seed": GENERATION_SEEDS[replicate],
                "generation_params": {
                    "max_new_tokens": 1000,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "top_k": 50,
                },
                "exact_stack_sha256": exact_stack_sha256,
            },
            f"raw keyless null replicate {replicate}",
            expected_model_roles={"source_model": SOURCE_MODEL},
        )
        validate_generation_rows(
            raw_rows,
            expected_null_rows,
            label=f"raw keyless null replicate {replicate}",
            split_name="keyless_null",
            seed=GENERATION_SEEDS[replicate],
            run_fingerprint=str(raw_run_spec["run_fingerprint"]),
            model_revision=str(raw_run_spec["model_revisions"]["source_model"]),
        )
        raw_summary_path = raw_path.with_suffix(".summary.json")
        if not raw_summary_path.is_file():
            raise FileNotFoundError(f"Missing raw keyless null summary: {raw_summary_path}")
        raw_summary = read_json(raw_summary_path)
        if raw_summary.get("total_samples") != EXPECTED_REFERENCE_ROWS:
            raise ValueError(f"Incomplete raw keyless null summary: {raw_summary_path}")
        if raw_summary.get("config", {}).get("run_fingerprint") != raw_run_spec["run_fingerprint"]:
            raise ValueError(f"Raw keyless null summary/run fingerprint mismatch: {raw_summary_path}")
        raw_rows_by_replicate[replicate] = raw_rows
        raw_artifacts[replicate] = {
            "path": str(raw_path),
            "sha256": digest(raw_path),
            "paired_text_sha256": paired_text_sha256(raw_rows),
            "rows": len(raw_rows),
            "run_identity": raw_run_spec,
            "summary": {
                "path": str(raw_summary_path),
                "sha256": digest(raw_summary_path),
            },
        }
    if raw_artifacts["a"]["sha256"] == raw_artifacts["b"]["sha256"]:
        raise ValueError("Raw keyless null replicates are byte-identical.")
    if raw_artifacts["a"]["paired_text_sha256"] == raw_artifacts["b"]["paired_text_sha256"]:
        raise ValueError("Raw keyless null replicates have identical paired generated texts.")

    null_artifacts: dict[str, dict[str, object]] = {}
    for attack in ATTACKS:
        replicate_ids: list[set[str]] = []
        null_artifacts[attack] = {}
        for replicate in ("a", "b"):
            path = null_root / attack / f"replicate_{replicate}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"Missing keyless null artifact: {path}")
            rows = read_jsonl(path)
            if len(rows) != EXPECTED_REFERENCE_ROWS:
                raise ValueError(f"{path} must contain {EXPECTED_REFERENCE_ROWS} rows.")
            ids = protocol_ids(rows, f"keyless null {attack}/{replicate}")
            if ids != expected_null_ids:
                raise ValueError(f"Keyless null IDs do not match the frozen split for {attack}/{replicate}.")
            replicate_ids.append(ids)
            run_path = path.with_name(path.name + ".run.json")
            expected_run = {
                "schema_version": "attack_run_identity_v1",
                "attack_name": attack,
                "input_file_sha256": raw_artifacts[replicate]["sha256"],
                "num_samples": EXPECTED_REFERENCE_ROWS,
                "source_model": SOURCE_MODEL,
                "attack_model": ATTACK_MODELS[attack],
                "forward_model": FORWARD_MODEL if attack == "backtranslation" else None,
                "backward_model": BACKWARD_MODEL if attack == "backtranslation" else None,
                "seed": ATTACK_SEEDS[replicate],
                "attack_profile_sha256": profile_hash if attack in PROFILED_ATTACKS else None,
                "manifest_sha256": digest(
                    repo / "experiments/llama2_lfqa_rate_matched/manifests/keyless_null.json"
                ),
                "protocol_id": PROTOCOL_ID,
                "protocol_lock_sha256": protocol_hash,
                "run_lock_sha256": None,
                "exact_stack_sha256": exact_stack_sha256,
            }
            expected_model_roles = {"source_model": SOURCE_MODEL}
            if ATTACK_MODELS[attack]:
                expected_model_roles["attack_model"] = str(ATTACK_MODELS[attack])
            if attack == "backtranslation":
                expected_model_roles["forward_model"] = FORWARD_MODEL
                expected_model_roles["backward_model"] = BACKWARD_MODEL
            run_spec = validate_run_identity(
                run_path,
                expected_run,
                f"keyless null {attack}/{replicate}",
                expected_model_roles=expected_model_roles,
            )
            raw_source_revision = raw_artifacts[replicate]["run_identity"][
                "model_revisions"
            ]["source_model"]
            if run_spec["model_revisions"]["source_model"] != raw_source_revision:
                raise ValueError(
                    f"Keyless null {attack}/{replicate} source-tokenizer revision differs "
                    "from its raw generation revision."
                )
            if attack in PROFILED_ATTACKS:
                calibration_provenance = profile.get("verification", {}).get(attack, {}).get(
                    "model_provenance"
                )
                calibration_revisions = {
                    role: details.get("resolved_commit")
                    for role, details in (calibration_provenance or {}).items()
                }
                if calibration_revisions != run_spec["model_revisions"]:
                    raise ValueError(
                        f"Keyless null {attack}/{replicate} model revisions differ from "
                        "the frozen calibration run."
                    )
            validate_attacked_rows_against_raw(
                rows,
                raw_rows_by_replicate[replicate],
                attack=attack,
                replicate=replicate,
                profile_hash=profile_hash,
                run_fingerprint=str(run_spec["run_fingerprint"]),
                model_revisions=dict(run_spec["model_revisions"]),
            )
            summary_path = path.with_suffix(".summary.json")
            if not summary_path.is_file():
                raise FileNotFoundError(f"Missing keyless null attack summary: {summary_path}")
            summary = read_json(summary_path)
            if summary.get("total_samples") != EXPECTED_REFERENCE_ROWS:
                raise ValueError(f"Incomplete keyless null attack summary: {summary_path}")
            if summary.get("config", {}).get("run_fingerprint") != run_spec["run_fingerprint"]:
                raise ValueError(f"Attack summary/run fingerprint mismatch: {summary_path}")
            null_artifacts[attack][replicate] = {
                "path": str(path),
                "sha256": digest(path),
                "paired_text_sha256": paired_text_sha256(rows),
                "rows": len(rows),
                "run_identity": run_spec,
                "summary": {
                    "path": str(summary_path),
                    "sha256": digest(summary_path),
                },
            }
        if replicate_ids[0] != replicate_ids[1]:
            raise ValueError(f"Null replicate IDs differ for attack {attack!r}.")
        if null_artifacts[attack]["a"]["sha256"] == null_artifacts[attack]["b"]["sha256"]:
            raise ValueError(f"Null replicates are byte-identical for attack {attack!r}.")
        if (
            null_artifacts[attack]["a"]["paired_text_sha256"]
            == null_artifacts[attack]["b"]["paired_text_sha256"]
        ):
            raise ValueError(f"Null replicates have identical paired texts for attack {attack!r}.")

    return {
        "exact_stack": {
            "path": str(exact_stack_path),
            "file_sha256": digest(exact_stack_path),
            "lock_sha256": exact_stack_sha256,
        },
        "keyless_fit": {
            "path": str(fit_file),
            "sha256": digest(fit_file),
            "rows": len(fit_rows),
            "run_identity": fit_run_spec,
            "summary": {
                "path": str(fit_summary_file),
                "sha256": digest(fit_summary_file),
            },
        },
        "keyless_null_raw": raw_artifacts,
        "keyless_null": null_artifacts,
        "frozen_attack_profile_sha256": profile_hash,
    }


def validate_existing_run_lock(repo: Path, lock_path: Path) -> dict:
    """Fail closed unless an existing sealed-run lock exactly reconstructs."""

    repo = repo.resolve()
    lock_path = lock_path.resolve()
    if not lock_path.is_file():
        raise FileNotFoundError(f"Required frozen run lock does not exist: {lock_path}")
    lock = read_json(lock_path)
    if lock.get("schema_version") != 1:
        raise ValueError("Frozen run lock must use schema_version=1.")
    if lock.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("Frozen run lock protocol_id is wrong.")
    if lock.get("unblinding_state") != "frozen_before_sealed_test_scoring":
        raise ValueError("Frozen run lock has an invalid unblinding state.")

    expected_relatives = frozen_relative_files(repo)
    files = lock.get("files")
    if not isinstance(files, dict) or set(files) != set(expected_relatives):
        missing = sorted(set(expected_relatives) - set(files or {}))
        unexpected = sorted(set(files or {}) - set(expected_relatives))
        raise ValueError(
            f"Frozen run lock file set is incomplete: missing={missing[:5]}, "
            f"unexpected={unexpected[:5]}."
        )
    for relative in expected_relatives:
        path = repo / relative
        if not path.is_file() or digest(path) != files[relative]:
            raise ValueError(f"Frozen run-lock hash mismatch: {relative}")

    references = lock.get("reference_artifacts")
    expected_reference_keys = {
        "keyless_fit",
        "keyless_null_raw",
        "keyless_null",
        "frozen_attack_profile_sha256",
    }
    if not isinstance(references, dict) or set(references) != expected_reference_keys:
        raise ValueError("Frozen run lock has an incomplete reference-artifact set.")
    raw_specs = references.get("keyless_null_raw")
    null_specs = references.get("keyless_null")
    if not isinstance(raw_specs, dict) or set(raw_specs) != {"a", "b"}:
        raise ValueError("Frozen run lock must contain both raw null replicates.")
    if not isinstance(null_specs, dict) or set(null_specs) != set(ATTACKS):
        raise ValueError("Frozen run lock must contain all seven attacked null conditions.")
    for attack in ATTACKS:
        if not isinstance(null_specs[attack], dict) or set(null_specs[attack]) != {"a", "b"}:
            raise ValueError(f"Frozen run lock is missing null replicates for {attack}.")

    fit_spec = references.get("keyless_fit")
    if (
        not isinstance(fit_spec, dict)
        or not fit_spec.get("path")
        or not isinstance(fit_spec.get("summary"), dict)
        or not fit_spec["summary"].get("path")
    ):
        raise ValueError("Frozen run lock is missing its keyless-fit artifact path.")
    raw_a_path = Path(str(raw_specs["a"].get("path") or "")).resolve()
    raw_b_path = Path(str(raw_specs["b"].get("path") or "")).resolve()
    if raw_a_path.parent != raw_b_path.parent:
        raise ValueError("Raw keyless-null replicates do not share one locked root.")
    null_a_path = Path(str(null_specs["none"]["a"].get("path") or "")).resolve()
    null_root = null_a_path.parent.parent
    rebuilt = validate_reference_artifacts(
        repo=repo,
        fit_file=Path(str(fit_spec["path"])).resolve(),
        fit_summary_file=Path(str(fit_spec["summary"]["path"])).resolve(),
        null_raw_root=raw_a_path.parent,
        null_root=null_root,
        frozen_profile_path=repo
        / "experiments/llama2_lfqa_rate_matched/calibration/frozen_attack_profiles.json",
    )
    if rebuilt != references:
        raise ValueError("Frozen run-lock reference provenance does not reconstruct exactly.")
    return lock


def main() -> None:
    args = parse_args()
    repo = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    track = repo / "experiments/llama2_lfqa_rate_matched"
    fit_file = Path(args.keyless_fit_file).resolve()
    fit_summary_file = Path(args.keyless_fit_summary_file).resolve()
    null_raw_root = Path(args.keyless_null_raw_root).resolve()
    null_root = Path(args.keyless_null_root).resolve()
    relative_files = frozen_relative_files(repo)
    files: dict[str, str] = {}
    for relative in relative_files:
        path = repo / relative
        if not path.is_file():
            raise FileNotFoundError(f"Cannot freeze protocol; required file is missing: {path}")
        files[relative] = digest(path)
    reference_artifacts = validate_reference_artifacts(
        repo=repo,
        fit_file=fit_file,
        fit_summary_file=fit_summary_file,
        null_raw_root=null_raw_root,
        null_root=null_root,
        frozen_profile_path=track / "calibration/frozen_attack_profiles.json",
    )
    lock = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "unblinding_state": "frozen_before_sealed_test_scoring",
        "files": files,
        "reference_artifacts": reference_artifacts,
    }
    serialized = json.dumps(lock, indent=2, sort_keys=True) + "\n"
    if not output.exists() and args.sealed_results_root:
        sealed_root = Path(args.sealed_results_root).resolve()
        materialized = [
            path
            for path in sealed_root.rglob("*")
            if path.is_file() and "task_lists" not in path.parts
        ] if sealed_root.exists() else []
        if materialized:
            raise RuntimeError(
                "Refusing to create a run lock after sealed-result artifacts already exist: "
                f"{materialized[:3]}"
            )
    if output.exists():
        observed = output.read_text(encoding="utf-8")
        if observed != serialized:
            raise RuntimeError(
                "Frozen run lock differs from current inputs. Use a new protocol/results version; "
                "do not overwrite the existing lock."
            )
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(json.dumps({"output": str(output), "sha256": digest(output), "files": len(files)}, indent=2))


if __name__ == "__main__":
    main()
