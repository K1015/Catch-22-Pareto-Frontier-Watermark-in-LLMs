#!/usr/bin/env python3
"""Select frozen, watermark-blind attack profiles from development summaries.

The input is a JSON object with this schema::

    {
      "schema_version": 1,
      "attacks": {
        "dipper": {
          "target": 0.25,
          "tolerance": 0.01,
          "min_bertscore": 0.85,
          "candidates": [
            {
              "summary_path": "dev/dipper_20.summary.json",
              "config_path": "dev/dipper_20.config.json"
            }
          ]
        }
      }
    }

Each candidate summary must identify itself as a development result with
``"split": "dev"`` and contain ``dev_mean_edit_rate`` and
``dev_mean_bertscore``. Selection first removes candidates below the BERTScore
floor or outside the edit-rate tolerance, then minimizes absolute edit-rate
error. Ties are broken by content hashes, never by a quality or watermark
outcome.

This module deliberately uses only the Python standard library and rejects
watermark-outcome keys and any reference to a ``sealed_test`` path before
selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


SELECTOR_NAME = "catch22-watermark-blind-attack-profile-selector"
SELECTOR_VERSION = "1.0.0"
BERTSCORE_MODEL = "roberta-large"
MAX_OUTPUT_FAILURE_RATE = 0.01
INPUT_SCHEMA_VERSION = 1
OUTPUT_SCHEMA_VERSION = 1

_TOP_LEVEL_REQUIRED_KEYS = {"schema_version", "attacks"}
_PROVENANCE_KEYS = {
    "protocol_id",
    "source_model",
    "calibration_num_pairs",
    "calibration_split_sha256",
    "calibration_qid_sha256",
}
_TOP_LEVEL_ALLOWED_KEYS = _TOP_LEVEL_REQUIRED_KEYS | _PROVENANCE_KEYS
_ATTACK_KEYS = {"target", "tolerance", "min_bertscore", "candidates"}
_CANDIDATE_REQUIRED_KEYS = {"summary_path", "config_path"}
_CANDIDATE_PROVENANCE_KEYS = {
    "source_path",
    "source_run_path",
    "attacked_path",
    "attacked_run_path",
    "attack_summary_path",
}
_CANDIDATE_ALLOWED_KEYS = _CANDIDATE_REQUIRED_KEYS | _CANDIDATE_PROVENANCE_KEYS
_EDIT_RATE_KEYS = ("dev_mean_edit_rate", "mean_realized_edit_rate")
_BERTSCORE_KEYS = ("dev_mean_bertscore", "dev_mean_bertscore_f1", "mean_bertscore")
_FORBIDDEN_EXACT_TOKENS = {"auc", "auroc", "tpr", "z", "zscore", "zscores"}
_FORBIDDEN_KEY_STEMS = ("detect", "watermark")


class CalibrationError(ValueError):
    """Raised when calibration input is unsafe, ambiguous, or infeasible."""


def _key_tokens(key: str) -> tuple[list[str], str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key)
    tokens = re.findall(r"[a-z0-9]+", expanded.lower())
    return tokens, "".join(tokens)


def _is_forbidden_key(key: str) -> bool:
    tokens, compact = _key_tokens(key)
    if any(token in _FORBIDDEN_EXACT_TOKENS for token in tokens):
        return True
    if compact in _FORBIDDEN_EXACT_TOKENS:
        return True
    return any(stem in compact for stem in _FORBIDDEN_KEY_STEMS)


def _contains_sealed_test(value: str) -> bool:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    normalized = re.sub(r"[^a-z0-9]+", "_", expanded.lower())
    return "sealed_test" in normalized


def _reject_forbidden_content(value: Any, location: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise CalibrationError(f"{location} contains a non-string JSON key.")
            child_location = f"{location}.{key}"
            if _is_forbidden_key(key):
                raise CalibrationError(f"Forbidden watermark-outcome key at {child_location}.")
            _reject_forbidden_content(child, child_location)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_forbidden_content(child, f"{location}[{index}]")
    elif isinstance(value, str) and _contains_sealed_test(value):
        raise CalibrationError(f"Reference to sealed_test data at {location}.")


def _require_object(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CalibrationError(f"{location} must be a JSON object.")
    return value


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], location: str) -> None:
    missing = sorted(expected - set(value))
    unexpected = sorted(set(value) - expected)
    if missing:
        raise CalibrationError(f"{location} is missing required keys: {', '.join(missing)}.")
    if unexpected:
        raise CalibrationError(f"{location} has unsupported keys: {', '.join(unexpected)}.")


def _require_allowed_keys(
    value: Mapping[str, Any],
    *,
    required: set[str],
    allowed: set[str],
    location: str,
) -> None:
    missing = sorted(required - set(value))
    unexpected = sorted(set(value) - allowed)
    if missing:
        raise CalibrationError(f"{location} is missing required keys: {', '.join(missing)}.")
    if unexpected:
        raise CalibrationError(f"{location} has unsupported keys: {', '.join(unexpected)}.")


def _calibration_provenance(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    present = _PROVENANCE_KEYS & set(manifest)
    if not present:
        return None
    if present != _PROVENANCE_KEYS:
        missing = sorted(_PROVENANCE_KEYS - present)
        raise CalibrationError(f"Calibration provenance is incomplete; missing: {', '.join(missing)}.")
    protocol_id = manifest["protocol_id"]
    source_model = manifest["source_model"]
    num_pairs = manifest["calibration_num_pairs"]
    split_hash = manifest["calibration_split_sha256"]
    qid_hash = manifest["calibration_qid_sha256"]
    if not isinstance(protocol_id, str) or not protocol_id.strip():
        raise CalibrationError("input.protocol_id must be a non-empty string.")
    if not isinstance(source_model, str) or not source_model.strip():
        raise CalibrationError("input.source_model must be a non-empty string.")
    if isinstance(num_pairs, bool) or not isinstance(num_pairs, int) or num_pairs <= 0:
        raise CalibrationError("input.calibration_num_pairs must be a positive integer.")
    for label, value in (
        ("calibration_split_sha256", split_hash),
        ("calibration_qid_sha256", qid_hash),
    ):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise CalibrationError(f"input.{label} must be a lowercase SHA-256 digest.")
    return {
        "protocol_id": protocol_id,
        "source_model": source_model,
        "calibration_num_pairs": num_pairs,
        "calibration_split_sha256": split_hash,
        "calibration_qid_sha256": qid_hash,
    }


def _finite_float(value: Any, location: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalibrationError(f"{location} must be numeric.")
    number = float(value)
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise CalibrationError(f"{location} must be finite and in [{minimum}, {maximum}].")
    return number


def _load_json(path: Path, location: str) -> tuple[Any, str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise CalibrationError(f"Unable to read {location}: {path}") from exc
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"{location} is not valid UTF-8 JSON: {path}") from exc
    return value, hashlib.sha256(raw).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_unsealed_path(path: Path, location: str) -> None:
    if _contains_sealed_test(str(path)):
        raise CalibrationError(f"{location} points into sealed_test data: {path}")


def _resolve_input_path(raw_path: Any, base_dir: Path, location: str) -> tuple[Path, str]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise CalibrationError(f"{location} must be a non-empty path string.")
    _assert_unsealed_path(Path(raw_path), location)
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    resolved = candidate.resolve()
    _assert_unsealed_path(resolved, location)
    if not resolved.is_file():
        raise CalibrationError(f"{location} does not name a file: {resolved}")
    return resolved, raw_path


def _extract_metric(summary: Mapping[str, Any], keys: Sequence[str], location: str) -> float:
    present = [key for key in keys if key in summary]
    if not present:
        raise CalibrationError(f"{location} must contain one of: {', '.join(keys)}.")
    values = [
        _finite_float(summary[key], f"{location}.{key}", minimum=0.0, maximum=1.0)
        for key in present
    ]
    if any(value != values[0] for value in values[1:]):
        raise CalibrationError(f"{location} contains ambiguous metric aliases: {', '.join(present)}.")
    return values[0]


def _candidate_parameters(
    config: Mapping[str, Any],
    *,
    attack_name: str,
    location: str,
) -> tuple[dict[str, Any], bool]:
    """Return runnable parameters and whether the config is attack-bound."""

    if "parameters" not in config and "attack_name" not in config:
        return dict(config), False
    expected = {"attack_name", "profile_version", "parameters"}
    _require_exact_keys(config, expected, location)
    if config["attack_name"] != attack_name:
        raise CalibrationError(
            f"{location} declares attack {config['attack_name']!r}; expected {attack_name!r}."
        )
    if config["profile_version"] != "candidate_config_v1":
        raise CalibrationError(f"{location} has an unsupported candidate profile_version.")
    parameters = _require_object(config["parameters"], f"{location}.parameters")
    return dict(parameters), True


def _candidate_record(
    candidate_spec: Mapping[str, Any],
    *,
    attack_name: str,
    candidate_index: int,
    base_dir: Path,
    target: float,
    tolerance: float,
    min_bertscore: float,
    provenance: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    location = f"input.attacks.{attack_name}.candidates[{candidate_index}]"
    _require_allowed_keys(
        candidate_spec,
        required=(
            _CANDIDATE_ALLOWED_KEYS if provenance is not None else _CANDIDATE_REQUIRED_KEYS
        ),
        allowed=_CANDIDATE_ALLOWED_KEYS,
        location=location,
    )

    summary_path, summary_path_input = _resolve_input_path(
        candidate_spec["summary_path"], base_dir, f"{location}.summary_path"
    )
    config_path, config_path_input = _resolve_input_path(
        candidate_spec["config_path"], base_dir, f"{location}.config_path"
    )

    summary_value, summary_hash = _load_json(summary_path, f"{location}.summary_path")
    config_value, config_hash = _load_json(config_path, f"{location}.config_path")
    summary = _require_object(summary_value, f"candidate summary {summary_path}")
    config = _require_object(config_value, f"candidate config {config_path}")
    _reject_forbidden_content(summary, f"candidate summary {summary_path}")
    _reject_forbidden_content(config, f"candidate config {config_path}")
    parameters, attack_bound = _candidate_parameters(
        config,
        attack_name=attack_name,
        location=f"candidate config {config_path}",
    )
    input_artifact_record: dict[str, Any] = {}
    integrity_source: Mapping[str, Any] = summary
    if provenance is not None:
        source_path, source_path_input = _resolve_input_path(
            candidate_spec["source_path"], base_dir, f"{location}.source_path"
        )
        source_run_path, source_run_path_input = _resolve_input_path(
            candidate_spec["source_run_path"], base_dir, f"{location}.source_run_path"
        )
        attacked_path, attacked_path_input = _resolve_input_path(
            candidate_spec["attacked_path"], base_dir, f"{location}.attacked_path"
        )
        attacked_run_path, attacked_run_path_input = _resolve_input_path(
            candidate_spec["attacked_run_path"], base_dir, f"{location}.attacked_run_path"
        )
        attack_summary_path, attack_summary_path_input = _resolve_input_path(
            candidate_spec["attack_summary_path"], base_dir, f"{location}.attack_summary_path"
        )
        input_hashes = summary.get("input_sha256")
        expected_input_hashes = {
            "source": file_sha256(source_path),
            "source_run": file_sha256(source_run_path),
            "attacked": file_sha256(attacked_path),
            "attacked_run": file_sha256(attacked_run_path),
            "attack_summary": file_sha256(attack_summary_path),
        }
        if input_hashes != expected_input_hashes:
            raise CalibrationError(
                f"Candidate summary input hashes do not match its registered artifacts: {summary_path}"
            )
        attack_summary_value, _attack_summary_hash = _load_json(
            attack_summary_path,
            f"{location}.attack_summary_path",
        )
        integrity_source = _require_object(
            attack_summary_value,
            f"candidate attack summary {attack_summary_path}",
        )
        for integrity_key in ("malformed_output_rate", "blank_output_rate"):
            if integrity_key not in integrity_source:
                raise CalibrationError(
                    f"Candidate attack summary lacks {integrity_key}: {attack_summary_path}"
                )
        input_artifact_record = {
            "source_path": source_path_input,
            "source_sha256": expected_input_hashes["source"],
            "source_run_path": source_run_path_input,
            "source_run_sha256": expected_input_hashes["source_run"],
            "attacked_path": attacked_path_input,
            "attacked_sha256": expected_input_hashes["attacked"],
            "attacked_run_path": attacked_run_path_input,
            "attacked_run_sha256": expected_input_hashes["attacked_run"],
            "attack_summary_path": attack_summary_path_input,
            "attack_summary_sha256": expected_input_hashes["attack_summary"],
        }

    if summary.get("split") not in {"dev", "attack_calibration_train"}:
        raise CalibrationError(
            f"Candidate summary must declare split='dev' or 'attack_calibration_train': {summary_path}"
        )
    if attack_bound or "attack_name" in summary or "attack_profile_sha256" in summary:
        if summary.get("attack_name") != attack_name:
            raise CalibrationError(
                f"Candidate summary attack_name does not match {attack_name!r}: {summary_path}"
            )
        if summary.get("attack_profile_sha256") != config_hash:
            raise CalibrationError(
                f"Candidate summary profile hash does not match the config for {attack_name!r}: "
                f"{summary_path}"
            )
    if provenance is not None:
        expected_summary_values = {
            "protocol_id": provenance["protocol_id"],
            "source_model": provenance["source_model"],
            "num_pairs": provenance["calibration_num_pairs"],
            "calibration_split_sha256": provenance["calibration_split_sha256"],
            "qid_sha256": provenance["calibration_qid_sha256"],
        }
        for key, expected in expected_summary_values.items():
            if summary.get(key) != expected:
                raise CalibrationError(
                    f"Candidate summary provenance {key} does not match the registered "
                    f"calibration split for {attack_name!r}: {summary_path}"
                )
        bertscore_provenance = summary.get("bertscore_model_provenance")
        if (
            summary.get("bertscore_model") != BERTSCORE_MODEL
            or not isinstance(bertscore_provenance, dict)
            or bertscore_provenance.get("requested_identifier") != BERTSCORE_MODEL
            or not re.fullmatch(
                r"[0-9a-f]{40}", str(bertscore_provenance.get("resolved_commit") or "")
            )
        ):
            raise CalibrationError(
                f"Candidate summary lacks immutable {BERTSCORE_MODEL} provenance: {summary_path}"
            )
        exact_stack_sha256 = summary.get("exact_stack_sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", str(exact_stack_sha256 or "")):
            raise CalibrationError(
                f"Candidate summary lacks an immutable exact-stack hash: {summary_path}"
            )

    edit_rate = _extract_metric(summary, _EDIT_RATE_KEYS, f"candidate summary {summary_path}")
    bertscore = _extract_metric(summary, _BERTSCORE_KEYS, f"candidate summary {summary_path}")
    malformed_rate = _finite_float(
        integrity_source.get("malformed_output_rate", 0.0),
        f"candidate integrity {attack_name}.malformed_output_rate",
        minimum=0.0,
        maximum=1.0,
    )
    blank_rate = _finite_float(
        integrity_source.get("blank_output_rate", 0.0),
        f"candidate integrity {attack_name}.blank_output_rate",
        minimum=0.0,
        maximum=1.0,
    )
    error = abs(edit_rate - target)
    passes_bertscore = bertscore >= min_bertscore
    within_tolerance = error <= tolerance or math.isclose(error, tolerance, rel_tol=0.0, abs_tol=1e-12)
    passes_output_integrity = (
        malformed_rate <= MAX_OUTPUT_FAILURE_RATE
        and blank_rate <= MAX_OUTPUT_FAILURE_RATE
    )

    record = {
        "summary_path": summary_path_input,
        "summary_sha256": summary_hash,
        "config_path": config_path_input,
        "config_sha256": config_hash,
        **input_artifact_record,
        "dev_mean_edit_rate": edit_rate,
        "dev_mean_bertscore": bertscore,
        "absolute_edit_rate_error": error,
        "passes_bertscore_floor": passes_bertscore,
        "within_edit_rate_tolerance": within_tolerance,
        "malformed_output_rate": malformed_rate,
        "blank_output_rate": blank_rate,
        "passes_output_integrity": passes_output_integrity,
        "eligible": passes_bertscore and within_tolerance and passes_output_integrity,
    }
    if provenance is not None:
        record["bertscore_model_provenance"] = dict(summary["bertscore_model_provenance"])
        record["exact_stack_sha256"] = str(summary["exact_stack_sha256"])
    ranking = {
        "sort_key": (error, config_hash, summary_hash, config_path_input, summary_path_input),
        "config": parameters,
    }
    return record, ranking


def build_attack_profile(input_path: str | Path) -> dict[str, Any]:
    """Validate an input manifest and return a deterministic frozen profile."""

    manifest_path = Path(input_path).expanduser().resolve()
    _assert_unsealed_path(manifest_path, "input manifest")
    manifest_value, manifest_hash = _load_json(manifest_path, "input manifest")
    manifest = _require_object(manifest_value, "input")
    _reject_forbidden_content(manifest, "input")
    _require_allowed_keys(
        manifest,
        required=_TOP_LEVEL_REQUIRED_KEYS,
        allowed=_TOP_LEVEL_ALLOWED_KEYS,
        location="input",
    )
    provenance = _calibration_provenance(manifest)

    if manifest["schema_version"] != INPUT_SCHEMA_VERSION:
        raise CalibrationError(
            f"Unsupported input schema_version={manifest['schema_version']!r}; expected {INPUT_SCHEMA_VERSION}."
        )
    attacks = _require_object(manifest["attacks"], "input.attacks")
    if not attacks:
        raise CalibrationError("input.attacks must not be empty.")

    selected_attacks: dict[str, Any] = {}
    for attack_name in sorted(attacks):
        if not isinstance(attack_name, str) or not attack_name.strip():
            raise CalibrationError("Attack names must be non-empty strings.")
        attack_location = f"input.attacks.{attack_name}"
        attack_spec = _require_object(attacks[attack_name], attack_location)
        _require_exact_keys(attack_spec, _ATTACK_KEYS, attack_location)
        target = _finite_float(attack_spec["target"], f"{attack_location}.target", minimum=0.0, maximum=1.0)
        tolerance = _finite_float(
            attack_spec["tolerance"], f"{attack_location}.tolerance", minimum=0.0, maximum=1.0
        )
        min_bertscore = _finite_float(
            attack_spec["min_bertscore"], f"{attack_location}.min_bertscore", minimum=0.0, maximum=1.0
        )
        candidates = attack_spec["candidates"]
        if not isinstance(candidates, list) or not candidates:
            raise CalibrationError(f"{attack_location}.candidates must be a non-empty list.")

        audit_records: list[dict[str, Any]] = []
        eligible: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for index, raw_candidate in enumerate(candidates):
            candidate = _require_object(raw_candidate, f"{attack_location}.candidates[{index}]")
            record, ranking = _candidate_record(
                candidate,
                attack_name=attack_name,
                candidate_index=index,
                base_dir=manifest_path.parent,
                target=target,
                tolerance=tolerance,
                min_bertscore=min_bertscore,
                provenance=provenance,
            )
            audit_records.append(record)
            if record["eligible"]:
                eligible.append((record, ranking))

        if not eligible:
            best_error = min(record["absolute_edit_rate_error"] for record in audit_records)
            best_bertscore = max(record["dev_mean_bertscore"] for record in audit_records)
            raise CalibrationError(
                f"No eligible candidate for {attack_name!r}: target={target}, tolerance={tolerance}, "
                f"min_bertscore={min_bertscore}, best_error={best_error}, best_bertscore={best_bertscore}."
            )

        selected_record, selected_ranking = min(eligible, key=lambda item: item[1]["sort_key"])
        selected_attacks[attack_name] = {
            "target": target,
            "tolerance": tolerance,
            "min_bertscore": min_bertscore,
            "selection_rule": "minimum_absolute_dev_edit_rate_error_subject_to_bertscore_floor_and_tolerance",
            "tie_break_rule": "config_sha256_then_summary_sha256_then_input_paths",
            "selected_candidate": {**selected_record, "config": selected_ranking["config"]},
            "candidate_audit": audit_records,
        }

    runnable_profiles = {}
    for attack_name, selection in selected_attacks.items():
        parameters = dict(selection["selected_candidate"]["config"])
        # Candidate configs historically used edit_rate_tolerance as the
        # token-hunk controller tolerance. Keep that calibrated behavior
        # explicit when the selected profile replaces edit_rate_tolerance with
        # the independent selector/lock gate tolerance.
        if (
            "edit_rate_tolerance" in parameters
            and "controller_edit_rate_tolerance" not in parameters
        ):
            parameters["controller_edit_rate_tolerance"] = parameters[
                "edit_rate_tolerance"
            ]
        if (
            "target_edit_rate" in parameters
            and "controller_target_edit_rate" not in parameters
        ):
            parameters["controller_target_edit_rate"] = parameters[
                "target_edit_rate"
            ]
        parameters["target_edit_rate"] = selection["target"]
        parameters["edit_rate_tolerance"] = selection["tolerance"]
        runnable_profiles[attack_name] = {
            "attack_name": attack_name,
            "profile_version": f"development-selected-{SELECTOR_VERSION}",
            "parameters": parameters,
        }
    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "status": "development_selected",
        "selector": {"name": SELECTOR_NAME, "version": SELECTOR_VERSION},
        "input_manifest": {
            "path": os.fspath(input_path),
            "sha256": manifest_hash,
            "schema_version": INPUT_SCHEMA_VERSION,
        },
        "calibration_provenance": provenance,
        "attacks": selected_attacks,
        "profiles": runnable_profiles,
    }


def write_attack_profile(profile: Mapping[str, Any], output_path: str | Path) -> None:
    """Atomically write a selected profile, refusing sealed-test destinations."""

    destination = Path(output_path).expanduser().resolve()
    _assert_unsealed_path(destination, "output path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(profile, indent=2, sort_keys=True) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
            temporary_path = Path(handle.name)
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def build_frozen_attack_profile(
    selected_profile_path: str | Path,
    *,
    protocol_id: str,
    source_model: str,
) -> dict[str, Any]:
    """Verify selected artifacts and create the runnable frozen-profile bundle.

    Selection and freezing are intentionally distinct states.  The selected
    bundle records the development decision, while this function re-hashes the
    selector manifest, candidate summaries, and candidate configs before
    marking the runnable bundle frozen for held-out use.
    """

    selected_path = Path(selected_profile_path).expanduser().resolve()
    selected_value, selected_hash = _load_json(selected_path, "selected attack profile")
    selected = _require_object(selected_value, "selected attack profile")
    _reject_forbidden_content(selected, "selected attack profile")
    if selected.get("status") != "development_selected":
        raise CalibrationError("Selected attack profile must have status='development_selected'.")
    if not isinstance(protocol_id, str) or not protocol_id.strip():
        raise CalibrationError("protocol_id must be a non-empty string.")
    if not isinstance(source_model, str) or not source_model.strip():
        raise CalibrationError("source_model must be a non-empty string.")
    selected_provenance = selected.get("calibration_provenance")
    strict_provenance = selected_provenance is not None
    if strict_provenance:
        provenance = _calibration_provenance(
            _require_object(selected_provenance, "selected.calibration_provenance")
        )
        if provenance is None:
            raise CalibrationError("Selected calibration provenance is missing.")
        if provenance["protocol_id"] != protocol_id:
            raise CalibrationError("Selected calibration protocol_id does not match the frozen protocol.")
        if provenance["source_model"] != source_model:
            raise CalibrationError("Selected calibration source_model does not match the frozen model.")

    input_manifest = _require_object(selected.get("input_manifest"), "selected.input_manifest")
    manifest_path_raw = input_manifest.get("path")
    if not isinstance(manifest_path_raw, str) or not manifest_path_raw.strip():
        raise CalibrationError("selected.input_manifest.path must be a non-empty path string.")
    manifest_path = Path(manifest_path_raw).expanduser()
    if not manifest_path.is_absolute():
        manifest_path = selected_path.parent / manifest_path
    manifest_path = manifest_path.resolve()
    _assert_unsealed_path(manifest_path, "selected input manifest")
    if not manifest_path.is_file():
        raise CalibrationError(f"Selected input manifest does not exist: {manifest_path}")
    if file_sha256(manifest_path) != input_manifest.get("sha256"):
        raise CalibrationError("Selected input manifest SHA-256 no longer matches.")

    attacks = _require_object(selected.get("attacks"), "selected.attacks")
    profiles = _require_object(selected.get("profiles"), "selected.profiles")
    if not attacks or set(attacks) != set(profiles):
        raise CalibrationError("Selected attacks and runnable profiles must name the same attacks.")

    verified_profiles: dict[str, Any] = {}
    verification: dict[str, Any] = {}
    for attack_name in sorted(attacks):
        selection = _require_object(attacks[attack_name], f"selected.attacks.{attack_name}")
        candidate = _require_object(
            selection.get("selected_candidate"),
            f"selected.attacks.{attack_name}.selected_candidate",
        )
        if not candidate.get("eligible"):
            raise CalibrationError(f"Selected candidate for {attack_name!r} is not eligible.")

        config_path, _ = _resolve_input_path(
            candidate.get("config_path"),
            manifest_path.parent,
            f"selected.attacks.{attack_name}.selected_candidate.config_path",
        )
        summary_path, _ = _resolve_input_path(
            candidate.get("summary_path"),
            manifest_path.parent,
            f"selected.attacks.{attack_name}.selected_candidate.summary_path",
        )
        config_value, config_hash = _load_json(config_path, f"selected config for {attack_name}")
        summary_value, summary_hash = _load_json(summary_path, f"selected summary for {attack_name}")
        _reject_forbidden_content(config_value, f"selected config for {attack_name}")
        _reject_forbidden_content(summary_value, f"selected summary for {attack_name}")
        if config_hash != candidate.get("config_sha256"):
            raise CalibrationError(f"Selected config SHA-256 changed for {attack_name!r}.")
        if summary_hash != candidate.get("summary_sha256"):
            raise CalibrationError(f"Selected summary SHA-256 changed for {attack_name!r}.")
        verified_input_artifacts: dict[str, Any] = {}
        verified_model_provenance: dict[str, Any] = {}
        if strict_provenance:
            for label, path_key, hash_key in (
                ("source", "source_path", "source_sha256"),
                ("source_run", "source_run_path", "source_run_sha256"),
                ("attacked", "attacked_path", "attacked_sha256"),
                ("attacked_run", "attacked_run_path", "attacked_run_sha256"),
                ("attack_summary", "attack_summary_path", "attack_summary_sha256"),
            ):
                artifact_path, artifact_path_input = _resolve_input_path(
                    candidate.get(path_key),
                    manifest_path.parent,
                    f"selected.attacks.{attack_name}.selected_candidate.{path_key}",
                )
                artifact_hash = file_sha256(artifact_path)
                if artifact_hash != candidate.get(hash_key):
                    raise CalibrationError(
                        f"Selected {label} artifact SHA-256 changed for {attack_name!r}."
                    )
                verified_input_artifacts[label] = {
                    "path": artifact_path_input,
                    "sha256": artifact_hash,
                }
                if label == "attack_summary":
                    attack_summary = _require_object(
                        json.loads(artifact_path.read_text(encoding="utf-8")),
                        f"selected attack summary for {attack_name}",
                    )
                    config_section = _require_object(
                        attack_summary.get("config"),
                        f"selected attack summary config for {attack_name}",
                    )
                    if config_section.get("strict_hf_model_revisions") is not True:
                        raise CalibrationError(
                            f"Selected attack summary did not require immutable model revisions for {attack_name!r}."
                        )
                    model_provenance = _require_object(
                        config_section.get("model_provenance"),
                        f"selected attack model provenance for {attack_name}",
                    )
                    for role, details_value in model_provenance.items():
                        details = _require_object(
                            details_value,
                            f"selected attack model provenance {attack_name}/{role}",
                        )
                        commit = str(details.get("resolved_commit") or "")
                        if not re.fullmatch(r"[0-9a-f]{40}", commit):
                            raise CalibrationError(
                                f"Selected attack model revision is not immutable for {attack_name!r}/{role}."
                            )
                        verified_model_provenance[role] = {
                            "requested_identifier": details.get("requested_identifier"),
                            "resolved_commit": commit,
                        }
                    if (
                        verified_model_provenance.get("source_model", {}).get(
                            "requested_identifier"
                        )
                        != source_model
                    ):
                        raise CalibrationError(
                            f"Selected attack source-model provenance is wrong for {attack_name!r}."
                        )
                if label in {"source_run", "attacked_run"}:
                    run_identity = _require_object(
                        json.loads(artifact_path.read_text(encoding="utf-8")),
                        f"selected {label} identity for {attack_name}",
                    )
                    run_fingerprint = run_identity.get("run_fingerprint")
                    payload = {
                        key: value
                        for key, value in run_identity.items()
                        if key != "run_fingerprint"
                    }
                    canonical = hashlib.sha256(
                        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
                            "utf-8"
                        )
                    ).hexdigest()
                    if run_fingerprint != canonical:
                        raise CalibrationError(
                            f"Selected {label} fingerprint is invalid for {attack_name!r}."
                        )
                    if run_identity.get("strict_hf_model_revisions") is not True:
                        raise CalibrationError(
                            f"Selected {label} did not require immutable model revisions for {attack_name!r}."
                        )
            summary_object = _require_object(
                summary_value,
                f"selected quality summary for {attack_name}",
            )
            expected_quality_inputs = {
                label: spec["sha256"] for label, spec in verified_input_artifacts.items()
            }
            if summary_object.get("input_sha256") != expected_quality_inputs:
                raise CalibrationError(
                    f"Selected quality-summary input hashes changed for {attack_name!r}."
                )
            if summary_object.get("bertscore_model_provenance") != candidate.get(
                "bertscore_model_provenance"
            ):
                raise CalibrationError(
                    f"Selected BERTScore model provenance changed for {attack_name!r}."
                )
            if summary_object.get("exact_stack_sha256") != candidate.get(
                "exact_stack_sha256"
            ):
                raise CalibrationError(
                    f"Selected exact-stack provenance changed for {attack_name!r}."
                )
        config_object = _require_object(config_value, f"selected config for {attack_name}")
        config_parameters, _ = _candidate_parameters(
            config_object,
            attack_name=attack_name,
            location=f"selected config for {attack_name}",
        )
        if config_parameters != candidate.get("config"):
            raise CalibrationError(f"Selected config contents changed for {attack_name!r}.")

        profile = _require_object(profiles[attack_name], f"selected.profiles.{attack_name}")
        parameters = _require_object(
            profile.get("parameters"), f"selected.profiles.{attack_name}.parameters"
        )
        expected_parameters = {
            **config_parameters,
            "target_edit_rate": selection.get("target"),
            "edit_rate_tolerance": selection.get("tolerance"),
        }
        if parameters != expected_parameters:
            raise CalibrationError(f"Runnable parameters do not match selected config for {attack_name!r}.")
        verified_profiles[attack_name] = {
            **profile,
            "profile_version": f"frozen-{SELECTOR_VERSION}",
            "calibration_summary_sha256": summary_hash,
            "calibration_config_sha256": config_hash,
        }
        verification[attack_name] = {
            "summary_path": candidate.get("summary_path"),
            "summary_sha256": summary_hash,
            "config_path": candidate.get("config_path"),
            "config_sha256": config_hash,
            "dev_mean_edit_rate": candidate.get("dev_mean_edit_rate"),
            "dev_mean_bertscore": candidate.get("dev_mean_bertscore"),
            "absolute_edit_rate_error": candidate.get("absolute_edit_rate_error"),
            "input_artifacts": verified_input_artifacts or None,
            "model_provenance": verified_model_provenance or None,
            "bertscore_model_provenance": candidate.get("bertscore_model_provenance"),
            "exact_stack_sha256": candidate.get("exact_stack_sha256"),
        }

    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "status": "frozen",
        "protocol_id": protocol_id,
        "source_model": source_model,
        "selector": selected.get("selector"),
        "selected_profile": {"path": os.fspath(selected_profile_path), "sha256": selected_hash},
        "input_manifest": {
            "path": os.fspath(manifest_path),
            "sha256": input_manifest.get("sha256"),
        },
        "verification": verification,
        "profiles": verified_profiles,
    }


def write_immutable_frozen_profile(profile: Mapping[str, Any], output_path: str | Path) -> None:
    """Write a frozen profile once, or verify an identical existing file."""

    destination = Path(output_path).expanduser().resolve()
    _assert_unsealed_path(destination, "frozen output path")
    serialized = json.dumps(profile, indent=2, sort_keys=True) + "\n"
    if destination.exists():
        if destination.read_text(encoding="utf-8") != serialized:
            raise CalibrationError(
                "Frozen attack profile already exists with different contents; use a new protocol version."
            )
        return
    write_attack_profile(profile, destination)


def select_attack_profiles(input_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Build and write a profile; return the in-memory representation."""

    profile = build_attack_profile(input_path)
    write_attack_profile(profile, output_path)
    return profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Watermark-blind attack calibration manifest JSON.")
    parser.add_argument("--output", required=True, help="Destination for the development-selected profile JSON.")
    parser.add_argument("--frozen-output", default=None, help="Optional immutable runnable profile destination.")
    parser.add_argument("--protocol-id", default=None, help="Required with --frozen-output.")
    parser.add_argument("--source-model", default=None, help="Required with --frozen-output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        profile = select_attack_profiles(args.input, args.output)
        frozen = None
        if args.frozen_output:
            if not args.protocol_id or not args.source_model:
                raise CalibrationError(
                    "--frozen-output requires both --protocol-id and --source-model."
                )
            frozen = build_frozen_attack_profile(
                args.output,
                protocol_id=args.protocol_id,
                source_model=args.source_model,
            )
            write_immutable_frozen_profile(frozen, args.frozen_output)
    except CalibrationError as exc:
        raise SystemExit(f"Calibration rejected: {exc}") from exc
    result = {"selected_profile": profile}
    if frozen is not None:
        result["frozen_profile"] = frozen
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
