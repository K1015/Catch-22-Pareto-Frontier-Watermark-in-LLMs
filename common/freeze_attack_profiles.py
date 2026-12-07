#!/usr/bin/env python3
"""Validate an untouched lock split and freeze detector-blind attack profiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.calibrate_attack_profiles import CalibrationError, write_attack_profile


LOCK_SCHEMA_VERSION = 1
FROZEN_PROFILE_SCHEMA_VERSION = 1


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(base: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise CalibrationError(f"{label} must be a non-empty path string.")
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    path = candidate.resolve()
    if "sealed_test" in str(path).lower():
        raise CalibrationError(f"{label} must not point into the sealed test split.")
    if not path.is_file():
        raise CalibrationError(f"{label} does not name a file: {path}")
    return path


def _load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CalibrationError(f"Expected a JSON object: {path}")
    return value


def _finite_rate(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalibrationError(f"{label} must be numeric.")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise CalibrationError(f"{label} must be finite and in [0, 1].")
    return number


def _lock_qid_digest(lock_rows: list[dict]) -> tuple[int, str]:
    q_ids: list[str] = []
    for index, row in enumerate(lock_rows):
        q_id = str(row.get("source_q_id") or row.get("q_id") or "")
        if not q_id:
            raise CalibrationError(f"Lock split row {index} has no source_q_id/q_id.")
        q_ids.append(q_id)
    if len(q_ids) != len(set(q_ids)):
        raise CalibrationError("Lock split contains duplicate source_q_id/q_id values.")
    digest = hashlib.sha256(("\n".join(sorted(q_ids)) + "\n").encode("utf-8")).hexdigest()
    return len(q_ids), digest


def build_frozen_profile(lock_manifest_path: str | Path) -> dict:
    manifest_path = Path(lock_manifest_path).expanduser().resolve()
    manifest = _load(manifest_path)
    required = {
        "schema_version",
        "protocol_id",
        "source_model",
        "selected_profile_path",
        "lock_split_path",
        "lock_split_sha256",
        "attacks",
    }
    if set(manifest) != required:
        raise CalibrationError(
            f"Lock manifest keys must be exactly {sorted(required)}; found {sorted(manifest)}."
        )
    if manifest["schema_version"] != LOCK_SCHEMA_VERSION:
        raise CalibrationError("Unsupported attack-profile lock schema version.")

    base = manifest_path.parent
    selected_path = _resolve(base, manifest["selected_profile_path"], "selected_profile_path")
    lock_split_path = _resolve(base, manifest["lock_split_path"], "lock_split_path")
    selected_sha = file_sha256(selected_path)
    selected = _load(selected_path)
    if selected.get("status") != "development_selected":
        raise CalibrationError("Selected profile must have status='development_selected'.")
    if not isinstance(selected.get("profiles"), dict):
        raise CalibrationError("Selected profile is missing runnable profiles.")
    if file_sha256(lock_split_path) != manifest["lock_split_sha256"]:
        raise CalibrationError("Attack lock split SHA-256 does not match the manifest.")
    lock_rows = [
        json.loads(line)
        for line in lock_split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lock_pair_count, lock_qid_sha256 = _lock_qid_digest(lock_rows)

    attack_specs = manifest["attacks"]
    if not isinstance(attack_specs, dict) or set(attack_specs) != set(selected["profiles"]):
        raise CalibrationError("Lock evidence and selected profiles must name exactly the same attacks.")

    frozen_profiles: dict[str, dict] = {}
    lock_audit: dict[str, dict] = {}
    for attack_name in sorted(attack_specs):
        spec = attack_specs[attack_name]
        if not isinstance(spec, dict) or set(spec) != {"summary_path", "min_bertscore"}:
            raise CalibrationError(
                f"Lock spec for {attack_name} must contain summary_path and min_bertscore only."
            )
        summary_path = _resolve(base, spec["summary_path"], f"{attack_name}.summary_path")
        summary = _load(summary_path)
        if summary.get("split") != "attack_calibration_lock":
            raise CalibrationError(f"{attack_name} lock summary has the wrong split.")
        if int(summary.get("num_pairs", -1)) != lock_pair_count:
            raise CalibrationError(
                f"{attack_name} lock summary has {summary.get('num_pairs')!r} pairs; "
                f"expected {lock_pair_count}."
            )
        if summary.get("qid_sha256") != lock_qid_sha256:
            raise CalibrationError(
                f"{attack_name} lock summary IDs do not match the declared lock split."
            )
        if summary.get("calibration_split_sha256") != manifest["lock_split_sha256"]:
            raise CalibrationError(
                f"{attack_name} lock summary is not bound to the declared lock split hash."
            )
        if summary.get("protocol_id") != manifest["protocol_id"]:
            raise CalibrationError(
                f"{attack_name} lock summary protocol ID does not match the lock manifest."
            )
        if summary.get("source_model") != manifest["source_model"]:
            raise CalibrationError(
                f"{attack_name} lock summary source model does not match the lock manifest."
            )
        if summary.get("attack_name") != attack_name:
            raise CalibrationError(f"{attack_name} lock summary has the wrong attack name.")
        config = summary.get("config")
        if not isinstance(config, dict) or config.get("attack_profile_sha256") != selected_sha:
            raise CalibrationError(f"{attack_name} lock summary was not produced by the selected profile.")
        if summary.get("attack_profile_sha256") != selected_sha:
            raise CalibrationError(f"{attack_name} lock summary profile hash is inconsistent.")

        selected_profile = selected["profiles"][attack_name]
        parameters = dict(selected_profile.get("parameters", {}))
        target = _finite_rate(parameters.get("target_edit_rate"), f"{attack_name}.target_edit_rate")
        tolerance = _finite_rate(parameters.get("edit_rate_tolerance"), f"{attack_name}.edit_rate_tolerance")
        mean_rate = _finite_rate(summary.get("mean_realized_edit_rate"), f"{attack_name}.mean_realized_edit_rate")
        ci95 = _finite_rate(summary.get("edit_rate_ci95"), f"{attack_name}.edit_rate_ci95")
        bertscore = _finite_rate(
            summary.get("lock_mean_bertscore", summary.get("mean_bertscore")),
            f"{attack_name}.lock_mean_bertscore",
        )
        min_bertscore = _finite_rate(spec["min_bertscore"], f"{attack_name}.min_bertscore")
        error = abs(mean_rate - target)
        target_in_ci = mean_rate - ci95 - 1e-12 <= target <= mean_rate + ci95 + 1e-12
        malformed_rate = _finite_rate(
            summary.get("malformed_output_rate", 0.0), f"{attack_name}.malformed_output_rate"
        )
        blank_rate = _finite_rate(
            summary.get("blank_output_rate", 0.0), f"{attack_name}.blank_output_rate"
        )
        if error > tolerance + 1e-12:
            raise CalibrationError(f"{attack_name} misses its lock edit-rate tolerance by {error:.6f}.")
        if not target_in_ci:
            raise CalibrationError(f"{attack_name} target is outside its lock-split 95% interval.")
        if bertscore < min_bertscore:
            raise CalibrationError(f"{attack_name} misses its lock BERTScore floor.")
        if malformed_rate > 0.01 or blank_rate > 0.01:
            raise CalibrationError(f"{attack_name} exceeds the 1% malformed/blank-output gate.")

        frozen_profiles[attack_name] = {
            **selected_profile,
            "profile_version": "frozen-lock-v1",
            "lock_evidence_sha256": file_sha256(summary_path),
        }
        lock_audit[attack_name] = {
            "summary_path": str(spec["summary_path"]),
            "summary_sha256": file_sha256(summary_path),
            "mean_realized_edit_rate": mean_rate,
            "edit_rate_ci95": ci95,
            "target_edit_rate": target,
            "absolute_target_error": error,
            "target_in_ci95": target_in_ci,
            "lock_mean_bertscore": bertscore,
            "min_bertscore": min_bertscore,
            "malformed_output_rate": malformed_rate,
            "blank_output_rate": blank_rate,
        }

    return {
        "schema_version": FROZEN_PROFILE_SCHEMA_VERSION,
        "status": "frozen",
        "protocol_id": str(manifest["protocol_id"]),
        "source_model": str(manifest["source_model"]),
        "selected_profile": {"path": str(manifest["selected_profile_path"]), "sha256": selected_sha},
        "lock_split": {
            "path": str(manifest["lock_split_path"]),
            "sha256": str(manifest["lock_split_sha256"]),
            "num_pairs": lock_pair_count,
            "qid_sha256": lock_qid_sha256,
        },
        "lock_audit": lock_audit,
        "profiles": frozen_profiles,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        profile = build_frozen_profile(args.lock_manifest)
        write_attack_profile(profile, args.output)
    except CalibrationError as exc:
        raise SystemExit(f"Attack-profile freeze rejected: {exc}") from exc
    print(json.dumps(profile, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
