#!/usr/bin/env python3
"""Materialize attack candidate configs and a selector manifest from one frozen grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def safe_id(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", value):
        raise ValueError(f"Unsafe candidate identifier: {value!r}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--calibration-file", default=None)
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--source-model", default=None)
    parser.add_argument("--protocol-id", default=None)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    args = parse_args()
    grid_path = Path(args.grid).resolve()
    output_root = Path(args.output_root).resolve()
    if "sealed_test" in str(output_root).lower().replace("-", "_"):
        raise ValueError("Candidate artifacts cannot be materialized under sealed_test.")
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    if grid.get("schema_version") != 1:
        raise ValueError("Unsupported attack candidate grid schema.")

    selector = {"schema_version": 1, "attacks": {}}
    provenance_values = (args.calibration_file, args.source_file, args.source_model, args.protocol_id)
    if any(provenance_values) and not all(provenance_values):
        raise ValueError(
            "--calibration-file, --source-file, --source-model, and --protocol-id must be provided together."
        )
    if args.calibration_file:
        calibration_path = Path(args.calibration_file).resolve()
        rows = [
            json.loads(line)
            for line in calibration_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        q_ids = sorted(str(row.get("source_q_id") or row.get("q_id") or "") for row in rows)
        if any(not q_id for q_id in q_ids) or len(q_ids) != len(set(q_ids)):
            raise ValueError("Calibration split has missing or duplicate q_ids.")
        selector.update(
            {
                "protocol_id": args.protocol_id,
                "source_model": args.source_model,
                "calibration_num_pairs": len(q_ids),
                "calibration_split_sha256": file_sha256(calibration_path),
                "calibration_qid_sha256": hashlib.sha256(
                    ("\n".join(q_ids) + "\n").encode("utf-8")
                ).hexdigest(),
            }
        )
    index: list[dict] = []
    for attack_name in sorted(grid["attacks"]):
        safe_id(attack_name)
        spec = grid["attacks"][attack_name]
        selector_candidates = []
        seen: set[str] = set()
        for candidate in spec["candidates"]:
            candidate_id = safe_id(str(candidate["id"]))
            if candidate_id in seen:
                raise ValueError(f"Duplicate candidate id {attack_name}/{candidate_id}.")
            seen.add(candidate_id)
            parameters = candidate["parameters"]
            if not isinstance(parameters, dict):
                raise ValueError(f"Parameters for {attack_name}/{candidate_id} must be an object.")
            config_path = output_root / "candidate_configs" / attack_name / f"{candidate_id}.json"
            summary_path = output_root / "candidate_summaries" / attack_name / f"{candidate_id}.json"
            attack_output = output_root / "candidate_outputs" / attack_name / f"{candidate_id}.jsonl"
            attack_summary = output_root / "candidate_attack_summaries" / attack_name / f"{candidate_id}.json"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(
                json.dumps(
                    {
                        "attack_name": attack_name,
                        "profile_version": "candidate_config_v1",
                        "parameters": parameters,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            selector_candidate = {
                "summary_path": str(summary_path.relative_to(output_root)),
                "config_path": str(config_path.relative_to(output_root)),
            }
            if args.source_file:
                selector_candidate.update(
                    {
                        "source_path": str(Path(args.source_file).resolve()),
                        "source_run_path": str(Path(str(Path(args.source_file).resolve()) + ".run.json")),
                        "attacked_path": str(attack_output.relative_to(output_root)),
                        "attacked_run_path": str(
                            Path(str(attack_output.relative_to(output_root)) + ".run.json")
                        ),
                        "attack_summary_path": str(attack_summary.relative_to(output_root)),
                    }
                )
            selector_candidates.append(selector_candidate)
            index.append(
                {
                    "attack_name": attack_name,
                    "candidate_id": candidate_id,
                    "target": float(spec["target"]),
                    "config_path": str(config_path.relative_to(output_root)),
                    "output_file": str(attack_output.relative_to(output_root)),
                    "attack_summary_file": str(attack_summary.relative_to(output_root)),
                    "quality_summary_file": str(summary_path.relative_to(output_root)),
                }
            )
        selector["attacks"][attack_name] = {
            "target": float(spec["target"]),
            "tolerance": float(spec["tolerance"]),
            "min_bertscore": float(spec["min_bertscore"]),
            "candidates": selector_candidates,
        }

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "selection_manifest.json").write_text(
        json.dumps(selector, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_root / "candidate_index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"candidates": len(index), "output_root": str(output_root)}, indent=2))


if __name__ == "__main__":
    main()
