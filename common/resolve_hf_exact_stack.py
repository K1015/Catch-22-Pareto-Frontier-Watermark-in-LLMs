#!/usr/bin/env python3
"""Resolve a frozen Hugging Face stack from an existing cache, without network."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.exact_stack import build_exact_stack_lock, file_sha256, validate_exact_stack_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--hf-cache", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec_path = Path(args.spec).resolve()
    output_path = Path(args.output).resolve()
    payload = build_exact_stack_lock(spec_path, args.hf_cache)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if output_path.exists():
        if output_path.read_text(encoding="utf-8") != serialized:
            raise RuntimeError(
                "Existing exact-stack lock differs from the resolved cache. "
                "Use a new protocol/results version instead of changing a frozen stack."
            )
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized, encoding="utf-8")
    report = validate_exact_stack_file(output_path, spec_path=spec_path)
    print(
        json.dumps(
            {
                "output": str(output_path),
                "sha256": file_sha256(output_path),
                "models": {
                    repo_id: entry["revision"]
                    for repo_id, entry in sorted(report["models"].items())
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
