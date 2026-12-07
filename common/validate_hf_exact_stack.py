#!/usr/bin/env python3
"""Validate a frozen Hugging Face/runtime stack without contacting the Hub."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.exact_stack import validate_exact_stack_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--spec", default=None)
    parser.add_argument("--require-model", action="append", default=[])
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = validate_exact_stack_file(
        args.lock,
        required_models=args.require_model,
        spec_path=args.spec,
        validate_runtime=True,
    )
    if not args.quiet:
        print(
            json.dumps(
                {
                    "status": "validated",
                    "lock": report["lock_path"],
                    "sha256": report["lock_sha256"],
                    "models": {
                        repo_id: entry["revision"]
                        for repo_id, entry in sorted(report["models"].items())
                    },
                    "runtime": report["runtime"],
                    "nltk_resources": report["nltk_resources"],
                },
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
