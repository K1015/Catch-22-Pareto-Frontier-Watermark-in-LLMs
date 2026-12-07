#!/usr/bin/env python3
"""Re-run the evaluator on shipped scored rows and compare with the shipped evaluations.

For every <tree>/<method>/evaluations/<condition>.json this script

1. checks that the shipped positive / negative / calibration files have the
   SHA-256 recorded in the evaluation (`input_sha256`), i.e. that the scored rows
   are byte-identical to the ones that produced the published numbers, and
2. re-runs common/evaluate_outputs.py with the protocol settings
   (legacy-unigram keyless metric, mean-standardized z, target FPR 1%) into a
   scratch directory and compares every metric used in the tables.

CPU only. Needs the Llama-2 / Mistral tokenizer files (HF cache or HF_TOKEN).
Exit status is non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COMPARED = [
    "auroc",
    "tpr_at_1_fpr",
    "auroc_bootstrap_ci_lower",
    "auroc_bootstrap_ci_upper",
    "external_keyless_condition_z",
    "external_keyless_z",
    "external_keyless_paired_z",
    "positive_mean_edit_rate",
    "negative_mean_edit_rate",
    "positive_mean_score",
    "negative_mean_score",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def close(a, b, tol: float) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, float) and isinstance(b, float) and (math.isnan(a) or math.isnan(b)):
        return math.isnan(a) and math.isnan(b)
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True, help="results tree with <method>/{scored,evaluations}, e.g. .../llama2_entropy_strata/low")
    ap.add_argument("--tokenizer-model", required=True)
    ap.add_argument("--calibration-file", default=None, help="default: <tree>/vanilla/raw/clean.jsonl")
    ap.add_argument("--methods", default=None, help="comma list; default: every method with evaluations")
    ap.add_argument("--tolerance", type=float, default=1e-9)
    ap.add_argument("--report", default=None, help="optional JSON report path")
    args = ap.parse_args()

    tree = Path(args.tree)
    calib = Path(args.calibration_file) if args.calibration_file else tree / "vanilla" / "raw" / "clean.jsonl"
    methods = args.methods.split(",") if args.methods else sorted(
        p.parent.name for p in tree.glob("*/evaluations") if p.is_dir()
    )
    results, failures = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for method in methods:
            for ev_path in sorted((tree / method / "evaluations").glob("*.json")):
                cond = ev_path.stem
                shipped = json.loads(ev_path.read_text())
                pos = tree / method / "scored" / cond / "positive_scored.jsonl"
                neg = tree / method / "scored" / cond / "negative_scored.jsonl"
                rec = {"method": method, "condition": cond, "checks": {}}
                recorded = shipped.get("input_sha256", {})
                for side, path in (("positive", pos), ("negative", neg), ("keyless_calibration", calib)):
                    rec["checks"][f"sha256_{side}"] = bool(path.exists() and recorded.get(side) == sha256(path))
                out = Path(tmp) / f"{method}__{cond}.json"
                cmd = [
                    sys.executable, str(ROOT / "common" / "evaluate_outputs.py"),
                    "--positive-file", str(pos), "--negative-file", str(neg),
                    "--keyless-calibration-file", str(calib),
                    "--tokenizer-model", args.tokenizer_model,
                    "--output-json", str(out),
                    "--z-score-definition", shipped.get("table_keyless_z_definition", "mean-standardized"),
                    "--multiplicity-tests", str(shipped.get("multiplicity_tests", 1)),
                    "--target-fpr", str(shipped.get("target_fpr", 0.01)),
                    "--keyless-metric", shipped.get("keyless_metric_definition", "legacy-unigram"),
                    "--condition-label", cond,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
                if proc.returncode != 0:
                    rec["checks"]["evaluator_ran"] = False
                    rec["stderr"] = proc.stderr[-2000:]
                else:
                    rec["checks"]["evaluator_ran"] = True
                    fresh = json.loads(out.read_text())
                    mismatched = {
                        k: [shipped.get(k), fresh.get(k)]
                        for k in COMPARED
                        if k in shipped and not close(fresh.get(k), shipped.get(k), args.tolerance)
                    }
                    rec["checks"]["metrics_match"] = not mismatched
                    if mismatched:
                        rec["mismatched"] = mismatched
                ok = all(rec["checks"].values())
                failures += 0 if ok else 1
                results.append(rec)
                flag = "ok  " if ok else "FAIL"
                print(f"{flag} {tree.name}/{method}/{cond}  " + " ".join(f"{k}={'y' if v else 'N'}" for k, v in rec["checks"].items()), flush=True)
    summary = {"tree": str(tree), "checked": len(results), "failed": failures, "results": results}
    if args.report:
        Path(args.report).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{tree}: {len(results) - failures}/{len(results)} evaluations reproduced")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
