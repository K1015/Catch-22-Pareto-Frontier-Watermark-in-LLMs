#!/usr/bin/env python3
"""Re-score a sample of stored rows with this code and compare with the stored scores.

The stored scored rows carry every input field the scorer reads; dropping their
`detection_stats` gives back the exact scorer input. A sample of positives and
negatives per condition is re-scored in ONE scorer run (one model load) and each
fresh score is compared with the stored one by (condition, side, sample_index).

Deterministic detectors should reproduce to floating-point noise; PMark re-samples
candidate sentences during detection, so for it the check is rank agreement and
the AUROC on the sample. Needs a GPU for every detector that runs the model.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
STOCHASTIC = {"pmark"}
# GaussMark scores a gradient of the fp16 model; GPU kernel choice moves scores by <1% (rank kept).
METHOD_REL_TOL = {"gaussmark": 1e-2}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def score_of(row: dict) -> float:
    det = row.get("detection_stats") or {}
    return float(det.get("score", det.get("z_score", 0.0)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--conditions", default="none,dipper")
    ap.add_argument("--n", type=int, default=20, help="rows per (condition, side)")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--torch-dtype", default="float16")
    ap.add_argument("--auxiliary-model", default=None)
    ap.add_argument("--rel-tol", type=float, default=1e-4)
    args = ap.parse_args()

    tree, work = Path(args.tree), Path(args.workdir) / args.method
    work.mkdir(parents=True, exist_ok=True)
    stored, inputs = {}, []
    for cond in args.conditions.split(","):
        for side in ("positive", "negative"):
            rows = read_jsonl(tree / args.method / "scored" / cond / f"{side}_scored.jsonl")
            rows = sorted(rows, key=lambda r: r["sample_index"])[: args.n]
            for r in rows:
                key = f"{cond}|{side}|{r['sample_index']}"
                stored[key] = score_of(r)
                inp = {k: v for k, v in r.items() if k != "detection_stats"}
                inp["verify_key"] = key
                inputs.append(inp)
    inp_path, out_path = work / "input.jsonl", work / "rescored.jsonl"
    inp_path.write_text("".join(json.dumps(r) + "\n" for r in inputs))
    cmd = [sys.executable, str(ROOT / "common" / "score_outputs.py"), "--manifest", args.manifest,
           "--method", args.method, "--input-file", str(inp_path), "--output-file", str(out_path),
           "--summary-file", str(work / "summary.json"), "--seed", "1234", "--batch-save", "5",
           "--torch-dtype", args.torch_dtype]
    if args.auxiliary_model:
        cmd += ["--auxiliary-model", args.auxiliary_model]
    proc = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    if proc.returncode != 0:
        print(f"scorer failed for {args.method} (exit {proc.returncode})")
        return 1

    fresh = {r["verify_key"]: score_of(r) for r in read_jsonl(out_path)}
    keys = [k for k in stored if k in fresh]
    a, b = np.array([stored[k] for k in keys]), np.array([fresh[k] for k in keys])
    diff = np.abs(a - b)
    tol = METHOD_REL_TOL.get(args.method, args.rel_tol)
    exact = float(np.mean(diff <= tol * np.maximum(1.0, np.abs(a))))
    rho = float(stats.spearmanr(a, b).statistic) if len(keys) > 2 else float("nan")
    per_cond = {}
    for cond in args.conditions.split(","):
        ks = [k for k in keys if k.startswith(cond + "|")]
        y = [1 if "|positive|" in k else 0 for k in ks]
        if len(set(y)) == 2:
            per_cond[cond] = {"auroc_stored": float(roc_auc_score(y, [stored[k] for k in ks])),
                              "auroc_rescored": float(roc_auc_score(y, [fresh[k] for k in ks]))}
    ok = (rho > 0.9) if args.method in STOCHASTIC else (exact == 1.0)
    report = {"method": args.method, "tree": str(tree), "n_compared": len(keys), "n_requested": len(stored),
              "relative_tolerance": tol, "exact_fraction": exact, "max_abs_diff": float(diff.max()) if len(diff) else None,
              "spearman": rho, "per_condition": per_cond, "stochastic_detector": args.method in STOCHASTIC,
              "pass": bool(ok and len(keys) == len(stored))}
    (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
