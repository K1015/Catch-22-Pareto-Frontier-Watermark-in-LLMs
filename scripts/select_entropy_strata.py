#!/usr/bin/env python3
"""Stage A: select the low- and high-entropy LFQA prompt sets.

Input: the unwatermarked generations of one model on the 487 never-used LFQA prompts
(data/LFQA_v2/reserve.jsonl). Each generation carries `avg_base_entropy_bits`, the mean
next-token entropy of the base model along its own completion. The K lowest form the
low arm and the K highest the high arm. Selection is watermark-blind and happens
before any watermarked text exists.

Writes <prompts-out>/{low,high}.jsonl (prompt rows, sample_index re-based to 0..K-1,
`pool_sample_index` kept), <results>/{low,high}/vanilla/raw/clean.jsonl (the matching
unwatermarked rows, used as negatives and as the keyless calibration set) and
<results>/strata_selection.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default="data/LFQA_v2/reserve.jsonl")
    ap.add_argument("--pool-vanilla", required=True, help="vanilla generations on the pool (raw/clean.jsonl)")
    ap.add_argument("--prompts-out", required=True, help="e.g. data/LFQA_entropy or data/LFQA_entropy_mistral")
    ap.add_argument("--results", required=True, help="strata results root, e.g. results/llama2_entropy_strata")
    ap.add_argument("--k", type=int, default=150)
    args = ap.parse_args()

    pool = read_jsonl(Path(args.pool))
    van = read_jsonl(Path(args.pool_vanilla))
    if len(van) < 400:
        raise SystemExit(f"vanilla pool incomplete: {len(van)} rows")
    by_idx = {r["sample_index"]: r for r in van}
    ent = sorted((r["avg_base_entropy_bits"], r["sample_index"]) for r in van if r.get("avg_base_entropy_bits") is not None)
    k = args.k
    strata = {"low": [i for _, i in ent[:k]], "high": [i for _, i in ent[-k:]]}
    summary = {"pool_rows": len(van), "per_stratum": k, "low_max_entropy": ent[k - 1][0],
               "high_min_entropy": ent[-k][0], "pool_median_entropy": ent[len(ent) // 2][0]}
    out_prompts, results = Path(args.prompts_out), Path(args.results)
    out_prompts.mkdir(parents=True, exist_ok=True)
    for name, idxs in strata.items():
        prompts, vrows = [], []
        for new_i, old_i in enumerate(idxs):
            p = dict(pool[old_i]); p["pool_sample_index"] = old_i; prompts.append(p)
            v = dict(by_idx[old_i]); v["pool_sample_index"] = old_i; v["sample_index"] = new_i; vrows.append(v)
        (out_prompts / f"{name}.jsonl").write_text("\n".join(json.dumps(p) for p in prompts) + "\n")
        vdir = results / name / "vanilla" / "raw"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "clean.jsonl").write_text("\n".join(json.dumps(v) for v in vrows) + "\n")
        summary[name] = {
            "n": len(idxs),
            "mean_entropy": statistics.mean(by_idx[i]["avg_base_entropy_bits"] for i in idxs),
            "categories": dict(collections.Counter(pool[i].get("category") for i in idxs)),
            "mean_completion_words": statistics.mean(
                len(str((by_idx[i].get("gen_completion") or [""])[0]).split()) for i in idxs),
        }
    (results / "strata_selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
