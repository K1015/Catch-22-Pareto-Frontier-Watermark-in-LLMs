#!/usr/bin/env python3
"""Build, verify, and replay the text-free Catch-22 result bundle."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ID = "catch22-hybrid-replay-v2"
SOURCE_COMMIT = "f7e599c46b672bffaeae03cd1b33c74564dc35e9"
CONDITIONS = ["none", "dipper", "opt", "wm-removal", "synonym", "backtranslation"]
METHODS = ["kgw", "unigram", "hcw", "simplexwater", "pmark", "cgw"]
ARMS = [
    ("llama2_low", "llama2_entropy_strata/low", "meta-llama/Llama-2-7b-hf", 42),
    ("llama2_high", "llama2_entropy_strata/high", "meta-llama/Llama-2-7b-hf", 36),
    ("mistral_low", "mistral7b_entropy_strata/low", "mistralai/Mistral-7B-v0.1", 36),
    ("mistral_high", "mistral7b_entropy_strata/high", "mistralai/Mistral-7B-v0.1", 36),
]
CODE_FILES = ["common/paper_hybrid_rule.py", "common/io_utils.py", "scripts/render_lfqa_tables.py"]
REPORTS = ["lfqa_tables.md", "lfqa_tables.tex", "hybrid_selection.md"]
EVALUATION_FIELDS = ["condition", "num_positive", "num_negative", "auroc", "tpr_at_1_fpr",
                     "table_keyless_z", "auroc_bootstrap_ci_lower", "auroc_bootstrap_ci_upper",
                     "negative_mean_edit_rate", "negative_mean_tokens"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def safe_file(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError(f"Unsafe bundle path: {name}")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Bundle path escapes its directory: {name}")
    return path


def load_manifest(bundle: Path) -> dict:
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("bundle_id") != BUNDLE_ID or manifest.get("format_version") != 2:
        raise ValueError("Use the text-free v2 hybrid replay bundle")
    return manifest


def check_numeric(value) -> None:
    if isinstance(value, dict):
        for child in value.values():
            check_numeric(child)
    elif isinstance(value, list):
        for child in value:
            check_numeric(child)
    elif isinstance(value, str):
        allowed = {"catch22_numeric_hybrid_v1", "pmark verifier sentence count on attacked unwatermarked text"}
        if value not in allowed:
            raise ValueError("Unexpected text in numeric replay inputs")
    elif value is not None and not isinstance(value, (int, float, bool)):
        raise ValueError("Unexpected numeric replay value")


def verify_bundle(bundle: Path) -> dict:
    manifest = load_manifest(bundle)
    for name, record in manifest["files"].items():
        path = safe_file(bundle, name)
        if not path.is_file() or path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"Missing or changed bundle file: {name}")
    counts = {}
    for arm, sub, _, expected in ARMS:
        numeric = json.loads((bundle / "inputs" / f"{arm}.json").read_text())
        check_numeric(numeric)
        methods = METHODS + (["pmark_len30"] if arm == "llama2_low" else [])
        if set(numeric["methods"]) != set(methods) or set(numeric["conditions"]) != set(CONDITIONS):
            raise ValueError(f"Incomplete numeric inputs: {arm}")
        row_count = 0
        for method in methods:
            if set(numeric["methods"][method]) != set(CONDITIONS):
                raise ValueError(f"Incomplete conditions: {arm}/{method}")
            for condition in CONDITIONS:
                for side in ["positive", "negative"]:
                    rows = numeric["methods"][method][condition][side]
                    if len(rows) != 150 or {r["sample_index"] for r in rows} != set(range(150)):
                        raise ValueError(f"Expected 150 indexed rows: {arm}/{method}/{condition}/{side}")
                    row_count += len(rows)
        evaluations = list((bundle / "results" / sub).glob("*/evaluations/*.json"))
        if len(evaluations) != expected:
            raise ValueError(f"Incomplete evaluation records: {arm}")
        counts[arm] = {"evaluations": expected, "numeric_rows": row_count}
    return {"bundle_id": BUNDLE_ID, "verified_files": len(manifest["files"]), "arms": counts}


def export_numeric(tree: Path, tokenizer: Path, methods: list[str]) -> dict:
    sys.path.insert(0, str(ROOT))
    from common import paper_hybrid_rule as rule
    from common.io_utils import compute_unigram_surprisal
    half = rule.HalfMetrics(tree, str(tokenizer))
    numeric = {
        "schema": "catch22_numeric_hybrid_v1",
        "calibration": {k: float(half.cal[k]) for k in ["null_mean", "null_std"]},
        "conditions": {}, "methods": {},
    }
    for condition in CONDITIONS:
        numeric["conditions"][condition] = {
            "edit": rule.edit_stats(tree, condition, "unigram", "pmark"),
            "flip": rule.flip_rate(tree, "pmark", condition, 0.3),
        }
    for method in methods:
        numeric["methods"][method] = {}
        for condition in CONDITIONS:
            sides = {}
            for side in ["positive", "negative"]:
                path = tree / method / "scored" / condition / f"{side}_scored.jsonl"
                rows = []
                for original in rule.read_jsonl(path):
                    row = {"sample_index": int(original["sample_index"]),
                           "score": float((original.get("detection_stats") or {}).get("score", 0.0))}
                    if side == "positive":
                        row["surprisal"] = float(compute_unigram_surprisal(rule.text_of(original), half.tok, half.cal))
                    rows.append(row)
                sides[side] = rows
            numeric["methods"][method][condition] = sides
    check_numeric(numeric)
    return numeric


def build_bundle(args) -> None:
    artifacts = args.artifacts.resolve()
    payload = {}
    for arm, sub, repo, _ in ARMS:
        tree = artifacts / "results" / sub
        methods = METHODS + (["pmark_len30"] if arm == "llama2_low" else [])
        model = artifacts / "hf_cache" / ("models--" + repo.replace("/", "--"))
        revision = (model / "refs/main").read_text().strip()
        numeric = export_numeric(tree, model / "snapshots" / revision, methods)
        payload[f"inputs/{arm}.json"] = json_bytes(numeric)
        for method in methods:
            for condition in CONDITIONS:
                source = json.loads((tree / method / "evaluations" / f"{condition}.json").read_text())
                payload[f"results/{sub}/{method}/evaluations/{condition}.json"] = json_bytes(
                    {k: source[k] for k in EVALUATION_FIELDS if k in source})
        reference = json.loads((artifacts / "results/hybrid_paper_rule" / arm / "paper_rule.json").read_text())
        reference["tree"] = f"results/{sub}"
        payload[f"reference/hybrid_paper_rule/{arm}/paper_rule.json"] = json_bytes(reference)
        print(f"Prepared numeric inputs: {arm}", flush=True)
    for name in REPORTS:
        payload[f"reference/reports/{name}"] = (ROOT / "reports" / name).read_bytes()
    payload["README.txt"] = (
        "Catch-22 text-free hybrid replay bundle v2\n\n"
        "Four cohorts, six conditions, 24 selections, and 150 evaluation records.\n"
        "The archive contains numeric per-row detector scores and surprisal values,\n"
        "calibration statistics, measured edit/semantic-flip rates, and reference reports.\n"
        "Six PMark length-control evaluations are retained; the prepared selection\n"
        "uses the original six schemes and excludes that control.\n"
        "Original answers, discussion metadata, tokenizers, model weights, and host paths\n"
        "are excluded. Replay starts from the published numeric inputs.\n"
        "See docs/hybrid_replay.md in the matching code repository.\n"
    ).encode()
    manifest = {
        "format_version": 2, "bundle_id": BUNDLE_ID, "source_commit": SOURCE_COMMIT,
        "scope": "Text-free replay of the prepared paper-rule hybrid selections",
        "hybrid_selections": 24, "evaluations": 150,
        "code_sha256": {name: sha256(ROOT / name) for name in CODE_FILES},
        "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                  for name, data in sorted(payload.items())},
    }
    payload["manifest.json"] = json_bytes(manifest)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"{BUNDLE_ID}.tar.gz"
    sidecar = output / f"{BUNDLE_ID}.manifest.json"
    checksum = output / f"{BUNDLE_ID}.tar.gz.sha256"
    if any(p.exists() for p in [archive, sidecar, checksum]):
        raise ValueError("Choose an empty output directory; bundle files already exist")
    partial = output / f".{BUNDLE_ID}.tar.gz.partial"
    with partial.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w|", format=tarfile.PAX_FORMAT) as stream:
            for name, data in sorted(payload.items()):
                info = tarfile.TarInfo(f"{BUNDLE_ID}/{name}")
                info.mode = 0o644
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.size = len(data)
                stream.addfile(info, io.BytesIO(data))
    partial.rename(archive)
    sidecar.write_bytes(payload["manifest.json"])
    checksum.write_text(f"{sha256(archive)}  {archive.name}\n")
    print(json.dumps({"archive": archive.name, "bytes": archive.stat().st_size,
                      "payload_files": len(manifest["files"]), "sha256": sha256(archive)}, indent=2))


def compare_values(expected, actual, label="report") -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            raise ValueError(f"Different keys in {label}")
        for key in expected:
            compare_values(expected[key], actual[key], f"{label}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"Different list in {label}")
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare_values(left, right, f"{label}[{i}]")
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Different numeric value in {label}: {expected!r} != {actual!r}")
    elif expected != actual:
        raise ValueError(f"Different value in {label}: {expected!r} != {actual!r}")


def replay(args) -> None:
    bundle = args.bundle.resolve()
    verification = verify_bundle(bundle)
    manifest = load_manifest(bundle)
    for name, expected in manifest["code_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Replay code differs from the bundle: {name}")
    output = args.output.resolve()
    if output.is_relative_to(bundle) or (output.exists() and any(output.iterdir())):
        raise ValueError("Choose a new, empty output directory outside the input bundle")
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for arm, sub, _, _ in ARMS:
        target = output / "hybrid_paper_rule" / arm / "paper_rule.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(ROOT / "common/paper_hybrid_rule.py"),
                   "--tree", f"results/{sub}", "--numeric-inputs", f"inputs/{arm}.json",
                   "--exclude-schemes", "pmark_len30", "--output", str(target)]
        with target.with_suffix(".log").open("w") as log:
            subprocess.run(command, env=env, cwd=bundle, stdout=log, stderr=subprocess.STDOUT, check=True)
        reference = json.loads((bundle / "reference/hybrid_paper_rule" / arm / "paper_rule.json").read_text())
        compare_values(reference, json.loads(target.read_text()), arm)
        print(f"{arm}: all six selections and metrics match", flush=True)
    reports = output / "reports"
    reports.mkdir()
    subprocess.run([sys.executable, str(ROOT / "scripts/render_lfqa_tables.py"),
                    "--results", "results", "--hybrid-dir", str(output / "hybrid_paper_rule"),
                    "--out-md", str(reports / "lfqa_tables.md"), "--out-tex", str(reports / "lfqa_tables.tex"),
                    "--out-hybrid", str(reports / "hybrid_selection.md")], env=env, cwd=bundle, check=True)
    for name in REPORTS:
        if (reports / name).read_bytes() != (bundle / "reference/reports" / name).read_bytes():
            raise ValueError(f"Rendered report differs: {name}")
    summary = {**verification, "matched_hybrid_selections": 24,
               "matched_reports": REPORTS, "numeric_tolerance": 1e-9, "status": "pass"}
    (output / "replay-summary.json").write_bytes(json_bytes(summary))
    print("PASS: 24 hybrid selections match; all three reports are byte-identical.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="prepare numeric inputs from the private experiment records")
    build.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    build.add_argument("--output-dir", type=Path, required=True)
    for name in ["verify", "replay"]:
        sub = commands.add_parser(name)
        sub.add_argument("--bundle", type=Path, required=True)
        if name == "replay":
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "build":build_bundle(args)
        elif args.command == "verify":print(json.dumps(verify_bundle(args.bundle.resolve()), indent=2))
        else:replay(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"hybrid replay: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
