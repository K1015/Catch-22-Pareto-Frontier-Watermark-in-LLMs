#!/usr/bin/env python3
"""Generate consolidated Catch-22 outputs for one method/track."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.dawa_utils import load_model
from common.dawa_watermark import Watermark
from common.exact_stack import exact_stack_fingerprint
from common.freeze_rate_matched_protocol import validate_existing_run_lock
from common.io_utils import (
    extract_gold_completion,
    extract_prompt,
    mean_confidence_interval,
    read_jsonl,
)
from common.manifests import load_manifest, manifest_dataset_path
from common.method_registry import get_method_spec, list_methods, runtime_watermark_params
from common.model_provenance import (
    canonical_sha256,
    compact_model_revisions,
    file_sha256,
    require_complete_revisions,
    resolve_hf_model_revision,
    validate_run_identity_fingerprint,
)
from common.watermark_adapters import WatermarkExperimentAdapter


if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--method", choices=list_methods(include_vanilla=True), required=True)
    parser.add_argument("--model-name", default=None, help="Override the manifest model name.")
    parser.add_argument("--auxiliary-model", default=None, help="Optional DAWA auxiliary model override.")
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--summary-file", required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--batch-save", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--torch-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--require-hf-model-revisions",
        action="store_true",
        help="Fail unless every loaded Hugging Face model resolves to one immutable commit.",
    )
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.set_defaults(load_in_4bit=True)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_score(detection: dict) -> float:
    if "score" in detection:
        return float(detection["score"])
    if "z_score" in detection:
        return float(detection["z_score"])
    if "confidence" in detection:
        return float(detection["confidence"])
    return 0.0


def compute_summary(rows: list[dict]) -> dict:
    if not rows:
        return {}

    lengths = [len(str(row["gen_completion"][0]).split()) for row in rows if row.get("gen_completion")]
    scores = [float(row["detection_stats"].get("score", 0.0)) for row in rows]
    detected = [float(bool(row["detection_stats"].get("is_watermarked", False))) for row in rows]
    mean_length, ci_length = mean_confidence_interval(lengths)
    mean_score, ci_score = mean_confidence_interval(scores)

    return {
        "total_samples": len(rows),
        "mean_completion_words": mean_length,
        "completion_words_ci95": ci_length,
        "mean_score": mean_score,
        "score_ci95": ci_score,
        "std_score": float(np.std(scores)),
        "mean_detection_rate": float(np.mean(detected)),
    }


def load_dawa_components(
    model_name: str,
    auxiliary_model_name: str | None,
    spec_kwargs: dict,
    torch_dtype_name: str,
):
    watermark_model, watermark_tokenizer = load_model(model_name, torch_dtype_name=torch_dtype_name)

    if auxiliary_model_name and auxiliary_model_name != model_name:
        auxiliary_model, auxiliary_tokenizer = load_model(auxiliary_model_name, torch_dtype_name=torch_dtype_name)
    else:
        auxiliary_model = watermark_model
        auxiliary_tokenizer = watermark_tokenizer

    device = next(watermark_model.parameters()).device
    watermark = Watermark(
        device=device,
        watermark_tokenizer=watermark_tokenizer,
        watermark_model=watermark_model,
        auxiliary_tokenizer=auxiliary_tokenizer,
        auxiliary_model=auxiliary_model,
        alpha=spec_kwargs.get("alpha", 0.2),
        top_p=spec_kwargs.get("top_p", 1.0),
        repetition_penalty=spec_kwargs.get("repetition_penalty", 1.0),
        no_repeat_ngram_size=spec_kwargs.get("no_repeat_ngram_size", 0),
        max_new_tokens=spec_kwargs.get("max_new_tokens", 300),
        min_new_tokens=spec_kwargs.get("min_new_tokens", 200),
        key=spec_kwargs.get("key", 123),
        temperature=spec_kwargs.get("temperature", 1.0),
        start=spec_kwargs.get("start", 5),
        max_prompt_tokens=spec_kwargs.get("max_prompt_tokens", 512),
    )
    return watermark, watermark_tokenizer


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest)
    spec = get_method_spec(args.method)

    run_lock_sha256 = None
    run_lock_rel = manifest.extras.get("run_lock_file")
    if run_lock_rel:
        run_lock_path = (manifest.manifest_path.parent / str(run_lock_rel)).resolve()
        validate_existing_run_lock(Path(__file__).resolve().parents[1], run_lock_path)
        run_lock_sha256 = hashlib.sha256(run_lock_path.read_bytes()).hexdigest()

    model_name = args.model_name or manifest.model_name
    input_path = Path(args.input_file) if args.input_file else manifest_dataset_path(manifest)
    if input_path is None:
        raise ValueError("No input dataset path provided via --input-file or manifest.")

    num_samples = args.num_samples if args.num_samples is not None else manifest.num_samples
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else manifest.max_new_tokens
    temperature = args.temperature if args.temperature is not None else manifest.temperature
    top_p = args.top_p if args.top_p is not None else manifest.top_p
    top_k = args.top_k if args.top_k is not None else manifest.top_k

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_file)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    input_rows = read_jsonl(input_path)
    start_index = max(0, args.start_index)
    stop_index = start_index + num_samples if num_samples is not None else None
    rows = input_rows[start_index:stop_index]

    existing_rows: list[dict] = []
    resume_existing_output = bool(args.resume and output_path.exists())
    if resume_existing_output:
        existing_rows = read_jsonl(output_path)
        print(f"Resuming from {len(existing_rows)} rows in {output_path}")
    elif output_path.exists():
        output_path.unlink()

    if spec.engine == "dawa":
        dawa_kwargs = dict(spec.method_kwargs)
        dawa_kwargs["max_new_tokens"] = max_new_tokens
        dawa_kwargs["temperature"] = temperature
        dawa_kwargs["top_p"] = top_p
        watermark, tokenizer = load_dawa_components(
            model_name=model_name,
            auxiliary_model_name=args.auxiliary_model,
            spec_kwargs=dawa_kwargs,
            torch_dtype_name=args.torch_dtype,
        )
        adapter = None
        threshold = float(dawa_kwargs.get("alpha", 0.2))
        model_provenance = {
            "source_model": resolve_hf_model_revision(
                model_name,
                watermark.watermark_model,
                watermark.watermark_tokenizer,
                require_immutable=args.require_hf_model_revisions,
                role="source model",
            ),
            "auxiliary_model": resolve_hf_model_revision(
                args.auxiliary_model or model_name,
                watermark.auxiliary_model,
                watermark.auxiliary_tokenizer,
                require_immutable=args.require_hf_model_revisions,
                role="DAWA auxiliary model",
            ),
        }
        effective_watermark_params = runtime_watermark_params(spec)
    else:
        adapter = WatermarkExperimentAdapter(
            method=spec.method,
            model_name=model_name,
            seed=args.seed,
            load_in_4bit=args.load_in_4bit and manifest.load_in_4bit,
            noise_level=spec.noise_level,
            hcw_method=spec.hcw_method,
            method_kwargs=spec.method_kwargs,
        )
        watermark = None
        tokenizer = None
        threshold = None
        model_provenance = {
            "source_model": resolve_hf_model_revision(
                model_name,
                adapter.model,
                adapter.tokenizer,
                require_immutable=args.require_hf_model_revisions,
                role="source model",
            )
        }
        effective_watermark_params = runtime_watermark_params(spec)
        effective_watermark_params.update(getattr(adapter, "method_kwargs", {}))

    if args.require_hf_model_revisions:
        required_roles = ["source_model"]
        if spec.engine == "dawa":
            required_roles.append("auxiliary_model")
        require_complete_revisions(model_provenance, required_roles)
    model_revisions = compact_model_revisions(model_provenance)

    run_identity = {
        "schema_version": "generation_run_identity_v1",
        "manifest_sha256": file_sha256(args.manifest),
        "protocol_id": manifest.extras.get("protocol_id"),
        "protocol_lock_sha256": manifest.extras.get("protocol_lock_sha256"),
        "run_lock_sha256": run_lock_sha256,
        "input_file_sha256": file_sha256(input_path),
        "method": spec.method,
        "preset": spec.preset,
        "family": spec.family,
        "engine": spec.engine,
        "model_name": model_name,
        "auxiliary_model": args.auxiliary_model or model_name if spec.engine == "dawa" else None,
        "model_provenance": model_provenance,
        "exact_stack_sha256": exact_stack_fingerprint(),
        "start_index": start_index,
        "num_samples": len(rows),
        "seed": args.seed,
        "generation_params": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        },
        "watermark_params": effective_watermark_params,
        "torch_dtype": args.torch_dtype,
        "load_in_4bit": bool(args.load_in_4bit and manifest.load_in_4bit),
        "strict_hf_model_revisions": bool(args.require_hf_model_revisions),
    }
    run_fingerprint = canonical_sha256(run_identity)
    run_identity["run_fingerprint"] = run_fingerprint
    run_metadata_path = output_path.with_name(output_path.name + ".run.json")

    if resume_existing_output:
        if run_metadata_path.is_file():
            prior_identity = json.loads(run_metadata_path.read_text(encoding="utf-8"))
            validate_run_identity_fingerprint(
                prior_identity,
                run_fingerprint,
                label="Generation",
            )
        else:
            raise RuntimeError(
                f"Refusing to resume generation output without run identity {run_metadata_path}."
            )
    else:
        run_metadata_path.write_text(
            json.dumps(run_identity, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    start_idx = len(existing_rows)
    written_rows = list(existing_rows)
    buffer: list[str] = []

    for idx in range(start_idx, len(rows)):
        sample = rows[idx]
        prompt = extract_prompt(sample)
        gold_completion = extract_gold_completion(sample)
        sample_seed = args.seed + (start_index + idx) * 1009
        seed_everything(sample_seed)

        if spec.engine == "dawa":
            generated_text = watermark.generate_watermarked(prompt)
            detection_score = float(watermark.detection(generated_text))
            num_tokens = len(tokenizer.encode(generated_text, add_special_tokens=False))
            detection = {
                "score": detection_score,
                "threshold": threshold,
                "is_watermarked": bool(detection_score >= threshold),
                "num_tokens": int(num_tokens),
                "detector_type": "dawa_native",
            }
            generation_metadata = {
                "auxiliary_model": args.auxiliary_model or model_name,
            }
            avg_entropy_bits = None
            avg_top1_prob = None
            generated_text_value = generated_text
        else:
            generated = adapter.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=sample_seed,
            )
            detection = dict(generated.detection)
            detection["score"] = extract_score(detection)
            detection["detector_type"] = spec.method
            generation_metadata = generated.metadata
            avg_entropy_bits = generated.avg_entropy_bits
            avg_top1_prob = generated.avg_top1_prob
            generated_text_value = generated.text

        watermark_params = dict(effective_watermark_params)

        row = {
            "sample_index": start_index + idx,
            "prefix": prompt,
            "gold_completion": gold_completion,
            "gen_completion": [generated_text_value],
            "preset": spec.preset,
            "method": spec.method,
            "family": spec.family,
            "display_name": spec.display_name,
            "model_name": model_name,
            "model_revision": model_revisions.get("source_model"),
            "model_revisions": model_revisions,
            "generation_run_fingerprint": run_fingerprint,
            "generation_seed": sample_seed,
            "generation_params": {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
            },
            "watermark_params": watermark_params,
            "generation_metadata": generation_metadata,
            "avg_base_entropy_bits": avg_entropy_bits,
            "avg_base_top1_prob": avg_top1_prob,
            "detection_stats": detection,
        }
        protocol_id = manifest.extras.get("protocol_id")
        protocol_lock_sha256 = manifest.extras.get("protocol_lock_sha256")
        if protocol_id:
            row["protocol_id"] = str(protocol_id)
            row["protocol_sample_id"] = str(
                sample.get("protocol_sample_id")
                or sample.get("source_q_id")
                or sample.get("q_id")
                or f"source-index-{start_index + idx}"
            )
            row["protocol_split"] = str(
                sample.get("protocol_split")
                or sample.get("split")
                or manifest.extras.get("split_name")
                or manifest.extras.get("split_role")
                or "unspecified"
            )
        if protocol_lock_sha256:
            row["protocol_lock_sha256"] = str(protocol_lock_sha256)
        if run_lock_sha256:
            row["run_lock_sha256"] = run_lock_sha256
        row["prompt_sha256"] = str(
            sample.get("prompt_sha256")
            or hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        )
        for metadata_key in (
            "protocol_sample_id",
            "protocol_split",
            "protocol_index",
            "source_row_index",
            "q_id",
            "category",
            "source_dataset_sha256",
        ):
            if metadata_key in sample:
                row[metadata_key] = sample[metadata_key]
        if sample.get("lfqa_v2_protocol"):
            row["protocol_sample_id"] = str(sample.get("source_q_id") or sample["q_id"])
            row["protocol_split"] = str(sample["split"])
            row["protocol_index"] = int(sample["split_index"])
            row["source_row_index"] = int(sample["source_index"])
            row["source_dataset_sha256"] = str(sample["source_file_sha256"])
            row["source_row_sha256"] = str(sample["source_row_sha256"])
        buffer.append(json.dumps(row))
        written_rows.append(row)

        if len(buffer) >= args.batch_save:
            with output_path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(buffer) + "\n")
            buffer = []
            print(f"Progress: {idx + 1}/{len(rows)}")

    if buffer:
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(buffer) + "\n")

    summary = compute_summary(written_rows)
    summary["config"] = {
        "manifest": str(Path(args.manifest).resolve()),
        "method": spec.method,
        "preset": spec.preset,
        "family": spec.family,
        "display_name": spec.display_name,
        "engine": spec.engine,
        "model_name": model_name,
        "input_file": str(input_path),
        "output_file": args.output_file,
        "start_index": start_index,
        "num_samples": num_samples,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": args.seed,
        "load_in_4bit": args.load_in_4bit and manifest.load_in_4bit,
        "run_lock_sha256": run_lock_sha256,
        "model_provenance": model_provenance,
        "exact_stack_sha256": exact_stack_fingerprint(),
        "strict_hf_model_revisions": bool(args.require_hf_model_revisions),
        "run_identity_file": str(run_metadata_path),
        "run_fingerprint": run_fingerprint,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
