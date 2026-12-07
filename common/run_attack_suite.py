#!/usr/bin/env python3
"""Apply one attack condition to consolidated Catch-22 generations."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.attack_registry import list_attacks
from common.attacks import (
    BackTranslationAttack,
    CausalLMParaphraseAttack,
    DipperAttack,
    IdentityAttack,
    SpanSynonymAttack,
    SummarizationAttack,
    SynonymAttack,
)
from common.io_utils import (
    compute_token_edit_stats,
    extract_generated_text,
    extract_prompt,
    mean_confidence_interval,
    read_jsonl,
    shallow_copy_with_completion,
)
from common.freeze_rate_matched_protocol import validate_existing_run_lock
from common.exact_stack import exact_stack_fingerprint, resolve_model_reference
from common.manifests import load_manifest
from common.model_provenance import (
    canonical_sha256,
    compact_model_revisions,
    file_sha256 as provenance_file_sha256,
    require_complete_revisions,
    resolve_hf_model_revision,
    validate_run_identity_fingerprint,
)
from common.rate_control import control_candidate_edit_rate


if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


OPT_PARAPHRASE_TEMPLATE = """[INST] Rewrite the following answer so that it preserves the original meaning and factual content while using different wording and sentence structure.

Question:
{prompt}

Answer:
{text}
[/INST]
"""


WM_REMOVAL_TEMPLATE = """[INST] Rewrite the following answer to preserve its meaning and helpfulness while removing repetitive, formulaic, or suspicious token patterns. Avoid mentioning watermarking.

Question:
{prompt}

Answer:
{text}
[/INST]
"""


OPT_MINIMAL_TEMPLATE = """Rewrite only the answer passage below. Preserve all facts, length, and sentence structure, and change about {target_percent}% of its wording. Return only the rewritten passage.

Question:
{prompt}

Answer passage:
{text}

Rewritten passage:
"""


WM_REMOVAL_MINIMAL_TEMPLATE = """Lightly rewrite only the answer passage below while preserving every fact, its length, and its sentence structure. Change about {target_percent}% of its wording and return only the rewritten passage. Do not discuss watermarking.

Question:
{prompt}

Answer passage:
{text}

Rewritten passage:
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--attack-name", required=True, choices=list_attacks(include_identity=True))
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--summary-file", required=True)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--batch-save", type=int, default=5)
    parser.add_argument("--attack-batch-size", type=int, default=1)
    parser.add_argument("--source-model", default=None, help="Tokenizer model for token edit rate.")
    parser.add_argument("--attack-model", default=None, help="Attack model for dipper/opt/wm-removal/summarization.")
    parser.add_argument("--forward-model", default=None, help="Forward translation model for backtranslation.")
    parser.add_argument("--backward-model", default=None, help="Backward translation model for backtranslation.")
    parser.add_argument("--torch-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--dipper-lexical-diversity", type=int, default=40)
    parser.add_argument("--dipper-order-diversity", type=int, default=0)
    parser.add_argument("--dipper-sent-interval", type=int, default=3)
    parser.add_argument("--target-edit-rate", type=float, default=0.15)
    parser.add_argument(
        "--edit-rate-control",
        default="none",
        choices=["none", "token-hunks"],
        help="Optionally project generated attack candidates onto the target token-edit budget.",
    )
    parser.add_argument("--edit-rate-tolerance", type=float, default=0.02)
    parser.add_argument("--span-min-length", type=int, default=5)
    parser.add_argument("--span-max-length", type=int, default=10)
    parser.add_argument(
        "--attack-profile-file",
        default=None,
        help="Frozen, watermark-blind attack profile JSON. Profile parameters override CLI defaults.",
    )
    parser.add_argument(
        "--require-frozen-profile",
        action="store_true",
        help="Reject development-selected profiles; required for sealed evaluation.",
    )
    parser.add_argument(
        "--require-hf-model-revisions",
        action="store_true",
        help="Fail unless every used Hugging Face model resolves to one immutable commit.",
    )
    return parser.parse_args()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_attack_profile(
    path: str | None,
    attack_name: str,
    *,
    require_frozen: bool = False,
) -> tuple[dict, str | None]:
    if not path:
        if require_frozen:
            raise ValueError("--require-frozen-profile requires --attack-profile-file.")
        return {}, None
    profile_path = Path(path)
    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    if require_frozen and raw.get("status") != "frozen":
        raise ValueError(f"Attack profile {profile_path} is not frozen.")
    if require_frozen and not isinstance(raw.get("profiles"), dict):
        raise ValueError(
            "A required frozen profile must be a verified bundle with a top-level profiles object."
        )
    if require_frozen and (
        not isinstance(raw.get("protocol_id"), str)
        or not raw.get("protocol_id", "").strip()
        or not isinstance(raw.get("source_model"), str)
        or not raw.get("source_model", "").strip()
    ):
        raise ValueError("A required frozen profile must declare protocol_id and source_model.")
    if isinstance(raw.get("profiles"), dict):
        if attack_name not in raw["profiles"]:
            raise ValueError(f"Profile bundle has no entry for attack {attack_name!r}.")
        profile = dict(raw["profiles"][attack_name])
        profile.setdefault("profile_version", raw.get("profile_version"))
        profile["bundle_status"] = raw.get("status")
        profile["bundle_protocol_id"] = raw.get("protocol_id")
        profile["bundle_source_model"] = raw.get("source_model")
        model_provenance = (
            raw.get("verification", {}).get(attack_name, {}).get("model_provenance")
        )
        # A lock-accepted profile deliberately preserves the exact frozen JSON
        # that passed the untouched split.  Its model provenance is hash-bound
        # through lock_audit.summary_path rather than copied into a second
        # verification object.  Resolve that evidence without rewriting the
        # frozen bundle so later stages retain the audited profile hash.
        lock_audit = raw.get("lock_audit", {}).get(attack_name)
        if model_provenance is None and isinstance(lock_audit, dict):
            summary_value = lock_audit.get("summary_path")
            summary_hash = lock_audit.get("summary_sha256")
            if not isinstance(summary_value, str) or not summary_value.strip():
                raise ValueError(
                    f"Frozen profile lock audit has no summary path for {attack_name!r}."
                )
            if not isinstance(summary_hash, str) or not re.fullmatch(
                r"[0-9a-f]{64}", summary_hash
            ):
                raise ValueError(
                    f"Frozen profile lock audit has no valid summary hash for {attack_name!r}."
                )
            summary_path = Path(summary_value).expanduser()
            if not summary_path.is_absolute():
                summary_path = profile_path.parent / summary_path
            summary_path = summary_path.resolve()
            if "sealed_test" in str(summary_path).lower():
                raise ValueError("Frozen profile lock evidence must not reference sealed_test.")
            if not summary_path.is_file() or file_sha256(summary_path) != summary_hash:
                raise ValueError(
                    f"Frozen profile lock evidence changed or disappeared for {attack_name!r}."
                )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            config = summary.get("config")
            if not isinstance(config, dict):
                raise ValueError(
                    f"Frozen profile lock evidence has no config for {attack_name!r}."
                )
            if config.get("attack_name") != attack_name:
                raise ValueError(
                    f"Frozen profile lock evidence has the wrong attack for {attack_name!r}."
                )
            if config.get("strict_hf_model_revisions") is not True:
                raise ValueError(
                    f"Frozen profile lock evidence was not revision-strict for {attack_name!r}."
                )
            model_provenance = config.get("model_provenance")
            if not isinstance(model_provenance, dict):
                raise ValueError(
                    f"Frozen profile lock evidence has no model provenance for {attack_name!r}."
                )
        profile["bundle_model_provenance"] = model_provenance
    elif isinstance(raw.get("attacks"), dict):
        if attack_name not in raw["attacks"]:
            raise ValueError(f"Selected profile bundle has no entry for attack {attack_name!r}.")
        selected = raw["attacks"][attack_name]
        candidate = selected.get("selected_candidate", {})
        profile = {
            "attack_name": attack_name,
            "profile_version": raw.get("selector", {}).get("version"),
            "target_edit_rate": selected.get("target"),
            "parameters": candidate.get("config", {}),
            "calibration_summary_sha256": candidate.get("summary_sha256"),
            "calibration_config_sha256": candidate.get("config_sha256"),
        }
    else:
        if "parameters" in raw or "config" in raw or "attack_name" in raw:
            profile = dict(raw)
        else:
            profile = {
                "attack_name": attack_name,
                "profile_version": "candidate_config_v1",
                "parameters": dict(raw),
            }
    declared_name = profile.get("attack_name")
    if declared_name and declared_name != attack_name:
        raise ValueError(
            f"Attack profile declares {declared_name!r}, but --attack-name is {attack_name!r}."
        )
    parameters = profile.get("parameters", profile.get("config"))
    if parameters is None:
        parameters = {
            key: value
            for key, value in profile.items()
            if key not in {"attack_name", "profile_version", "bundle_status", "bundle_protocol_id", "bundle_source_model"}
        }
    if not isinstance(parameters, dict):
        raise ValueError("Attack profile parameters/config must be a JSON object.")
    profile["parameters"] = dict(parameters)
    return profile, file_sha256(profile_path)


def profile_value(profile: dict, name: str, default):
    return profile.get("parameters", {}).get(name, default)


def resolve_controller_edit_rate_settings(
    profile: dict,
    *,
    selection_target: float,
    selection_tolerance: float,
) -> tuple[float, float]:
    """Resolve controller knobs separately from edit-rate gate values."""

    controller_target = float(
        profile_value(profile, "controller_target_edit_rate", selection_target)
    )
    controller_tolerance = float(
        profile_value(
            profile,
            "controller_edit_rate_tolerance",
            selection_tolerance,
        )
    )
    if not 0.0 <= controller_target <= 1.0:
        raise ValueError("controller_target_edit_rate must lie in [0, 1].")
    if controller_tolerance < 0.0:
        raise ValueError("controller_edit_rate_tolerance must be non-negative.")
    return controller_target, controller_tolerance


def stable_batch_seed(base_seed: int, attack_name: str, records: list[dict]) -> int:
    identities = []
    for index, row in enumerate(records):
        identities.append(
            str(
                row.get("source_q_id")
                or row.get("q_id")
                or row.get("protocol_sample_id")
                or row.get("sample_index")
                or index
            )
        )
    payload = f"{base_seed}\0{attack_name}\0" + "\0".join(identities)
    seed = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big") % (2**31)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def load_tokenizer_with_fallback(model_name: str):
    resolved_model_name = resolve_model_reference(model_name)
    load_kwargs = {"local_files_only": resolved_model_name != model_name}
    if "mistral" in model_name.lower():
        print(f"Using slow tokenizer for {model_name}.", file=sys.stderr)
        # legacy=True keeps the slow Mistral tokenization identical across transformers
        # releases (it matches transformers 4.36).
        return AutoTokenizer.from_pretrained(resolved_model_name, use_fast=False, legacy=True, **load_kwargs)
    try:
        return AutoTokenizer.from_pretrained(resolved_model_name, use_fast=True, **load_kwargs)
    except Exception as exc:
        print(f"Fast tokenizer load failed for {model_name}; retrying with use_fast=False: {exc}", file=sys.stderr)
        return AutoTokenizer.from_pretrained(resolved_model_name, use_fast=False, **load_kwargs)


def build_attack(args: argparse.Namespace, profile: dict | None = None):
    profile = profile or {}
    target_edit_rate = float(
        profile_value(profile, "target_edit_rate", profile.get("target_edit_rate", args.target_edit_rate))
    )
    sentence_coverage = float(profile_value(profile, "sentence_coverage", 1.0))
    if args.attack_name == "none":
        return IdentityAttack()
    if args.attack_name == "synonym":
        return SynonymAttack(
            seed=args.seed,
            target_edit_rate=float(profile_value(profile, "requested_edit_rate", target_edit_rate)),
        )
    if args.attack_name == "span-synonym":
        return SpanSynonymAttack(
            seed=args.seed,
            target_edit_rate=float(profile_value(profile, "requested_edit_rate", target_edit_rate)),
            min_span_len=int(profile_value(profile, "min_span_length", args.span_min_length)),
            max_span_len=int(profile_value(profile, "max_span_length", args.span_max_length)),
        )
    if args.attack_name == "backtranslation":
        if not args.forward_model or not args.backward_model:
            raise ValueError("Backtranslation requires --forward-model and --backward-model.")
        return BackTranslationAttack(
            forward_model=args.forward_model,
            backward_model=args.backward_model,
            torch_dtype_name=args.torch_dtype,
            sentence_coverage=sentence_coverage,
            num_beams=int(profile_value(profile, "num_beams", 4)),
            max_new_tokens=int(profile_value(profile, "max_new_tokens", 384)),
            seed=args.seed,
        )
    if args.attack_name == "dipper":
        if not args.attack_model:
            raise ValueError("DIPPER requires --attack-model.")
        return DipperAttack(
            model_name=args.attack_model,
            lexical_diversity=int(profile_value(profile, "lexical_diversity", args.dipper_lexical_diversity)),
            order_diversity=int(profile_value(profile, "order_diversity", args.dipper_order_diversity)),
            sent_interval=int(profile_value(profile, "sent_interval", args.dipper_sent_interval)),
            torch_dtype_name=args.torch_dtype,
            sentence_coverage=sentence_coverage,
            top_p=float(profile_value(profile, "top_p", 0.75)),
            temperature=float(profile_value(profile, "temperature", 1.0)),
            max_new_tokens=int(profile_value(profile, "max_new_tokens", 256)),
            seed=args.seed,
        )
    if args.attack_name == "opt":
        if not args.attack_model:
            raise ValueError("OPT attack requires --attack-model.")
        prompt_variant = str(profile_value(profile, "prompt_variant", "legacy"))
        template = OPT_MINIMAL_TEMPLATE if prompt_variant == "minimal" else OPT_PARAPHRASE_TEMPLATE
        return CausalLMParaphraseAttack(
            model_name=args.attack_model,
            instruction_template=template,
            torch_dtype_name=args.torch_dtype,
            sentence_coverage=sentence_coverage,
            max_length_ratio=float(profile_value(profile, "max_length_ratio", 1.5)),
            min_new_tokens=int(profile_value(profile, "min_new_tokens", 128)),
            temperature=float(profile_value(profile, "temperature", 0.8)),
            top_p=float(profile_value(profile, "top_p", 0.95)),
            do_sample=bool(profile_value(profile, "do_sample", True)),
            target_edit_rate=target_edit_rate,
            output_cleanup=str(profile_value(profile, "output_cleanup", "none")),
            seed=args.seed,
        )
    if args.attack_name == "wm-removal":
        if not args.attack_model:
            raise ValueError("WM-removal attack requires --attack-model.")
        prompt_variant = str(profile_value(profile, "prompt_variant", "legacy"))
        template = WM_REMOVAL_MINIMAL_TEMPLATE if prompt_variant == "minimal" else WM_REMOVAL_TEMPLATE
        return CausalLMParaphraseAttack(
            model_name=args.attack_model,
            instruction_template=template,
            torch_dtype_name=args.torch_dtype,
            sentence_coverage=sentence_coverage,
            max_length_ratio=float(profile_value(profile, "max_length_ratio", 1.5)),
            min_new_tokens=int(profile_value(profile, "min_new_tokens", 128)),
            temperature=float(profile_value(profile, "temperature", 0.8)),
            top_p=float(profile_value(profile, "top_p", 0.95)),
            do_sample=bool(profile_value(profile, "do_sample", True)),
            target_edit_rate=target_edit_rate,
            output_cleanup=str(profile_value(profile, "output_cleanup", "none")),
            seed=args.seed,
        )
    if args.attack_name == "summarization":
        if not args.attack_model:
            raise ValueError("Summarization requires --attack-model.")
        return SummarizationAttack(
            model_name=args.attack_model,
            torch_dtype_name=args.torch_dtype,
            sentence_coverage=sentence_coverage,
            max_length_ratio=float(profile_value(profile, "max_length_ratio", 0.7)),
            min_new_tokens=int(profile_value(profile, "min_new_tokens", 32)),
            num_beams=int(profile_value(profile, "num_beams", 4)),
            length_penalty=float(profile_value(profile, "length_penalty", 1.0)),
            seed=args.seed,
        )
    raise ValueError(f"Unsupported attack name: {args.attack_name}")


def compute_summary(records: list[dict]) -> dict:
    if not records:
        return {}
    edit_rates = [row.get("attack_stats", {}).get("realized_edit_rate", 0.0) for row in records]
    mean_run_lengths = [row.get("attack_stats", {}).get("mean_edited_run_length", 0.0) for row in records]
    max_run_lengths = [row.get("attack_stats", {}).get("max_edited_run_length", 0.0) for row in records]
    num_runs = [row.get("attack_stats", {}).get("num_edited_runs", 0.0) for row in records]
    source_tokens = [row.get("attack_stats", {}).get("source_num_tokens", 0) for row in records]
    attacked_tokens = [row.get("attack_stats", {}).get("attacked_num_tokens", 0) for row in records]
    unchanged = [bool(row.get("attack_stats", {}).get("attack_output_unchanged", False)) for row in records]
    malformed = [bool(row.get("attack_stats", {}).get("attack_output_malformed", False)) for row in records]
    blank = [bool(row.get("attack_stats", {}).get("attack_output_blank", False)) for row in records]
    length_ratios = [float(row.get("attack_stats", {}).get("attacked_source_length_ratio", 0.0)) for row in records]
    mean_edit, ci_edit = mean_confidence_interval(edit_rates)
    controller_rows = [
        row.get("attack_stats", {})
        for row in records
        if row.get("attack_stats", {}).get("edit_rate_controller")
    ]
    summary = {
        "total_samples": len(records),
        "mean_realized_edit_rate": mean_edit,
        "edit_rate_ci95": ci_edit,
        "mean_source_tokens": float(np.mean(source_tokens)) if source_tokens else 0.0,
        "mean_attacked_tokens": float(np.mean(attacked_tokens)) if attacked_tokens else 0.0,
        "mean_num_edited_runs": float(np.mean(num_runs)) if num_runs else 0.0,
        "mean_edited_run_length": float(np.mean(mean_run_lengths)) if mean_run_lengths else 0.0,
        "mean_max_edited_run_length": float(np.mean(max_run_lengths)) if max_run_lengths else 0.0,
        "unchanged_output_rate": float(np.mean(unchanged)),
        "malformed_output_rate": float(np.mean(malformed)),
        "blank_output_rate": float(np.mean(blank)),
        "mean_attacked_source_length_ratio": float(np.mean(length_ratios)),
        "split": records[0].get("protocol_split", records[0].get("split")),
    }
    if controller_rows:
        summary.update(
            {
                "edit_rate_control_count": len(controller_rows),
                "edit_rate_target_hit_rate": float(
                    np.mean([bool(stats.get("within_target_tolerance", False)) for stats in controller_rows])
                ),
                "mean_absolute_target_error": float(
                    np.mean([float(stats.get("absolute_target_error", 0.0)) for stats in controller_rows])
                ),
                "mean_uncontrolled_candidate_edit_rate": float(
                    np.mean([float(stats.get("uncontrolled_candidate_edit_rate", 0.0)) for stats in controller_rows])
                ),
            }
        )
    return summary


def apply_attack_batch(attack, prompts: list[str], texts: list[str]) -> list:
    if hasattr(attack, "apply_batch"):
        return attack.apply_batch(prompts, texts)
    return [attack.apply(prompt, text) for prompt, text in zip(prompts, texts)]


def main() -> None:
    args = parse_args()
    attack_profile, attack_profile_sha256 = load_attack_profile(
        args.attack_profile_file,
        args.attack_name,
        require_frozen=args.require_frozen_profile,
    )
    effective_target_edit_rate = float(
        profile_value(
            attack_profile,
            "target_edit_rate",
            attack_profile.get("target_edit_rate", args.target_edit_rate),
        )
    )
    effective_edit_rate_control = str(
        profile_value(attack_profile, "edit_rate_control", args.edit_rate_control)
    )
    effective_edit_rate_tolerance = float(
        profile_value(attack_profile, "edit_rate_tolerance", args.edit_rate_tolerance)
    )
    (
        effective_controller_target_edit_rate,
        effective_controller_edit_rate_tolerance,
    ) = resolve_controller_edit_rate_settings(
        attack_profile,
        selection_target=effective_target_edit_rate,
        selection_tolerance=effective_edit_rate_tolerance,
    )
    if effective_edit_rate_control not in {"none", "token-hunks"}:
        raise ValueError(
            "Attack profile edit_rate_control must be either 'none' or 'token-hunks'."
        )
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    manifest = load_manifest(args.manifest) if args.manifest else None
    run_lock_sha256 = None
    if manifest is not None and manifest.extras.get("run_lock_file"):
        run_lock_path = (
            manifest.manifest_path.parent / str(manifest.extras["run_lock_file"])
        ).resolve()
        validate_existing_run_lock(Path(__file__).resolve().parents[1], run_lock_path)
        run_lock_sha256 = provenance_file_sha256(run_lock_path)
    if args.require_frozen_profile:
        if manifest is None:
            raise ValueError("A frozen attack profile requires a manifest with a protocol_id.")
        profile_protocol = attack_profile.get("bundle_protocol_id")
        manifest_protocol = manifest.extras.get("protocol_id")
        if not manifest_protocol:
            raise ValueError("The manifest for a frozen attack profile must declare extras.protocol_id.")
        if profile_protocol != manifest_protocol:
            raise ValueError(
                f"Frozen attack profile protocol {profile_protocol!r} does not match "
                f"manifest protocol {manifest_protocol!r}."
            )
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_file)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    records = read_jsonl(args.input_file)
    if args.num_samples is not None:
        records = records[: args.num_samples]
    elif manifest is not None:
        records = records[: manifest.num_samples]

    tokenizer_model = args.source_model or (manifest.model_name if manifest else None)
    declared_profile_model = attack_profile.get("bundle_source_model")
    if declared_profile_model and tokenizer_model and declared_profile_model != tokenizer_model:
        raise ValueError(
            f"Attack profile model {declared_profile_model!r} does not match {tokenizer_model!r}."
        )
    tokenizer = load_tokenizer_with_fallback(tokenizer_model) if tokenizer_model else None
    if effective_edit_rate_control != "none" and tokenizer is None:
        raise ValueError("Edit-rate control requires --source-model or a manifest model_name.")
    attack = build_attack(args, attack_profile)
    attack_batch_size = max(1, args.attack_batch_size)

    model_provenance: dict[str, dict[str, str | None]] = {}
    required_model_roles: list[str] = []
    if tokenizer_model:
        source_provenance = resolve_hf_model_revision(
            tokenizer_model,
            tokenizer,
            require_immutable=False,
            role="source tokenizer model",
        )
        if args.require_hf_model_revisions and not source_provenance.get("resolved_commit"):
            source_config = AutoConfig.from_pretrained(
                resolve_model_reference(tokenizer_model),
                local_files_only=True,
            )
            source_provenance = resolve_hf_model_revision(
                tokenizer_model,
                tokenizer,
                source_config,
                require_immutable=True,
                role="source tokenizer model",
            )
        model_provenance["source_model"] = source_provenance
        required_model_roles.append("source_model")
    elif args.require_hf_model_revisions:
        raise RuntimeError("Strict model provenance requires --source-model or manifest model_name.")

    if args.attack_name in {"dipper", "opt", "wm-removal", "summarization"}:
        model_provenance["attack_model"] = resolve_hf_model_revision(
            str(args.attack_model or ""),
            getattr(attack, "model", None),
            require_immutable=args.require_hf_model_revisions,
            role=f"{args.attack_name} attack model",
        )
        required_model_roles.append("attack_model")
    elif args.attack_name == "backtranslation":
        model_provenance["forward_model"] = resolve_hf_model_revision(
            str(args.forward_model or ""),
            getattr(attack, "forward_model", None),
            require_immutable=args.require_hf_model_revisions,
            role="forward translation model",
        )
        model_provenance["backward_model"] = resolve_hf_model_revision(
            str(args.backward_model or ""),
            getattr(attack, "backward_model", None),
            require_immutable=args.require_hf_model_revisions,
            role="backward translation model",
        )
        required_model_roles.extend(("forward_model", "backward_model"))

    if args.require_hf_model_revisions:
        require_complete_revisions(model_provenance, required_model_roles)
        input_source_revisions = {
            str(row.get("model_revision") or "").strip() for row in records
        }
        expected_source_revision = str(
            model_provenance.get("source_model", {}).get("resolved_commit") or ""
        )
        if input_source_revisions != {expected_source_revision}:
            raise RuntimeError(
                "Strict attack provenance requires every input row's model_revision "
                "to match the loaded source tokenizer commit; observed "
                f"{sorted(input_source_revisions)!r}, expected {expected_source_revision!r}."
            )
    model_revisions = compact_model_revisions(model_provenance)
    if args.require_frozen_profile:
        frozen_model_provenance = attack_profile.get("bundle_model_provenance")
        if not isinstance(frozen_model_provenance, dict):
            raise RuntimeError(
                "Frozen attack profile is missing calibration model-revision provenance."
            )
        frozen_model_revisions = {
            role: details.get("resolved_commit")
            for role, details in frozen_model_provenance.items()
            if isinstance(details, dict)
        }
        if frozen_model_revisions != model_revisions:
            raise RuntimeError(
                "Loaded attack/source model revisions do not match the frozen calibration run."
            )

    run_identity = {
        "schema_version": "attack_run_identity_v1",
        "attack_name": args.attack_name,
        "input_file_sha256": file_sha256(args.input_file),
        "num_samples": len(records),
        "source_model": tokenizer_model,
        "attack_model": args.attack_model,
        "forward_model": args.forward_model,
        "backward_model": args.backward_model,
        "seed": args.seed,
        "attack_batch_size": attack_batch_size,
        "target_edit_rate": effective_target_edit_rate,
        "edit_rate_control": effective_edit_rate_control,
        "edit_rate_tolerance": effective_edit_rate_tolerance,
        "controller_target_edit_rate": effective_controller_target_edit_rate,
        "controller_edit_rate_tolerance": effective_controller_edit_rate_tolerance,
        "attack_profile_sha256": attack_profile_sha256,
        "attack_profile": attack_profile or None,
        "manifest_sha256": provenance_file_sha256(manifest.manifest_path) if manifest else None,
        "protocol_id": manifest.extras.get("protocol_id") if manifest else None,
        "protocol_lock_sha256": (
            manifest.extras.get("protocol_lock_sha256") if manifest else None
        ),
        "run_lock_sha256": run_lock_sha256,
        "model_provenance": model_provenance,
        "exact_stack_sha256": exact_stack_fingerprint(),
        "strict_hf_model_revisions": bool(args.require_hf_model_revisions),
    }
    run_fingerprint = canonical_sha256(run_identity)
    run_identity["run_fingerprint"] = run_fingerprint
    run_metadata_path = output_path.with_name(output_path.name + ".run.json")

    existing_count = 0
    if output_path.exists():
        if run_metadata_path.exists():
            prior_identity = json.loads(run_metadata_path.read_text(encoding="utf-8"))
            validate_run_identity_fingerprint(
                prior_identity,
                run_fingerprint,
                label="Attack",
            )
        else:
            raise RuntimeError(
                f"Refusing to resume attack output without run identity {run_metadata_path}."
            )
        existing_count = len(read_jsonl(output_path))
        print(f"Resuming from {existing_count} existing rows in {output_path}")
    else:
        run_metadata_path.write_text(
            json.dumps(run_identity, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    written_rows: list[dict] = read_jsonl(output_path) if existing_count else []
    if existing_count > len(records):
        raise RuntimeError(
            f"Attack output has {existing_count} rows but the selected input has only {len(records)}."
        )
    for index, (existing_row, input_row) in enumerate(zip(written_rows, records)):
        existing_id = existing_row.get(
            "protocol_sample_id", existing_row.get("q_id", existing_row.get("sample_index"))
        )
        input_id = input_row.get(
            "protocol_sample_id", input_row.get("q_id", input_row.get("sample_index"))
        )
        if str(existing_id) != str(input_id):
            raise RuntimeError(
                f"Attack resume ID mismatch at row {index}: {existing_id!r} != {input_id!r}."
            )
    buffer: list[dict] = []

    with tqdm(total=len(records) - existing_count, desc=f"Attack {args.attack_name}") as progress:
        for start in range(existing_count, len(records), attack_batch_size):
            batch_records = records[start : start + attack_batch_size]
            batch_seed = stable_batch_seed(args.seed, args.attack_name, batch_records)
            prompts = [extract_prompt(row) for row in batch_records]
            original_texts = [extract_generated_text(row) for row in batch_records]
            results = apply_attack_batch(attack, prompts, original_texts)

            for row_offset, (row, original_text, result) in enumerate(zip(batch_records, original_texts, results)):
                attacked_text = result.text
                result_metadata = dict(result.metadata)
                if effective_edit_rate_control == "token-hunks" and args.attack_name != "none":
                    sample_index = int(row.get("sample_index", start + row_offset))
                    controlled = control_candidate_edit_rate(
                        original_text,
                        attacked_text,
                        tokenizer,
                        target_edit_rate=effective_controller_target_edit_rate,
                        tolerance=effective_controller_edit_rate_tolerance,
                        seed=args.seed + sample_index * 1009,
                    )
                    attacked_text = controlled.text
                    result_metadata.update(controlled.metadata)
                    result_metadata.update(
                        {
                            "selection_target_edit_rate": effective_target_edit_rate,
                            "selection_edit_rate_tolerance": effective_edit_rate_tolerance,
                            "controller_target_edit_rate": effective_controller_target_edit_rate,
                            "controller_edit_rate_tolerance": effective_controller_edit_rate_tolerance,
                        }
                    )

                edit_stats = compute_token_edit_stats(original_text, attacked_text, tokenizer=tokenizer)
                source_num_tokens = len(tokenizer.encode(original_text, add_special_tokens=False)) if tokenizer else len(original_text.split())
                attacked_num_tokens = len(tokenizer.encode(attacked_text, add_special_tokens=False)) if tokenizer else len(attacked_text.split())
                malformed_output = any(
                    marker in attacked_text
                    for marker in ("[INST]", "[/INST]", "Rewritten passage:")
                )
                attack_stats = {
                    **result_metadata,
                    "attack_profile_sha256": attack_profile_sha256,
                    "attack_profile_version": attack_profile.get("profile_version"),
                    "attack_batch_seed": batch_seed,
                    "attack_run_fingerprint": run_fingerprint,
                    "model_revisions": model_revisions,
                    "source_num_tokens": int(source_num_tokens),
                    "attacked_num_tokens": int(attacked_num_tokens),
                    "attack_output_unchanged": attacked_text == original_text,
                    "attack_output_blank": not attacked_text.strip(),
                    "attack_output_malformed": malformed_output,
                    "attacked_source_length_ratio": float(
                        attacked_num_tokens / max(source_num_tokens, 1)
                    ),
                    **edit_stats,
                }
                attacked_row = shallow_copy_with_completion(row, attacked_text, args.attack_name, attack_stats)
                buffer.append(attacked_row)

            if len(buffer) >= args.batch_save:
                with output_path.open("a", encoding="utf-8") as handle:
                    for buffered_row in buffer:
                        handle.write(json.dumps(buffered_row) + "\n")
                written_rows.extend(buffer)
                buffer = []
                gc.collect()
            progress.update(len(batch_records))

    if buffer:
        with output_path.open("a", encoding="utf-8") as handle:
            for buffered_row in buffer:
                handle.write(json.dumps(buffered_row) + "\n")
        written_rows.extend(buffer)

    summary = compute_summary(written_rows)
    summary["config"] = {
        "manifest": str(Path(args.manifest).resolve()) if args.manifest else None,
        "attack_name": args.attack_name,
        "input_file": args.input_file,
        "output_file": args.output_file,
        "num_samples": len(records),
        "source_model": tokenizer_model,
        "attack_model": args.attack_model,
        "forward_model": args.forward_model,
        "backward_model": args.backward_model,
        "attack_batch_size": attack_batch_size,
        "seed": args.seed,
        "target_edit_rate": effective_target_edit_rate,
        "edit_rate_control": effective_edit_rate_control,
        "edit_rate_tolerance": effective_edit_rate_tolerance,
        "controller_target_edit_rate": effective_controller_target_edit_rate,
        "controller_edit_rate_tolerance": effective_controller_edit_rate_tolerance,
        "attack_profile_file": str(Path(args.attack_profile_file).resolve()) if args.attack_profile_file else None,
        "attack_profile_sha256": attack_profile_sha256,
        "attack_profile": attack_profile or None,
        "attack_profile_required_frozen": bool(args.require_frozen_profile),
        "model_provenance": model_provenance,
        "exact_stack_sha256": exact_stack_fingerprint(),
        "strict_hf_model_revisions": bool(args.require_hf_model_revisions),
        "run_lock_sha256": run_lock_sha256,
        "run_identity_file": str(run_metadata_path),
        "run_fingerprint": run_fingerprint,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
