from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from common.exact_stack import (
    ExactStackError,
    file_sha256,
    resolve_model_reference,
    validate_exact_stack_file,
    validate_exact_stack_spec,
)


DEFAULT_MODELS = (
    "facebook/opt-2.7b",
    "facebook/bart-large-cnn",
    "kalpeshk2011/dipper-paraphraser-xxl",
    "Helsinki-NLP/opus-mt-en-fr",
    "Helsinki-NLP/opus-mt-fr-en",
    "sentence-transformers/all-mpnet-base-v2",
    "roberta-large",
    "hkunlp/instructor-large",
    "google/t5-v1_1-xxl",
)


def _load_nltk():
    try:
        import nltk
    except ImportError as exc:
        raise RuntimeError("NLTK is required for staging attack assets.") from exc
    return nltk


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def snapshot_download(repo_id: str, cache_dir: str, allow_patterns: list[str] | None = None) -> str:
    try:
        from huggingface_hub import snapshot_download as hf_snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required for staging attack assets.") from exc
    return hf_snapshot_download(
        repo_id=repo_id,
        cache_dir=cache_dir,
        resume_download=True,
        allow_patterns=allow_patterns,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage attack models and NLTK assets for offline runs.")
    parser.add_argument("--hf-cache", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--exact-stack-spec", default=None)
    parser.add_argument(
        "--exact-stack-file",
        default=os.environ.get("CATCH22_EXACT_STACK_FILE"),
    )
    return parser.parse_args()


def _model_specs(spec_path: str | None) -> list[dict]:
    if not spec_path:
        return [{"repo_id": repo_id} for repo_id in DEFAULT_MODELS]
    spec = validate_exact_stack_spec(spec_path)
    return [dict(model) for model in spec["models"]]


def _require_nltk_resource(label: str, candidates: tuple[str, ...]) -> None:
    # NLTK 3.8.1 resolves paths beginning with ``tokenizers/punkt`` through its
    # PY3 compatibility decorator, which maps ``tokenizers/punkt_tab`` to
    # ``tokenizers/punkt/PY3_tab``. Inspect NLTK's configured data roots
    # directly, matching the exact-stack resolver.
    for root in _load_nltk().data.path:
        root_path = Path(root).expanduser()
        for candidate in candidates:
            resource = root_path / candidate
            if resource.is_file() or resource.is_dir():
                return
    raise RuntimeError(f"Frozen staging requires the pre-staged NLTK resource {label!r}.")


def main() -> None:
    args = parse_args()
    nltk = _load_nltk()
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_specs = _model_specs(args.exact_stack_spec)
    required_models = [str(model["repo_id"]) for model in model_specs]
    strict = _env_bool("CATCH22_REQUIRE_EXACT_STACK") or _env_bool("REQUIRE_EXACT_STACK")
    if args.exact_stack_file:
        lock = validate_exact_stack_file(
            args.exact_stack_file,
            required_models=required_models,
            spec_path=args.exact_stack_spec,
            validate_runtime=strict,
        )
        assets = {
            repo_id: resolve_model_reference(
                repo_id,
                lock_path=args.exact_stack_file,
                required=True,
            )
            for repo_id in required_models
        }
        revisions = {
            repo_id: lock["models"][repo_id]["revision"] for repo_id in required_models
        }
    else:
        if strict:
            raise ExactStackError("Strict asset staging requires --exact-stack-file.")
        assets = {
            str(model["repo_id"]): snapshot_download(
                str(model["repo_id"]),
                args.hf_cache,
                allow_patterns=list(model["allow_patterns"])
                if model.get("allow_patterns")
                else None,
            )
            for model in model_specs
        }
        revisions = None

    if strict:
        _require_nltk_resource("punkt", ("tokenizers/punkt", "tokenizers/punkt.zip"))
        _require_nltk_resource("punkt_tab", ("tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"))
        _require_nltk_resource("wordnet", ("corpora/wordnet", "corpora/wordnet.zip"))
        _require_nltk_resource("omw-1.4", ("corpora/omw-1.4", "corpora/omw-1.4.zip"))
    else:
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)

    summary = {
        "hf_cache": str(Path(args.hf_cache).expanduser().resolve()),
        "mode": "offline_exact_stack" if args.exact_stack_file else "bootstrap",
        "exact_stack_file": str(Path(args.exact_stack_file).resolve()) if args.exact_stack_file else None,
        "exact_stack_sha256": file_sha256(args.exact_stack_file) if args.exact_stack_file else None,
        "assets": assets,
        "revisions": revisions,
        "nltk": ["punkt", "punkt_tab", "wordnet", "omw-1.4"],
    }
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
