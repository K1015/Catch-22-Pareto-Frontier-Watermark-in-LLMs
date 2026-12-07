"""Offline resolution and validation for frozen Hugging Face snapshots.

Strict experiment tracks point ``CATCH22_EXACT_STACK_FILE`` at a lock created
from an already-populated Hugging Face cache.  Runtime callers then replace
mutable repository aliases with the locked snapshot directory before invoking
Transformers or SentenceTransformers.  This module never contacts the Hub.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
import platform
import re
from pathlib import Path
from typing import Iterable


SCHEMA_VERSION = "catch22_hf_exact_stack_v1"
EXACT_STACK_FILE_ENV = "CATCH22_EXACT_STACK_FILE"
REQUIRE_EXACT_STACK_ENV = "CATCH22_REQUIRE_EXACT_STACK"
_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")


class ExactStackError(RuntimeError):
    """Raised when an exact-stack lock cannot be resolved or validated."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def path_sha256(path: str | Path) -> str:
    resource = Path(path).resolve()
    if resource.is_file():
        return file_sha256(resource)
    if not resource.is_dir():
        raise ExactStackError(f"Cannot hash missing runtime resource: {resource}")
    digest = hashlib.sha256()
    for item in sorted(resource.rglob("*")):
        if not item.is_file():
            continue
        relative = item.relative_to(resource).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        item_digest = bytes.fromhex(file_sha256(item))
        digest.update(item_digest)
    return digest.hexdigest()


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def exact_stack_required() -> bool:
    return _env_bool(REQUIRE_EXACT_STACK_ENV, False)


def _commit(value: object, *, label: str) -> str:
    text = str(value or "").strip().lower()
    if not _COMMIT_RE.fullmatch(text):
        raise ExactStackError(f"{label} is not a 40-hex immutable Hugging Face commit: {value!r}")
    return text


def _repo_cache_name(repo_id: str) -> str:
    return "models--" + repo_id.replace("/", "--")


def _cache_roots(cache_dir: str | Path) -> list[Path]:
    base = Path(cache_dir).expanduser().resolve()
    roots = [base]
    hub = base / "hub"
    if hub != base:
        roots.append(hub)
    return roots


def _snapshot_materialization_score(path: Path) -> tuple[int, int]:
    """Rank duplicate copies of one revision by locally available content.

    Hugging Face may populate both ``$HF_HOME`` and ``$HF_HOME/hub``.  If an
    interrupted download leaves the same revision in both layouts, selecting
    by pathname can bind the lock to the incomplete copy.  Counting resolved
    files and their materialized sizes prefers the usable local snapshot
    without reading model weights or consulting the network.
    """

    file_count = 0
    total_size = 0
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        file_count += 1
        total_size += item.stat().st_size
    return file_count, total_size


def _select_materialized_snapshot(paths: Iterable[Path]) -> Path:
    candidates = list(dict.fromkeys(Path(path).resolve() for path in paths))
    if not candidates:
        raise ExactStackError("Cannot select from an empty cached-snapshot set.")
    scores = [_snapshot_materialization_score(path) for path in candidates]
    best_score = max(scores)
    # Preserve cache-root discovery order for genuinely identical copies.
    return candidates[scores.index(best_score)]


def validate_exact_stack_spec(path: str | Path) -> dict:
    spec_path = Path(path).resolve()
    if not spec_path.is_file():
        raise ExactStackError(f"Exact-stack spec is missing: {spec_path}")
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ExactStackError(
            f"Exact-stack spec schema must be {SCHEMA_VERSION!r}, "
            f"not {payload.get('schema_version')!r}."
        )
    models = payload.get("models")
    if not isinstance(models, list) or not models:
        raise ExactStackError("Exact-stack spec must contain a non-empty models list.")
    seen: set[str] = set()
    for index, model in enumerate(models):
        if not isinstance(model, dict):
            raise ExactStackError(f"Exact-stack spec model {index} must be an object.")
        repo_id = str(model.get("repo_id") or "").strip()
        if not repo_id or repo_id in seen:
            raise ExactStackError(f"Exact-stack spec has a missing or duplicate repo_id: {repo_id!r}")
        if Path(repo_id).is_absolute() or ".." in Path(repo_id).parts:
            raise ExactStackError(f"Exact-stack repo_id is not a Hub identifier: {repo_id!r}")
        purposes = model.get("purposes")
        if not isinstance(purposes, list) or not purposes or not all(
            isinstance(value, str) and value.strip() for value in purposes
        ):
            raise ExactStackError(f"Exact-stack model {repo_id!r} must declare non-empty purposes.")
        allow_patterns = model.get("allow_patterns")
        if allow_patterns is not None and (
            not isinstance(allow_patterns, list)
            or not allow_patterns
            or not all(isinstance(value, str) and value.strip() for value in allow_patterns)
        ):
            raise ExactStackError(
                f"Exact-stack model {repo_id!r} has invalid allow_patterns."
            )
        seen.add(repo_id)
    runtime_packages = payload.get("runtime_packages")
    if not isinstance(runtime_packages, list) or not runtime_packages or not all(
        isinstance(value, str) and value.strip() for value in runtime_packages
    ):
        raise ExactStackError("Exact-stack spec must declare non-empty runtime_packages.")
    if len(runtime_packages) != len(set(runtime_packages)):
        raise ExactStackError("Exact-stack spec runtime_packages contains duplicates.")
    nltk_resources = payload.get("nltk_resources")
    if not isinstance(nltk_resources, dict) or not nltk_resources:
        raise ExactStackError("Exact-stack spec must declare non-empty nltk_resources.")
    for label, candidates in nltk_resources.items():
        if not isinstance(label, str) or not label.strip():
            raise ExactStackError("Exact-stack NLTK resource labels must be non-empty strings.")
        if not isinstance(candidates, list) or not candidates or not all(
            isinstance(value, str) and value.strip() for value in candidates
        ):
            raise ExactStackError(
                f"Exact-stack NLTK resource {label!r} must declare candidate relative paths."
            )
    return payload


def resolve_runtime_versions(packages: Iterable[str]) -> dict:
    package_versions: dict[str, str] = {}
    for package in packages:
        try:
            package_versions[str(package)] = metadata.version(str(package))
        except metadata.PackageNotFoundError as exc:
            raise ExactStackError(
                f"Required exact-stack runtime package is not installed: {package}"
            ) from exc
    return {
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
        },
        "packages": package_versions,
    }


def validate_runtime_versions(expected: object) -> dict:
    if not isinstance(expected, dict):
        raise ExactStackError("Exact-stack lock has no runtime version mapping.")
    expected_python = expected.get("python")
    expected_packages = expected.get("packages")
    if not isinstance(expected_python, dict) or not isinstance(expected_packages, dict):
        raise ExactStackError("Exact-stack runtime must contain python and packages mappings.")
    observed = resolve_runtime_versions(expected_packages)
    if observed != expected:
        raise ExactStackError(
            "Current Python/package runtime differs from the exact-stack lock: "
            f"expected={expected!r}, observed={observed!r}"
        )
    return observed


def resolve_nltk_resources(spec: dict) -> dict[str, dict[str, str]]:
    try:
        import nltk
    except ImportError as exc:
        raise ExactStackError("NLTK is required to bind exact-stack text resources.") from exc

    resolved: dict[str, dict[str, str]] = {}
    for label, candidates in spec["nltk_resources"].items():
        matches: list[Path] = []
        for root in nltk.data.path:
            root_path = Path(root).expanduser()
            for candidate in candidates:
                path = root_path / candidate
                if path.is_file() or path.is_dir():
                    matches.append(path.resolve())
        if not matches:
            raise ExactStackError(
                f"Required NLTK resource {label!r} is not staged; searched {list(candidates)!r}."
            )
        resource = sorted(set(matches), key=str)[0]
        resolved[str(label)] = {
            "path": str(resource),
            "sha256": path_sha256(resource),
        }
    return resolved


def validate_nltk_resources(expected: object) -> None:
    if not isinstance(expected, dict) or not expected:
        raise ExactStackError("Exact-stack lock has no frozen NLTK resources.")
    for label, entry in expected.items():
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ExactStackError(f"Invalid exact-stack NLTK resource entry: {label!r}")
        path = Path(str(entry["path"])).expanduser()
        if not path.is_absolute() or (not path.is_file() and not path.is_dir()):
            raise ExactStackError(f"Frozen NLTK resource is missing: {label!r} at {path}")
        if path_sha256(path) != str(entry["sha256"]):
            raise ExactStackError(f"Frozen NLTK resource changed: {label!r} at {path}")


def resolve_cached_snapshot(cache_dir: str | Path, repo_id: str) -> tuple[Path, str]:
    """Resolve one repository to a unique immutable local snapshot.

    A valid ``refs/main`` wins when present.  Without it, exactly one commit
    across the supported cache layouts is accepted.  Multiple commits are
    deliberately rejected instead of guessing by timestamp.
    """

    repo_name = _repo_cache_name(repo_id)
    snapshot_paths: dict[str, list[Path]] = {}
    main_refs: dict[str, list[Path]] = {}
    found_repo_dirs: list[Path] = []
    for cache_root in _cache_roots(cache_dir):
        repo_dir = cache_root / repo_name
        if not repo_dir.is_dir():
            continue
        found_repo_dirs.append(repo_dir)
        snapshots_dir = repo_dir / "snapshots"
        if snapshots_dir.is_dir():
            for path in snapshots_dir.iterdir():
                if not path.is_dir() or not _COMMIT_RE.fullmatch(path.name):
                    continue
                snapshot_paths.setdefault(path.name.lower(), []).append(path.resolve())
        ref_path = repo_dir / "refs" / "main"
        if ref_path.is_file():
            revision = _commit(ref_path.read_text(encoding="utf-8").strip(), label=f"{repo_id} refs/main")
            target = snapshots_dir / revision
            if not target.is_dir():
                raise ExactStackError(
                    f"Cached refs/main for {repo_id!r} points to missing snapshot {target}."
                )
            main_refs.setdefault(revision, []).append(target.resolve())

    if main_refs:
        if len(main_refs) != 1:
            raise ExactStackError(
                f"Conflicting cached refs/main revisions for {repo_id!r}: {sorted(main_refs)}"
            )
        revision = next(iter(main_refs))
        return _select_materialized_snapshot(main_refs[revision]), revision
    if len(snapshot_paths) == 1:
        revision = next(iter(snapshot_paths))
        return _select_materialized_snapshot(snapshot_paths[revision]), revision
    if not snapshot_paths:
        searched = found_repo_dirs or [root / repo_name for root in _cache_roots(cache_dir)]
        raise ExactStackError(
            f"No immutable cached snapshot found for {repo_id!r}; searched "
            + ", ".join(str(path) for path in searched)
        )
    raise ExactStackError(
        f"Multiple cached snapshots exist for {repo_id!r} without one unambiguous refs/main: "
        f"{sorted(snapshot_paths)}"
    )


def build_exact_stack_lock(
    spec_path: str | Path,
    cache_dir: str | Path,
) -> dict:
    spec_path = Path(spec_path).resolve()
    cache_dir = Path(cache_dir).expanduser().resolve()
    spec = validate_exact_stack_spec(spec_path)
    models: dict[str, dict] = {}
    for model in spec["models"]:
        repo_id = str(model["repo_id"])
        snapshot_path, revision = resolve_cached_snapshot(cache_dir, repo_id)
        models[repo_id] = {
            "repo_id": repo_id,
            "revision": revision,
            "snapshot_path": str(snapshot_path),
            "purposes": list(model["purposes"]),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "spec_sha256": file_sha256(spec_path),
        "cache_dir": str(cache_dir),
        "runtime": resolve_runtime_versions(spec["runtime_packages"]),
        "nltk_resources": resolve_nltk_resources(spec),
        "models": models,
    }


def _validate_entry(repo_id: str, entry: object) -> dict:
    if not isinstance(entry, dict):
        raise ExactStackError(f"Exact-stack entry for {repo_id!r} must be an object.")
    if str(entry.get("repo_id") or "") != repo_id:
        raise ExactStackError(f"Exact-stack entry key/repo_id mismatch for {repo_id!r}.")
    revision = _commit(entry.get("revision"), label=f"{repo_id} revision")
    raw_path = str(entry.get("snapshot_path") or "")
    snapshot = Path(raw_path).expanduser()
    if not snapshot.is_absolute():
        raise ExactStackError(f"Exact-stack snapshot path for {repo_id!r} must be absolute: {raw_path!r}")
    snapshot = snapshot.resolve()
    if not snapshot.is_dir():
        raise ExactStackError(f"Exact-stack snapshot is missing for {repo_id!r}: {snapshot}")
    if snapshot.name.lower() != revision or snapshot.parent.name != "snapshots":
        raise ExactStackError(
            f"Exact-stack snapshot path/revision mismatch for {repo_id!r}: {snapshot} vs {revision}"
        )
    expected_repo_dir = _repo_cache_name(repo_id)
    if snapshot.parent.parent.name != expected_repo_dir:
        raise ExactStackError(
            f"Exact-stack snapshot path does not belong to {repo_id!r}: {snapshot}"
        )
    purposes = entry.get("purposes")
    if not isinstance(purposes, list) or not purposes:
        raise ExactStackError(f"Exact-stack entry for {repo_id!r} has no purposes.")
    return {
        "repo_id": repo_id,
        "revision": revision,
        "snapshot_path": str(snapshot),
        "purposes": list(purposes),
    }


def validate_exact_stack_file(
    path: str | Path,
    *,
    required_models: Iterable[str] = (),
    spec_path: str | Path | None = None,
    validate_runtime: bool = False,
) -> dict:
    lock_path = Path(path).resolve()
    if not lock_path.is_file():
        raise ExactStackError(f"Exact-stack lock is missing: {lock_path}")
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ExactStackError(
            f"Exact-stack lock schema must be {SCHEMA_VERSION!r}, "
            f"not {payload.get('schema_version')!r}."
        )
    cache_dir = Path(str(payload.get("cache_dir") or "")).expanduser()
    if not cache_dir.is_absolute():
        raise ExactStackError("Exact-stack lock cache_dir must be absolute.")
    models = payload.get("models")
    if not isinstance(models, dict) or not models:
        raise ExactStackError("Exact-stack lock must contain a non-empty models mapping.")
    normalized = {repo_id: _validate_entry(str(repo_id), entry) for repo_id, entry in models.items()}
    allowed_cache_roots = _cache_roots(cache_dir)
    for repo_id, entry in normalized.items():
        snapshot = Path(entry["snapshot_path"])
        if not any(root == snapshot or root in snapshot.parents for root in allowed_cache_roots):
            raise ExactStackError(
                f"Exact-stack snapshot for {repo_id!r} is outside locked cache_dir {cache_dir}: {snapshot}"
            )
    missing = sorted(set(required_models) - set(normalized))
    if missing:
        raise ExactStackError("Exact-stack lock is missing required models: " + ", ".join(missing))
    if spec_path is not None:
        spec = validate_exact_stack_spec(spec_path)
        if payload.get("spec_sha256") != file_sha256(spec_path):
            raise ExactStackError("Exact-stack lock does not match the current spec hash.")
        expected = {str(item["repo_id"]) for item in spec["models"]}
        if set(normalized) != expected:
            raise ExactStackError(
                "Exact-stack lock model set differs from the current spec: "
                f"missing={sorted(expected - set(normalized))}, extra={sorted(set(normalized) - expected)}"
            )
        if set(payload.get("runtime", {}).get("packages", {})) != set(spec["runtime_packages"]):
            raise ExactStackError("Exact-stack lock runtime package set differs from the current spec.")
        if set(payload.get("nltk_resources", {})) != set(spec["nltk_resources"]):
            raise ExactStackError("Exact-stack lock NLTK resource set differs from the current spec.")
    if validate_runtime:
        validate_runtime_versions(payload.get("runtime"))
        validate_nltk_resources(payload.get("nltk_resources"))
    return {
        **payload,
        "cache_dir": str(cache_dir.resolve()),
        "models": normalized,
        "lock_path": str(lock_path),
        "lock_sha256": file_sha256(lock_path),
    }


def _logical_repo_id(model_name: str) -> str:
    suffix = "::tokenizer"
    return model_name[: -len(suffix)] if model_name.endswith(suffix) else model_name


def resolve_model_reference(
    model_name: str,
    *,
    lock_path: str | Path | None = None,
    required: bool | None = None,
) -> str:
    """Return the locked local snapshot for ``model_name`` when configured."""

    requested = str(model_name or "").strip()
    if not requested:
        raise ExactStackError("Cannot resolve an empty Hugging Face model identifier.")
    strict = exact_stack_required() if required is None else bool(required)
    configured = str(lock_path or os.environ.get(EXACT_STACK_FILE_ENV, "")).strip()
    if not configured:
        if strict:
            raise ExactStackError(
                f"{REQUIRE_EXACT_STACK_ENV}=1 requires {EXACT_STACK_FILE_ENV} to name a lock file."
            )
        return requested

    lock = validate_exact_stack_file(configured, validate_runtime=strict)
    logical = _logical_repo_id(requested)
    entry = lock["models"].get(logical)
    requested_path = Path(requested).expanduser()
    if entry is None and requested_path.exists():
        resolved_requested = str(requested_path.resolve())
        matches = [
            value for value in lock["models"].values()
            if value["snapshot_path"] == resolved_requested
        ]
        if len(matches) == 1:
            entry = matches[0]
    if entry is None:
        if strict:
            raise ExactStackError(
                f"Hugging Face model {requested!r} is not bound by exact-stack lock {configured}."
            )
        return requested
    return str(entry["snapshot_path"])


def frozen_revision(model_name: str, *, lock_path: str | Path | None = None) -> str | None:
    """Return the locked revision for a logical model name, if configured."""

    configured = str(lock_path or os.environ.get(EXACT_STACK_FILE_ENV, "")).strip()
    if not configured:
        return None
    lock = validate_exact_stack_file(configured)
    entry = lock["models"].get(_logical_repo_id(str(model_name)))
    return str(entry["revision"]) if entry else None


def exact_stack_fingerprint(
    *,
    lock_path: str | Path | None = None,
    required: bool | None = None,
) -> str | None:
    """Return the validated exact-stack lock hash for run identities."""

    strict = exact_stack_required() if required is None else bool(required)
    configured = str(lock_path or os.environ.get(EXACT_STACK_FILE_ENV, "")).strip()
    if not configured:
        if strict:
            raise ExactStackError(
                f"{REQUIRE_EXACT_STACK_ENV}=1 requires {EXACT_STACK_FILE_ENV} to name a lock file."
            )
        return None
    return str(validate_exact_stack_file(configured, validate_runtime=strict)["lock_sha256"])
