"""Resolve immutable Hugging Face revisions from already-loaded components.

The helpers in this module deliberately do not contact the Hub.  Transformers
records the resolved repository commit on configs/tokenizers and in snapshot
cache paths; strict experiment tracks can therefore fail closed after loading
instead of silently recording a mutable model alias.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable


_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SNAPSHOT_RE = re.compile(r"(?:^|[/\\])snapshots[/\\]([0-9a-fA-F]{40})(?:[/\\]|$)")


def canonical_sha256(value: object) -> str:
    """Hash a JSON-compatible value with a stable canonical encoding."""

    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_run_identity_fingerprint(
    identity: object,
    expected_fingerprint: str,
    *,
    label: str,
) -> None:
    """Reject malformed, tampered, or configuration-mismatched sidecars."""

    if not isinstance(identity, dict):
        raise RuntimeError(f"{label} run identity must be a JSON object.")
    observed = identity.get("run_fingerprint")
    payload = {key: value for key, value in identity.items() if key != "run_fingerprint"}
    if observed != canonical_sha256(payload):
        raise RuntimeError(f"{label} run identity is internally inconsistent.")
    if observed != expected_fingerprint:
        raise RuntimeError(
            f"Refusing to resume {label.lower()} output produced by a different "
            "input/model revision/configuration."
        )


def _valid_commit(value: object) -> str | None:
    text = str(value or "").strip()
    return text.lower() if _COMMIT_RE.fullmatch(text) else None


def _snapshot_commit(value: object) -> str | None:
    text = str(value or "").strip()
    match = _SNAPSHOT_RE.search(text)
    return match.group(1).lower() if match else None


def _component_commits(component: object | None) -> set[str]:
    if component is None:
        return set()

    candidates: list[object] = []
    for attribute in ("_commit_hash", "commit_hash", "name_or_path"):
        candidates.append(getattr(component, attribute, None))

    config = getattr(component, "config", None)
    if config is not None:
        for attribute in ("_commit_hash", "commit_hash", "name_or_path"):
            candidates.append(getattr(config, attribute, None))

    init_kwargs = getattr(component, "init_kwargs", None)
    if isinstance(init_kwargs, dict):
        candidates.extend(
            init_kwargs.get(key)
            for key in ("_commit_hash", "commit_hash", "name_or_path")
        )

    commits: set[str] = set()
    for candidate in candidates:
        direct = _valid_commit(candidate)
        snapshot = _snapshot_commit(candidate)
        if direct:
            commits.add(direct)
        if snapshot:
            commits.add(snapshot)
    return commits


def resolve_hf_model_revision(
    requested_identifier: str,
    *components: object | None,
    require_immutable: bool = False,
    role: str = "model",
) -> dict[str, str | None]:
    """Return the one immutable commit observed on loaded HF components.

    Conflicting commits are always rejected because a model/tokenizer pair from
    different snapshots cannot be represented by one trustworthy revision.  A
    missing commit remains permitted for legacy workflows, but strict tracks use
    ``require_immutable=True`` and fail closed.
    """

    requested = str(requested_identifier or "").strip()
    commits: set[str] = set()
    identifier_commit = _snapshot_commit(requested)
    if identifier_commit:
        commits.add(identifier_commit)
    for component in components:
        commits.update(_component_commits(component))

    if len(commits) > 1:
        raise RuntimeError(
            f"Conflicting immutable Hugging Face commits for {role} {requested!r}: "
            f"{sorted(commits)}"
        )
    resolved = next(iter(commits), None)
    if require_immutable and resolved is None:
        raise RuntimeError(
            f"Could not resolve an immutable Hugging Face commit for {role} "
            f"{requested!r}; strict model provenance refuses to continue."
        )
    return {
        "requested_identifier": requested,
        "resolved_commit": resolved,
    }


def compact_model_revisions(provenance: dict[str, dict[str, str | None]]) -> dict[str, str | None]:
    """Extract a concise role-to-commit mapping for summaries and rows."""

    return {
        role: details.get("resolved_commit")
        for role, details in sorted(provenance.items())
    }


def require_complete_revisions(
    provenance: dict[str, dict[str, str | None]],
    required_roles: Iterable[str],
) -> None:
    """Validate that every required role has one immutable commit."""

    missing = [
        role
        for role in required_roles
        if role not in provenance or not provenance[role].get("resolved_commit")
    ]
    if missing:
        raise RuntimeError(
            "Strict model provenance is missing immutable revisions for: "
            + ", ".join(sorted(missing))
        )


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
