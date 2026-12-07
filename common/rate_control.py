from __future__ import annotations

import difflib
import hashlib
from dataclasses import dataclass
from typing import Sequence

from common.io_utils import levenshtein_distance


RATE_CONTROLLER_VERSION = "token_hunk_projection_v1"


@dataclass(frozen=True)
class EditRateControlResult:
    text: str
    metadata: dict


def _edit_rate(source_ids: Sequence[int], attacked_ids: Sequence[int]) -> float:
    distance = levenshtein_distance(source_ids, attacked_ids)
    return float(distance / max(len(source_ids), len(attacked_ids), 1))


def _decode(tokenizer, token_ids: Sequence[int]) -> str:
    kwargs = {"skip_special_tokens": True}
    try:
        return tokenizer.decode(
            list(token_ids),
            clean_up_tokenization_spaces=False,
            **kwargs,
        ).strip()
    except TypeError:
        return tokenizer.decode(list(token_ids), **kwargs).strip()


def _stable_hunk_order(seed: int, hunks: Sequence[tuple[str, int, int, int, int]]) -> list[int]:
    def key(index: int) -> bytes:
        payload = f"{seed}|{index}|{hunks[index]}".encode("utf-8")
        return hashlib.sha256(payload).digest()

    return sorted(range(len(hunks)), key=key)


def _materialize_ids(
    source_ids: Sequence[int],
    candidate_ids: Sequence[int],
    opcodes: Sequence[tuple[str, int, int, int, int]],
    selected_hunks: set[int],
) -> list[int]:
    output: list[int] = []
    hunk_index = 0
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            output.extend(source_ids[i1:i2])
            continue
        if hunk_index in selected_hunks:
            output.extend(candidate_ids[j1:j2])
        else:
            output.extend(source_ids[i1:i2])
        hunk_index += 1
    return output


def control_candidate_edit_rate(
    original_text: str,
    candidate_text: str,
    tokenizer,
    *,
    target_edit_rate: float,
    tolerance: float = 0.02,
    seed: int = 1234,
) -> EditRateControlResult:
    """Project an attack candidate onto a frozen token-edit budget.

    The controller uses only the source text, candidate text, tokenizer, target
    rate, and seed. It never reads watermark detector outputs. Whole alignment
    hunks are retained or discarded, which is less exact than arbitrary token
    surgery but preserves more local fluency.
    """

    if not 0.0 <= target_edit_rate <= 1.0:
        raise ValueError("target_edit_rate must lie in [0, 1].")
    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative.")

    source_ids = tokenizer.encode(original_text, add_special_tokens=False)
    candidate_ids = tokenizer.encode(candidate_text, add_special_tokens=False)
    candidate_rate = _edit_rate(source_ids, candidate_ids)

    base_metadata = {
        "edit_rate_controller": RATE_CONTROLLER_VERSION,
        "target_edit_rate": float(target_edit_rate),
        "edit_rate_tolerance": float(tolerance),
        "uncontrolled_candidate_edit_rate": float(candidate_rate),
        "controller_seed": int(seed),
    }

    if candidate_rate <= target_edit_rate + tolerance:
        error = abs(candidate_rate - target_edit_rate)
        return EditRateControlResult(
            text=candidate_text,
            metadata={
                **base_metadata,
                "controlled_edit_rate": float(candidate_rate),
                "absolute_target_error": float(error),
                "within_target_tolerance": bool(error <= tolerance),
                "controller_action": "candidate_unchanged",
                "selected_edit_hunks": None,
                "total_edit_hunks": None,
            },
        )

    matcher = difflib.SequenceMatcher(a=source_ids, b=candidate_ids, autojunk=False)
    opcodes = matcher.get_opcodes()
    hunks = [opcode for opcode in opcodes if opcode[0] != "equal"]
    if not hunks:
        return EditRateControlResult(
            text=original_text,
            metadata={
                **base_metadata,
                "controlled_edit_rate": 0.0,
                "absolute_target_error": float(target_edit_rate),
                "within_target_tolerance": bool(target_edit_rate <= tolerance),
                "controller_action": "no_edit_hunks",
                "selected_edit_hunks": 0,
                "total_edit_hunks": 0,
            },
        )

    order = _stable_hunk_order(seed, hunks)
    estimated_budget = max(1, round(target_edit_rate * max(len(source_ids), 1)))
    selected: set[int] = set()
    estimated_cost = 0
    for index in order:
        _, i1, i2, j1, j2 = hunks[index]
        hunk_cost = max(i2 - i1, j2 - j1, 1)
        current_error = abs(estimated_cost - estimated_budget)
        proposed_error = abs(estimated_cost + hunk_cost - estimated_budget)
        if proposed_error < current_error:
            selected.add(index)
            estimated_cost += hunk_cost

    def materialize(selection: set[int]) -> list[int]:
        return _materialize_ids(source_ids, candidate_ids, opcodes, selection)

    controlled_ids = materialize(selected)
    controlled_rate = _edit_rate(source_ids, controlled_ids)
    controlled_error = abs(controlled_rate - target_edit_rate)

    # One deterministic local-search pass corrects the rough hunk-cost budget.
    # Ties keep the earlier selection so repeated runs are stable.
    for index in order:
        proposed = set(selected)
        if index in proposed:
            proposed.remove(index)
        else:
            proposed.add(index)
        proposed_ids = materialize(proposed)
        proposed_rate = _edit_rate(source_ids, proposed_ids)
        proposed_error = abs(proposed_rate - target_edit_rate)
        if proposed_error + 1e-12 < controlled_error:
            selected = proposed
            controlled_ids = proposed_ids
            controlled_rate = proposed_rate
            controlled_error = proposed_error

    controlled_text = _decode(tokenizer, controlled_ids) if controlled_ids else ""
    if not controlled_text:
        controlled_text = original_text
    roundtrip_ids = tokenizer.encode(controlled_text, add_special_tokens=False)
    roundtrip_rate = _edit_rate(source_ids, roundtrip_ids)
    roundtrip_error = abs(roundtrip_rate - target_edit_rate)

    return EditRateControlResult(
        text=controlled_text,
        metadata={
            **base_metadata,
            "controlled_edit_rate": float(roundtrip_rate),
            "absolute_target_error": float(roundtrip_error),
            "within_target_tolerance": bool(roundtrip_error <= tolerance),
            "controller_action": "projected_alignment_hunks",
            "selected_edit_hunks": len(selected),
            "total_edit_hunks": len(hunks),
        },
    )
