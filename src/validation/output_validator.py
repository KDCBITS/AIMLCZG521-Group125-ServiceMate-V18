"""Format & Business-Rule Output Validator with 3-Tier Recovery Strategy (Task 2c).

Tier 1: Deterministic JSON extraction/repair (strips markdown fences, extracts balanced braces, fixes trailing commas).
Tier 2: Targeted self-correction re-prompt to the LLM with exact schema/business-rule error messages (up to 2 retries).
Tier 3: Safe graceful fallback returning a clarification request (never crashes or hallucinates).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.validation.schemas import (
    MUTATING_INTENTS,
    VALID_INTENTS,
    ExtractedSlots,
    ReActAction,
    TurnUnderstanding,
)


@dataclass
class ValidationResult:
    valid: bool
    parsed: Any = None
    errors: List[str] = field(default_factory=list)
    tier_used: str = "tier0_direct"  # tier0_direct | tier1_json_repair | tier2_llm_retry | tier3_fallback
    retries: int = 0


def repair_and_parse_json(raw_text: str) -> Tuple[Optional[Dict[str, Any]], bool, Optional[str]]:
    """Attempts direct JSON parse, then Tier-1 deterministic repair.

    Returns (parsed_dict, was_repaired, error_msg).
    """
    text = (raw_text or "").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, False, None
        return None, False, "Top-level JSON must be an object."
    except json.JSONDecodeError:
        pass

    # Tier-1 Repair: strip markdown code fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    # Extract outermost {...}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        # Remove trailing commas before } or ]
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, True, None
        except json.JSONDecodeError as exc:
            return None, True, f"JSON decode error after repair: {exc}"
    return None, True, "No valid JSON object found in model output."


def validate_turn_understanding_dict(data: Dict[str, Any]) -> Tuple[Optional[TurnUnderstanding], List[str]]:
    """Checks both structural schema AND Library domain business rules."""
    errors: List[str] = []

    intents = data.get("intents")
    if not isinstance(intents, list) or not intents:
        errors.append("'intents' must be a non-empty list.")
        intents = []
    else:
        bad = [i for i in intents if i not in VALID_INTENTS]
        if bad:
            errors.append(f"Unknown intent(s): {bad}. Must be in {sorted(VALID_INTENTS)}.")

    raw_slots = data.get("slots", {})
    if not isinstance(raw_slots, dict):
        errors.append("'slots' must be a JSON object.")
        raw_slots = {}
    slots = ExtractedSlots.from_dict(raw_slots)

    # Domain format rules (regex validation for synthetic library IDs)
    if slots.book_id and not re.match(r"^BK-\d{3,}$", slots.book_id, re.IGNORECASE):
        errors.append(f"Invalid book_id format '{slots.book_id}' (expected BK-NNN).")
    if slots.reservation_id and not re.match(r"^RES-\d{3,}$", slots.reservation_id, re.IGNORECASE):
        errors.append(f"Invalid reservation_id format '{slots.reservation_id}' (expected RES-NNN).")
    if slots.loan_id and not re.match(r"^LN-\d{3,}$", slots.loan_id, re.IGNORECASE):
        errors.append(f"Invalid loan_id format '{slots.loan_id}' (expected LN-NNN).")
    if slots.isbn and not re.match(r"^(97[89]-?)?\d{9,10}[\dX]$", slots.isbn.replace("-", "")):
        errors.append(f"Invalid ISBN format '{slots.isbn}'.")

    # Business rule: mutating intents must flag requires_confirmation=True
    requires_confirmation = bool(data.get("requires_confirmation", False))
    if any(i in MUTATING_INTENTS for i in intents) and not requires_confirmation:
        errors.append("Business rule violation: mutating intent detected but requires_confirmation=false.")

    # Business rule: out_of_scope consistency
    is_oos = bool(data.get("is_out_of_scope", False))
    if "out_of_scope" in intents and not is_oos:
        is_oos = True
    if is_oos and "out_of_scope" not in intents:
        intents = ["out_of_scope"]

    # Confidence bounds check
    try:
        conf = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        errors.append("'confidence' must be numeric in [0.0, 1.0].")
        conf = 0.0
    if not (0.0 <= conf <= 1.0):
        errors.append(f"'confidence'={conf} out of range [0.0, 1.0].")

    missing_slots = data.get("missing_slots", [])
    if not isinstance(missing_slots, list):
        errors.append("'missing_slots' must be a list of strings.")
        missing_slots = []

    if errors:
        return None, errors

    parsed = TurnUnderstanding(
        reasoning=str(data.get("reasoning", "")),
        intents=intents,
        slots=slots,
        missing_slots=[str(x) for x in missing_slots],
        is_multi_request=bool(data.get("is_multi_request", len(intents) > 1)) or len(intents) > 1,
        is_out_of_scope=is_oos,
        refusal_reason=data.get("refusal_reason"),
        requires_confirmation=requires_confirmation,
        confidence=conf,
    )
    return parsed, []


def validate_with_recovery(
    raw_output: str,
    *,
    retry_fn: Optional[Callable[[str], str]] = None,
    max_retries: int = 2,
) -> ValidationResult:
    """Runs validation + 3-tier recovery for TurnUnderstanding outputs."""
    obj, repaired, err = repair_and_parse_json(raw_output)
    if obj is not None:
        parsed, val_errors = validate_turn_understanding_dict(obj)
        if parsed is not None:
            return ValidationResult(
                valid=True,
                parsed=parsed,
                errors=[],
                tier_used="tier1_json_repair" if repaired else "tier0_direct",
                retries=0,
            )
        all_errors = val_errors
    else:
        all_errors = [err or "Invalid JSON"]

    # Tier 2: Targeted LLM self-correction re-prompt
    if retry_fn is not None:
        for attempt in range(1, max_retries + 1):
            feedback = (
                "Your previous JSON output failed validation with these exact errors:\n- "
                + "\n- ".join(all_errors)
                + "\nFix all issues and return ONLY a valid JSON object matching the schema."
            )
            corrected_raw = retry_fn(feedback)
            obj2, _, err2 = repair_and_parse_json(corrected_raw)
            if obj2 is not None:
                parsed2, val_errors2 = validate_turn_understanding_dict(obj2)
                if parsed2 is not None:
                    return ValidationResult(
                        valid=True,
                        parsed=parsed2,
                        errors=[],
                        tier_used="tier2_llm_retry",
                        retries=attempt,
                    )
                all_errors = val_errors2
            else:
                all_errors = [err2 or "Invalid JSON on retry"]

    # Tier 3: Safe deterministic fallback (never crashes or mutates DB)
    fallback = TurnUnderstanding(
        reasoning="Fallback triggered after validation failures; requesting clarification safely.",
        intents=["search_book"],
        slots=ExtractedSlots(),
        missing_slots=["clarification"],
        is_multi_request=False,
        is_out_of_scope=False,
        requires_confirmation=False,
        confidence=0.0,
    )
    return ValidationResult(
        valid=False,
        parsed=fallback,
        errors=all_errors,
        tier_used="tier3_fallback",
        retries=max_retries if retry_fn else 0,
    )


def validate_react_step(raw_output: str, allowed_tools: List[str]) -> Tuple[Optional[ReActAction], List[str], bool]:
    """Validates a single ReAct JSON step against allowed tools."""
    obj, repaired, err = repair_and_parse_json(raw_output)
    if obj is None:
        return None, [err or "Unparseable ReAct JSON"], repaired

    action = str(obj.get("action", "")).strip()
    thought = str(obj.get("thought", "")).strip()
    if not action:
        return None, ["Missing 'action' field in ReAct output."], repaired

    if action == "FINAL_ANSWER":
        ans = obj.get("final_answer")
        if not ans or not isinstance(ans, str):
            return None, ["FINAL_ANSWER requires non-empty string 'final_answer'."], repaired
        return ReActAction(thought=thought, action="FINAL_ANSWER", final_answer=ans.strip()), [], repaired

    if action not in allowed_tools:
        return None, [f"Tool '{action}' is not in allowed tools: {allowed_tools}"], repaired

    action_input = obj.get("action_input", {})
    if not isinstance(action_input, dict):
        return None, ["'action_input' must be a JSON object."], repaired

    return ReActAction(thought=thought, action=action, action_input=action_input), [], repaired
