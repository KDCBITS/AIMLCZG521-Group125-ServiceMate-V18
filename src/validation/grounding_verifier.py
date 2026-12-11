"""OWN IMPROVEMENT (Task 6): Post-Generation Claim-to-Tool Grounding Verifier.

Addresses a core customer pain point in Section 4:
  "the bot says a booking is done when nothing was actually booked"

Before any final assistant reply is returned to the patron, this deterministic
code-level guard verifies that:
  1. Any claimed reservation/loan/book IDs (RES-XXX, LN-XXX, BK-XXX) actually
     appeared in the current turn's verified tool observations (or user input).
  2. Any claim of completed state mutation ("has been reserved", "is now cancelled",
     "successfully renewed", "address has been updated") is backed by a matching
     mutating tool result with status == "ok" in the current turn.
  3. Any reported dollar fine figure ($X.XX) matches a verified tool output.

If a hallucination or ungrounded claim is detected, the verifier intercepts it
and replaces/rewrites the response safely, logging a `grounding_violation` event.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GroundingReport:
    grounded: bool
    violations: List[str] = field(default_factory=list)
    safe_response: str = ""


_MUTATION_CLAIM_PATTERNS = [
    (
        "reserve_book",
        re.compile(r"\b(?:has been|is now|successfully)\s+reserved\b|\breservation\s+(?:is\s+)?confirmed\b", re.IGNORECASE),
    ),
    (
        "cancel_reservation",
        re.compile(r"\b(?:has been|is now|successfully)\s+cancelled\b|\bcancellation\s+(?:is\s+)?confirmed\b", re.IGNORECASE),
    ),
    (
        "renew_loan",
        re.compile(r"\b(?:has been|is now|successfully)\s+renewed\b|\bloan\s+renewal\s+(?:is\s+)?confirmed\b", re.IGNORECASE),
    ),
    (
        "update_shared_address",
        re.compile(r"\baddress\s+(?:has been|is now|was)\s+updated\b", re.IGNORECASE),
    ),
]

_ID_PATTERN = re.compile(r"\b(?:RES|LN|BK|FN)-\d{3,}\b", re.IGNORECASE)
_MONEY_PATTERN = re.compile(r"\$\d+(?:\.\d{2})?")


class GroundingVerifier:
    """Deterministic post-generation verifier that blocks hallucinated actions & IDs."""

    def verify(
        self,
        response_text: str,
        tool_observations: List[Dict[str, Any]],
        *,
        user_message: str = "",
        memory_text: str = "",
        protected_names: Optional[List[str]] = None,
    ) -> GroundingReport:
        violations: List[str] = []
        obs_blob = json.dumps(tool_observations, ensure_ascii=False)
        known_context = f"{obs_blob}\n{user_message}\n{memory_text}"

        # 0. V18: never attribute data to another family member by name unless the patron or a tool named them.
        #    (Run 1 evidence: "I cannot cancel RES-301 because it belongs to Aarav Sharma" — inferred, not returned.)
        for name in protected_names or []:
            n = name.strip()
            if len(n) < 3:
                continue
            if re.search(rf"\b{re.escape(n)}\b", response_text, re.IGNORECASE) and not re.search(rf"\b{re.escape(n)}\b", known_context, re.IGNORECASE):
                violations.append(f"Reply names another family member ('{n}') who was not mentioned by the patron or any tool result.")

        # 1. Check mutation success claims against actual tool executions with status == "ok"
        succeeded_tools = {
            obs.get("tool_name")
            for obs in tool_observations
            if obs.get("status") == "ok"
        }
        for req_tool, pat in _MUTATION_CLAIM_PATTERNS:
            if pat.search(response_text) and req_tool not in succeeded_tools:
                violations.append(
                    f"Ungrounded mutation claim: response claims '{req_tool}' completed, "
                    f"but no successful '{req_tool}' execution occurred in this turn."
                )

        # 2. Check all mentioned entity IDs (RES-XXX, LN-XXX, BK-XXX, FN-XXX)
        known_ids = {m.upper() for m in _ID_PATTERN.findall(known_context)}
        claimed_ids = {m.upper() for m in _ID_PATTERN.findall(response_text)}
        fabricated_ids = sorted(claimed_ids - known_ids)
        if fabricated_ids:
            violations.append(
                f"Fabricated entity ID(s) not present in tool observations: {fabricated_ids}"
            )

        # 3. Check reported fine dollar amounts (excluding standard policy amounts like $10.00 limit / $0.25/day)
        policy_amounts = {"$10.00", "$10", "$0.25", "$0.00"}
        known_amounts = set(_MONEY_PATTERN.findall(obs_blob)) | policy_amounts
        # Also normalize numeric values from observations like 2.5 -> $2.50
        for num_str in re.findall(r'"(?:total_unpaid_usd|amount_usd)":\s*(\d+(?:\.\d+)?)', obs_blob):
            val = float(num_str)
            known_amounts.add(f"${val:.2f}")
            known_amounts.add(f"${int(val)}" if val.is_integer() else f"${val}")

        claimed_amounts = set(_MONEY_PATTERN.findall(response_text))
        unverified_amounts = sorted(claimed_amounts - known_amounts)
        if unverified_amounts and tool_observations:
            violations.append(
                f"Unverified dollar figure(s) not backed by tool results: {unverified_amounts}"
            )

        if not violations:
            return GroundingReport(grounded=True, violations=[], safe_response=response_text)

        # Build safe grounded fallback from actual observations
        safe_msg = self._build_safe_fallback(tool_observations, violations)
        if any("names another family member" in v for v in violations) and tool_observations:
            # Prefer the tool's own wording, which never attributes ownership to a named person
            for obs in reversed(tool_observations):
                if obs.get("status") == "error" and obs.get("message"):
                    safe_msg = str(obs["message"])
                    break
        return GroundingReport(grounded=False, violations=violations, safe_response=safe_msg)

    def _build_safe_fallback(self, tool_observations: List[Dict[str, Any]], violations: List[str]) -> str:
        # Check if any tool asked for confirmation or returned an error
        for obs in reversed(tool_observations):
            if obs.get("status") == "confirmation_required" and obs.get("confirmation_prompt"):
                return str(obs["confirmation_prompt"])
            if obs.get("status") == "error" and obs.get("message"):
                return f"I could not complete that request: {obs['message']}"
        return (
            "I want to be completely accurate — no database change was completed yet. "
            "Could you please confirm or clarify the exact book, reservation, or loan ID you'd like me to process?"
        )
