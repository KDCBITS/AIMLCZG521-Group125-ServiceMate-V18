"""Pattern & Model Router + Dynamic Tool Pruning (Tasks 1c & 5b).

Implements:
  1. Deterministic FAQ / policy handler (no LLM call, 0 tokens).
  2. Orchestration Pattern Selection:
       - deterministic_faq: Static library hours, fine rates, renewal limits, family plan rules.
       - deterministic_state_machine: Confirming/cancelling a pending DB action or memory consent.
       - single_step_workflow: Simple single-intent read-only lookup (pruned tools + fast secondary model).
       - react_agent: Multi-step, compound, mutating, or error-prone tasks (strong primary model).
  3. Dynamic Tool Pruning: Sends only the relevant subset of tools (2–4 tools instead of all 9)
     to cut prompt tokens without reducing accuracy (Task 5b optimization).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.config import Settings
from src.tools.library_tools import LIBRARY_POLICIES, TOOL_SCHEMAS
from src.validation.schemas import MUTATING_INTENTS, TurnUnderstanding


STATIC_LIBRARY_FAQS: Dict[str, str] = LIBRARY_POLICIES  # single source of truth lives in library_tools

INTENT_TO_TOOLS: Dict[str, List[str]] = {
    "library_faq": ["get_library_policies"],
    "search_book": ["search_books"],
    "reserve_book": ["search_books", "check_account_fines", "reserve_book"],
    "cancel_reservation": ["get_member_reservations", "cancel_reservation"],
    "renew_loan": ["get_member_loans", "check_account_fines", "renew_loan"],
    "check_loans": ["get_member_loans"],
    "check_reservations": ["get_member_reservations"],
    "check_fines": ["check_account_fines"],
    "check_family_info": ["get_family_shared_info"],
    "update_address": ["get_family_shared_info", "update_shared_address"],
}


@dataclass
class RouteDecision:
    pattern: str  # deterministic_faq | deterministic_state_machine | single_step_workflow | react_agent
    selected_model: str
    allowed_tools: List[str] = field(default_factory=list)
    faq_answer: Optional[str] = None
    reason: str = ""


class PatternAndModelRouter:
    """Routes each turn to the lowest-cost orchestration pattern & model that maintains full accuracy."""

    def __init__(self, settings: Settings, *, optimization_enabled: bool = True) -> None:
        self.settings = settings
        self.optimization_enabled = optimization_enabled

    def match_static_faq(self, user_message: str) -> Optional[str]:
        """Deterministic rule-based FAQ matcher (0 LLM tokens) — only triggers for pure policy questions."""
        low = user_message.lower().strip()
        # Do NOT intercept if user mentions personal account lookups, book titles, or actions
        personal_signals = [
            "my ", "i owe", "do i ", "reserve", "cancel", "renew", "search", "find ",
            "bk-", "res-", "ln-", "remember", "forget", "address", "dune", "foundation",
            "sapiens", "algorithms", "hail mary", "wolf hall", "clean code", "odyssey",
        ]
        if any(sig in low for sig in personal_signals):
            return None

        if any(k in low for k in ("opening hours", "library hours", "what time do you open", "when do you close", "hours of operation")):
            return STATIC_LIBRARY_FAQS["hours"]
        if any(k in low for k in ("late fee rate", "fine rate", "fine policy", "overdue fine rate", "borrowing block")):
            return STATIC_LIBRARY_FAQS["fines_policy"]
        if any(k in low for k in ("borrowing rule", "renewal policy", "how many renewals", "how many books can", "reservation limit", "reference-only policy")):
            return STATIC_LIBRARY_FAQS["borrowing_rules"]
        return None

    def route(self, understanding: TurnUnderstanding, user_message: str) -> RouteDecision:
        # 1. Pure FAQ fast-path (when optimization enabled)
        if self.optimization_enabled:
            faq = self.match_static_faq(user_message)
            if faq:
                return RouteDecision(
                    pattern="deterministic_faq",
                    selected_model="none (deterministic)",
                    allowed_tools=[],
                    faq_answer=faq,
                    reason="Static library policy/hours question answered deterministically with 0 LLM tokens.",
                )

        # 2. Compute pruned tool list based on detected intents
        if self.optimization_enabled:
            pruned: List[str] = []
            for intent in understanding.intents:
                for t in INTENT_TO_TOOLS.get(intent, []):
                    if t not in pruned:
                        pruned.append(t)
            allowed_tools = pruned if pruned else ["search_books"]
        else:
            allowed_tools = list(TOOL_SCHEMAS.keys())

        # 3. Choose pattern + model tier
        is_simple_readonly = (
            not understanding.is_multi_request
            and len(understanding.intents) == 1
            and understanding.intents[0] in ("library_faq", "search_book", "check_loans", "check_reservations", "check_fines", "check_family_info")
            and not any(i in MUTATING_INTENTS for i in understanding.intents)
        )

        if is_simple_readonly and self.optimization_enabled:
            chosen_model = self.settings.model_secondary
            return RouteDecision(
                pattern="single_step_workflow",
                selected_model=chosen_model,
                allowed_tools=allowed_tools,
                reason="Single read-only lookup routed to lightweight workflow & pruned tools.",
            )

        return RouteDecision(
            pattern="react_agent",
            selected_model=self.settings.model_primary,
            allowed_tools=allowed_tools,
            reason="Multi-step, mutating, or complex request routed to ReAct agent on primary model.",
        )
