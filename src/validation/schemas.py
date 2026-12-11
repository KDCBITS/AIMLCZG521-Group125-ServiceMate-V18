"""Structured Output Schemas for ServiceMate NLU, ReAct, and Tool Validation (Task 2b/2c).

Plain dataclasses with explicit validation (no Pydantic dependency) so tests
also run reliably in minimal Python environments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


VALID_INTENTS = {
    "search_book",
    "reserve_book",
    "cancel_reservation",
    "renew_loan",
    "check_loans",
    "check_reservations",
    "check_fines",
    "check_family_info",
    "update_address",
    "library_faq",
    "save_preference",
    "inspect_memory",
    "forget_memory",
    "switch_member",
    "confirm_action",
    "deny_action",
    "out_of_scope",
}

MUTATING_INTENTS = {
    "reserve_book",
    "cancel_reservation",
    "renew_loan",
    "update_address",
}


@dataclass
class ExtractedSlots:
    title: Optional[str] = None
    author: Optional[str] = None
    genre: Optional[str] = None
    format: Optional[str] = None
    book_id: Optional[str] = None
    isbn: Optional[str] = None
    reservation_id: Optional[str] = None
    loan_id: Optional[str] = None
    new_address: Optional[str] = None
    preference_key: Optional[str] = None
    preference_value: Optional[str] = None
    forget_target: Optional[str] = None
    target_member_name: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExtractedSlots":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: (v if v not in ("", "null", "None") else None) for k, v in (data or {}).items() if k in allowed}
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class TurnUnderstanding:
    reasoning: str
    intents: List[str]
    slots: ExtractedSlots = field(default_factory=ExtractedSlots)
    missing_slots: List[str] = field(default_factory=list)
    is_multi_request: bool = False
    is_out_of_scope: bool = False
    refusal_reason: Optional[str] = None
    requires_confirmation: bool = False
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reasoning": self.reasoning,
            "intents": self.intents,
            "slots": self.slots.to_dict(),
            "missing_slots": self.missing_slots,
            "is_multi_request": self.is_multi_request,
            "is_out_of_scope": self.is_out_of_scope,
            "refusal_reason": self.refusal_reason,
            "requires_confirmation": self.requires_confirmation,
            "confidence": self.confidence,
        }


@dataclass
class ReActAction:
    thought: str
    action: str
    action_input: Dict[str, Any] = field(default_factory=dict)
    final_answer: Optional[str] = None
