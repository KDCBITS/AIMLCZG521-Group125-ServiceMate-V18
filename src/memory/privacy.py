"""Privacy Governance Module for ServiceMate (Task 4d & V18 Shared Family Isolation).

Enforces:
  1. Explicit Consent before storing personal preferences in long-term memory.
  2. Truthful, structured response to "What do you remember about me?" showing
     Shared Family Facts and the Active Member's Private Facts separately — NEVER
     exposing another family member's private data.
  3. Clean forget confirmation.
"""
from __future__ import annotations

from typing import Dict

from src.memory.long_term import LongTermMemoryStore
from src.state.conversation_state import ConversationState


class PrivacyManager:
    """Handles memory consent, transparent memory inspection, and forget replies."""

    def __init__(self, ltm: LongTermMemoryStore) -> None:
        self.ltm = ltm

    def prepare_consent_request(self, state: ConversationState, fact_key: str, fact_value: str) -> str:
        """Queues a pending personal preference in external state and asks explicit consent."""
        state.pending_consent_fact = {"fact_key": fact_key, "fact_value": fact_value}
        nice_key = fact_key.replace("_", " ")
        return (
            f"Got it — would you like me to save your personal preference ({nice_key}: {fact_value}) "
            f"to your private profile ({state.active_member_name}) for future sessions? "
            "(Reply 'yes' to save it or 'no' to keep it only for this chat.)"
        )

    def resolve_consent(self, state: ConversationState, approved: bool) -> str:
        """Commits or discards the pending preference based on explicit patron consent."""
        pending = state.pending_consent_fact
        state.pending_consent_fact = None
        if not pending:
            return "There is no pending preference waiting for consent."
        if not approved:
            return "No problem — I will not save that preference to long-term memory."

        res = self.ltm.upsert_semantic_fact(
            account_id=state.account_id,
            member_id=state.active_member_id,
            fact_key=pending["fact_key"],
            fact_value=pending["fact_value"],
            session_date=state.session_date,
            consent_granted=True,
            session_id=state.session_id,
        )
        nice_key = pending["fact_key"].replace("_", " ")
        verb = "updated" if res["action"] == "updated" else "saved"
        return (
            f"Done! I have {verb} your private preference ({nice_key}: {pending['fact_value']}) "
            f"under your individual profile ({state.active_member_name}). Other members on your family account cannot see it."
        )

    def format_memory_disclosure(self, account_id: str, member_id: str, member_name: str) -> str:
        """Answers 'What do you remember about me?' truthfully with strict shared vs private separation."""
        mem = self.ltm.get_all_visible_memories(account_id, member_id)
        lines = [f"Here is everything stored for your profile ({member_name} / {member_id}):"]

        lines.append("\n1. Shared Family Account Facts (visible to all members on this account):")
        if mem["shared_semantic"]:
            for m in mem["shared_semantic"]:
                lines.append(f"   - {m['fact_key'].replace('_', ' ').title()}: {m['fact_value']} (updated {m['updated_date']})")
        else:
            lines.append("   - (None stored)")

        lines.append("\n2. Your Private Preferences & Facts (visible ONLY to you):")
        if mem["private_semantic"]:
            for m in mem["private_semantic"]:
                lines.append(f"   - {m['fact_key'].replace('_', ' ').title()}: {m['fact_value']} (updated {m['updated_date']})")
        else:
            lines.append("   - (None stored)")

        lines.append("\n3. Your Private Past Session History (visible ONLY to you):")
        if mem["episodic"]:
            for ep in mem["episodic"][:6]:
                lines.append(f"   - [{ep['event_date']}] {ep['summary']}")
        else:
            lines.append("   - (No past events recorded)")

        lines.append("\nYou can ask me to update or forget any of your private facts at any time.")
        return "\n".join(lines)
