"""External Conversation State Manager persisted in SQLite (Tasks 3d & 4a).

State is kept strictly outside the LLM so that:
  1. Turn-by-turn state changes are explicit, inspectable, and deterministic.
  2. Interrupted tasks (e.g., pending reservation confirmations) survive a full
     process crash or restart and resume seamlessly.
  3. Switching family members on a shared account cleanly flushes private buffers.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.db.database import LibraryDatabase


@dataclass
class ConversationState:
    session_id: str
    account_id: str
    active_member_id: str
    active_member_name: str
    active_member_role: str
    session_date: str
    turn_count: int = 0
    current_goal: Optional[str] = None
    collected_slots: Dict[str, Any] = field(default_factory=dict)
    pending_action_id: Optional[str] = None
    pending_consent_fact: Optional[Dict[str, str]] = None
    pending_switch: Optional[Dict[str, Any]] = None  # {"member_id", "full_name", "attempts"} awaiting PIN (V18)
    rolling_summary: str = ""
    history: List[Dict[str, str]] = field(default_factory=list)  # [{"role": "user"|"assistant", "content": "..."}]

    def to_prompt_summary(self) -> str:
        parts = [
            f"goal={self.current_goal or 'none'}",
            f"turn={self.turn_count}",
            f"member={self.active_member_id} ({self.active_member_role})",
        ]
        if self.collected_slots:
            parts.append(f"slots={json.dumps(self.collected_slots, ensure_ascii=False)}")
        if self.pending_action_id:
            parts.append(f"pending_confirmation={self.pending_action_id}")
        if self.pending_consent_fact:
            parts.append(f"pending_memory_consent={self.pending_consent_fact.get('fact_key')}")
        if self.pending_switch:
            parts.append(f"pending_profile_switch={self.pending_switch.get('member_id')} (awaiting PIN)")
        return " | ".join(parts)

    def snapshot(self) -> Dict[str, Any]:
        return copy.deepcopy(asdict(self))


def diff_state(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Computes concise key-level state diff between two turns for Task 4(a) reporting."""
    changes: Dict[str, Any] = {}
    keys = ["active_member_id", "turn_count", "current_goal", "collected_slots", "pending_action_id", "pending_consent_fact", "pending_switch"]
    for k in keys:
        if before.get(k) != after.get(k):
            changes[k] = {"before": before.get(k), "after": after.get(k)}
    if len(before.get("history", [])) != len(after.get("history", [])):
        changes["history_length"] = {"before": len(before.get("history", [])), "after": len(after.get("history", []))}
    return changes


class ConversationStateStore:
    """Persists and restores ConversationState from SQLite (`conversation_states` table)."""

    def __init__(self, db: LibraryDatabase) -> None:
        self.db = db

    def load_or_create(
        self,
        *,
        session_id: str,
        account_id: str,
        member_id: str,
        session_date: str,
    ) -> ConversationState:
        row = self.db.query_one(
            "SELECT state_json FROM conversation_states WHERE session_id = ?",
            (session_id,),
        )
        if row:
            data = json.loads(row["state_json"])
            return ConversationState(**data)

        member = self.db.get_member_context(member_id)
        if not member or member["account_id"] != account_id:
            raise ValueError(f"Member {member_id} does not belong to account {account_id}.")

        state = ConversationState(
            session_id=session_id,
            account_id=account_id,
            active_member_id=member_id,
            active_member_name=member["full_name"],
            active_member_role=member["role"],
            session_date=session_date,
        )
        self.save(state)
        return state

    def save(self, state: ConversationState) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """INSERT INTO conversation_states
                   (session_id, account_id, active_member_id, session_date, state_json, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET
                     active_member_id = excluded.active_member_id,
                     session_date = excluded.session_date,
                     state_json = excluded.state_json,
                     updated_at = excluded.updated_at""",
                (
                    state.session_id,
                    state.account_id,
                    state.active_member_id,
                    state.session_date,
                    json.dumps(asdict(state), ensure_ascii=False),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def get_pending_action(self, session_id: str, account_id: str, member_id: str) -> Optional[Dict[str, Any]]:
        return self.db.query_one(
            """SELECT * FROM pending_actions
               WHERE session_id = ? AND account_id = ? AND member_id = ? AND status = 'pending'
               ORDER BY created_at DESC LIMIT 1""",
            (session_id, account_id, member_id),
        )

    def update_pending_action_status(self, action_id: str, status: str) -> None:
        with self.db.connect() as conn:
            conn.execute("UPDATE pending_actions SET status = ? WHERE action_id = ?", (status, action_id))
