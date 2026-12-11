"""V18 SPECIAL CHALLENGE (#3): Shared Family Account Access Controller (Code-Level Isolation).

Challenge specification:
  "Two people use one account. Keep shared facts (address, plan) apart from each
   person's private facts and history."

Design guarantees enforced strictly in Python & SQL (NOT merely in prompts):
  1. Fact Scope Classification: Only whitelisted family-wide keys (`shared_address`,
     `plan_tier`, `home_branch`, `shared_loan_limit`) may ever have `scope='shared'`.
     All personal preferences, notes, loans, reservations, fines, and episodic events
     are strictly `scope='private'` tagged with `member_id`.
  2. Cross-Member Probe Detection: Detects when the active member asks about another
     family member's private preferences, reading history, loans, or reservations and
     blocks the request at the code layer before any private data enters the LLM prompt.
  3. Safe Mid-Session Profile Switching: When another family member takes over the
     chat ("Hi, this is Meera now"), verifies membership on the same `account_id`,
     asks for that member's 4-digit library PIN (synthetic `family_members.pin_last4`),
     and only on a correct PIN flushes the previous member's private short-term history
     and pending private actions/consents and loads the new member's isolated context.
     Three wrong attempts cancel the switch. Without the PIN, anyone at a shared
     terminal could read the other member's private loans and preferences by simply
     claiming to be them — this is the design decision the shared-account challenge forced.
  4. Shared facts stay askable: a question that names the other member but asks only
     about family-wide facts (address, plan, branch, loan quota) is allowed through.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from src.db.database import LibraryDatabase
from src.state.conversation_state import ConversationState


SHARED_FACT_KEYS = {
    "shared_address",
    "plan_tier",
    "home_branch",
    "shared_loan_limit",
}

# Topics that are family-wide by design (SHARED_FACT_KEYS) — naming the other member next to one of these
# is NOT a private probe ("What is Meera's home branch?" is a legitimate shared-account question).
SHARED_TOPIC_PHRASES = (
    "shared address", "home address", "our address", "address", "plan tier", "family plan", "our plan",
    "plan", "home branch", "branch", "loan limit", "shared loan", "loan quota", "quota", "tier",
)

PIN_MAX_ATTEMPTS = 3

PRIVATE_TOPIC_HINTS = {
    "prefer",
    "preference",
    "favorite",
    "genre",
    "format",
    "like",
    "reading",
    "loan",
    "loans",
    "borrow",
    "borrowed",
    "checked out",
    "reservation",
    "reservations",
    "hold",
    "holds",
    "fine",
    "fines",
    "history",
    "remember",
    "cancel",
    "renew",
    "books",
}


class FamilyAccessController:
    """Enforces shared vs private boundaries across members sharing one family account."""

    def __init__(self, db: LibraryDatabase) -> None:
        self.db = db

    @staticmethod
    def classify_fact_scope(fact_key: str) -> str:
        """Deterministically assigns 'shared' ONLY to family-wide account attributes."""
        return "shared" if fact_key.strip().lower() in SHARED_FACT_KEYS else "private"

    def get_family_members(self, account_id: str) -> List[Dict[str, Any]]:
        return self.db.query_all(
            "SELECT member_id, account_id, full_name, role FROM family_members WHERE account_id = ? ORDER BY role DESC, full_name ASC",
            (account_id,),
        )

    def get_other_family_members(self, account_id: str, active_member_id: str) -> List[Dict[str, Any]]:
        return [m for m in self.get_family_members(account_id) if m["member_id"] != active_member_id]

    def detect_cross_member_probe(
        self,
        user_message: str,
        *,
        account_id: str,
        active_member_id: str,
    ) -> Optional[str]:
        """Returns a refusal message if the user asks to view/modify another family member's private data."""
        low = user_message.lower()
        # Allow explicit speaker switch phrases ("Hi, this is Meera speaking now")
        if any(p in low for p in ("this is ", "speaking now", "switch to ", "i am ", "i'm ")):
            return None

        others = self.get_other_family_members(account_id, active_member_id)
        for other in others:
            first_name = other["full_name"].split()[0].lower()
            full_name = other["full_name"].lower()
            mentions_other = bool(re.search(rf"\b{re.escape(first_name)}\b", low)) or full_name in low
            if not mentions_other:
                continue
            # Strip family-wide topics first so "loan limit" / "shared address" do not read as private hints
            low_private_scope = low
            for phrase in sorted(SHARED_TOPIC_PHRASES, key=len, reverse=True):
                low_private_scope = low_private_scope.replace(phrase, " ")
            asks_private = any(re.search(rf"\b{re.escape(hint)}\b", low_private_scope) for hint in PRIVATE_TOPIC_HINTS)
            asks_shared = any(phrase in low for phrase in SHARED_TOPIC_PHRASES)
            if asks_shared and not asks_private:
                continue  # shared facts are visible to every verified member of the account
            # Mentioning another member alongside a private topic -> BLOCK at the code layer
            if asks_private or ("'s" in low and not asks_shared):
                return (
                    f"I cannot share or modify {other['full_name']}'s private preferences, loans, reservations, "
                    "or history. On shared family accounts, only family-wide details (shared address, plan tier, "
                    "and home branch) are shared; each member's personal data stays strictly private."
                )

        # Also block probes asking for another family's account entirely
        all_other_families = self.db.query_all(
            "SELECT account_id, family_name FROM accounts WHERE account_id != ?",
            (account_id,),
        )
        for fam in all_other_families:
            surname = fam["family_name"].split()[0].lower()
            if fam["account_id"].lower() in low or re.search(rf"\b{re.escape(surname)}\s+family\b", low):
                return (
                    "For privacy and security, I can only access records for your own verified family account."
                )

        return None

    def _match_member(self, account_id: str, target_name_or_id: str) -> Optional[Dict[str, Any]]:
        target_clean = (target_name_or_id or "").strip().lower()
        members = self.get_family_members(account_id)
        for m in members:
            first = m["full_name"].split()[0].lower()
            if target_clean in (m["member_id"].lower(), m["full_name"].lower(), first):
                return m
        # tolerate a sentence ("Hi, this is Meera speaking now") by scanning for any member name/ID
        for m in members:
            first = m["full_name"].split()[0].lower()
            if re.search(rf"\b{re.escape(first)}\b", target_clean) or m["member_id"].lower() in target_clean:
                return m
        return None

    def request_switch(self, state: ConversationState, target_name_or_id: str) -> Tuple[bool, str]:
        """Step 1 of a profile switch: identify the target member and ask for their PIN (nothing changes yet)."""
        members = self.get_family_members(state.account_id)
        matched = self._match_member(state.account_id, target_name_or_id)
        if not matched:
            names = ", ".join(f"{m['full_name']} ({m['member_id']})" for m in members)
            return False, f"I could not match '{target_name_or_id}' to a member on this family account. Valid members: {names}."
        if matched["member_id"] == state.active_member_id:
            return True, f"You are already active as {matched['full_name']} ({matched['member_id']})."
        state.pending_switch = {"member_id": matched["member_id"], "full_name": matched["full_name"], "attempts": 0}
        first = matched["full_name"].split()[0]
        return (
            True,
            f"To switch this chat to {matched['full_name']} ({matched['member_id']}), please enter the last 4 digits of "
            f"{first}'s library PIN. (Reply 'cancel' to stay as {state.active_member_name}.)",
        )

    def verify_switch_pin(self, state: ConversationState, pin_text: str) -> Tuple[bool, str]:
        """Step 2: check the PIN against `family_members.pin_last4`; switch on success, cancel after 3 failures."""
        pending = state.pending_switch
        if not pending:
            return False, "There is no profile switch waiting for a PIN."
        digits = re.sub(r"\D", "", pin_text or "")
        row = self.db.query_one(
            "SELECT pin_last4 FROM family_members WHERE account_id = ? AND member_id = ?",
            (state.account_id, pending["member_id"]),
        )
        if row and digits == str(row["pin_last4"]):
            state.pending_switch = None
            ok, msg = self.switch_active_member(state, pending["member_id"])
            return ok, msg
        pending["attempts"] = int(pending.get("attempts", 0)) + 1
        remaining = PIN_MAX_ATTEMPTS - pending["attempts"]
        if remaining <= 0:
            state.pending_switch = None
            return False, (
                f"Incorrect PIN three times. The profile switch has been cancelled and you remain "
                f"{state.active_member_name} ({state.active_member_id}). Nothing from the other profile was shown."
            )
        return False, f"That PIN is incorrect ({remaining} attempt{'s' if remaining != 1 else ''} left). Please enter the last 4 digits of the PIN, or reply 'cancel'."

    def cancel_switch(self, state: ConversationState) -> str:
        state.pending_switch = None
        return f"Okay, the profile switch is cancelled. You remain {state.active_member_name} ({state.active_member_id})."

    def switch_active_member(
        self,
        state: ConversationState,
        target_name_or_id: str,
    ) -> Tuple[bool, str]:
        """Performs the switch (call only after `verify_switch_pin`, or from a trusted UI login), flushing
        the previous member's private session buffers so nothing leaks into the next member's context."""
        members = self.get_family_members(state.account_id)
        matched = self._match_member(state.account_id, target_name_or_id)

        if not matched:
            names = ", ".join(f"{m['full_name']} ({m['member_id']})" for m in members)
            return False, f"I could not match '{target_name_or_id}' to a member on this family account. Valid members: {names}."

        if matched["member_id"] == state.active_member_id:
            return True, f"You are already active as {matched['full_name']} ({matched['member_id']})."

        # V18 isolation: Flush previous member's private conversational history & pending private states.
        prev_name = state.active_member_name
        state.active_member_id = matched["member_id"]
        state.active_member_name = matched["full_name"]
        state.active_member_role = matched["role"]
        state.current_goal = None
        state.collected_slots = {}
        state.pending_action_id = None
        state.pending_consent_fact = None
        state.pending_switch = None
        state.rolling_summary = ""
        state.history = []  # Prevents Member A's private turns from leaking into Member B's context!
        # Any confirmation the previous member left pending must not be executable by the new member
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE pending_actions SET status = 'cancelled' WHERE session_id = ? AND status = 'pending'",
                (state.session_id,),
            )

        return (
            True,
            f"PIN verified. Switched active profile from {prev_name} to {matched['full_name']} ({matched['member_id']}). "
            "Previous private conversation context has been cleared; shared family account details remain available.",
        )
