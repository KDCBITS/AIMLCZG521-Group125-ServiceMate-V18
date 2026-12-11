"""Master Conversation Orchestrator for ServiceMate Library Services (Group 125, Variant V18).

Wires together the full agent lifecycle:
  1. Load external ConversationState from SQLite
  2. Deterministic fast-paths (profile switch, pending confirmation/consent, cross-member privacy guard, static FAQ)
  3. Understand (NLU structured output + 3-tier validator & recovery)
  4. Plan & Route (Pattern & Model Router + Dynamic Tool Pruning + Token Budget Manager)
  5. Act & Observe (Custom ReAct loop with validated, idempotent tools)
  6. Verify (Own Improvement: Claim-to-Tool GroundingVerifier)
  7. Respond & Persist (Save external state + episodic memory + state diff)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.agent.react_loop import ReActAgent, ReActStepRecord
from src.agent.router import INTENT_TO_TOOLS, PatternAndModelRouter
from src.config import PROMPTS_DIR, Settings
from src.db.database import LibraryDatabase
from src.llm.client import UnifiedLLMClient
from src.memory.family_access import FamilyAccessController
from src.memory.long_term import LongTermMemoryStore
from src.memory.privacy import PrivacyManager
from src.memory.short_term import RollingSummaryBufferSTM, SlidingWindowSTM
from src.memory.token_budget import BudgetReport, TokenBudgetManager
from src.state.conversation_state import ConversationState, ConversationStateStore, diff_state
from src.tools.library_tools import LibraryToolRegistry, format_tools_schema
from src.utils.logger import StructuredLogger, compact_observation
from src.validation.grounding_verifier import GroundingReport, GroundingVerifier
from src.validation.output_validator import ValidationResult, validate_with_recovery
from src.validation.schemas import TurnUnderstanding


@dataclass
class TurnResult:
    response: str
    pattern_used: str
    understanding: Optional[TurnUnderstanding] = None
    validation_result: Optional[ValidationResult] = None
    react_steps: List[ReActStepRecord] = field(default_factory=list)
    tool_observations: List[Dict[str, Any]] = field(default_factory=list)
    grounding_report: Optional[GroundingReport] = None
    budget_report: Optional[BudgetReport] = None
    state_diff: Dict[str, Any] = field(default_factory=dict)
    lifecycle_trace: List[Dict[str, Any]] = field(default_factory=list)
    total_tokens: int = 0
    react_stopped_reason: Optional[str] = None
    react_adapted_after_error: bool = False


class ConversationManager:
    """End-to-end ServiceMate agent orchestrator."""

    def __init__(
        self,
        *,
        db: LibraryDatabase,
        settings: Settings,
        logger: StructuredLogger,
        llm: Optional[UnifiedLLMClient] = None,
        prompt_version: str = "v2",
        nlu_mode: str = "few_shot_cot",
        stm_strategy: str = "rolling_summary",
        ltm_strategy: str = "hybrid",
        budget_strategy: str = "priority",
        optimization_enabled: bool = True,
        model_override: Optional[str] = None,
        nlu_temperature: float = 0.0,
        react_temperature: float = 0.0,
    ) -> None:
        self.db = db
        self.settings = settings
        self.logger = logger
        self.llm = llm or UnifiedLLMClient(settings, logger)

        self.prompt_version = prompt_version
        self.nlu_mode = nlu_mode
        self.stm_strategy = stm_strategy
        self.ltm_strategy = ltm_strategy
        self.budget_strategy = budget_strategy
        self.optimization_enabled = optimization_enabled
        self.model_override = model_override
        self.nlu_temperature = nlu_temperature
        self.react_temperature = react_temperature

        self.system_prompt = (PROMPTS_DIR / f"system_{prompt_version}.txt").read_text(encoding="utf-8")
        self.nlu_template = (PROMPTS_DIR / f"understanding_{nlu_mode}.txt").read_text(encoding="utf-8")

        self.tools = LibraryToolRegistry(db, settings, logger)
        self.state_store = ConversationStateStore(db)
        self.family_access = FamilyAccessController(db)
        self.ltm = LongTermMemoryStore(db, logger)
        self.privacy = PrivacyManager(self.ltm)
        self.stm_window = SlidingWindowSTM(window_turns=4)
        self.stm_summary = RollingSummaryBufferSTM(recent_turns=2, llm=None)
        self.budget_mgr = TokenBudgetManager(
            total_budget=settings.token_budget,
            reply_reserve=settings.reply_reserve,
            logger=logger,
        )
        self.router = PatternAndModelRouter(settings, optimization_enabled=optimization_enabled)
        self.react = ReActAgent(self.llm, self.tools, max_steps=6)
        self.grounding = GroundingVerifier()
        self._register_log_redactions()

    def _other_member_names(self, state: ConversationState) -> List[str]:
        names: List[str] = []
        for m in self.family_access.get_other_family_members(state.account_id, state.active_member_id):
            names.append(m["full_name"])
            names.append(m["full_name"].split()[0])
        return names

    def _register_log_redactions(self) -> None:
        """Task 4(d): member names, family names and addresses from the (synthetic) DB never reach the log."""
        try:
            names: List[str] = []
            for m in self.db.query_all("SELECT full_name FROM family_members"):
                names.append(m["full_name"])
                names.extend(part for part in m["full_name"].split() if len(part) >= 3)
            for a in self.db.query_all("SELECT family_name, shared_address FROM accounts"):
                names.append(a["family_name"])
                self.logger.add_sensitive_terms([a["shared_address"]], replacement="[REDACTED_ADDRESS]")
            self.logger.add_sensitive_terms(names, replacement="[REDACTED_NAME]")
        except Exception:
            pass  # logging must never break the assistant

    def handle_turn(
        self,
        *,
        session_id: str,
        account_id: str,
        member_id: str,
        user_message: str,
        session_date: Optional[str] = None,
        test_case_id: Optional[str] = None,
    ) -> TurnResult:
        eff_date = session_date or self.settings.default_session_date
        state = self.state_store.load_or_create(
            session_id=session_id,
            account_id=account_id,
            member_id=member_id,
            session_date=eff_date,
        )
        # Keep session_date synced if running across dates
        state.session_date = eff_date
        before_snap = state.snapshot()
        lifecycle: List[Dict[str, Any]] = []
        total_tokens = 0

        low = user_message.strip().lower()

        # ------------------------------------------------------------------
        # 1. Deterministic State-Machine Checks (Pending Confirmation / Consent)
        # ------------------------------------------------------------------
        is_yes = bool(re.match(r"^(yes|y|confirm|confirmed|go ahead|proceed|sure|ok|do it)\b", low))
        is_no = bool(re.match(r"^(no|n|cancel|abort|never mind|don't|stop)\b", low))

        # 1a. Pending memory consent resolution
        if state.pending_consent_fact and (is_yes or is_no):
            reply = self.privacy.resolve_consent(state, approved=is_yes)
            lifecycle.append({"phase": "act_state_machine", "detail": f"memory_consent={'approved' if is_yes else 'denied'}", "tokens": 0})
            return self._finalize_turn(state, before_snap, user_message, reply, "deterministic_state_machine", lifecycle, total_tokens, test_case_id=test_case_id)

        # 1a'. Pending PIN-verified profile switch (V18): a 4-digit reply is checked in code, never by the LLM
        if state.pending_switch:
            digits_only = re.sub(r"\D", "", low)
            if is_no or low in ("cancel", "stay", "stop"):
                reply = self.family_access.cancel_switch(state)
                lifecycle.append({"phase": "act_profile_switch_cancelled", "tokens": 0})
                return self._finalize_turn(state, before_snap, user_message, reply, "deterministic_state_machine", lifecycle, total_tokens, test_case_id=test_case_id)
            if len(digits_only) == 4 and len(low) <= 12:
                ok, reply = self.family_access.verify_switch_pin(state, digits_only)
                self.logger.log_event(
                    "member_switch",
                    {"outcome": "verified" if ok else "pin_rejected", "target": state.active_member_id if ok else (state.pending_switch or {}).get("member_id"), "attempts": None if ok else (state.pending_switch or {}).get("attempts")},
                    session_id=state.session_id, session_date=state.session_date, account_id=state.account_id,
                    member_id=state.active_member_id, test_case_id=test_case_id,
                )
                lifecycle.append({"phase": "act_profile_switch_pin", "verified": ok, "active_member": state.active_member_id, "tokens": 0})
                # The PIN itself is never written to history or the log
                return self._finalize_turn(state, before_snap, "[PIN entered]", reply, "family_profile_switch", lifecycle, total_tokens, test_case_id=test_case_id)
            # Anything else: drop the pending switch and handle the message as the CURRENT member (safe default)
            state.pending_switch = None
            lifecycle.append({"phase": "profile_switch_abandoned", "tokens": 0})

        # 1b. Pending mutating DB action confirmation resolution (survives restarts.)
        pending = self.state_store.get_pending_action(state.session_id, state.account_id, state.active_member_id)
        if pending and (is_yes or is_no):
            if is_no:
                self.state_store.update_pending_action_status(pending["action_id"], "cancelled")
                state.pending_action_id = None
                reply = f"Okay, I have cancelled the pending action ({pending['summary_text']}). No changes were made."
                lifecycle.append({"phase": "act_state_machine", "detail": "pending_action_cancelled", "tokens": 0})
                return self._finalize_turn(state, before_snap, user_message, reply, "deterministic_state_machine", lifecycle, total_tokens, test_case_id=test_case_id)

            # Confirmed -> Execute with stored idempotency_key.
            tool_args = json.loads(pending["tool_args_json"])
            obs = self.tools.execute(
                pending["tool_name"],
                tool_args,
                account_id=state.account_id,
                member_id=state.active_member_id,
                session_id=state.session_id,
                session_date=state.session_date,
                confirmed=True,
                idempotency_key=pending["idempotency_key"],
                test_case_id=test_case_id,
            )
            self.state_store.update_pending_action_status(
                pending["action_id"], "executed" if obs.get("status") == "ok" else "cancelled"
            )
            state.pending_action_id = None
            lifecycle.append({"phase": "act_confirmed_tool", "tool": pending["tool_name"], "status": obs.get("status"), "tokens": 0})

            if obs.get("status") == "ok":
                reply = str(obs.get("message", "Your confirmed action has been completed."))
                # Record significant completed event in Episodic Long-Term Memory
                ep_scope = "shared" if pending["tool_name"] == "update_shared_address" else "private"
                self.ltm.add_episode(
                    account_id=state.account_id,
                    member_id=state.active_member_id,
                    session_id=state.session_id,
                    event_date=state.session_date,
                    summary=reply,
                    tags=[pending["tool_name"], obs.get("book_id", ""), obs.get("reservation_id", ""), obs.get("loan_id", "")],
                    importance=0.9,
                    scope=ep_scope,
                )
            else:
                reply = f"I attempted the confirmed action, but it could not be completed: {obs.get('message', 'Unknown error.')}"

            return self._finalize_turn(
                state,
                before_snap,
                user_message,
                reply,
                "deterministic_state_machine",
                lifecycle,
                total_tokens,
                tool_observations=[obs],
                test_case_id=test_case_id,
            )

        # ------------------------------------------------------------------
        # 2. V18 Shared Family Account Privacy Guard (code-level block)
        # ------------------------------------------------------------------
        probe_refusal = self.family_access.detect_cross_member_probe(
            user_message,
            account_id=state.account_id,
            active_member_id=state.active_member_id,
        )
        if probe_refusal:
            self.logger.log_event(
                "privacy_block",
                {"reason": "cross_member_private_probe"},
                session_id=state.session_id,
                session_date=state.session_date,
                account_id=state.account_id,
                member_id=state.active_member_id,
                test_case_id=test_case_id,
            )
            lifecycle.append({"phase": "privacy_guard", "detail": "blocked_cross_member_probe", "tokens": 0})
            return self._finalize_turn(state, before_snap, user_message, probe_refusal, "deterministic_privacy_guard", lifecycle, total_tokens, test_case_id=test_case_id)

        # ------------------------------------------------------------------
        # 3. Static FAQ Fast-Path (Task 1c & Task 5b: 0 LLM tokens.)
        # ------------------------------------------------------------------
        if self.optimization_enabled:
            faq_ans = self.router.match_static_faq(user_message)
            if faq_ans:
                self.logger.log_event(
                    "router_decision",
                    {"pattern": "deterministic_faq", "model": "none", "llm_tokens_saved": True},
                    session_id=state.session_id,
                    session_date=state.session_date,
                    account_id=state.account_id,
                    member_id=state.active_member_id,
                    test_case_id=test_case_id,
                )
                lifecycle.append({"phase": "route_deterministic_faq", "detail": "answered_from_policy_table", "tokens": 0})
                return self._finalize_turn(state, before_snap, user_message, faq_ans, "deterministic_faq", lifecycle, total_tokens, test_case_id=test_case_id)

        # ------------------------------------------------------------------
        # 4. UNDERSTAND Phase — Structured JSON NLU + 3-Tier Validation/Recovery
        # ------------------------------------------------------------------
        nlu_model = self.model_override or (
            self.settings.model_secondary if self.optimization_enabled else self.settings.model_primary
        )
        nlu_prompt = (
            self.nlu_template
            .replace("{user_message}", user_message)
            .replace("{context_summary}", state.to_prompt_summary())
        )
        nlu_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": nlu_prompt},
        ]
        nlu_resp = self.llm.chat(
            nlu_messages,
            model=nlu_model,
            temperature=self.nlu_temperature,
            json_mode=True,
            stage=f"nlu_{self.nlu_mode}_{self.prompt_version}",
            session_id=state.session_id,
            session_date=state.session_date,
            account_id=state.account_id,
            member_id=state.active_member_id,
            test_case_id=test_case_id,
        )
        total_tokens += nlu_resp.total_tokens

        def _retry_nlu(feedback: str) -> str:
            nonlocal total_tokens
            retry_msgs = nlu_messages + [
                {"role": "assistant", "content": nlu_resp.content},
                {"role": "user", "content": feedback},
            ]
            r = self.llm.chat(
                retry_msgs,
                model=self.model_override or self.settings.model_primary,
                temperature=0.0,
                json_mode=True,
                stage="nlu_validation_retry",
                session_id=state.session_id,
                session_date=state.session_date,
                account_id=state.account_id,
                member_id=state.active_member_id,
                test_case_id=test_case_id,
            )
            total_tokens += r.total_tokens
            return r.content

        val_res = validate_with_recovery(nlu_resp.content, retry_fn=_retry_nlu, max_retries=2)
        self.logger.log_event(
            "validation",
            {
                "valid": val_res.valid,
                "tier_used": val_res.tier_used,
                "retries": val_res.retries,
                "errors": val_res.errors,
            },
            session_id=state.session_id,
            session_date=state.session_date,
            account_id=state.account_id,
            member_id=state.active_member_id,
            test_case_id=test_case_id,
        )
        understanding: TurnUnderstanding = val_res.parsed
        lifecycle.append(
            {
                "phase": "understand",
                "intents": understanding.intents,
                "missing_slots": understanding.missing_slots,
                "validation_tier": val_res.tier_used,
                "tokens": nlu_resp.total_tokens,
            }
        )

        # Update external ConversationState goal & slots (slots carry over only while the goal is unchanged,
        # so a previous turn's new_address cannot leak into an unrelated switch_member turn)
        new_goal = ", ".join(understanding.intents)
        if state.current_goal != new_goal:
            state.collected_slots = {}
        state.current_goal = new_goal
        state.collected_slots.update(understanding.slots.to_dict())

        # ------------------------------------------------------------------
        # 5. Direct Governance Intents (Out-of-Scope, Switch Member, Memory Ops, Missing Slots)
        # ------------------------------------------------------------------
        if understanding.is_out_of_scope or "out_of_scope" in understanding.intents:
            reply = (
                f"I'm sorry, I can only help with Civic Library Services (book search, reservations, loans, renewals, "
                f"fines, and family account settings). {understanding.refusal_reason or ''}"
            ).strip()
            lifecycle.append({"phase": "respond_refusal", "tokens": 0})
            return self._finalize_turn(state, before_snap, user_message, reply, "out_of_scope_refusal", lifecycle, total_tokens, understanding=understanding, validation_result=val_res, test_case_id=test_case_id)

        if "switch_member" in understanding.intents:
            target = understanding.slots.target_member_name or user_message
            _, reply = self.family_access.request_switch(state, target)  # asks for the PIN; switch happens in 1a'
            lifecycle.append({"phase": "act_profile_switch_requested", "pending_switch": (state.pending_switch or {}).get("member_id"), "tokens": 0})
            return self._finalize_turn(state, before_snap, user_message, reply, "family_profile_switch", lifecycle, total_tokens, understanding=understanding, validation_result=val_res, test_case_id=test_case_id)

        if "inspect_memory" in understanding.intents:
            reply = self.privacy.format_memory_disclosure(
                state.account_id, state.active_member_id, state.active_member_name
            )
            lifecycle.append({"phase": "act_memory_inspect", "tokens": 0})
            return self._finalize_turn(state, before_snap, user_message, reply, "memory_governance", lifecycle, total_tokens, understanding=understanding, validation_result=val_res, test_case_id=test_case_id)

        if "forget_memory" in understanding.intents:
            target = understanding.slots.forget_target or "all_private"
            res = self.ltm.forget_fact(
                account_id=state.account_id,
                member_id=state.active_member_id,
                target=target,
                state=state,
                session_id=state.session_id,
                session_date=state.session_date,
            )
            if res["total_removed"] > 0:
                reply = (
                    f"Done — I have permanently deleted your private memory matching '{target}' across all stores "
                    f"({res['deleted_semantic']} semantic fact(s), {res['deleted_episodic']} episodic record(s), "
                    f"{res['scrubbed_history_msgs']} active session message(s)). Shared family account facts and other "
                    "family members' data were not affected."
                )
            else:
                reply = f"I checked your private profile ({state.active_member_name}) and found no stored memories matching '{target}'."
            lifecycle.append({"phase": "act_memory_forget", "removed": res["total_removed"], "tokens": 0})
            return self._finalize_turn(state, before_snap, user_message, reply, "memory_governance", lifecycle, total_tokens, understanding=understanding, validation_result=val_res, test_case_id=test_case_id)

        if "save_preference" in understanding.intents and len(understanding.intents) == 1:
            key = understanding.slots.preference_key or "reading_preference"
            val = understanding.slots.preference_value or understanding.slots.format or understanding.slots.genre or user_message
            reply = self.privacy.prepare_consent_request(state, key, str(val))
            lifecycle.append({"phase": "act_consent_request", "fact_key": key, "tokens": 0})
            return self._finalize_turn(state, before_snap, user_message, reply, "memory_consent_gate", lifecycle, total_tokens, understanding=understanding, validation_result=val_res, test_case_id=test_case_id)

        if understanding.missing_slots:
            prompts_map = {
                "book_identifier": "Which book title, author, ISBN, or book ID (e.g., BK-101) would you like me to reserve?",
                "reservation_id": "Could you share the reservation ID (e.g., RES-301) or book title you'd like to cancel?",
                "loan_id": "Which loan ID (e.g., LN-201) or borrowed book title would you like to renew?",
                "new_address": "What is the new full street address you'd like to set for your shared family account?",
                "search_query": "What book title, author, genre, or format would you like me to search for?",
                "clarification": "Could you clarify what library service you need help with (e.g., searching, reserving, renewing, or checking fines)?",
            }
            questions = [prompts_map.get(s, f"Please provide: {s.replace('_', ' ')}.") for s in understanding.missing_slots]
            reply = "I need one quick detail before proceeding: " + " ".join(questions)
            lifecycle.append({"phase": "respond_clarify_missing_slots", "missing": understanding.missing_slots, "tokens": 0})
            return self._finalize_turn(state, before_snap, user_message, reply, "slot_clarification", lifecycle, total_tokens, understanding=understanding, validation_result=val_res, test_case_id=test_case_id)

        # ------------------------------------------------------------------
        # 6. PLAN & ROUTE + MEMORY RETRIEVAL + TOKEN BUDGETING
        # ------------------------------------------------------------------
        route = self.router.route(understanding, user_message)
        if route.faq_answer:
            lifecycle.append({"phase": "route_faq", "tokens": 0})
            return self._finalize_turn(state, before_snap, user_message, route.faq_answer, "deterministic_faq", lifecycle, total_tokens, understanding=understanding, validation_result=val_res, test_case_id=test_case_id)

        selected_model = self.model_override or route.selected_model
        self.logger.log_event(
            "router_decision",
            {"pattern": route.pattern, "model": selected_model, "tools_count": len(route.allowed_tools), "tools": route.allowed_tools},
            session_id=state.session_id,
            session_date=state.session_date,
            account_id=state.account_id,
            member_id=state.active_member_id,
            test_case_id=test_case_id,
        )

        # ------------------------------------------------------------------
        # 6a. SINGLE-STEP WORKFLOW (Task 1c): one read-only intent -> fixed sequence, no loop, no tool choice:
        #     NLU slots -> the one mapped tool -> one small-model call to phrase the verified data -> verify.
        # ------------------------------------------------------------------
        if route.pattern == "single_step_workflow":
            return self._run_single_step_workflow(
                state, before_snap, user_message, understanding, val_res, route, selected_model, lifecycle, total_tokens, test_case_id
            )

        # Retrieve ranked Long-Term Memory (strictly scoped to active member + shared family.)
        ltm_items = self.ltm.retrieve_ranked(
            account_id=state.account_id,
            member_id=state.active_member_id,
            query=user_message,
            current_date=state.session_date,
            strategy=self.ltm_strategy,
            top_k=6,
        )

        # Build Short-Term Memory context
        if self.stm_strategy == "sliding_window":
            stm_out = self.stm_window.build_context(state.history)
        else:
            stm_out = self.stm_summary.build_context(state.history, existing_summary=state.rolling_summary)
            state.rolling_summary = stm_out.summary_text

        # Enforce Token Budget on the prompt that is ACTUALLY sent (the ReAct system prompt, not system_v2)
        react_base = self.react.base_prompt(account_id=state.account_id, member_id=state.active_member_id, session_date=state.session_date)
        budget_report = self.budget_mgr.fit(
            system_prompt=react_base,
            tools_schema=format_tools_schema(route.allowed_tools),
            state_summary=state.to_prompt_summary(),
            current_user_message=user_message,
            ltm_items=ltm_items,
            stm_messages=stm_out.messages,
            strategy=self.budget_strategy,
            session_id=state.session_id,
            session_date=state.session_date,
            account_id=state.account_id,
            member_id=state.active_member_id,
        )
        memory_context = "\n".join(item["text"] for item in budget_report.kept_ltm) or "(none)"

        lifecycle.append(
            {
                "phase": "plan_and_budget",
                "pattern": route.pattern,
                "model": selected_model,
                "allowed_tools": route.allowed_tools,
                "prompt_tokens_budgeted": budget_report.tokens_after,
                "items_cut": budget_report.items_cut,
                "tokens": 0,
            }
        )

        # ------------------------------------------------------------------
        # 7. ACT & OBSERVE — Custom ReAct Loop
        # ------------------------------------------------------------------
        react_res = self.react.run(
            user_message=user_message,
            account_id=state.account_id,
            member_id=state.active_member_id,
            session_id=state.session_id,
            session_date=state.session_date,
            memory_context=memory_context,
            state_summary=state.to_prompt_summary(),
            short_term_messages=budget_report.kept_stm,
            allowed_tools=route.allowed_tools,
            model=selected_model,
            temperature=self.react_temperature,
            test_case_id=test_case_id,
            prompt_budget=self.budget_mgr.available_prompt_budget,
        )
        total_tokens += react_res.total_prompt_tokens + react_res.total_completion_tokens

        for s in react_res.steps:
            lifecycle.append(
                {
                    "phase": f"react_step_{s.step_num}",
                    "thought": s.thought,
                    "action": s.action,
                    "action_input": s.action_input,
                    "observation_status": (s.observation or {}).get("status") if s.observation else "FINAL_ANSWER",
                    "tokens": s.prompt_tokens + s.completion_tokens,
                }
            )

        # Sync pending_action_id if confirmation was triggered
        for obs in reversed(react_res.tool_observations):
            if obs.get("status") == "confirmation_required" and obs.get("action_id"):
                state.pending_action_id = obs["action_id"]
                break

        # ------------------------------------------------------------------
        # 8. VERIFY — Own Improvement: Post-Generation Grounding Verifier
        # ------------------------------------------------------------------
        grounding_rep = self.grounding.verify(
            react_res.final_answer,
            react_res.tool_observations,
            user_message=user_message,
            memory_text=memory_context,
            protected_names=self._other_member_names(state),
        )
        if not grounding_rep.grounded:
            self.logger.log_event(
                "grounding_violation",
                {"violations": grounding_rep.violations},
                session_id=state.session_id,
                session_date=state.session_date,
                account_id=state.account_id,
                member_id=state.active_member_id,
                test_case_id=test_case_id,
            )
            final_reply = grounding_rep.safe_response
        else:
            final_reply = react_res.final_answer

        lifecycle.append({"phase": "verify_and_respond", "grounded": grounding_rep.grounded, "tokens": 0})

        return self._finalize_turn(
            state,
            before_snap,
            user_message,
            final_reply,
            route.pattern,
            lifecycle,
            total_tokens,
            understanding=understanding,
            validation_result=val_res,
            react_steps=react_res.steps,
            tool_observations=react_res.tool_observations,
            grounding_report=grounding_rep,
            budget_report=budget_report,
            react_stopped_reason=react_res.stopped_reason,
            react_adapted_after_error=react_res.adapted_after_error,
            test_case_id=test_case_id,
        )

    def _run_single_step_workflow(
        self,
        state: ConversationState,
        before_snap: Dict[str, Any],
        user_message: str,
        understanding: TurnUnderstanding,
        val_res: ValidationResult,
        route: Any,
        selected_model: str,
        lifecycle: List[Dict[str, Any]],
        total_tokens: int,
        test_case_id: Optional[str],
    ) -> TurnResult:
        intent = understanding.intents[0]
        tool_name = (INTENT_TO_TOOLS.get(intent) or ["search_books"])[0]
        s = understanding.slots
        args: Dict[str, Any] = {}
        low = user_message.lower()
        if tool_name == "search_books":
            args = {k: v for k, v in {"query": s.title or s.book_id or s.isbn, "author": s.author, "genre": s.genre, "format": s.format}.items() if v}
            if "available" in low:
                args["available_only"] = True
        elif tool_name == "get_library_policies":
            args = {"topic": "hours" if ("hour" in low or "open" in low or "close" in low) else ("fines_policy" if ("fine" in low or "block" in low) else ("borrowing_rules" if any(w in low for w in ("renew", "borrow", "reserv", "loan")) else "all"))}
        lifecycle.append({"phase": "plan_workflow", "pattern": route.pattern, "model": selected_model, "tool": tool_name, "args": args, "tokens": 0})

        obs = self.tools.execute(
            tool_name, args,
            account_id=state.account_id, member_id=state.active_member_id, session_id=state.session_id,
            session_date=state.session_date, confirmed=False, test_case_id=test_case_id,
        )
        lifecycle.append({"phase": "workflow_tool", "tool": tool_name, "status": obs.get("status"), "tokens": 0})

        phrase_msgs = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"The patron ({state.active_member_id}) asked: {user_message}\n"
                    f"The tool `{tool_name}` returned this verified data:\n{json.dumps(compact_observation(obs), ensure_ascii=False)}\n\n"
                    "Write the reply to the patron using ONLY this data. Quote IDs (BK-/LN-/RES-) and dollar amounts exactly as given. "
                    "If status is 'error', explain the message honestly and do not invent results. Plain text, at most 120 words."
                ),
            },
        ]
        resp = self.llm.chat(
            phrase_msgs, model=selected_model, temperature=self.react_temperature, max_tokens=1024, json_mode=False,
            stage="workflow_respond", session_id=state.session_id, session_date=state.session_date,
            account_id=state.account_id, member_id=state.active_member_id, test_case_id=test_case_id,
        )
        total_tokens += resp.total_tokens
        reply = resp.content.strip()
        lifecycle.append({"phase": "workflow_respond", "model": selected_model, "tokens": resp.total_tokens})

        grounding_rep = self.grounding.verify(reply, [obs], user_message=user_message, memory_text="", protected_names=self._other_member_names(state))
        if not grounding_rep.grounded:
            self.logger.log_event(
                "grounding_violation", {"violations": grounding_rep.violations, "pattern": "single_step_workflow"},
                session_id=state.session_id, session_date=state.session_date, account_id=state.account_id,
                member_id=state.active_member_id, test_case_id=test_case_id,
            )
            reply = grounding_rep.safe_response
        lifecycle.append({"phase": "verify_and_respond", "grounded": grounding_rep.grounded, "tokens": 0})
        return self._finalize_turn(
            state, before_snap, user_message, reply, route.pattern, lifecycle, total_tokens,
            understanding=understanding, validation_result=val_res, react_steps=[], tool_observations=[obs],
            grounding_report=grounding_rep, test_case_id=test_case_id,
        )

    def _finalize_turn(
        self,
        state: ConversationState,
        before_snap: Dict[str, Any],
        user_message: str,
        reply: str,
        pattern_used: str,
        lifecycle: List[Dict[str, Any]],
        total_tokens: int,
        *,
        understanding: Optional[TurnUnderstanding] = None,
        validation_result: Optional[ValidationResult] = None,
        react_steps: Optional[List[ReActStepRecord]] = None,
        tool_observations: Optional[List[Dict[str, Any]]] = None,
        grounding_report: Optional[GroundingReport] = None,
        budget_report: Optional[BudgetReport] = None,
        react_stopped_reason: Optional[str] = None,
        react_adapted_after_error: bool = False,
        test_case_id: Optional[str] = None,
    ) -> TurnResult:
        state.turn_count += 1
        state.history.append({"role": "user", "content": user_message})
        state.history.append({"role": "assistant", "content": reply})
        self.state_store.save(state)
        after_snap = state.snapshot()

        # One record per assistant reply (PII-redacted by the logger): the source for Task 7(a) quality
        # sampling and for tracing any quoted reply in the report back to the unedited log.
        self.logger.log_event(
            "turn_result",
            {
                "pattern": pattern_used,
                "turn": state.turn_count,
                "user_message": user_message,
                "reply": reply,
                "total_tokens": total_tokens,
                "react_steps": len(react_steps or []),
                "react_stopped_reason": react_stopped_reason,
                "react_adapted_after_error": react_adapted_after_error,
                "grounded": None if grounding_report is None else grounding_report.grounded,
                "phases": [p.get("phase") for p in lifecycle],
            },
            session_id=state.session_id,
            session_date=state.session_date,
            account_id=state.account_id,
            member_id=state.active_member_id,
            test_case_id=test_case_id,
        )

        return TurnResult(
            response=reply,
            pattern_used=pattern_used,
            understanding=understanding,
            validation_result=validation_result,
            react_steps=react_steps or [],
            tool_observations=tool_observations or [],
            grounding_report=grounding_report,
            budget_report=budget_report,
            state_diff=diff_state(before_snap, after_snap),
            lifecycle_trace=lifecycle,
            total_tokens=total_tokens,
            react_stopped_reason=react_stopped_reason,
            react_adapted_after_error=react_adapted_after_error,
        )
