"""Custom ReAct Loop (Thought -> Action -> Observation -> Repeat) for ServiceMate (Task 3b).

Key engineering features:
  - Explicit step trace with per-step token counts (used for Task 1d lifecycle reporting).
  - Stopping rules: max_steps cap, duplicate-failing-call circuit breaker, terminal confirmation/answer.
  - Adaptive error handling: feeds structured tool error observations back into the prompt so
    the agent adapts its plan (e.g., searching an available alternative edition) rather than
    blindly repeating a failed call.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.config import PROMPTS_DIR
from src.llm.client import UnifiedLLMClient, count_tokens
from src.tools.library_tools import LibraryToolRegistry, TOOL_SCHEMAS, format_tools_schema
from src.validation.output_validator import validate_react_step


@dataclass
class ReActStepRecord:
    step_num: int
    thought: str
    action: str
    action_input: Dict[str, Any]
    observation: Optional[Dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


@dataclass
class ReActResult:
    final_answer: str
    steps: List[ReActStepRecord] = field(default_factory=list)
    tool_observations: List[Dict[str, Any]] = field(default_factory=list)
    stopped_reason: str = "final_answer"
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    adapted_after_error: bool = False


class ReActAgent:
    """Custom Thought -> Action -> Observation loop with safety & stopping guarantees."""

    def __init__(
        self,
        llm: UnifiedLLMClient,
        tools: LibraryToolRegistry,
        *,
        max_steps: int = 6,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self._react_template = (PROMPTS_DIR / "react_system.txt").read_text(encoding="utf-8")

    def base_prompt(self, *, account_id: str, member_id: str, session_date: str) -> str:
        """The fixed part of the ReAct system prompt (tools, memory and state blanked) — what the token
        budget counts as 'system prompt', so the budget matches the prompt that is actually sent."""
        return (
            self._react_template
            .replace("{tools_schema}", "")
            .replace("{account_id}", account_id)
            .replace("{member_id}", member_id)
            .replace("{session_date}", session_date)
            .replace("{memory_context}", "")
            .replace("{state_summary}", "")
        )

    @staticmethod
    def _fit_scratchpad(messages: List[Dict[str, str]], prompt_budget: int, prefix_len: int) -> List[str]:
        """Keeps the growing Thought/Action/Observation scratchpad inside the prompt budget by dropping the
        OLDEST action+observation pair first (the newest observations are what the next step needs)."""
        cut: List[str] = []
        total = sum(count_tokens(m["content"]) for m in messages)
        # messages[:prefix_len] = system + short-term history + current user turn (never trimmed here)
        while total > prompt_budget and len(messages) - prefix_len >= 4:
            dropped = messages[prefix_len:prefix_len + 2]
            del messages[prefix_len:prefix_len + 2]
            cut.append(f"react_scratchpad_pair({sum(count_tokens(m['content']) for m in dropped)}t)")
            total = sum(count_tokens(m["content"]) for m in messages)
        return cut

    def run(
        self,
        *,
        user_message: str,
        account_id: str,
        member_id: str,
        session_id: str,
        session_date: str,
        memory_context: str,
        state_summary: str,
        short_term_messages: List[Dict[str, str]],
        allowed_tools: Optional[List[str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        test_case_id: Optional[str] = None,
        prompt_budget: Optional[int] = None,
    ) -> ReActResult:
        tool_list = allowed_tools or list(TOOL_SCHEMAS.keys())
        sys_prompt = (
            self._react_template
            .replace("{tools_schema}", format_tools_schema(tool_list))
            .replace("{account_id}", account_id)
            .replace("{member_id}", member_id)
            .replace("{session_date}", session_date)
            .replace("{memory_context}", memory_context or "(none)")
            .replace("{state_summary}", state_summary or "(fresh session)")
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(short_term_messages)
        messages.append({"role": "user", "content": user_message})

        steps: List[ReActStepRecord] = []
        observations: List[Dict[str, Any]] = []
        failed_call_signatures: Dict[str, int] = {}
        saw_error = False
        adapted_after_error = False
        total_p_tok = 0
        total_c_tok = 0

        prefix_len = 1 + len(short_term_messages) + 1
        for step_num in range(1, self.max_steps + 1):
            if prompt_budget:
                cut = self._fit_scratchpad(messages, prompt_budget, prefix_len)
                if cut:
                    self.llm.logger.log_event(
                        "budget_trim",
                        {"strategy": "react_scratchpad", "budget": prompt_budget, "step": step_num, "items_cut": cut,
                         "tokens_after": sum(count_tokens(m["content"]) for m in messages)},
                        session_id=session_id, session_date=session_date, account_id=account_id, member_id=member_id,
                        test_case_id=test_case_id,
                    )
            resp = self.llm.chat(
                messages,
                model=model,
                temperature=temperature,
                json_mode=True,
                stage=f"react_step_{step_num}",
                session_id=session_id,
                session_date=session_date,
                account_id=account_id,
                member_id=member_id,
                test_case_id=test_case_id,
            )
            total_p_tok += resp.prompt_tokens
            total_c_tok += resp.completion_tokens

            parsed, val_errors, _ = validate_react_step(resp.content, tool_list)
            if parsed is None:
                # Self-correction nudge inside the ReAct loop
                messages.append({"role": "assistant", "content": resp.content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Format error: {'; '.join(val_errors)}. "
                            f"Reply ONLY with valid JSON using an action in {tool_list} or FINAL_ANSWER."
                        ),
                    }
                )
                continue

            if parsed.action == "FINAL_ANSWER":
                steps.append(
                    ReActStepRecord(
                        step_num=step_num,
                        thought=parsed.thought,
                        action="FINAL_ANSWER",
                        action_input={},
                        observation=None,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        latency_ms=resp.latency_ms,
                    )
                )
                return ReActResult(
                    final_answer=parsed.final_answer or "",
                    steps=steps,
                    tool_observations=observations,
                    stopped_reason="final_answer",
                    total_prompt_tokens=total_p_tok,
                    total_completion_tokens=total_c_tok,
                    adapted_after_error=adapted_after_error,
                )

            # Circuit breaker: prevent repeating an identical failing tool call
            call_sig = f"{parsed.action}:{json.dumps(parsed.action_input, sort_keys=True)}"
            if failed_call_signatures.get(call_sig, 0) >= 1:
                obs = {
                    "tool_name": parsed.action,
                    "status": "error",
                    "error_code": "REPEAT_CALL_BLOCKED",
                    "message": (
                        f"You already tried {parsed.action} with the exact same arguments and it failed. "
                        "Do not repeat it; either choose a different tool/argument or return FINAL_ANSWER."
                    ),
                }
            else:
                if saw_error:
                    adapted_after_error = True
                obs = self.tools.execute(
                    parsed.action,
                    parsed.action_input,
                    account_id=account_id,
                    member_id=member_id,
                    session_id=session_id,
                    session_date=session_date,
                    confirmed=False,
                    test_case_id=test_case_id,
                )
                if obs.get("status") == "error":
                    saw_error = True
                    failed_call_signatures[call_sig] = failed_call_signatures.get(call_sig, 0) + 1

            observations.append(obs)
            steps.append(
                ReActStepRecord(
                    step_num=step_num,
                    thought=parsed.thought,
                    action=parsed.action,
                    action_input=parsed.action_input,
                    observation=obs,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    latency_ms=resp.latency_ms,
                )
            )

            # Append Thought/Action + Observation to scratchpad
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"thought": parsed.thought, "action": parsed.action, "action_input": parsed.action_input},
                        ensure_ascii=False,
                    ),
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": f"Observation: {json.dumps(obs, ensure_ascii=False)}",
                }
            )

            # Immediate stop if a mutating tool requested confirmation (cannot proceed until patron replies)
            if obs.get("status") == "confirmation_required":
                return ReActResult(
                    final_answer=str(obs["confirmation_prompt"]),
                    steps=steps,
                    tool_observations=observations,
                    stopped_reason="confirmation_required",
                    total_prompt_tokens=total_p_tok,
                    total_completion_tokens=total_c_tok,
                    adapted_after_error=adapted_after_error,
                )

        # Max steps reached: fail safely using verified observations
        fallback_msg = (
            "I reached the maximum reasoning steps for this turn without completing all checks. "
            "No database changes were made; please clarify your next step."
        )
        if observations and observations[-1].get("message"):
            fallback_msg = str(observations[-1]["message"])
        return ReActResult(
            final_answer=fallback_msg,
            steps=steps,
            tool_observations=observations,
            stopped_reason="max_steps_reached",
            total_prompt_tokens=total_p_tok,
            total_completion_tokens=total_c_tok,
            adapted_after_error=adapted_after_error,
        )
