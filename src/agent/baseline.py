"""Simpler Single-Shot Baseline Agent for Task 3(c) Comparison against ReAct.

Executes AT MOST ONE tool call per user message with NO multi-step observation loop
and NO error-driven replanning. Fast and low-token for simple single-step queries,
but fails on dependent multi-step workflows (e.g., search -> verify fines -> reserve).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.config import PROMPTS_DIR
from src.llm.client import UnifiedLLMClient
from src.tools.library_tools import LibraryToolRegistry, TOOL_SCHEMAS, format_tools_schema
from src.validation.output_validator import repair_and_parse_json


@dataclass
class BaselineResult:
    final_answer: str
    tool_called: Optional[str] = None
    observation: Optional[Dict[str, Any]] = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    latency_ms: float = 0.0


class SingleShotBaselineAgent:
    """Non-iterative single-shot tool-calling baseline (Task 3c)."""

    def __init__(self, llm: UnifiedLLMClient, tools: LibraryToolRegistry) -> None:
        self.llm = llm
        self.tools = tools
        self._template = (PROMPTS_DIR / "baseline_single_shot.txt").read_text(encoding="utf-8")

    def run(
        self,
        *,
        user_message: str,
        account_id: str,
        member_id: str,
        session_id: str,
        session_date: str,
        model: Optional[str] = None,
        test_case_id: Optional[str] = None,
    ) -> BaselineResult:
        prompt = (
            self._template
            .replace("{tools_schema}", format_tools_schema())
            .replace("{account_id}", account_id)
            .replace("{member_id}", member_id)
            .replace("{session_date}", session_date)
            .replace("{user_message}", user_message)
        )
        resp = self.llm.chat(
            [{"role": "user", "content": prompt}],
            model=model,
            temperature=0.0,
            json_mode=True,
            stage="baseline_single_shot",
            session_id=session_id,
            session_date=session_date,
            account_id=account_id,
            member_id=member_id,
            test_case_id=test_case_id,
        )

        obj, _, _ = repair_and_parse_json(resp.content)
        if not obj or obj.get("action") == "FINAL_ANSWER" or obj.get("action") not in TOOL_SCHEMAS:
            ans = (obj or {}).get("final_answer") or "Could you provide the exact book ID or loan ID?"
            return BaselineResult(
                final_answer=str(ans),
                total_prompt_tokens=resp.prompt_tokens,
                total_completion_tokens=resp.completion_tokens,
                latency_ms=resp.latency_ms,
            )

        tool_name = str(obj["action"])
        tool_args = obj.get("action_input") if isinstance(obj.get("action_input"), dict) else {}
        obs = self.tools.execute(
            tool_name,
            tool_args,
            account_id=account_id,
            member_id=member_id,
            session_id=session_id,
            session_date=session_date,
            confirmed=False,
            test_case_id=test_case_id,
        )

        if obs.get("status") == "confirmation_required":
            ans = str(obs["confirmation_prompt"])
        elif obs.get("message"):
            ans = str(obs["message"])
        elif "books" in obs:
            titles = [f"{b['title']} ({b['book_id']}, avail={b['copies_available']})" for b in obs["books"][:4]]
            ans = "Found books: " + (", ".join(titles) if titles else "none")
        elif "total_unpaid_usd" in obs:
            ans = f"Your unpaid fines total ${obs['total_unpaid_usd']:.2f}."
        else:
            ans = json.dumps(obs, ensure_ascii=False)

        return BaselineResult(
            final_answer=ans,
            tool_called=tool_name,
            observation=obs,
            total_prompt_tokens=resp.prompt_tokens,
            total_completion_tokens=resp.completion_tokens,
            latency_ms=resp.latency_ms,
        )
