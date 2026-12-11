"""Context Token Budget Manager (Task 4e).

Budget allocation (default 4,096 total context tokens; 800 reserved for reply -> 3,296 prompt budget):
  - System Prompt:       600 tokens (protected)
  - Tool Schemas:        550 tokens (protected; pruned dynamically by Router)
  - Conversation State:  250 tokens (protected)
  - Long-Term Memory:    450 tokens (ranked; lowest-score dropped first under pressure)
  - Short-Term History: 1446 tokens (trimmed/compressed first under pressure)
  - Reserved Reply:      800 tokens (always preserved)

Compares two overflow strategies:
  1. `fifo`: Naive First-In-First-Out truncation (drops oldest turns & memories blindly).
  2. `priority`: Priority-Aware Selective Trimming (protects system prompt, current turn,
     pending confirmation state, and high-relevance semantic memories; trims low-ranked
     episodic memories and older STM turns first).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.llm.client import count_tokens
from src.utils.logger import StructuredLogger


@dataclass
class BudgetReport:
    strategy: str
    total_budget: int
    reply_reserve: int
    available_prompt_budget: int
    tokens_before: int
    tokens_after: int
    breakdown: Dict[str, int]
    items_cut: List[str] = field(default_factory=list)
    kept_ltm: List[Dict[str, Any]] = field(default_factory=list)
    kept_stm: List[Dict[str, str]] = field(default_factory=list)


class TokenBudgetManager:
    """Enforces context budget and logs exact trim decisions for Task 4(e)."""

    def __init__(
        self,
        total_budget: int = 4096,
        reply_reserve: int = 800,
        logger: Optional[StructuredLogger] = None,
    ) -> None:
        self.total_budget = total_budget
        self.reply_reserve = reply_reserve
        self.available_prompt_budget = max(256, total_budget - reply_reserve)
        self.logger = logger

    def fit(
        self,
        *,
        system_prompt: str,
        tools_schema: str,
        state_summary: str,
        current_user_message: str,
        ltm_items: List[Dict[str, Any]],
        stm_messages: List[Dict[str, str]],
        strategy: str = "priority",
        session_id: Optional[str] = None,
        session_date: Optional[str] = None,
        account_id: Optional[str] = None,
        member_id: Optional[str] = None,
    ) -> BudgetReport:
        sys_tok = count_tokens(system_prompt)
        tools_tok = count_tokens(tools_schema)
        state_tok = count_tokens(state_summary)
        user_tok = count_tokens(current_user_message)

        kept_ltm = list(ltm_items)
        kept_stm = list(stm_messages)
        items_cut: List[str] = []

        def current_total() -> int:
            return (
                sys_tok
                + tools_tok
                + state_tok
                + user_tok
                + sum(count_tokens(x["text"]) for x in kept_ltm)
                + sum(count_tokens(m["content"]) for m in kept_stm)
            )

        tokens_before = current_total()

        if tokens_before > self.available_prompt_budget:
            if strategy == "fifo":
                # Naive FIFO: drop oldest STM messages first, then oldest LTM items by date
                while current_total() > self.available_prompt_budget and kept_stm:
                    dropped = kept_stm.pop(0)
                    items_cut.append(f"fifo_stm:{dropped['role']}({count_tokens(dropped['content'])}t)")
                if current_total() > self.available_prompt_budget and kept_ltm:
                    kept_ltm.sort(key=lambda x: x.get("date", ""))  # oldest first
                    while current_total() > self.available_prompt_budget and kept_ltm:
                        dropped = kept_ltm.pop(0)
                        items_cut.append(f"fifo_ltm:{dropped['id']}({count_tokens(dropped['text'])}t)")
            else:
                # Priority-Aware:
                # 1. Trim oldest non-summary STM turns while preserving at least the last 2 messages
                while current_total() > self.available_prompt_budget and len(kept_stm) > 2:
                    dropped = kept_stm.pop(0)
                    items_cut.append(f"priority_old_stm:{dropped['role']}({count_tokens(dropped['content'])}t)")

                # 2. Trim lowest-ranked episodic memories first, keeping high-relevance semantic memories
                while current_total() > self.available_prompt_budget and any(x["type"] == "episodic" for x in kept_ltm):
                    ep_idx = min(
                        (i for i, x in enumerate(kept_ltm) if x["type"] == "episodic"),
                        key=lambda i: kept_ltm[i].get("score", 0.0),
                    )
                    dropped = kept_ltm.pop(ep_idx)
                    items_cut.append(f"priority_low_episodic:{dropped['id']}({count_tokens(dropped['text'])}t)")

                # 3. Trim lowest-ranked remaining semantic memories
                while current_total() > self.available_prompt_budget and kept_ltm:
                    sem_idx = min(range(len(kept_ltm)), key=lambda i: kept_ltm[i].get("score", 0.0))
                    dropped = kept_ltm.pop(sem_idx)
                    items_cut.append(f"priority_low_semantic:{dropped['id']}({count_tokens(dropped['text'])}t)")

                # 4. Last resort: drop remaining STM messages
                while current_total() > self.available_prompt_budget and kept_stm:
                    dropped = kept_stm.pop(0)
                    items_cut.append(f"priority_last_stm:{dropped['role']}({count_tokens(dropped['content'])}t)")

        tokens_after = current_total()
        breakdown = {
            "system_prompt": sys_tok,
            "tools_schema": tools_tok,
            "conversation_state": state_tok,
            "current_user_turn": user_tok,
            "long_term_memory": sum(count_tokens(x["text"]) for x in kept_ltm),
            "short_term_history": sum(count_tokens(m["content"]) for m in kept_stm),
            "reply_reserve": self.reply_reserve,
        }

        if self.logger and items_cut:
            self.logger.log_event(
                "budget_trim",
                {
                    "strategy": strategy,
                    "budget": self.available_prompt_budget,
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                    "items_cut": items_cut,
                },
                session_id=session_id,
                session_date=session_date,
                account_id=account_id,
                member_id=member_id,
            )

        return BudgetReport(
            strategy=strategy,
            total_budget=self.total_budget,
            reply_reserve=self.reply_reserve,
            available_prompt_budget=self.available_prompt_budget,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            breakdown=breakdown,
            items_cut=items_cut,
            kept_ltm=kept_ltm,
            kept_stm=kept_stm,
        )
