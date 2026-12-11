"""Short-Term Memory Strategies for Comparison & Runtime Use (Task 4b).

Implements two distinct strategies:
  1. SlidingWindowSTM(window_turns=4): Keeps only the most recent k turns (2*k messages).
     Zero extra LLM calls, bounded tokens, but forgets early session facts once pushed out.
  2. RollingSummaryBufferSTM(recent_turns=2): Keeps the last k raw turns verbatim and
     maintains a compact rolling summary of older turns. Retains early session details
     at a fraction of full-history token cost.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.llm.client import UnifiedLLMClient, count_tokens


@dataclass
class STMOutput:
    strategy: str
    messages: List[Dict[str, str]]
    summary_text: str
    estimated_tokens: int
    turns_dropped: int


class SlidingWindowSTM:
    """Keeps the last `window_turns` user+assistant turn pairs verbatim."""

    def __init__(self, window_turns: int = 4) -> None:
        self.window_turns = window_turns

    def build_context(self, history: List[Dict[str, str]]) -> STMOutput:
        max_msgs = self.window_turns * 2
        kept = history[-max_msgs:] if len(history) > max_msgs else list(history)
        dropped_turns = max(0, (len(history) - len(kept)) // 2)
        toks = sum(count_tokens(m["content"]) for m in kept)
        return STMOutput(
            strategy=f"sliding_window_k{self.window_turns}",
            messages=kept,
            summary_text="",
            estimated_tokens=toks,
            turns_dropped=dropped_turns,
        )


class RollingSummaryBufferSTM:
    """Keeps `recent_turns` raw turns + a compact rolling summary of earlier turns."""

    def __init__(self, recent_turns: int = 2, llm: Optional[UnifiedLLMClient] = None) -> None:
        self.recent_turns = recent_turns
        self.llm = llm

    def build_context(
        self,
        history: List[Dict[str, str]],
        existing_summary: str = "",
        *,
        session_id: Optional[str] = None,
        session_date: Optional[str] = None,
        account_id: Optional[str] = None,
        member_id: Optional[str] = None,
    ) -> STMOutput:
        max_recent_msgs = self.recent_turns * 2
        if len(history) <= max_recent_msgs:
            toks = sum(count_tokens(m["content"]) for m in history)
            return STMOutput(
                strategy=f"rolling_summary_k{self.recent_turns}",
                messages=list(history),
                summary_text=existing_summary,
                estimated_tokens=toks,
                turns_dropped=0,
            )

        older = history[:-max_recent_msgs]
        recent = history[-max_recent_msgs:]

        if self.llm is not None:
            older_text = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in older)
            prompt = (
                "Summarize the following earlier library helpdesk turns into 2-3 concise factual bullets "
                "(preserve exact book titles, IDs, fine amounts, preferences, and decisions):\n\n"
                f"Previous summary: {existing_summary or '(none)'}\n\n"
                f"Earlier turns:\n{older_text}"
            )
            resp = self.llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=160,
                stage="stm_rolling_summary",
                session_id=session_id,
                session_date=session_date,
                account_id=account_id,
                member_id=member_id,
            )
            summary = resp.content.strip()
        else:
            # Deterministic extractive compression preserving key titles, IDs, amounts & intents across ALL older turns
            snippets = []
            for idx in range(0, len(older), 2):
                u_txt = " ".join(older[idx]["content"].split())[:60]
                a_txt = " ".join(older[idx + 1]["content"].split())[:65] if idx + 1 < len(older) else ""
                snippets.append(f"T{idx // 2 + 1}: {u_txt} -> {a_txt}")
            summary = "Earlier turns summary: " + " | ".join(snippets)

        msgs = [{"role": "system", "content": f"Conversation Summary (earlier turns): {summary}"}] + list(recent)
        toks = sum(count_tokens(m["content"]) for m in msgs)
        return STMOutput(
            strategy=f"rolling_summary_k{self.recent_turns}",
            messages=msgs,
            summary_text=summary,
            estimated_tokens=toks,
            turns_dropped=len(older) // 2,
        )
