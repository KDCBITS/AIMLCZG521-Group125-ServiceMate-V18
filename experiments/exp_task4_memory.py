"""Task 4 Experiments: External State, STM Comparison, 3-Session LTM Across Dates (Fresh Subprocesses), Forget, Privacy & Token Budget."""
from __future__ import annotations

import json
import subprocess
import sys
from typing import Any, Dict, List

from src.agent.conversation_manager import ConversationManager
from src.config import PROJECT_ROOT, Settings, get_settings
from src.db.database import LibraryDatabase
from src.memory.long_term import LongTermMemoryStore
from src.memory.short_term import RollingSummaryBufferSTM, SlidingWindowSTM
from src.memory.token_budget import TokenBudgetManager
from src.tools.library_tools import format_tools_schema
from src.utils.logger import StructuredLogger


def run_task4(settings: Settings, logger: StructuredLogger) -> Dict[str, Any]:
    # ------------------------------------------------------------------
    # 4(a) & 4(b): External State Diffs + Short-Term Memory Comparison (10-turn Session 1)
    # ------------------------------------------------------------------
    logger.set_experiment_tag("task4ab_state_and_stm")
    db = LibraryDatabase(settings.db_path)
    db.reset_and_seed()
    mgr = ConversationManager(db=db, settings=settings, logger=logger)

    ten_turns = [
        "Hi, I want to look for Dune by Frank Herbert.",
        "What are the library opening hours?",
        "Check my unpaid fines.",
        "What books do I currently have checked out on my loans?",
        "Search for available Sci-Fi books by Isaac Asimov.",
        "What is our family plan tier and shared address?",
        "Search for Wolf Hall in the catalog.",
        "Check my active reservations.",
        "Search for Atomic Habits.",
        "Search for Thinking, Fast and Slow.",
    ]
    state_diffs: List[Dict[str, Any]] = []
    for idx, msg in enumerate(ten_turns, 1):
        res = mgr.handle_turn(
            session_id="sess-t4-stm",
            account_id="ACC-1001",
            member_id="M-1001-A",
            user_message=msg,
            session_date="2026-11-15",
            test_case_id=f"T4-STM-{idx}",
        )
        state_diffs.append({"turn": idx, "user": msg, "state_diff": res.state_diff})

    st = mgr.state_store.load_or_create(
        session_id="sess-t4-stm", account_id="ACC-1001", member_id="M-1001-A", session_date="2026-11-15"
    )
    sw_out = SlidingWindowSTM(window_turns=4).build_context(st.history)
    rs_out = RollingSummaryBufferSTM(recent_turns=2, llm=None).build_context(st.history)

    # Check if Turn 1 ("Dune") & Turn 3 ("fines") are still retained by each strategy
    sw_blob = " ".join(m["content"] for m in sw_out.messages).lower()
    rs_blob = " ".join(m["content"] for m in rs_out.messages).lower()
    stm_comparison = {
        "sliding_window_k4": {
            "estimated_tokens": sw_out.estimated_tokens,
            "turns_dropped": sw_out.turns_dropped,
            "retains_turn1_dune": "dune" in sw_blob,
            "retains_turn3_fines": "2.50" in sw_blob or "fine" in sw_blob,
        },
        "rolling_summary_k2": {
            "estimated_tokens": rs_out.estimated_tokens,
            "turns_dropped": rs_out.turns_dropped,
            "retains_turn1_dune": "dune" in rs_blob,
            "retains_turn3_fines": "2.50" in rs_blob or "fine" in rs_blob,
            "summary_preview": rs_out.summary_text[:220],
        },
    }

    # ------------------------------------------------------------------
    # 4(c) & 4(d): 3 Fresh-Process Sessions Across Different Dates + Fact Update + Total Forget + Retrieval Comparison
    # ------------------------------------------------------------------
    ltm_db_path = settings.db_path.parent / "ltm_multisession.db"
    LibraryDatabase(ltm_db_path).reset_and_seed()

    def _run_fresh_session(tag: str, sid: str, sdate: str, turns: List[str]) -> List[Dict[str, str]]:
        code = (
            "import json\n"
            "from src.config import Settings\n"
            "from src.db.database import LibraryDatabase\n"
            "from src.utils.logger import StructuredLogger\n"
            "from src.agent.conversation_manager import ConversationManager\n"
            f"s = Settings(provider={settings.provider!r}, model_primary={settings.model_primary!r}, model_secondary={settings.model_secondary!r}, db_path={str(ltm_db_path)!r}, log_path={str(settings.log_path)!r})\n"
            f"lg = StructuredLogger(s.log_path)\n"
            f"lg.set_experiment_tag({tag!r})\n"
            "m = ConversationManager(db=LibraryDatabase(s.db_path), settings=s, logger=lg)\n"
            "outs = []\n"
            f"for i, msg in enumerate({turns!r}, 1):\n"
            f"    r = m.handle_turn(session_id={sid!r}, account_id='ACC-1001', member_id='M-1001-A', user_message=msg, session_date={sdate!r}, test_case_id=f'{tag}-{{i}}')\n"
            "    outs.append({'user': msg, 'assistant': r.response})\n"
            "print(json.dumps(outs))\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Fresh-session subprocess '{tag}' failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    sess1 = _run_fresh_session(
        "task4c_session1_nov15",
        "ltm-sess-1",
        "2026-11-15",
        ["I prefer Paperback editions.", "Yes, save that.", "Reserve Dune (BK-101) for me.", "Yes, confirm."],
    )
    sess2 = _run_fresh_session(
        "task4c_session2_nov20",
        "ltm-sess-2",
        "2026-11-20",
        ["What do you remember about me?", "Actually I prefer Audiobook editions now.", "Yes, update it."],
    )
    sess3 = _run_fresh_session(
        "task4c_session3_nov26",
        "ltm-sess-3",
        "2026-11-26",
        ["What do you remember about me?", "Please forget my format preference.", "What do you remember about me?"],
    )
    sess4_verify = _run_fresh_session(
        "task4c_session4_verify_forget",
        "ltm-sess-4",
        "2026-11-27",
        ["What do you remember about me?"],
    )

    # Compare LTM retrieval strategies (Recency-Only vs Hybrid Relevance+Recency+Importance)
    logger.set_experiment_tag("task4c_retrieval_compare")
    ltm_db = LibraryDatabase(ltm_db_path)
    ltm_store = LongTermMemoryStore(ltm_db, logger)
    # Add diverse dated facts/episodes to test topical recall vs recency
    ltm_store.upsert_semantic_fact(account_id="ACC-1001", member_id="M-1001-A", fact_key="preferred_genre", fact_value="Sci-Fi space opera", session_date="2026-10-01")
    ltm_store.upsert_semantic_fact(account_id="ACC-1001", member_id="M-1001-A", fact_key="pickup_time", fact_value="weekday mornings", session_date="2026-11-25")
    ltm_store.add_episode(account_id="ACC-1001", member_id="M-1001-A", session_id="hist-1", event_date="2026-10-05", summary="Reserved Sci-Fi novel Foundation by Isaac Asimov.", tags=["sci-fi", "asimov"], importance=0.9)
    ltm_store.add_episode(account_id="ACC-1001", member_id="M-1001-A", session_id="hist-2", event_date="2026-11-24", summary="Asked about Sunday opening hours.", tags=["hours"], importance=0.3)

    query = "Recommend a Sci-Fi book by Asimov"
    rec_top2 = ltm_store.retrieve_ranked(account_id="ACC-1001", member_id="M-1001-A", query=query, current_date="2026-11-26", strategy="recency", top_k=2)
    hyb_top2 = ltm_store.retrieve_ranked(account_id="ACC-1001", member_id="M-1001-A", query=query, current_date="2026-11-26", strategy="hybrid", top_k=2)

    # ------------------------------------------------------------------
    # 4(e): Token Budget — FIFO vs Priority-Aware on the REAL prompt parts of the 10-turn session
    #       (ReAct system base + full tool schema + state + ranked LTM + full STM history), at the default
    #       4096/800 budget and a tight 2048/350 budget, so the cuts shown are the cuts the assistant makes.
    # ------------------------------------------------------------------
    logger.set_experiment_tag("task4e_token_budget")
    react_base = mgr.react.base_prompt(account_id="ACC-1001", member_id="M-1001-A", session_date="2026-11-15")
    all_ltm = ltm_store.retrieve_ranked(account_id="ACC-1001", member_id="M-1001-A", query=query, current_date="2026-11-26", strategy="hybrid", top_k=10)
    # Measure the real prompt first, then derive the tight budgets from it: the fixed parts (ReAct base, tool
    # schema, state, user turn) always fit; the tight tiers leave room for only 50% / 20% of the memory parts
    # (LTM + STM), so the cuts shown are decided by strategy, not by tokenizer differences between machines.
    probe = TokenBudgetManager(total_budget=1_000_000, reply_reserve=0, logger=None).fit(
        system_prompt=react_base, tools_schema=format_tools_schema(), state_summary=st.to_prompt_summary(),
        current_user_message=query, ltm_items=all_ltm, stm_messages=st.history, strategy="priority",
    )
    fixed_tokens = sum(probe.breakdown[k] for k in ("system_prompt", "tools_schema", "conversation_state", "current_user_turn"))
    memory_tokens = probe.breakdown["long_term_memory"] + probe.breakdown["short_term_history"]
    reserve = settings.reply_reserve
    budget_tiers = {
        f"default_{settings.token_budget}_{reserve}": (settings.token_budget, reserve),
        "tight_fixed_plus_50pct_memory": (fixed_tokens + int(0.5 * memory_tokens) + reserve, reserve),
        "very_tight_fixed_plus_20pct_memory": (fixed_tokens + int(0.2 * memory_tokens) + reserve, reserve),
    }
    budget_runs: Dict[str, Any] = {"measured_prompt": {"fixed_tokens": fixed_tokens, "memory_tokens": memory_tokens, "breakdown": probe.breakdown}}
    for label, (total, reserve) in budget_tiers.items():
        mgr_b = TokenBudgetManager(total_budget=total, reply_reserve=reserve, logger=logger)
        reps = {}
        for strategy in ("fifo", "priority"):
            rep = mgr_b.fit(
                system_prompt=react_base,
                tools_schema=format_tools_schema(),
                state_summary=st.to_prompt_summary(),
                current_user_message=query,
                ltm_items=all_ltm,
                stm_messages=st.history,
                strategy=strategy,
                session_id="t4-budget",
                session_date="2026-11-26",
                account_id="ACC-1001",
                member_id="M-1001-A",
            )
            top_sem = next((x for x in all_ltm if x["type"] == "semantic"), None)
            reps[strategy] = {
                "available_prompt_budget": rep.available_prompt_budget,
                "tokens_before": rep.tokens_before,
                "tokens_after": rep.tokens_after,
                "breakdown": rep.breakdown,
                "items_cut": rep.items_cut,
                "kept_ltm_count": len(rep.kept_ltm),
                "kept_stm_count": len(rep.kept_stm),
                "top_semantic_memory_kept": bool(top_sem and any(x["id"] == top_sem["id"] for x in rep.kept_ltm)),
                "latest_user_turn_kept": bool(rep.kept_stm and rep.kept_stm[-2:] == st.history[-2:]),
            }
        budget_runs[label] = reps
    default_label = next(k for k in budget_runs if k.startswith("default_"))
    fifo_rep_default = budget_runs[default_label]["fifo"]
    prio_rep_default = budget_runs[default_label]["priority"]

    return {
        "task": "Task 4 — Conversation State, Memory, Privacy & Token Budget",
        "state_diffs_sample": state_diffs[:4],
        "stm_comparison": stm_comparison,
        "ltm_three_sessions": {
            "session_1_nov15": sess1,
            "session_2_nov20": sess2,
            "session_3_nov26": sess3,
            "session_4_post_forget_restart": sess4_verify,
            "forget_verified_clean": ("audiobook" not in sess4_verify[0]["assistant"].lower() and "paperback" not in sess4_verify[0]["assistant"].lower()),
        },
        "ltm_retrieval_comparison": {
            "query": query,
            "recency_top2": [{"id": x["id"], "score": x["score"], "text": x["text"]} for x in rec_top2],
            "hybrid_top2": [{"id": x["id"], "score": x["score"], "text": x["text"]} for x in hyb_top2],
        },
        "token_budget_comparison": {
            "note": "Real prompt parts from the 10-turn session; 'tokens' are tiktoken cl100k estimates, actual provider counts are in the llm_call log lines.",
            "runs": budget_runs,
            "fifo": {"tokens_before": fifo_rep_default["tokens_before"], "tokens_after": fifo_rep_default["tokens_after"], "items_cut_count": len(fifo_rep_default["items_cut"]), "kept_ltm_count": fifo_rep_default["kept_ltm_count"], "kept_stm_count": fifo_rep_default["kept_stm_count"]},
            "priority": {"tokens_before": prio_rep_default["tokens_before"], "tokens_after": prio_rep_default["tokens_after"], "items_cut_count": len(prio_rep_default["items_cut"]), "kept_ltm_count": prio_rep_default["kept_ltm_count"], "kept_stm_count": prio_rep_default["kept_stm_count"]},
        },
    }


if __name__ == "__main__":
    s = get_settings()
    lg = StructuredLogger(s.log_path)
    print(json.dumps(run_task4(s, lg), indent=2))
