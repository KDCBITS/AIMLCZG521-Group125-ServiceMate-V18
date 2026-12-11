"""Task 1 Experiment: Orchestration Pattern Routing & Full Agent Lifecycle Trace (Tasks 1c, 1d)."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from src.agent.conversation_manager import ConversationManager
from src.config import Settings, get_settings
from src.db.database import LibraryDatabase
from src.utils.logger import StructuredLogger


def run_task1(settings: Settings, logger: StructuredLogger) -> Dict[str, Any]:
    db = LibraryDatabase(settings.db_path)
    db.reset_and_seed()
    logger.set_experiment_tag("task1_lifecycle")
    mgr = ConversationManager(db=db, settings=settings, logger=logger, optimization_enabled=True)

    scenarios = [
        ("T1-FAQ", "sess-t1-faq", "ACC-1001", "M-1001-A", "What are the library opening hours?"),
        ("T1-SINGLE", "sess-t1-single", "ACC-1001", "M-1001-A", "Search for the book Dune in the catalog."),
        (
            "T1-MULTI-1",
            "sess-t1-multi",
            "ACC-1001",
            "M-1001-A",
            "Check my unpaid fines and search for available Sci-Fi books by Isaac Asimov, then reserve Foundation.",
        ),
        ("T1-MULTI-2", "sess-t1-multi", "ACC-1001", "M-1001-A", "Yes, confirm."),
    ]

    traces: List[Dict[str, Any]] = []
    for tc_id, sid, acc, mem, msg in scenarios:
        res = mgr.handle_turn(
            session_id=sid,
            account_id=acc,
            member_id=mem,
            user_message=msg,
            session_date="2026-11-15",
            test_case_id=tc_id,
        )
        traces.append(
            {
                "case_id": tc_id,
                "user_message": msg,
                "pattern_used": res.pattern_used,
                "total_tokens": res.total_tokens,
                "lifecycle_trace": res.lifecycle_trace,
                "response": res.response,
            }
        )
    return {"task": "Task 1 — Design & Lifecycle", "traces": traces}


if __name__ == "__main__":
    s = get_settings()
    lg = StructuredLogger(s.log_path)
    out = run_task1(s, lg)
    print(json.dumps(out, indent=2))
