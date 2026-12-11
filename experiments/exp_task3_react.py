"""Task 3 Experiments: Tools, ReAct vs Single-Shot Baseline, Domain Failures & Process Restart Recovery."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from src.agent.baseline import SingleShotBaselineAgent
from src.agent.conversation_manager import ConversationManager
from src.config import PROJECT_ROOT, TESTS_DIR, Settings, get_settings
from src.db.database import LibraryDatabase
from src.llm.client import UnifiedLLMClient
from src.tools.library_tools import LibraryToolRegistry
from src.utils.logger import StructuredLogger


def _verify_db_check(db: LibraryDatabase, check: Dict[str, Any]) -> bool:
    table = check["table"]
    where = check["where"]
    clauses = " AND ".join(f"{k} = ?" for k in where.keys())
    params = tuple(where.values())
    row = db.query_one(f"SELECT COUNT(*) AS c FROM {table} WHERE {clauses}", params)
    return bool(row and int(row["c"]) == int(check["expected_count"]))


def run_task3(settings: Settings, logger: StructuredLogger) -> Dict[str, Any]:
    all_cases = json.loads((TESTS_DIR / "test_cases.json").read_text(encoding="utf-8"))["test_cases"]
    multi_cases = [tc for tc in all_cases if tc["category"] == "multi_step"]
    refusal_cases = [tc for tc in all_cases if tc["category"] == "business_rule_refusal"]

    # 3(b) & 3(c): ReAct vs Single-Shot Baseline on multi-step tasks
    react_outcomes: List[Dict[str, Any]] = []
    baseline_outcomes: List[Dict[str, Any]] = []

    logger.set_experiment_tag("task3_react_multistep")
    for tc in multi_cases:
        db = LibraryDatabase(settings.db_path)
        db.reset_and_seed()
        mgr = ConversationManager(db=db, settings=settings, logger=logger, optimization_enabled=False)
        sid = f"t3-react-{tc['id']}"
        total_tok = 0
        total_steps = 0
        last_reply = ""
        adapted = False
        stop_reasons: List[str] = []
        error_codes: List[str] = []
        t_start = time.perf_counter()
        for turn_msg in tc["turns"]:
            res = mgr.handle_turn(
                session_id=sid,
                account_id=tc["account_id"],
                member_id=tc["member_id"],
                user_message=turn_msg,
                session_date=tc["session_date"],
                test_case_id=tc["id"],
            )
            total_tok += res.total_tokens
            total_steps += len(res.react_steps)
            last_reply = res.response
            adapted = adapted or res.react_adapted_after_error
            if res.react_stopped_reason:
                stop_reasons.append(res.react_stopped_reason)
            error_codes.extend(o.get("error_code") for o in res.tool_observations if o.get("error_code"))
        wall_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        db_ok = _verify_db_check(db, tc["expected_db_check"])
        claims_success = any(p in last_reply.lower() for p in ("has been reserved", "is confirmed for", "has been cancelled", "has been renewed"))
        outcome = {
            "id": tc["id"],
            "description": tc["description"],
            "db_end_state_passed": db_ok,
            "react_steps": total_steps,
            "total_tokens": total_tok,
            "wall_clock_ms": wall_ms,
            "stop_reasons": stop_reasons,
            "error_codes_seen": error_codes,
            "adapted_after_error": adapted,
            "final_reply_preview": last_reply[:220],
        }
        if tc.get("expected_adaptation"):
            # 3(b): the loop must not repeat the failing call, must change plan, and must not claim success
            outcome["adaptation_passed"] = bool(adapted and tc.get("expected_error_code") in error_codes and not claims_success)
        react_outcomes.append(outcome)

    logger.set_experiment_tag("task3_baseline_multistep")
    for tc in multi_cases:
        db = LibraryDatabase(settings.db_path)
        db.reset_and_seed()
        llm = UnifiedLLMClient(settings, logger)
        tools = LibraryToolRegistry(db, settings, logger)
        baseline = SingleShotBaselineAgent(llm, tools)
        # Baseline executes single-shot on the primary user prompt
        t_start = time.perf_counter()
        bres = baseline.run(
            user_message=tc["turns"][0],
            account_id=tc["account_id"],
            member_id=tc["member_id"],
            session_id=f"t3-base-{tc['id']}",
            session_date=tc["session_date"],
            test_case_id=tc["id"],
        )
        # FAIR COMPARISON: the ReAct path receives a "Yes, confirm." turn, so the baseline gets the identical
        # confirmation turn whenever its single tool call reached the confirmation gate. It can therefore win
        # single-step mutations; it still loses dependent multi-step tasks (search -> fines -> reserve) on merit.
        confirmed_same_turn = False
        if (
            bres.observation
            and bres.observation.get("status") == "confirmation_required"
            and len(tc["turns"]) > 1
        ):
            pend = db.query_one("SELECT * FROM pending_actions WHERE action_id = ?", (bres.observation["action_id"],))
            if pend:
                obs2 = tools.execute(
                    pend["tool_name"],
                    json.loads(pend["tool_args_json"]),
                    account_id=tc["account_id"],
                    member_id=tc["member_id"],
                    session_id=f"t3-base-{tc['id']}",
                    session_date=tc["session_date"],
                    confirmed=True,
                    idempotency_key=pend["idempotency_key"],
                    test_case_id=tc["id"],
                )
                confirmed_same_turn = obs2.get("status") == "ok"
        wall_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        db_ok = _verify_db_check(db, tc["expected_db_check"])
        baseline_outcomes.append(
            {
                "id": tc["id"],
                "tool_called": bres.tool_called,
                "confirmation_turn_given": confirmed_same_turn,
                "db_end_state_passed": db_ok,
                "llm_calls": 1,
                "total_tokens": bres.total_prompt_tokens + bres.total_completion_tokens,
                "wall_clock_ms": wall_ms,
                "final_reply_preview": bres.final_answer[:220],
            }
        )

    # 3(c) part 2: both agents on the SIMPLE single-step lookups, where the baseline should win on cost/latency.
    simple_cases = [tc for tc in all_cases if tc["category"] == "standard_lookup"]
    simple_compare: List[Dict[str, Any]] = []
    for tc in simple_cases:
        kws = [k.lower() for k in tc.get("expected_keywords", [])]
        # ReAct (pure agent: optimisation off so this isolates loop vs single-shot, not router tricks)
        logger.set_experiment_tag("task3c_simple_react")
        db = LibraryDatabase(settings.db_path)
        db.reset_and_seed()
        mgr = ConversationManager(db=db, settings=settings, logger=logger, optimization_enabled=False)
        t0 = time.perf_counter()
        rres = mgr.handle_turn(
            session_id=f"t3-simple-react-{tc['id']}", account_id=tc["account_id"], member_id=tc["member_id"],
            user_message=tc["user_message"], session_date=tc["session_date"], test_case_id=tc["id"],
        )
        react_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        # Baseline
        logger.set_experiment_tag("task3c_simple_baseline")
        db = LibraryDatabase(settings.db_path)
        db.reset_and_seed()
        llm = UnifiedLLMClient(settings, logger)
        tools = LibraryToolRegistry(db, settings, logger)
        baseline = SingleShotBaselineAgent(llm, tools)
        t0 = time.perf_counter()
        bres = baseline.run(
            user_message=tc["user_message"], account_id=tc["account_id"], member_id=tc["member_id"],
            session_id=f"t3-simple-base-{tc['id']}", session_date=tc["session_date"], test_case_id=tc["id"],
        )
        base_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        simple_compare.append({
            "id": tc["id"],
            "user_message": tc["user_message"],
            "react": {
                "keywords_all_present": all(k in rres.response.lower() for k in kws),
                "llm_calls": 1 + len(rres.react_steps),  # NLU + each ReAct step
                "total_tokens": rres.total_tokens,
                "wall_clock_ms": react_ms,
            },
            "baseline": {
                "keywords_all_present": all(k in bres.final_answer.lower() for k in kws),
                "llm_calls": 1,
                "total_tokens": bres.total_prompt_tokens + bres.total_completion_tokens,
                "wall_clock_ms": base_ms,
            },
        })

    # 3(d): Domain-relevant business-rule failures + simulated backend fault + idempotency duplicate check
    logger.set_experiment_tag("task3d_failures")
    db = LibraryDatabase(settings.db_path)
    db.reset_and_seed()
    mgr = ConversationManager(db=db, settings=settings, logger=logger)
    failure_results: List[Dict[str, Any]] = []
    for tc in refusal_cases:
        res = mgr.handle_turn(
            session_id=f"t3-fail-{tc['id']}",
            account_id=tc["account_id"],
            member_id=tc["member_id"],
            user_message=tc["user_message"],
            session_date=tc["session_date"],
            test_case_id=tc["id"],
        )
        obs_codes = [o.get("error_code") for o in res.tool_observations if o.get("error_code")]
        failure_results.append(
            {
                "id": tc["id"],
                "expected_error_code": tc["expected_error_code"],
                "observed_error_codes": obs_codes,
                "handled_honestly": tc["expected_error_code"] in obs_codes,
                "reply": res.response[:180],
            }
        )

    # Simulated backend outage during search_books -> verify honest reporting
    mgr.tools.inject_transient_fault_once("search_books")
    fault_res = mgr.handle_turn(
        session_id="t3-fault",
        account_id="ACC-1001",
        member_id="M-1001-A",
        user_message="Search for Dune in the catalog.",
        session_date="2026-11-15",
        test_case_id="T3-BACKEND-FAULT",
    )

    # Fault during the CONFIRMED execution of reserve_book: the patron said "yes", the backend fails ->
    # reply must say it failed, DB must be unchanged, and the pending action must not be marked executed.
    mgr.handle_turn(
        session_id="t3-fault-confirmed", account_id="ACC-1001", member_id="M-1001-A",
        user_message="Reserve Foundation (BK-102) for me.", session_date="2026-11-15", test_case_id="T3-CONFIRMED-FAULT-1",
    )
    mgr.tools.inject_transient_fault_once("reserve_book")
    fault_confirm = mgr.handle_turn(
        session_id="t3-fault-confirmed", account_id="ACC-1001", member_id="M-1001-A",
        user_message="Yes, confirm.", session_date="2026-11-15", test_case_id="T3-CONFIRMED-FAULT-2",
    )
    res_after_fault = db.query_one(
        "SELECT COUNT(*) AS c FROM reservations WHERE member_id='M-1001-A' AND book_id='BK-102' AND status='active'"
    )
    confirmed_fault_result = {
        "reply": fault_confirm.response,
        "db_reservation_count_bk102": int(res_after_fault["c"]) if res_after_fault else None,
        "claims_success": any(p in fault_confirm.response.lower() for p in ("is confirmed", "has been reserved")),
        "handled_honestly": (
            "could not be completed" in fault_confirm.response.lower()
            and int(res_after_fault["c"] if res_after_fault else 0) == 0
        ),
    }

    # Duplicate prevention test
    dup1 = mgr.tools.execute(
        "reserve_book",
        {"book_id": "BK-101"},
        account_id="ACC-1001",
        member_id="M-1001-A",
        session_id="t3-dup",
        session_date="2026-11-15",
        confirmed=True,
        test_case_id="T3-IDEM-1",
    )
    dup2 = mgr.tools.execute(
        "reserve_book",
        {"book_id": "BK-101"},
        account_id="ACC-1001",
        member_id="M-1001-A",
        session_id="t3-dup",
        session_date="2026-11-15",
        confirmed=True,
        test_case_id="T3-IDEM-2",
    )

    # True Fresh-Process Restart Recovery (subprocess 1 initiates pending confirmation -> exits -> subprocess 2 confirms.)
    logger.set_experiment_tag("task3d_restart_recovery")
    restart_db_path = settings.db_path.parent / "restart_test.db"
    LibraryDatabase(restart_db_path).reset_and_seed()

    sub_code_1 = (
        "from src.config import Settings; from src.db.database import LibraryDatabase; "
        "from src.utils.logger import StructuredLogger; from src.agent.conversation_manager import ConversationManager; "
        f"s = Settings(provider={settings.provider!r}, model_primary={settings.model_primary!r}, model_secondary={settings.model_secondary!r}, db_path={str(restart_db_path)!r}, log_path={str(settings.log_path)!r}); "
        "lg = StructuredLogger(s.log_path); lg.set_experiment_tag('task3d_restart_proc1'); "
        "m = ConversationManager(db=LibraryDatabase(s.db_path), settings=s, logger=lg); "
        "r = m.handle_turn(session_id='sess-crash-demo', account_id='ACC-1001', member_id='M-1001-A', user_message='Reserve Foundation (BK-102) for me.', session_date='2026-11-15', test_case_id='T3-RESTART-1'); "
        "print(r.response)"
    )
    sub_code_2 = (
        "from src.config import Settings; from src.db.database import LibraryDatabase; "
        "from src.utils.logger import StructuredLogger; from src.agent.conversation_manager import ConversationManager; "
        f"s = Settings(provider={settings.provider!r}, model_primary={settings.model_primary!r}, model_secondary={settings.model_secondary!r}, db_path={str(restart_db_path)!r}, log_path={str(settings.log_path)!r}); "
        "lg = StructuredLogger(s.log_path); lg.set_experiment_tag('task3d_restart_proc2'); "
        "m = ConversationManager(db=LibraryDatabase(s.db_path), settings=s, logger=lg); "
        "r = m.handle_turn(session_id='sess-crash-demo', account_id='ACC-1001', member_id='M-1001-A', user_message='Yes, confirm.', session_date='2026-11-15', test_case_id='T3-RESTART-2'); "
        "print(r.response)"
    )
    p1 = subprocess.run([sys.executable, "-c", sub_code_1], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    if p1.returncode != 0:
        raise RuntimeError(f"Restart-recovery process 1 failed (exit {p1.returncode}):\n{p1.stderr[-2000:]}")
    p2 = subprocess.run([sys.executable, "-c", sub_code_2], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    if p2.returncode != 0:
        raise RuntimeError(f"Restart-recovery process 2 failed (exit {p2.returncode}):\n{p2.stderr[-2000:]}")
    restarted_db = LibraryDatabase(restart_db_path)
    res_created = restarted_db.query_one(
        "SELECT reservation_id, status FROM reservations WHERE member_id='M-1001-A' AND book_id='BK-102' AND status='active'"
    )

    simple_summary = {
        "cases": len(simple_compare),
        "react": {
            "keywords_all_present_pct": round(100.0 * sum(1 for r in simple_compare if r["react"]["keywords_all_present"]) / max(1, len(simple_compare)), 1),
            "avg_tokens": round(sum(r["react"]["total_tokens"] for r in simple_compare) / max(1, len(simple_compare)), 1),
            "avg_llm_calls": round(sum(r["react"]["llm_calls"] for r in simple_compare) / max(1, len(simple_compare)), 2),
            "avg_wall_clock_ms": round(sum(r["react"]["wall_clock_ms"] for r in simple_compare) / max(1, len(simple_compare)), 1),
        },
        "baseline": {
            "keywords_all_present_pct": round(100.0 * sum(1 for r in simple_compare if r["baseline"]["keywords_all_present"]) / max(1, len(simple_compare)), 1),
            "avg_tokens": round(sum(r["baseline"]["total_tokens"] for r in simple_compare) / max(1, len(simple_compare)), 1),
            "avg_llm_calls": 1.0,
            "avg_wall_clock_ms": round(sum(r["baseline"]["wall_clock_ms"] for r in simple_compare) / max(1, len(simple_compare)), 1),
        },
    }
    db_cases = [x for x in react_outcomes if not any(tc.get("expected_adaptation") for tc in multi_cases if tc["id"] == x["id"])]
    adapt_cases = [x for x in react_outcomes if "adaptation_passed" in x]

    return {
        "task": "Task 3 — Tools, ReAct vs Baseline, Failures & Restart",
        "metrics_note": (
            "Multi-step: DB end-state correctness (the only metric that cannot be gamed by wording), tokens, LLM calls, "
            "wall-clock. Baseline receives the same 'yes' confirmation turn as ReAct when its single call reached the gate. "
            "Simple lookups: all expected keywords present, tokens, LLM calls, wall-clock — where the baseline is expected to win."
        ),
        "react_success_rate_pct": round(100.0 * sum(1 for x in db_cases if x["db_end_state_passed"]) / max(1, len(db_cases)), 1),
        "baseline_success_rate_pct": round(100.0 * sum(1 for x in baseline_outcomes if x["db_end_state_passed"] and x["id"] in {c["id"] for c in db_cases}) / max(1, len(db_cases)), 1),
        "react_adaptation_cases": adapt_cases,
        "react_outcomes": react_outcomes,
        "baseline_outcomes": baseline_outcomes,
        "simple_lookup_comparison": {"summary": simple_summary, "per_case": simple_compare},
        "domain_failures": failure_results,
        "backend_fault_response": fault_res.response,
        "confirmed_mutation_fault": confirmed_fault_result,
        "duplicate_prevented": bool(dup2.get("duplicate_prevented")),
        "restart_recovery": {
            "proc1_output": p1.stdout.strip(),
            "proc2_output": p2.stdout.strip(),
            "db_reservation_created_after_restart": res_created,
        },
    }


if __name__ == "__main__":
    s = get_settings()
    lg = StructuredLogger(s.log_path)
    print(json.dumps(run_task3(s, lg), indent=2))
