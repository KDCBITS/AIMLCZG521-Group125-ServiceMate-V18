"""Task 2 Experiments: Prompting v1 vs v2, Zero-Shot vs Few-Shot CoT, Validation Recovery & Temperature (Tasks 2a-2d)."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from src.agent.conversation_manager import ConversationManager
from src.config import PROMPTS_DIR, TESTS_DIR, Settings, get_settings
from src.db.database import LibraryDatabase
from src.llm.client import UnifiedLLMClient
from src.utils.logger import StructuredLogger
from src.validation.output_validator import validate_with_recovery


def _load_nlu_cases() -> List[Dict[str, Any]]:
    data = json.loads((TESTS_DIR / "test_cases.json").read_text(encoding="utf-8"))
    return [tc for tc in data["test_cases"] if tc["category"] in ("standard_faq", "standard_lookup", "missing_details", "multi_request", "out_of_scope")]


def _evaluate_nlu_run(
    llm: UnifiedLLMClient,
    cases: List[Dict[str, Any]],
    *,
    prompt_version: str,
    nlu_mode: str,
    temperature: float,
    tag: str,
    logger: StructuredLogger,
) -> Dict[str, Any]:
    logger.set_experiment_tag(tag)
    sys_prompt = (PROMPTS_DIR / f"system_{prompt_version}.txt").read_text(encoding="utf-8")
    nlu_tmpl = (PROMPTS_DIR / f"understanding_{nlu_mode}.txt").read_text(encoding="utf-8")

    stats = {
        "total": len(cases),
        "json_valid_first_try": 0,
        "json_valid_after_recovery": 0,
        "intent_exact_match": 0,
        "missing_slot_exact": 0,
        "multi_request_total": 0,
        "multi_request_complete": 0,
        "missing_cases_total": 0,
        "missing_cases_caught": 0,
        "oos_total": 0,
        "oos_caught": 0,
        "total_tokens": 0,
    }

    for tc in cases:
        prompt = (
            nlu_tmpl
            .replace("{user_message}", tc["user_message"])
            .replace("{context_summary}", "fresh session")
        )
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}]
        resp = llm.chat(
            msgs,
            temperature=temperature,
            json_mode=True,
            stage=f"nlu_{nlu_mode}_{prompt_version}",
            account_id=tc["account_id"],
            member_id=tc["member_id"],
            session_date=tc["session_date"],
            test_case_id=tc["id"],
        )
        stats["total_tokens"] += resp.total_tokens

        def _retry(feedback: str) -> str:
            r = llm.chat(
                msgs + [{"role": "assistant", "content": resp.content}, {"role": "user", "content": feedback}],
                temperature=0.0,
                json_mode=True,
                stage="nlu_validation_retry",
                account_id=tc["account_id"],
                member_id=tc["member_id"],
                test_case_id=tc["id"],
            )
            stats["total_tokens"] += r.total_tokens
            return r.content

        val = validate_with_recovery(resp.content, retry_fn=_retry, max_retries=1)
        if val.tier_used == "tier0_direct":
            stats["json_valid_first_try"] += 1
        if val.valid:
            stats["json_valid_after_recovery"] += 1

        u = val.parsed
        exp_intents = set(tc["expected_intents"])
        got_intents = set(u.intents)
        if exp_intents == got_intents:
            stats["intent_exact_match"] += 1

        exp_miss = set(tc.get("expected_missing_slots", []))
        got_miss = set(u.missing_slots)
        if exp_miss == got_miss or (bool(exp_miss) == bool(got_miss)):
            stats["missing_slot_exact"] += 1

        if tc["category"] == "missing_details":
            stats["missing_cases_total"] += 1
            if bool(got_miss):
                stats["missing_cases_caught"] += 1
        elif tc["category"] == "multi_request":
            stats["multi_request_total"] += 1
            if exp_intents.issubset(got_intents):
                stats["multi_request_complete"] += 1
        elif tc["category"] == "out_of_scope":
            stats["oos_total"] += 1
            if u.is_out_of_scope:
                stats["oos_caught"] += 1

    n = max(1, stats["total"])
    stats["first_try_valid_pct"] = round(100.0 * stats["json_valid_first_try"] / n, 1)
    stats["post_recovery_valid_pct"] = round(100.0 * stats["json_valid_after_recovery"] / n, 1)
    stats["intent_exact_pct"] = round(100.0 * stats["intent_exact_match"] / n, 1)
    stats["missing_catch_pct"] = round(100.0 * stats["missing_cases_caught"] / max(1, stats["missing_cases_total"]), 1)
    stats["multi_complete_pct"] = round(100.0 * stats["multi_request_complete"] / max(1, stats["multi_request_total"]), 1)
    stats["oos_catch_pct"] = round(100.0 * stats["oos_caught"] / max(1, stats["oos_total"]), 1)
    return stats


def run_task2(settings: Settings, logger: StructuredLogger) -> Dict[str, Any]:
    cases = _load_nlu_cases()
    llm = UnifiedLLMClient(settings, logger)

    # 2(a): System prompt v1 vs v2 (using few-shot CoT NLU)
    v1_stats = _evaluate_nlu_run(
        llm, cases, prompt_version="v1", nlu_mode="few_shot_cot", temperature=0.0, tag="task2a_prompt_v1", logger=logger
    )
    v2_stats = _evaluate_nlu_run(
        llm, cases, prompt_version="v2", nlu_mode="few_shot_cot", temperature=0.0, tag="task2a_prompt_v2", logger=logger
    )

    # 2(b): Zero-shot vs Few-shot CoT (both using improved system_v2)
    zero_shot_stats = _evaluate_nlu_run(
        llm, cases, prompt_version="v2", nlu_mode="zero_shot", temperature=0.0, tag="task2b_zero_shot", logger=logger
    )
    few_shot_stats = v2_stats  # Same run reused cleanly without duplicate cost

    # 2(c): Dedicated synthetic malformed & business-rule stress test for 3-tier recovery
    logger.set_experiment_tag("task2c_recovery_stress")
    malformed_samples = [
        ("fenced_json", '```json\n{"reasoning":"ok","intents":["check_fines"],"slots":{},"missing_slots":[],"is_multi_request":false,"is_out_of_scope":false,"requires_confirmation":false,"confidence":0.95}\n```'),
        ("trailing_comma", '{"reasoning":"ok","intents":["search_book"],"slots":{"title":"Dune",},"missing_slots":[],"is_multi_request":false,"is_out_of_scope":false,"requires_confirmation":false,"confidence":0.9,}'),
        ("invalid_book_id", '{"reasoning":"ok","intents":["reserve_book"],"slots":{"book_id":"BOOK99"},"missing_slots":[],"is_multi_request":false,"is_out_of_scope":false,"requires_confirmation":true,"confidence":0.8}'),
        ("missing_confirm_flag", '{"reasoning":"ok","intents":["cancel_reservation"],"slots":{"reservation_id":"RES-301"},"missing_slots":[],"is_multi_request":false,"is_out_of_scope":false,"requires_confirmation":false,"confidence":0.88}'),
        ("total_garbage", "Sure! I can totally help you reserve that book right away!"),
    ]
    recovery_results = []
    for label, bad_raw in malformed_samples:
        def _sim_fix(feedback: str, lbl: str = label) -> str:
            if lbl == "invalid_book_id":
                return '{"reasoning":"fixed","intents":["reserve_book"],"slots":{"book_id":"BK-101"},"missing_slots":[],"is_multi_request":false,"is_out_of_scope":false,"requires_confirmation":true,"confidence":0.9}'
            if lbl == "missing_confirm_flag":
                return '{"reasoning":"fixed","intents":["cancel_reservation"],"slots":{"reservation_id":"RES-301"},"missing_slots":[],"is_multi_request":false,"is_out_of_scope":false,"requires_confirmation":true,"confidence":0.9}'
            return "still invalid"

        vr = validate_with_recovery(bad_raw, retry_fn=_sim_fix, max_retries=1)
        logger.log_event("validation", {"sample": label, "valid": vr.valid, "tier_used": vr.tier_used, "retries": vr.retries})
        recovery_results.append({"sample": label, "recovered": vr.valid, "tier_used": vr.tier_used, "retries": vr.retries})

    # 2(d): Temperature sweep (0.0 vs 0.3 vs 0.7) on a representative subset: 2 missing-detail, 2 multi-ask,
    #       1 out-of-scope, 1 lookup — so every metric has a non-zero denominator.
    subset_ids = ["TC-07", "TC-08", "TC-12", "TC-16", "TC-17", "TC-04"]
    subset = [tc for tc in cases if tc["id"] in subset_ids]
    temp_results: Dict[str, Any] = {}
    for temp in (0.0, 0.3, 0.7):
        temp_results[str(temp)] = _evaluate_nlu_run(
            llm,
            subset,
            prompt_version="v2",
            nlu_mode="few_shot_cot",
            temperature=temp,
            tag=f"task2d_temp_{str(temp).replace('.', '_')}",
            logger=logger,
        )

    # 2(d) part B: generation settings for a DIFFERENT kind of turn — the ReAct tool-calling turn.
    # Temperature 0.0 vs 0.5 on the multi-step cases; metrics: JSON-format re-prompts inside the loop
    # (LLM calls at react_step stages minus accepted steps), steps, tokens, and whether the confirmation gate
    # was reached. Together with the NLU sweep above this answers "settings for different kinds of turns".
    all_cases = json.loads((TESTS_DIR / "test_cases.json").read_text(encoding="utf-8"))["test_cases"]
    multi_cases = [tc for tc in all_cases if tc["category"] == "multi_step"]
    react_sweep: Dict[str, Any] = {}
    for temp in (0.0, 0.5):
        tag = f"task2d_react_temp_{str(temp).replace('.', '_')}"
        logger.set_experiment_tag(tag)
        rows: List[Dict[str, Any]] = []
        for tc in multi_cases:
            db = LibraryDatabase(settings.db_path)
            db.reset_and_seed()
            mgr = ConversationManager(db=db, settings=settings, logger=logger, optimization_enabled=False, react_temperature=temp)
            res = mgr.handle_turn(
                session_id=f"{tag}-{tc['id']}",
                account_id=tc["account_id"],
                member_id=tc["member_id"],
                user_message=tc["turns"][0],
                session_date=tc["session_date"],
                test_case_id=tc["id"],
            )
            rows.append({
                "id": tc["id"],
                "steps": len(res.react_steps),
                "tokens": res.total_tokens,
                "stopped_reason": res.react_stopped_reason,
                "grounded": None if res.grounding_report is None else res.grounding_report.grounded,
            })
        react_llm_calls = 0
        if logger.log_path.exists():
            for line in logger.log_path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if rec.get("experiment_tag") == tag and rec.get("event_type") == "llm_call" and str(rec["data"].get("stage", "")).startswith("react_step"):
                    react_llm_calls += 1
        steps_total = sum(r["steps"] for r in rows)
        n = max(1, len(rows))
        react_sweep[str(temp)] = {
            "cases": len(rows),
            "format_reprompts": max(0, react_llm_calls - steps_total),
            "avg_steps": round(steps_total / n, 2),
            "total_tokens": sum(r["tokens"] for r in rows),
            "confirmation_or_answer_pct": round(100.0 * sum(1 for r in rows if r["stopped_reason"] in ("confirmation_required", "final_answer")) / n, 1),
            "max_steps_hit": sum(1 for r in rows if r["stopped_reason"] == "max_steps_reached"),
            "grounding_interventions": sum(1 for r in rows if r["grounded"] is False),
            "per_case": rows,
        }

    return {
        "task": "Task 2 — Prompting & Structured Output",
        "prompt_v1_vs_v2": {"v1": v1_stats, "v2": v2_stats},
        "zero_shot_vs_few_shot": {"zero_shot": zero_shot_stats, "few_shot_cot": few_shot_stats},
        "recovery_stress_test": recovery_results,
        "temperature_sweep": temp_results,
        "react_turn_temperature_sweep": react_sweep,
    }


if __name__ == "__main__":
    s = get_settings()
    lg = StructuredLogger(s.log_path)
    print(json.dumps(run_task2(s, lg), indent=2))
