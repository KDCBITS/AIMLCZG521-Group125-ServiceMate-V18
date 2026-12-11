"""Task 5 Experiments: Two-Model Comparison, Routing/Pruning Optimization & Monthly Cost Estimate."""
from __future__ import annotations

import json
import math
import statistics
from dataclasses import replace
from typing import Any, Dict, List

from src.agent.conversation_manager import ConversationManager
from src.config import TESTS_DIR, Settings, get_settings
from src.db.database import LibraryDatabase
from src.utils.logger import StructuredLogger


def _run_benchmark_suite(
    settings: Settings,
    logger: StructuredLogger,
    cases: List[Dict[str, Any]],
    *,
    tag: str,
    optimization_enabled: bool,
    model_override: str | None,
) -> Dict[str, Any]:
    logger.set_experiment_tag(tag)
    db = LibraryDatabase(settings.db_path)
    db.reset_and_seed()
    mgr = ConversationManager(
        db=db,
        settings=settings,
        logger=logger,
        optimization_enabled=optimization_enabled,
        model_override=model_override,
    )

    passed = 0          # ALL expected keywords present in the reply (strict)
    intent_ok = 0       # NLU intents exactly match expected_intents (deterministic FAQ counts as library_faq)
    both_ok = 0
    total_tokens = 0
    turn_tokens: List[int] = []
    per_case: List[Dict[str, Any]] = []

    for tc in cases:
        res = mgr.handle_turn(
            session_id=f"{tag}-{tc['id']}",
            account_id=tc["account_id"],
            member_id=tc["member_id"],
            user_message=tc["user_message"],
            session_date=tc["session_date"],
            test_case_id=tc["id"],
        )
        total_tokens += res.total_tokens
        turn_tokens.append(res.total_tokens)
        kws = [k.lower() for k in tc.get("expected_keywords", [])]
        kw_ok = all(k in res.response.lower() for k in kws)
        exp_int = set(tc.get("expected_intents", []))
        if res.understanding is not None:
            got_int = set(res.understanding.intents)
        elif res.pattern_used == "deterministic_faq":
            got_int = {"library_faq"}
        elif res.pattern_used == "deterministic_privacy_guard":
            got_int = {"out_of_scope"}  # code-level refusal before NLU is the intended handling of a cross-account probe
        else:
            got_int = set()
        i_ok = (exp_int == got_int) if exp_int else True
        passed += int(kw_ok)
        intent_ok += int(i_ok)
        both_ok += int(kw_ok and i_ok)
        per_case.append({"id": tc["id"], "pattern": res.pattern_used, "keywords_all_present": kw_ok, "intent_exact": i_ok, "tokens": res.total_tokens})

    # Pull exact latency & cost directly from the unedited log for this tag.
    latencies: List[float] = []
    cost_usd = 0.0
    p_toks = 0
    c_toks = 0
    llm_calls = 0
    if logger.log_path.exists():
        for line in logger.log_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("experiment_tag") == tag and rec.get("event_type") == "llm_call":
                d = rec["data"]
                llm_calls += 1
                latencies.append(float(d.get("latency_ms", 0.0)))
                cost_usd += float(d.get("estimated_cost_usd", 0.0))
                p_toks += int(d.get("prompt_tokens", 0))
                c_toks += int(d.get("completion_tokens", 0))

    mean_lat = round(statistics.mean(latencies), 2) if latencies else 0.0
    p95_lat = round(sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1)], 2) if latencies else 0.0
    n_cases = max(1, len(cases))

    return {
        "tag": tag,
        "cases": len(cases),
        "quality_metric": "all expected keywords present AND intents exactly match (both must hold)",
        "keywords_all_present_pct": round(100.0 * passed / n_cases, 1),
        "intent_exact_pct": round(100.0 * intent_ok / n_cases, 1),
        "pass_rate_pct": round(100.0 * both_ok / n_cases, 1),
        "per_case": per_case,
        "llm_calls": llm_calls,
        "prompt_tokens": p_toks,
        "completion_tokens": c_toks,
        "total_tokens": p_toks + c_toks,
        "avg_tokens_per_turn": round((p_toks + c_toks) / n_cases, 1),
        "mean_llm_latency_ms": mean_lat,
        "p95_llm_latency_ms": p95_lat,
        "measured_cost_usd": round(cost_usd, 6),
        "cost_per_turn_usd": round(cost_usd / n_cases, 6),
    }


def run_task5(settings: Settings, logger: StructuredLogger) -> Dict[str, Any]:
    all_cases = json.loads((TESTS_DIR / "test_cases.json").read_text(encoding="utf-8"))["test_cases"]
    bench_cases = [tc for tc in all_cases if "user_message" in tc and tc["category"] in ("standard_faq", "standard_lookup", "missing_details", "multi_request", "out_of_scope")]

    # 5(a): primary vs secondary model (both unoptimised, so only the model differs)
    model_primary_stats = _run_benchmark_suite(
        settings, logger, bench_cases, tag="task5a_model_primary", optimization_enabled=False, model_override=settings.model_primary
    )
    model_secondary_stats = _run_benchmark_suite(
        settings, logger, bench_cases, tag="task5a_model_secondary", optimization_enabled=False, model_override=settings.model_secondary
    )

    # 5(b): Optimized Hybrid System (Deterministic FAQ + Tiered Model Routing + Dynamic Tool Pruning)
    optimized_stats = _run_benchmark_suite(
        settings, logger, bench_cases, tag="task5b_optimized_router", optimization_enabled=True, model_override=None
    )

    # 5(b) part 2 (Gemini): generation-setting optimisation at the model level. The whole system runs at
    # reasoning_effort="low"; this re-runs the primary unoptimised benchmark at the provider DEFAULT effort so the
    # effect of the setting on quality, latency and cost is measured on the same cases (thinking tokens are billed
    # as output on Gemini 3.x, so this is usually the largest single cost lever).
    effort_stats = None
    effort_used = getattr(settings, "gemini_reasoning_effort", "")
    if settings.provider in ("gemini", "mock") and effort_used:
        default_effort_settings = replace(settings, gemini_reasoning_effort="")
        effort_stats = _run_benchmark_suite(
            default_effort_settings, logger, bench_cases, tag="task5b_primary_default_effort", optimization_enabled=False, model_override=settings.model_primary
        )

    # 5(c): Monthly Cost Estimation from MEASURED log tokens & cost
    # Justified Civic Library Desk Workload:
    #   500 patron conversations/day * 5 turns/conversation * 30 days = 75,000 turns/month (15,000 conversations/month)
    daily_conversations = 500
    avg_turns_per_conv = 5
    days_per_month = 30
    monthly_turns = daily_conversations * avg_turns_per_conv * days_per_month

    before_monthly_usd = round(model_primary_stats["cost_per_turn_usd"] * monthly_turns, 2)
    after_monthly_usd = round(optimized_stats["cost_per_turn_usd"] * monthly_turns, 2)
    savings_pct = round(100.0 * (before_monthly_usd - after_monthly_usd) / max(1e-9, before_monthly_usd), 1)
    token_savings_pct = round(
        100.0 * (model_primary_stats["total_tokens"] - optimized_stats["total_tokens"]) / max(1, model_primary_stats["total_tokens"]),
        1,
    )

    return {
        "task": "Task 5 — Model Comparison, Optimization & Monthly Cost",
        "model_primary": settings.model_primary,
        "model_secondary": settings.model_secondary,
        "comparison": {
            "primary_unoptimized": model_primary_stats,
            "secondary_unoptimized": model_secondary_stats,
            "optimized_tiered_router": optimized_stats,
        },
        "reasoning_effort_comparison": (
            {
                "note": "Same model, same 20 cases, optimisation off; only the Gemini reasoning_effort differs.",
                "system_setting": effort_used,
                "low": model_primary_stats,
                "default": effort_stats,
                "cost_reduction_pct": round(100.0 * (effort_stats["measured_cost_usd"] - model_primary_stats["measured_cost_usd"]) / max(1e-9, effort_stats["measured_cost_usd"]), 1),
                "latency_reduction_pct": round(100.0 * (effort_stats["mean_llm_latency_ms"] - model_primary_stats["mean_llm_latency_ms"]) / max(1e-9, effort_stats["mean_llm_latency_ms"]), 1),
            }
            if effort_stats else None
        ),
        "monthly_cost_projection": {
            "assumptions": f"{daily_conversations} conversations/day x {avg_turns_per_conv} turns/conv x {days_per_month} days = {monthly_turns:,} turns/month",
            "before_optimization_usd": before_monthly_usd,
            "after_optimization_usd": after_monthly_usd,
            "monthly_cost_reduction_pct": savings_pct,
            "token_reduction_pct": token_savings_pct,
        },
    }


if __name__ == "__main__":
    s = get_settings()
    lg = StructuredLogger(s.log_path)
    print(json.dumps(run_task5(s, lg), indent=2))
