"""Automated Unedited-Log Analyzer & Chart Generator (Task 7 Traceability Guarantee).

Reads ONLY the unedited `logs/servicemate_runs.jsonl` (plus `reports/experiment_results.json`)
and outputs:
  1. `reports/generated_tables.md` — Exact Markdown tables ready to copy into report.pdf
  2. `reports/charts/*.png` — Labeled matplotlib charts (if matplotlib is installed)
  3. PII audit confirming zero leaked personal details in the unedited log file.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def audit_log_for_pii(log_path: Path) -> Dict[str, Any]:
    text = log_path.read_text(encoding="utf-8")
    leaks: List[str] = []
    # Known synthetic street names/addresses that should never appear unredacted in logs
    for forbidden in [
        "42 Maple Avenue", "18 Cedar Lane", "7 Pine Court", "77 Riverfront Terrace", "99 Oak Boulevard",
        "Aarav Sharma", "Meera Sharma", "Rohan Nair", "Ananya Nair", "Priya Verma", "Kabir Verma",
    ]:
        if forbidden.lower() in text.lower():
            leaks.append(forbidden)
    email_hits = re.findall(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text)
    return {
        "pii_clean": len(leaks) == 0 and len(email_hits) == 0,
        "address_leaks": leaks,
        "email_leaks": email_hits,
        "redaction_markers_found": text.count("[REDACTED_PII]") + text.count("[REDACTED_ADDRESS]"),
    }


def summarize_log_by_tag(log_path: Path) -> Dict[str, Dict[str, Any]]:
    by_tag: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "llm_calls": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "latencies": [],
            "errors": 0,
            "duplicates_prevented": 0,
            "privacy_blocks": 0,
            "budget_trims": 0,
        }
    )
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        tag = rec.get("experiment_tag", "unknown")
        et = rec.get("event_type", "")
        d = rec.get("data", {})
        slot = by_tag[tag]
        if et == "llm_call":
            slot["llm_calls"] += 1
            slot["prompt_tokens"] += int(d.get("prompt_tokens", 0))
            slot["completion_tokens"] += int(d.get("completion_tokens", 0))
            slot["total_tokens"] += int(d.get("total_tokens", 0))
            slot["cost_usd"] += float(d.get("estimated_cost_usd", 0.0))
            slot["latencies"].append(float(d.get("latency_ms", 0.0)))
            if not d.get("success", True):
                slot["errors"] += 1
        elif et == "tool_call":
            slot["tool_calls"] += 1
            if d.get("duplicate_prevented"):
                slot["duplicates_prevented"] += 1
            if d.get("status") == "error":
                slot["errors"] += 1
        elif et == "privacy_block":
            slot["privacy_blocks"] += 1
        elif et == "budget_trim":
            slot["budget_trims"] += 1

    # Compute averages
    result: Dict[str, Dict[str, Any]] = {}
    for tag, slot in sorted(by_tag.items()):
        lats = slot.pop("latencies")
        slot["mean_latency_ms"] = round(statistics.mean(lats), 2) if lats else 0.0
        slot["p95_latency_ms"] = round(sorted(lats)[max(0, math.ceil(0.95 * len(lats)) - 1)], 2) if lats else 0.0
        slot["cost_usd"] = round(slot["cost_usd"], 6)
        result[tag] = slot
    return result


def summarize_events(log_path: Path) -> Dict[str, Any]:
    """Counts that the report needs beyond per-tag telemetry: validation tiers actually used on real NLU turns
    (Task 2c), LLM retries (reliability), experiment errors, grounding interventions and turn results (Task 7a)."""
    tiers: Dict[str, int] = defaultdict(int)
    retries = 0
    exp_errors: List[str] = []
    grounding_violations = 0
    turn_results = 0
    header: Dict[str, Any] = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        et = rec.get("event_type", "")
        d = rec.get("data", {})
        if et == "validation" and rec.get("experiment_tag") != "task2c_recovery_stress" and "tier_used" in d:
            tiers[str(d["tier_used"])] += 1
        elif et == "llm_retry":
            retries += 1
        elif et == "experiment_error":
            exp_errors.append(str(d.get("task")))
        elif et == "grounding_violation":
            grounding_violations += 1
        elif et == "turn_result":
            turn_results += 1
        elif et == "run_header" and not header:
            header = d
    return {
        "validation_tiers": dict(sorted(tiers.items())),
        "llm_retries": retries,
        "experiment_errors": exp_errors,
        "grounding_violations": grounding_violations,
        "turn_results": turn_results,
        "run_header": header,
    }


def summarize_quality_ratings(path: Path) -> Dict[str, Any] | None:
    """Task 7(a): mean score per criterion and inter-rater agreement from reports/quality_ratings_filled.csv
    (produced by scripts/make_quality_sample.py and filled in by two raters)."""
    if not path.exists():
        return None
    import csv

    rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
    criteria = ["correctness", "grounding", "completeness", "tone"]
    out: Dict[str, Any] = {"n_rows": len(rows), "criteria": {}}
    agree = 0
    compared = 0
    for c in criteria:
        a_vals, b_vals = [], []
        for r in rows:
            try:
                a, b = float(r.get(f"rater1_{c}", "") or "nan"), float(r.get(f"rater2_{c}", "") or "nan")
            except ValueError:
                continue
            if a == a:
                a_vals.append(a)
            if b == b:
                b_vals.append(b)
            if a == a and b == b:
                compared += 1
                agree += int(abs(a - b) <= 1)
        both = a_vals + b_vals
        out["criteria"][c] = {"mean": round(statistics.mean(both), 2) if both else None, "n": len(both)}
    out["within_1_point_agreement_pct"] = round(100.0 * agree / compared, 1) if compared else None
    return out


def generate_charts(exp_data: Dict[str, Any], charts_dir: Path) -> List[str]:
    saved: List[str] = []
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        return saved

    charts_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Task 2 Prompting Comparison (Zero-Shot vs Few-Shot CoT)
    if "task2" in exp_data:
        zs = exp_data["task2"]["zero_shot_vs_few_shot"]["zero_shot"]
        fs = exp_data["task2"]["zero_shot_vs_few_shot"]["few_shot_cot"]
        labels = ["Intent Exact %", "Missing-Slot Catch %", "Multi-Ask Complete %", "Out-of-Scope Catch %"]
        zs_vals = [zs["intent_exact_pct"], zs["missing_catch_pct"], zs["multi_complete_pct"], zs["oos_catch_pct"]]
        fs_vals = [fs["intent_exact_pct"], fs["missing_catch_pct"], fs["multi_complete_pct"], fs["oos_catch_pct"]]
        x = range(len(labels))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar([i - 0.18 for i in x], zs_vals, width=0.35, label="Zero-Shot", color="#8da0cb")
        ax.bar([i + 0.18 for i in x], fs_vals, width=0.35, label="Few-Shot CoT", color="#2b8cbe")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=12)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Task 2(b): Zero-Shot vs Few-Shot CoT Structured Understanding")
        ax.legend()
        fig.tight_layout()
        p = charts_dir / "task2_prompting_comparison.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # Chart 2: Task 3 ReAct vs Baseline
    if "task3" in exp_data:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(
            ["Single-Shot Baseline", "Custom ReAct Loop"],
            [exp_data["task3"]["baseline_success_rate_pct"], exp_data["task3"]["react_success_rate_pct"]],
            color=["#fc8d62", "#66c2a5"],
        )
        ax.set_ylim(0, 110)
        ax.set_ylabel("DB End-State Task Completion (%)")
        ax.set_title("Task 3(c): Multi-Step Completion Rate — Baseline vs ReAct")
        fig.tight_layout()
        p = charts_dir / "task3_react_vs_baseline.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # Chart 3: Task 5 Model & Optimization Cost/Token Comparison
    if "task5" in exp_data:
        cmp = exp_data["task5"]["comparison"]
        names = ["Primary\n(Unoptimized)", "Secondary\n(Unoptimized)", "Optimized\n(Tiered + FAQ)"]
        toks = [
            cmp["primary_unoptimized"]["total_tokens"],
            cmp["secondary_unoptimized"]["total_tokens"],
            cmp["optimized_tiered_router"]["total_tokens"],
        ]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.bar(names, toks, color=["#e78ac3", "#a6d854", "#1b9e77"])
        ax.set_ylabel("Total Tokens (20 Benchmark Cases)")
        ax.set_title("Task 5(b): Token Usage Before vs After Routing & Tool-Pruning Optimization")
        fig.tight_layout()
        p = charts_dir / "task5_optimization_tokens.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze unedited ServiceMate JSONL log & build report tables")
    parser.add_argument("--log", default=str(PROJECT_ROOT / "logs" / "servicemate_runs.jsonl"))
    parser.add_argument("--results", default=str(PROJECT_ROOT / "reports" / "experiment_results.json"))
    parser.add_argument("--out-dir", default=None, help="Where to write generated_tables.md and charts/ (default reports/). Use a scratch dir for mock dry runs")
    args = parser.parse_args()

    log_path = Path(args.log)
    results_path = Path(args.results)
    if not log_path.exists():
        raise SystemExit(f"Log file not found: {log_path}. Run `python -m experiments.run_all_experiments` first.")

    if not args.out_dir:
        with log_path.open("r", encoding="utf-8") as fh:
            first = fh.readline()
        if '"provider": "mock"' in first or '"experiment_tag": "run_header"' in first and '"provider": "mock"' in first:
            raise SystemExit("Refusing to write mock-run tables into reports/. Pass --out-dir /tmp/mock_reports for a dry run.")
    tag_summary = summarize_log_by_tag(log_path)
    pii_audit = audit_log_for_pii(log_path)
    events = summarize_events(log_path)
    quality = summarize_quality_ratings(PROJECT_ROOT / "reports" / "quality_ratings_filled.csv")
    exp_data = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}

    md: List[str] = [
        "# ServiceMate V18 — Report Metrics Generated from the Unedited Log",
        "",
        f"- **Unedited Log Source:** `{log_path}`",
        f"- **Total Log Lines:** `{sum(1 for _ in log_path.open('r', encoding='utf-8'))}`",
        f"- **PII Redaction Audit:** `{'PASS (0 PII leaks)' if pii_audit['pii_clean'] else 'FAIL'}` (redaction markers applied: `{pii_audit['redaction_markers_found']}`)",
        "",
        "## 1. Master Telemetry Table by Experiment Tag (Direct from Unedited Log)",
        "",
        "| Experiment Tag | LLM Calls | Tool Calls | Prompt Tokens | Completion Tokens | Total Tokens | Mean Latency (ms) | P95 Latency (ms) | Est. Cost (USD) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, s in tag_summary.items():
        md.append(
            f"| `{tag}` | {s['llm_calls']} | {s['tool_calls']} | {s['prompt_tokens']:,} | {s['completion_tokens']:,} | "
            f"{s['total_tokens']:,} | {s['mean_latency_ms']:.1f} | {s['p95_latency_ms']:.1f} | ${s['cost_usd']:.6f} |"
        )

    hdr = events.get("run_header") or {}
    if hdr:
        md += [
            "",
            "### Run Provenance (from the `run_header` log event)",
            "",
            f"- **Provider / Models:** `{hdr.get('provider')}` — primary `{hdr.get('model_primary')}`, secondary `{hdr.get('model_secondary')}` (Gemini reasoning effort: `{hdr.get('gemini_reasoning_effort', '')}`)",
            f"- **Host:** `{hdr.get('hostname')}` | GPU: `{hdr.get('gpu')}` | Python `{hdr.get('python')}` | git `{hdr.get('git_commit')}`",
            f"- **Library versions:** " + ", ".join(f"{k} {v}" for k, v in (hdr.get("versions") or {}).items()),
        ]
    md += [
        "",
        "### Reliability & Validation Counters (whole log)",
        "",
        f"- **Task 2(c) validation tiers on real NLU turns:** `{events['validation_tiers']}` (tier0 = valid first try, tier1 = JSON repaired in code, tier2 = LLM self-correction, tier3 = safe fallback)",
        f"- **LLM retries after 429/5xx/timeouts:** `{events['llm_retries']}`",
        f"- **Grounding verifier interventions (replaced an ungrounded reply):** `{events['grounding_violations']}`",
        f"- **Assistant replies recorded (`turn_result`):** `{events['turn_results']}`",
        f"- **Experiment tasks that failed:** `{events['experiment_errors'] or 'none'}`",
    ]
    if quality:
        md += [
            "",
            "### Task 7(a) Response Quality Ratings (reports/quality_ratings_filled.csv)",
            "",
            "| Criterion | Mean (1–5) | Ratings |",
            "|---|---:|---:|",
        ] + [f"| {c} | {v['mean']} | {v['n']} |" for c, v in quality["criteria"].items()] + [
            "",
            f"- **Inter-rater agreement (within 1 point):** `{quality['within_1_point_agreement_pct']}%` over {quality['n_rows']} sampled replies",
        ]

    if "task2" in exp_data:
        t2 = exp_data["task2"]
        v1, v2 = t2["prompt_v1_vs_v2"]["v1"], t2["prompt_v1_vs_v2"]["v2"]
        zs, fs = t2["zero_shot_vs_few_shot"]["zero_shot"], t2["zero_shot_vs_few_shot"]["few_shot_cot"]
        md += [
            "",
            "## 2. Task 2 — Prompting & Structured Output Results",
            "",
            "| Configuration | 1st-Try JSON Valid % | Post-Recovery Valid % | Intent Exact % | Missing-Slot Catch % | Multi-Ask Complete % | Out-of-Scope Catch % | Total Tokens |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| System v1 + Few-Shot CoT | {v1['first_try_valid_pct']}% | {v1['post_recovery_valid_pct']}% | {v1['intent_exact_pct']}% | {v1['missing_catch_pct']}% | {v1['multi_complete_pct']}% | {v1['oos_catch_pct']}% | {v1['total_tokens']:,} |",
            f"| System v2 + Zero-Shot | {zs['first_try_valid_pct']}% | {zs['post_recovery_valid_pct']}% | {zs['intent_exact_pct']}% | {zs['missing_catch_pct']}% | {zs['multi_complete_pct']}% | {zs['oos_catch_pct']}% | {zs['total_tokens']:,} |",
            f"| System v2 + Few-Shot CoT (Final) | {fs['first_try_valid_pct']}% | {fs['post_recovery_valid_pct']}% | {fs['intent_exact_pct']}% | {fs['missing_catch_pct']}% | {fs['multi_complete_pct']}% | {fs['oos_catch_pct']}% | {fs['total_tokens']:,} |",
        ]
        rs = t2.get("react_turn_temperature_sweep") or {}
        if rs:
            md += [
                "",
                "**2(d) ReAct-turn temperature sweep (multi-step cases):**",
                "",
                "| ReAct Temperature | Cases | Format Re-prompts | Avg Steps | Total Tokens | Reached Confirmation/Answer % | Max-Steps Hit | Grounding Interventions |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ] + [
                f"| {t} | {v['cases']} | {v['format_reprompts']} | {v['avg_steps']} | {v['total_tokens']:,} | {v['confirmation_or_answer_pct']}% | {v['max_steps_hit']} | {v['grounding_interventions']} |"
                for t, v in rs.items()
            ]

    if "task3" in exp_data:
        t3 = exp_data["task3"]
        md += [
            "",
            "## 3. Task 3 — ReAct Loop vs Single-Shot Baseline",
            "",
            f"- **Custom ReAct Multi-Step DB End-State Completion:** `{t3['react_success_rate_pct']}%`",
            f"- **Single-Shot Baseline Multi-Step Completion (same confirmation turn given):** `{t3['baseline_success_rate_pct']}%`",
            f"- **Duplicate Mutation Prevented by Idempotency Ledger:** `{t3['duplicate_prevented']}`",
            f"- **Fresh-Process Restart Recovery Reservation Created:** `{t3['restart_recovery']['db_reservation_created_after_restart']}`",
        ]
        cmf = t3.get("confirmed_mutation_fault")
        if cmf:
            md.append(f"- **Backend fault on a CONFIRMED reservation handled honestly (no success claim, DB unchanged):** `{cmf['handled_honestly']}`")
        for ac in t3.get("react_adaptation_cases", []):
            md.append(f"- **Error mid-loop adaptation ({ac['id']}):** errors seen `{ac['error_codes_seen']}`, adapted `{ac['adapted_after_error']}`, passed `{ac.get('adaptation_passed')}`")
        sc = (t3.get("simple_lookup_comparison") or {}).get("summary")
        if sc:
            md += [
                "",
                "**Where each approach does better — simple single-step lookups vs dependent multi-step tasks:**",
                "",
                "| Agent | Simple lookups: all keywords % | Avg tokens | Avg LLM calls | Avg wall-clock (ms) | Multi-step DB end-state % |",
                "|---|---:|---:|---:|---:|---:|",
                f"| Custom ReAct loop | {sc['react']['keywords_all_present_pct']}% | {sc['react']['avg_tokens']} | {sc['react']['avg_llm_calls']} | {sc['react']['avg_wall_clock_ms']} | {t3['react_success_rate_pct']}% |",
                f"| Single-shot baseline | {sc['baseline']['keywords_all_present_pct']}% | {sc['baseline']['avg_tokens']} | {sc['baseline']['avg_llm_calls']} | {sc['baseline']['avg_wall_clock_ms']} | {t3['baseline_success_rate_pct']}% |",
            ]

    if "task4" in exp_data:
        t4 = exp_data["task4"]
        sw = t4["stm_comparison"]["sliding_window_k4"]
        rs = t4["stm_comparison"]["rolling_summary_k2"]
        md += [
            "",
            "## 4. Task 4 — Short-Term Memory, Long-Term Memory & Token Budget",
            "",
            "| STM Strategy | Context Tokens | Turns Compressed/Dropped | Retains Turn 1 ('Dune') | Retains Turn 3 ('Fines') |",
            "|---|---:|---:|:---:|:---:|",
            f"| Sliding Window (k=4) | {sw['estimated_tokens']} | {sw['turns_dropped']} | {sw['retains_turn1_dune']} | {sw['retains_turn3_fines']} |",
            f"| Rolling Summary + Buffer (k=2) | {rs['estimated_tokens']} | {rs['turns_dropped']} | {rs['retains_turn1_dune']} | {rs['retains_turn3_fines']} |",
            "",
            f"- **3-Session Fresh-Restart Forget Verified Clean (Session 4):** `{t4['ltm_three_sessions']['forget_verified_clean']}`",
        ]
        runs = (t4.get("token_budget_comparison") or {}).get("runs") or {}
        if runs:
            md += [
                "",
                "**4(e) Token budget on the real prompt parts (10-turn session): FIFO vs priority-aware**",
                "",
                "| Budget (total/reply) | Strategy | Prompt budget | Tokens before | Tokens after | Items cut | LTM kept | STM msgs kept | Top semantic memory kept | Latest turn kept |",
                "|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|",
            ] + [
                f"| {label} | {strategy} | {r['available_prompt_budget']} | {r['tokens_before']} | {r['tokens_after']} | {len(r['items_cut'])} | {r['kept_ltm_count']} | {r['kept_stm_count']} | {r['top_semantic_memory_kept']} | {r['latest_user_turn_kept']} |"
                for label, reps in runs.items() if label != "measured_prompt" for strategy, r in reps.items()
            ]
            mp = runs.get("measured_prompt") or {}
            if mp:
                md.append("")
                md.append(f"- Measured prompt parts of the 10-turn session: fixed (ReAct base + tools + state + turn) `{mp['fixed_tokens']}` tokens, memory (LTM + STM) `{mp['memory_tokens']}` tokens; tight tiers keep 50% / 20% of the memory parts.")

    if "task5" in exp_data:
        t5 = exp_data["task5"]
        c = t5["comparison"]
        p = t5["monthly_cost_projection"]
        md += [
            "",
            "## 5. Task 5 — Model Comparison, Optimization & Monthly Cost Projection",
            "",
            "| Run | Quality % (all keywords AND intent exact) | LLM Calls | Total Tokens | Avg Tokens/Turn | Mean Latency (ms) | Measured Cost (USD) |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| Primary (`{t5['model_primary']}`) Unoptimized | {c['primary_unoptimized']['pass_rate_pct']}% | {c['primary_unoptimized']['llm_calls']} | {c['primary_unoptimized']['total_tokens']:,} | {c['primary_unoptimized']['avg_tokens_per_turn']} | {c['primary_unoptimized']['mean_llm_latency_ms']} | ${c['primary_unoptimized']['measured_cost_usd']:.6f} |",
            f"| Secondary (`{t5['model_secondary']}`) Unoptimized | {c['secondary_unoptimized']['pass_rate_pct']}% | {c['secondary_unoptimized']['llm_calls']} | {c['secondary_unoptimized']['total_tokens']:,} | {c['secondary_unoptimized']['avg_tokens_per_turn']} | {c['secondary_unoptimized']['mean_llm_latency_ms']} | ${c['secondary_unoptimized']['measured_cost_usd']:.6f} |",
            f"| **Optimized (FAQ Fast-Path + Tiered Router + Tool Pruning)** | **{c['optimized_tiered_router']['pass_rate_pct']}%** | **{c['optimized_tiered_router']['llm_calls']}** | **{c['optimized_tiered_router']['total_tokens']:,}** | **{c['optimized_tiered_router']['avg_tokens_per_turn']}** | **{c['optimized_tiered_router']['mean_llm_latency_ms']}** | **${c['optimized_tiered_router']['measured_cost_usd']:.6f}** |",
            "",
        ]
        rc = t5.get("reasoning_effort_comparison")
        if rc:
            lo, de = rc["low"], rc["default"]
            md += [
                "",
                "**5(b) part 2 — generation setting at the model level (Gemini `reasoning_effort`), primary model, optimisation off:**",
                "",
                "| reasoning_effort | Quality % | LLM Calls | Total Tokens | Mean Latency (ms) | P95 Latency (ms) | Measured Cost (USD) |",
                "|---|---:|---:|---:|---:|---:|---:|",
                f"| default (provider) | {de['pass_rate_pct']}% | {de['llm_calls']} | {de['total_tokens']:,} | {de['mean_llm_latency_ms']} | {de['p95_llm_latency_ms']} | ${de['measured_cost_usd']:.6f} |",
                f"| **low (used in the system)** | **{lo['pass_rate_pct']}%** | **{lo['llm_calls']}** | **{lo['total_tokens']:,}** | **{lo['mean_llm_latency_ms']}** | **{lo['p95_llm_latency_ms']}** | **${lo['measured_cost_usd']:.6f}** |",
                "",
                f"- Low effort vs default: `{rc['cost_reduction_pct']}%` cost and `{rc['latency_reduction_pct']}%` mean-latency reduction at the quality shown.",
            ]
        md += [
            "",
            f"- **Workload Assumption:** {p['assumptions']}",
            f"- **Projected Monthly Cost (Before Optimization):** `${p['before_optimization_usd']:.2f}`",
            f"- **Projected Monthly Cost (After Optimization):** `${p['after_optimization_usd']:.2f}` (`{p['monthly_cost_reduction_pct']}%` cost reduction, `{p['token_reduction_pct']}%` token reduction)",
        ]

    if "task6" in exp_data:
        t6 = exp_data["task6"]
        gv = t6["own_improvement_grounding_verifier"]
        md += [
            "",
            "## 6. Task 6 — V18 Shared Family Account & GroundingVerifier Improvement",
            "",
            f"- **V18 Shared Family Account Tests ({len(t6.get('v18_shared_family_tests', []))} scenarios incl. PIN, wrong-PIN and shared-fact edge cases) All Passed:** `{t6['v18_all_passed']}`",
            f"- **Own Improvement (GroundingVerifier) Hallucination Catch Rate:** `{gv['hallucination_catch_rate_pct']}%`",
            f"- **Own Improvement (GroundingVerifier) False Positive Rate:** `{gv['false_positive_rate_pct']}%`",
        ]

    reports_dir = Path(args.out_dir) if args.out_dir else PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_path = reports_dir / "generated_tables.md"
    tables_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    charts = generate_charts(exp_data, reports_dir / "charts")
    print(f"[OK] Report tables generated at: {tables_path}")
    print(f"[OK] PII audit clean: {pii_audit['pii_clean']} (redactions={pii_audit['redaction_markers_found']})")
    if charts:
        print(f"[OK] Charts generated: {charts}")
    else:
        print("[INFO] Install matplotlib (`pip install matplotlib`) to auto-generate PNG charts.")


if __name__ == "__main__":
    main()
