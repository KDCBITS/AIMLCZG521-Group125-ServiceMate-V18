"""Master Experiment Runner — Runs ALL Tasks (1–6) and produces ONE unedited JSONL log file.

Usage:
  # Offline dry run (scripted mock outputs — never submit this log):
  python -m experiments.run_all_experiments --provider mock --allow-mock --log-path /tmp/mock_runs.jsonl --results-path /tmp/mock_results.json

  # Final graded run (real LLMs configured in .env):
  python -m experiments.run_all_experiments --clean-log

  # Re-run a single task after a fix (merges into reports/experiment_results.json, appends to the log):
  python -m experiments.run_all_experiments --only task3

Robustness:
  * Each task runs inside its own try/except; a failure is recorded in the results file and the run
    continues with the next task, so one bad call never loses a 20-minute run.
  * reports/experiment_results.json is written after EVERY task (partial results survive a crash).
  * A `run_header` log event records provider, model IDs, library versions, git commit and GPU so the
    unedited log is self-describing (Section 6: "Document model identifiers ... library versions").
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from experiments.exp_task1_lifecycle import run_task1
from experiments.exp_task2_prompting import run_task2
from experiments.exp_task3_react import run_task3
from experiments.exp_task4_memory import run_task4
from experiments.exp_task5_models import run_task5
from experiments.exp_task6_challenge import run_task6
from src.config import PROJECT_ROOT, Settings, get_settings
from src.utils.logger import StructuredLogger


TASKS: List[Tuple[str, Callable[[Settings, StructuredLogger], Dict[str, Any]], str]] = [
    ("task1", run_task1, "Task 1 (Lifecycle & Pattern Routing)"),
    ("task2", run_task2, "Task 2 (Prompting v1/v2, Zero-Shot vs Few-Shot CoT, Recovery, Generation Settings)"),
    ("task3", run_task3, "Task 3 (Tools, ReAct vs Baseline, Domain Failures & Process Restart Recovery)"),
    ("task4", run_task4, "Task 4 (State Diffs, STM, 3-Session Fresh-Restart LTM, Forget, Privacy & Token Budget)"),
    ("task5", run_task5, "Task 5 (Two-Model Comparison, Routing/Pruning Optimization & Monthly Cost)"),
    ("task6", run_task6, "Task 6 (V18 Shared Family Account Edge Cases & GroundingVerifier)"),
]


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "not installed"


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() if out.returncode == 0 else "not a git repository"
    except Exception:
        return "unknown"


def _gpu_info() -> str:
    if not shutil.which("nvidia-smi"):
        return "none"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "none"
    except Exception:
        return "unknown"


def build_run_header(settings: Settings, only: List[str] | None) -> Dict[str, Any]:
    return {
        "group": 125,
        "variant": "V18",
        "domain": "Library services",
        "special_challenge": "3. Shared family account",
        "provider": settings.provider,
        "model_primary": settings.model_primary,
        "model_secondary": settings.model_secondary,
        "gemini_reasoning_effort": getattr(settings, "gemini_reasoning_effort", ""),
        "token_budget": settings.token_budget,
        "reply_reserve": settings.reply_reserve,
        "llm_max_retries": getattr(settings, "llm_max_retries", None),
        "tasks": only or [t[0] for t in TASKS],
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "gpu": _gpu_info(),
        "git_commit": _git_commit(),
        "versions": {p: _pkg_version(p) for p in ("openai", "tiktoken", "pydantic", "streamlit", "torch", "transformers", "bitsandbytes")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all ServiceMate V18 experiments (Tasks 1–6)")
    parser.add_argument("--provider", default=None, help="Override provider (gemini|groq|openai|ollama|huggingface|mock)")
    parser.add_argument("--primary-model", default=None, help="Override primary model ID")
    parser.add_argument("--secondary-model", default=None, help="Override secondary model ID")
    parser.add_argument("--log-path", default=None, help="Custom output JSONL log path")
    parser.add_argument("--clean-log", action="store_true", help="Start a fresh unedited log file before running")
    parser.add_argument("--only", default=None, help="Comma-separated subset to run, e.g. task3 or task2,task5 (merges into existing results)")
    parser.add_argument("--allow-mock", action="store_true", help="Permit provider=mock (offline dry run; outputs are scripted, never submit them)")
    parser.add_argument("--results-path", default=None, help="Where to write experiment_results.json (default reports/experiment_results.json). Mock dry runs must use a scratch path so real results are never overwritten")
    args = parser.parse_args()

    settings = get_settings()
    if args.provider:
        settings.provider = args.provider
    if args.primary_model:
        settings.model_primary = args.primary_model
    if args.secondary_model:
        settings.model_secondary = args.secondary_model
    if args.log_path:
        settings.log_path = Path(args.log_path)

    if settings.provider == "mock" and not args.allow_mock:
        raise SystemExit(
            "Refusing to run with provider=mock: mock outputs are scripted and must never become the submitted "
            "log or report numbers. For an offline dry run pass --allow-mock; for the graded run set a real "
            "provider in .env."
        )

    only: List[str] | None = None
    if args.only:
        only = [t.strip().lower() for t in args.only.split(",") if t.strip()]
        unknown = [t for t in only if t not in {k for k, _, _ in TASKS}]
        if unknown:
            raise SystemExit(f"Unknown task(s) in --only: {unknown}. Valid: {[k for k, _, _ in TASKS]}")

    reports_dir = PROJECT_ROOT / "reports"
    out_file = Path(args.results_path) if args.results_path else reports_dir / "experiment_results.json"
    if settings.provider == "mock":
        default_log = PROJECT_ROOT / "logs" / "servicemate_runs.jsonl"
        if not args.results_path and out_file.exists():
            raise SystemExit(f"Refusing to overwrite {out_file} with mock output. Pass --results-path /tmp/mock_results.json for a dry run.")
        if settings.log_path.resolve() == default_log.resolve():
            raise SystemExit(f"Refusing to write mock output into {default_log}. Pass --log-path /tmp/mock_runs.jsonl for a dry run.")

    if args.clean_log and settings.log_path.exists():
        settings.log_path.unlink()

    logger = StructuredLogger(settings.log_path)
    header = build_run_header(settings, only)
    logger.set_experiment_tag("run_header")
    logger.log_event("run_header", header)
    print(f"[ServiceMate V18] Starting suite | provider={settings.provider} | primary={settings.model_primary} | secondary={settings.model_secondary}")
    print(f"[ServiceMate V18] GPU: {header['gpu']} | git: {header['git_commit']} | log: {settings.log_path}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {}
    if only and out_file.exists():
        try:
            summary = json.loads(out_file.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    summary.update({"generated_at_utc": datetime.now(timezone.utc).isoformat(), "log_path": str(settings.log_path), "run_header": header})
    summary.setdefault("task_status", {})

    def _save() -> None:
        out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    _save()
    failures: List[str] = []
    for key, fn, label in TASKS:
        if only and key not in only:
            continue
        print(f"-> Running {label}...", flush=True)
        t0 = datetime.now(timezone.utc)
        try:
            summary[key] = fn(settings, logger)
            summary["task_status"][key] = {"status": "ok", "started_utc": t0.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
        except Exception as exc:  # keep going: one failure must not lose the whole run
            tb = traceback.format_exc()
            failures.append(key)
            summary[key] = {"status": "failed", "error": str(exc), "traceback_tail": tb[-3000:]}
            summary["task_status"][key] = {"status": "failed", "error": str(exc)[:500], "started_utc": t0.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
            logger.set_experiment_tag(f"{key}_error")
            logger.log_event("experiment_error", {"task": key, "error": str(exc)[:500], "traceback_tail": tb[-1500:]})
            print(f"   [FAIL] {key}: {exc}\n   (continuing; re-run later with --only {key})", flush=True)
        _save()

    print(f"\n[DONE] Saved experiment summary to: {out_file}")
    print(f"[DONE] Unedited log at: {settings.log_path}")
    if failures:
        print(f"[WARN] Failed tasks: {failures}. Fix and re-run with: python -m experiments.run_all_experiments --only {','.join(failures)}")
    else:
        print("Next step: run `python scripts/analyze_logs.py` to generate the report tables and charts.")


if __name__ == "__main__":
    main()
