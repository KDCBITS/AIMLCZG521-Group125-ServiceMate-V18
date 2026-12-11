"""Configuration, model registry, and pricing metadata for ServiceMate (Group 125, Variant V18)."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

# Optional python-dotenv loader (gracefully skipped if not installed)
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
TESTS_DIR = PROJECT_ROOT / "tests"


# Published pricing per 1M tokens (input_usd_per_1m, output_usd_per_1m).
# For local GPU models (Ollama / vLLM / HuggingFace), API fee is $0.00;
# compute-equivalent cost is also reported in Task 5(c).
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    # Groq (paid on-demand rates for Task 5 cost modeling).
    # NOTE: llama-3.3-70b-versatile / llama-3.1-8b-instant were shut down by Groq on 2026-08-16;
    # kept only so old log lines still price. Use the gpt-oss replacements.
    "openai/gpt-oss-120b": (0.15, 0.75),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "qwen-qwq-32b": (0.29, 0.39),
    # Google Gemini (OpenAI-compatible endpoint). Paid-tier list prices per 1M tokens as of Dec 2026.
    # Output price INCLUDES thinking tokens. 3.8 Flash is an introductory rate that doubles on 2027-01-01.
    # Re-check https://ai.google.dev/gemini-api/docs/pricing on the day of the final run.
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-2.5-flash": (0.30, 2.50),        # legacy: access limited to prior users
    "gemini-2.5-flash-lite": (0.10, 0.40),   # legacy: access limited to prior users
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    # Local GPU / Apple Silicon MPS models (HuggingFace / Ollama / vLLM)
    # Using equivalent cloud-GPU amortized rate for Task 5(c) cost modeling
    "Qwen/Qwen2.5-14B-Instruct": (0.08, 0.16),
    "Qwen/Qwen2.5-7B-Instruct": (0.04, 0.08),
    "Qwen/Qwen2.5-3B-Instruct": (0.02, 0.04),
    "Qwen/Qwen2.5-1.5B-Instruct": (0.015, 0.03),
    "Qwen/Qwen2.5-0.5B-Instruct": (0.01, 0.02),
    "qwen2.5:14b": (0.08, 0.16),
    "qwen2.5:7b": (0.04, 0.08),
    "llama3.1:8b": (0.04, 0.08),
    # Deterministic offline test mock
    "mock-primary": (0.59, 0.79),
    "mock-secondary": (0.05, 0.08),
}

# Default OpenAI-compatible base URLs per provider
PROVIDER_BASE_URLS: Dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    "vllm": os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
}

PROVIDER_ENV_KEY_MAP: Dict[str, str] = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


_UNPRICED_MODELS_WARNED: set = set()


@dataclass
class Settings:
    provider: str = os.getenv("SERVICEMATE_PROVIDER", "gemini")
    model_primary: str = os.getenv("SERVICEMATE_MODEL_PRIMARY", "gemini-3.8-flash")
    model_secondary: str = os.getenv("SERVICEMATE_MODEL_SECONDARY", "gemini-3.5-flash-lite")
    db_path: Path = PROJECT_ROOT / os.getenv("SERVICEMATE_DB_PATH", "data/servicemate.db")
    log_path: Path = PROJECT_ROOT / os.getenv("SERVICEMATE_LOG_PATH", "logs/servicemate_runs.jsonl")
    token_budget: int = int(os.getenv("SERVICEMATE_TOKEN_BUDGET", "4096"))
    reply_reserve: int = int(os.getenv("SERVICEMATE_REPLY_RESERVE", "800"))
    default_session_date: str = os.getenv("SERVICEMATE_DEFAULT_DATE", "2026-11-15")
    hf_load_in_4bit: bool = os.getenv("HF_LOAD_IN_4BIT", "true").lower() == "true"
    # Gemini 3.x models cannot switch thinking off; "low" keeps JSON turns cheap/fast. "" = provider default.
    gemini_reasoning_effort: str = os.getenv("GEMINI_REASONING_EFFORT", "low")
    # Retry budget for hosted APIs on 429 / 5xx / timeouts (exponential backoff, honours Retry-After).
    llm_max_retries: int = int(os.getenv("SERVICEMATE_LLM_MAX_RETRIES", "5"))

    # Domain Business Rules (Library Services — Variant V18)
    max_unpaid_fine_usd: float = 10.00
    max_renewals_per_loan: int = 2
    max_active_reservations_per_member: int = 3
    loan_renewal_days: int = 14
    reservation_hold_days: int = 7

    def estimate_cost_usd(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        if model not in MODEL_PRICING_PER_1M:
            if model not in _UNPRICED_MODELS_WARNED:
                _UNPRICED_MODELS_WARNED.add(model)
                print(
                    f"[WARN] No entry in MODEL_PRICING_PER_1M for '{model}'; using fallback (0.15, 0.60) per 1M tokens. "
                    "Task 5 cost numbers will be wrong until you add it in src/config.py.",
                    file=sys.stderr,
                )
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
        return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 8)


def get_settings() -> Settings:
    return Settings(
        provider=os.getenv("SERVICEMATE_PROVIDER", "gemini"),
        model_primary=os.getenv("SERVICEMATE_MODEL_PRIMARY", "gemini-3.8-flash"),
        model_secondary=os.getenv("SERVICEMATE_MODEL_SECONDARY", "gemini-3.5-flash-lite"),
        db_path=PROJECT_ROOT / os.getenv("SERVICEMATE_DB_PATH", "data/servicemate.db"),
        log_path=PROJECT_ROOT / os.getenv("SERVICEMATE_LOG_PATH", "logs/servicemate_runs.jsonl"),
        token_budget=int(os.getenv("SERVICEMATE_TOKEN_BUDGET", "4096")),
        reply_reserve=int(os.getenv("SERVICEMATE_REPLY_RESERVE", "800")),
        default_session_date=os.getenv("SERVICEMATE_DEFAULT_DATE", "2026-11-15"),
        hf_load_in_4bit=os.getenv("HF_LOAD_IN_4BIT", "true").lower() == "true",
        gemini_reasoning_effort=os.getenv("GEMINI_REASONING_EFFORT", "low"),
        llm_max_retries=int(os.getenv("SERVICEMATE_LLM_MAX_RETRIES", "5")),
    )
