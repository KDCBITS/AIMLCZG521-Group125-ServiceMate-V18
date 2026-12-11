"""Unified Multi-Provider LLM Client for ServiceMate (Group 125, Variant V18).

Supports:
  1. Hosted OpenAI-compatible APIs: groq, gemini, openai, openrouter
  2. Local OpenAI-compatible servers: ollama, vllm
  3. Direct local inference via HuggingFace Transformers (CUDA GPU or Apple Silicon)
  4. Offline Deterministic Mock Provider (unit testing only)

Every call is automatically timed, token-counted, cost-estimated, and written
unedited to StructuredLogger.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.config import PROVIDER_BASE_URLS, PROVIDER_ENV_KEY_MAP, Settings
from src.llm.mock_provider import MockLLMProvider
from src.utils.logger import StructuredLogger


try:
    import tiktoken  # type: ignore
except ImportError:
    tiktoken = None


_TIKTOKEN_DISABLED = False


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Counts tokens using tiktoken when available & cached, else a calibrated heuristic (~4 chars/token)."""
    global _TIKTOKEN_DISABLED
    if not text:
        return 0
    if tiktoken is not None and not _TIKTOKEN_DISABLED:
        try:
            try:
                enc = tiktoken.encoding_for_model(model)
            except KeyError:
                enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception:
            # Offline environment without cached tiktoken BPE files -> fall back cleanly
            _TIKTOKEN_DISABLED = True
    return max(1, (len(text) + 3) // 4)


_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_TRANSIENT_HINTS = (
    "429", "rate limit", "rate_limit", "ratelimit", "resource_exhausted", "resource exhausted",
    "overloaded", "502", "503", "504", "timed out", "timeout", "connection error", "connection reset",
    "temporarily unavailable", "server error", "unavailable",
)


def classify_transient_error(exc: Exception) -> tuple[bool, Optional[float]]:
    """Returns (is_retryable, retry_after_seconds) for hosted-API failures.

    Retries only rate limits, server errors and network timeouts. Auth errors, bad requests
    (e.g. unknown model ID) and validation errors are NOT retried so they fail fast and visibly.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)  # urllib.error.HTTPError
    retry_after: Optional[float] = None
    headers = getattr(getattr(exc, "response", None), "headers", None) or getattr(exc, "headers", None)
    if headers is not None:
        try:
            raw = headers.get("retry-after") or headers.get("Retry-After")
            if raw:
                retry_after = float(raw)
        except Exception:
            retry_after = None
    if isinstance(status, int):
        return (status in _TRANSIENT_STATUS), retry_after
    msg = str(exc).lower()
    return any(h in msg for h in _TRANSIENT_HINTS), retry_after


@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    estimated_cost_usd: float


class _HuggingFaceLocalBackend:
    """Lazy-loading local HuggingFace backend for BOTH:
      - NVIDIA GPU (CUDA + optional 4-bit bitsandbytes)
      - Apple Silicon Mac (MPS + float16; one resident model to limit unified-memory use)
    """

    _cache: Dict[str, Any] = {}

    @classmethod
    def _evict_other_models(cls, keep_model_id: str) -> None:
        """Keeps at most one local HF model resident to avoid out-of-memory on machines without a large GPU."""
        import gc
        import torch  # type: ignore

        evicted = [k for k in list(cls._cache.keys()) if k != keep_model_id]
        if not evicted:
            return
        for k in evicted:
            del cls._cache[k]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    @classmethod
    def generate(
        cls,
        messages: List[Dict[str, str]],
        model_id: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 800,
        load_in_4bit: bool = True,
    ) -> tuple[str, int, int, float]:
        # Disable hf-xet middleware so downloads use reliable standard HTTPS CDN (avoids xethub timeouts)
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        has_cuda = torch.cuda.is_available()
        has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

        if model_id not in cls._cache:
            # Keep one model resident only where memory is tight (Apple MPS / CPU). On a CUDA GPU such as
            # a 24 GB+ GPU both the 14B and 7B 4-bit models fit, and evicting would reload
            # a model from disk on every primary<->secondary switch (every optimised turn).
            if not has_cuda:
                cls._evict_other_models(model_id)
            print(f"[HuggingFace Local] Loading '{model_id}' on {'CUDA' if has_cuda else ('Apple MPS' if has_mps else 'CPU')}...", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(model_id)

            if has_cuda and load_in_4bit:
                from transformers import BitsAndBytesConfig  # type: ignore

                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    device_map="auto",
                    quantization_config=BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_quant_type="nf4",
                    ),
                )
            elif has_cuda:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, device_map="auto", torch_dtype=torch.bfloat16
                )
            elif has_mps:
                # Apple Silicon M1/M2/M3/M4: float16 on MPS (bitsandbytes CUDA is not used on macOS)
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True
                ).to("mps")
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True
                )

            model.eval()
            cls._cache[model_id] = (tokenizer, model)

        tokenizer, model = cls._cache[model_id]
        t0 = time.perf_counter()
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
        new_tokens = outputs[0][prompt_tokens:]
        completion_tokens = int(new_tokens.shape[0])
        content = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return content, prompt_tokens, completion_tokens, round(latency_ms, 2)


class UnifiedLLMClient:
    """Single interface to invoke any configured LLM with automatic unedited logging."""

    def __init__(
        self,
        settings: Settings,
        logger: StructuredLogger,
        *,
        provider_override: Optional[str] = None,
    ) -> None:
        self.settings = settings
        self.logger = logger
        self.provider = (provider_override or settings.provider).lower()
        self._mock = MockLLMProvider()

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1200,   # Gemini counts thinking tokens against max_tokens; 800 truncated real replies
        json_mode: bool = False,
        stage: str = "general",
        session_id: Optional[str] = None,
        session_date: Optional[str] = None,
        account_id: Optional[str] = None,
        member_id: Optional[str] = None,
        test_case_id: Optional[str] = None,
        extra_log: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        chosen_model = model or self.settings.model_primary
        if self.provider == "mock" and chosen_model not in ("mock-primary", "mock-secondary"):
            chosen_model = "mock-secondary" if chosen_model == self.settings.model_secondary else "mock-primary"

        usage_extra: Dict[str, Any] = {}
        try:
            if self.provider == "mock":
                content, p_tok, c_tok, lat_ms = self._mock.generate(
                    messages, model=chosen_model, temperature=temperature, stage=stage, json_mode=json_mode
                )
            elif self.provider == "huggingface":
                content, p_tok, c_tok, lat_ms = _HuggingFaceLocalBackend.generate(
                    messages,
                    chosen_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    load_in_4bit=self.settings.hf_load_in_4bit,
                )
            else:
                content, p_tok, c_tok, lat_ms, usage_extra = self._call_with_retries(
                    messages,
                    model=chosen_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    stage=stage,
                    session_id=session_id,
                    session_date=session_date,
                    account_id=account_id,
                    member_id=member_id,
                    test_case_id=test_case_id,
                )

            cost = self.settings.estimate_cost_usd(chosen_model, p_tok, c_tok)
            merged_extra: Dict[str, Any] = dict(extra_log or {})
            merged_extra.update(usage_extra)
            self.logger.log_llm_call(
                stage=stage,
                provider=self.provider,
                model=chosen_model,
                temperature=temperature,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=lat_ms,
                estimated_cost_usd=cost,
                success=True,
                session_id=session_id,
                session_date=session_date,
                account_id=account_id,
                member_id=member_id,
                test_case_id=test_case_id,
                extra=merged_extra or None,
                prompt_text=json.dumps(messages, ensure_ascii=False),
                response_text=content,
            )
            return LLMResponse(
                content=content,
                provider=self.provider,
                model=chosen_model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=p_tok + c_tok,
                latency_ms=lat_ms,
                estimated_cost_usd=cost,
            )
        except Exception as exc:
            self.logger.log_llm_call(
                stage=stage,
                provider=self.provider,
                model=chosen_model,
                temperature=temperature,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=0.0,
                estimated_cost_usd=0.0,
                success=False,
                error=str(exc),
                session_id=session_id,
                session_date=session_date,
                account_id=account_id,
                member_id=member_id,
                test_case_id=test_case_id,
                extra=extra_log,
            )
            raise

    def _call_with_retries(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        stage: str,
        session_id: Optional[str],
        session_date: Optional[str],
        account_id: Optional[str],
        member_id: Optional[str],
        test_case_id: Optional[str],
    ) -> tuple[str, int, int, float, Dict[str, Any]]:
        """Exponential backoff around hosted-API calls (429 / 5xx / timeouts). Every retry is logged."""
        max_retries = max(0, int(getattr(self.settings, "llm_max_retries", 5)))
        delay = 2.0
        for attempt in range(1, max_retries + 2):
            try:
                return self._call_openai_compatible(
                    messages, model=model, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
                )
            except Exception as exc:
                retryable, retry_after = classify_transient_error(exc)
                if not retryable or attempt > max_retries:
                    raise
                wait = retry_after if retry_after is not None else delay
                wait = min(max(float(wait), 1.0), 60.0)
                self.logger.log_event(
                    "llm_retry",
                    {
                        "stage": stage,
                        "provider": self.provider,
                        "model": model,
                        "attempt": attempt,
                        "max_retries": max_retries,
                        "wait_s": round(wait, 1),
                        "error": str(exc)[:300],
                    },
                    session_id=session_id,
                    session_date=session_date,
                    account_id=account_id,
                    member_id=member_id,
                    test_case_id=test_case_id,
                )
                print(
                    f"[LLM retry] {self.provider}/{model} attempt {attempt}/{max_retries} "
                    f"after transient error ({str(exc)[:100]}); waiting {wait:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait)
                delay = min(delay * 2.0, 60.0)
        raise RuntimeError("unreachable")  # pragma: no cover

    def _call_openai_compatible(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> tuple[str, int, int, float, Dict[str, Any]]:
        base_url = PROVIDER_BASE_URLS.get(self.provider)
        if not base_url:
            raise ValueError(f"Unsupported provider: {self.provider}")

        env_key_name = PROVIDER_ENV_KEY_MAP.get(self.provider)
        api_key = os.getenv(env_key_name, "") if env_key_name else "local-no-key-needed"
        if env_key_name and (not api_key or api_key.startswith("your_")):
            raise RuntimeError(
                f"Missing API key for provider '{self.provider}'. Set {env_key_name} in your .env file."
            )

        t0 = time.perf_counter()

        # Prefer the official openai SDK if installed; fall back to a urllib HTTP client
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode and self.provider in ("openai", "groq", "gemini", "openrouter"):
                kwargs["response_format"] = {"type": "json_object"}
            # Gemini 3.x models always think; "low" keeps structured-output turns cheap and fast.
            effort = getattr(self.settings, "gemini_reasoning_effort", "")
            if self.provider == "gemini" and effort:
                kwargs["reasoning_effort"] = effort
            resp = client.chat.completions.create(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or sum(count_tokens(m["content"], model) for m in messages))
            c_tok = int(getattr(usage, "completion_tokens", 0) or count_tokens(content, model))
            extra: Dict[str, Any] = {}
            details = getattr(usage, "completion_tokens_details", None)
            reasoning_tok = getattr(details, "reasoning_tokens", None) if details is not None else None
            if reasoning_tok:
                extra["reasoning_tokens"] = int(reasoning_tok)
            if self.provider == "gemini" and effort:
                extra["reasoning_effort"] = effort
            return content, p_tok, c_tok, round((time.perf_counter() - t0) * 1000.0, 2), extra
        except ImportError:
            url = base_url.rstrip("/") + "/chat/completions"
            body: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode and self.provider in ("openai", "groq", "gemini", "openrouter"):
                body["response_format"] = {"type": "json_object"}
            effort = getattr(self.settings, "gemini_reasoning_effort", "")
            if self.provider == "gemini" and effort:
                body["reasoning_effort"] = effort
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = (data["choices"][0]["message"]["content"] or "").strip()
            usage = data.get("usage", {})
            p_tok = int(usage.get("prompt_tokens") or sum(count_tokens(m["content"], model) for m in messages))
            c_tok = int(usage.get("completion_tokens") or count_tokens(content, model))
            extra: Dict[str, Any] = {}
            reasoning_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if reasoning_tok:
                extra["reasoning_tokens"] = int(reasoning_tok)
            if self.provider == "gemini" and effort:
                extra["reasoning_effort"] = effort
            return content, p_tok, c_tok, round((time.perf_counter() - t0) * 1000.0, 2), extra
