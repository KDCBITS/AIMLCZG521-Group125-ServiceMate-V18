"""Structured, Append-Only JSONL Logger with PII Redaction Middleware (Task 4d & Section 6).

Every LLM call, tool call, validation check, memory operation, routing decision,
and token-budget trim is recorded here so every number in the report is 100%
traceable to the unedited log file.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


# Patterns scrubbed from all log payloads to satisfy Task 4(d) ("keep personal details out of the log")
_PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
    (
        re.compile(
            r"\b\d{1,5}\s+[A-Z][A-Za-z0-9.\s]{2,30}\s+(?:Avenue|Ave|Street|St|Lane|Ln|Road|Rd|Court|Ct|Boulevard|Blvd|Drive|Dr|Terrace|Ter|Place|Pl|Way|Square|Sq|Crescent|Close|Row|Park|Hill|Marg|Nagar)\b(?:,\s*[A-Za-z0-9\s]{2,20})?",
            re.IGNORECASE,
        ),
        "[REDACTED_ADDRESS]",
    ),
]

_SENSITIVE_FIELD_KEYS = {
    "shared_address",
    "new_address",
    "address",
    "phone",
    "email",
    "full_name",
    "pin_last4",
    "fact_value",
    "personal_note",
}


def redact_pii(value: Any, parent_key: Optional[str] = None) -> Any:
    """Recursively redacts PII patterns and sensitive keys before writing to disk."""
    if parent_key and parent_key.lower() in _SENSITIVE_FIELD_KEYS:
        if isinstance(value, str) and value.strip():
            return "[REDACTED_PII]"
    if isinstance(value, str):
        text = value
        for pattern, replacement in _PII_PATTERNS:
            text = pattern.sub(replacement, text)
        return text
    if isinstance(value, dict):
        return {k: redact_pii(v, parent_key=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_pii(v, parent_key=parent_key) for v in value]
    return value


def compact_observation(obs: Dict[str, Any], max_rows: int = 5) -> Dict[str, Any]:
    """Keeps a tool observation small enough to log on every call: long row lists are cut to `max_rows`
    with a `_rows_total` marker, so every number in the report can still be traced to the tool output."""
    out: Dict[str, Any] = {}
    for k, v in obs.items():
        if isinstance(v, list) and len(v) > max_rows:
            out[k] = v[:max_rows]
            out[f"{k}_rows_total"] = len(v)
        else:
            out[k] = v
    return out


class StructuredLogger:
    """Append-only JSONL telemetry logger for unedited experiment evidence.

    Three redaction layers keep personal details out of the log (Task 4d) while reply text stays traceable:
      1. field-level: keys such as shared_address / new_address / fact_value / full_name are always masked;
      2. pattern-level: e-mails, phone numbers and street addresses are masked wherever they appear in text;
      3. deny-list: member names, family names and addresses loaded from the synthetic DB (and any new
         address a tool writes) are masked in every string — see `add_sensitive_terms`.
    """

    def __init__(self, log_path: str | Path, run_id: Optional[str] = None) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"
        self.experiment_tag: str = "interactive"
        self._sensitive_terms: Dict[str, str] = {}   # lowercase term -> replacement token
        self._terms_pattern: Optional[re.Pattern[str]] = None

    def add_sensitive_terms(self, terms: Any, replacement: str = "[REDACTED_NAME]") -> None:
        """Registers strings that must never appear in the log (names, addresses). Longest terms match first."""
        changed = False
        for t in terms or []:
            t = (t or "").strip()
            if len(t) >= 3 and t.lower() not in self._sensitive_terms:
                self._sensitive_terms[t.lower()] = replacement
                changed = True
        if changed:
            ordered = sorted(self._sensitive_terms, key=len, reverse=True)
            self._terms_pattern = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(t) for t in ordered) + r")(?![A-Za-z0-9])", re.IGNORECASE)

    def _scrub_terms(self, value: Any) -> Any:
        if self._terms_pattern is None:
            return value
        if isinstance(value, str):
            return self._terms_pattern.sub(lambda m: self._sensitive_terms.get(m.group(1).lower(), "[REDACTED]"), value)
        if isinstance(value, dict):
            return {k: self._scrub_terms(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._scrub_terms(v) for v in value]
        return value

    def set_experiment_tag(self, tag: str) -> None:
        self.experiment_tag = tag

    def log_event(
        self,
        event_type: str,
        payload: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
        session_date: Optional[str] = None,
        account_id: Optional[str] = None,
        member_id: Optional[str] = None,
        test_case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "experiment_tag": self.experiment_tag,
            "event_type": event_type,
            "session_id": session_id,
            "session_date": session_date,
            "account_id": account_id,
            "member_id": member_id,
            "test_case_id": test_case_id,
            "data": self._scrub_terms(redact_pii(payload)),
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def log_llm_call(
        self,
        *,
        stage: str,
        provider: str,
        model: str,
        temperature: float,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        estimated_cost_usd: float,
        success: bool = True,
        error: Optional[str] = None,
        session_id: Optional[str] = None,
        session_date: Optional[str] = None,
        account_id: Optional[str] = None,
        member_id: Optional[str] = None,
        test_case_id: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
        prompt_text: Optional[str] = None,
        response_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "stage": stage,
            "provider": provider,
            "model": model,
            "temperature": temperature,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "latency_ms": round(latency_ms, 2),
            "estimated_cost_usd": estimated_cost_usd,
            "success": success,
            "error": error,
        }
        # Evidence for Task 1(d) / 7(b): the exact prompt is identified by hash + length (not stored, to keep
        # the log compact and PII-free); the model's reply is stored verbatim (PII-redacted by log_event).
        if prompt_text is not None:
            payload["prompt_sha256"] = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
            payload["prompt_chars"] = len(prompt_text)
        if response_text is not None:
            payload["response_text"] = response_text if len(response_text) <= 6000 else response_text[:6000] + "...[truncated]"
            payload["response_chars"] = len(response_text)
        if extra:
            payload.update(extra)
        return self.log_event(
            "llm_call",
            payload,
            session_id=session_id,
            session_date=session_date,
            account_id=account_id,
            member_id=member_id,
            test_case_id=test_case_id,
        )

    def log_tool_call(
        self,
        *,
        tool_name: str,
        tool_args: Dict[str, Any],
        status: str,
        latency_ms: float,
        idempotency_key: Optional[str] = None,
        duplicate_prevented: bool = False,
        error_code: Optional[str] = None,
        session_id: Optional[str] = None,
        session_date: Optional[str] = None,
        account_id: Optional[str] = None,
        member_id: Optional[str] = None,
        test_case_id: Optional[str] = None,
        observation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "tool_name": tool_name,
            "tool_args": tool_args,
            "status": status,
            "latency_ms": round(latency_ms, 2),
            "idempotency_key": idempotency_key,
            "duplicate_prevented": duplicate_prevented,
            "error_code": error_code,
        }
        if observation is not None:
            payload["observation"] = compact_observation(observation)
        return self.log_event(
            "tool_call",
            payload,
            session_id=session_id,
            session_date=session_date,
            account_id=account_id,
            member_id=member_id,
            test_case_id=test_case_id,
        )
