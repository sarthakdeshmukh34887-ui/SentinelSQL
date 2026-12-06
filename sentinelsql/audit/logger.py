"""Structured, redacted audit logging isolated from end users and the LLM."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import deque
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_SECRET_LEAK_RE = re.compile(
    r"(password|secret|api[_-]?key|token|authorization)\s*[:=]\s*\S+",
    re.IGNORECASE,
)


def redact_internal_text(text: str | None) -> str | None:
    """Scrub accidental credential patterns from internal diagnostic strings."""
    if text is None:
        return None
    return _SECRET_LEAK_RE.sub(r"\1=[REDACTED]", text)


def hash_sql(canonical_sql: str | None) -> str | None:
    """Return SHA-256 hex digest of canonical SQL for audit correlation."""
    if not canonical_sql:
        return None
    return hashlib.sha256(canonical_sql.encode("utf-8")).hexdigest()


class AuditEvent(BaseModel):
    """Structured telemetry record emitted once per request."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    tenant_id: str
    user_id: str
    prompt_hash: str
    prompt_length: int
    injection_risk_score: float
    risk_flags: tuple[str, ...] = ()
    plan_cache_hit: bool = False
    result_cache_hit: bool = False
    validation_decision: Literal["approved", "rejected", "clarification", "skipped"] = "skipped"
    rejection_code: str | None = None
    sql_hash: str | None = None
    repair_attempts: int = 0
    row_count: int = 0
    truncated: bool = False
    warning_codes: tuple[str, ...] = ()
    status: Literal["success", "clarification_needed", "rejected", "error"]
    total_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    db_latency_ms: float = 0.0
    internal_error: str | None = None


class AuditLogger:
    """Protected internal audit sink recording redacted request telemetry."""

    def __init__(self, logger_name: str = "sentinelsql.audit", retain_events: int = 500) -> None:
        self._logger = logging.getLogger(logger_name)
        self._recent_events: deque[AuditEvent] = deque(maxlen=retain_events)

    def emit(self, event: AuditEvent) -> AuditEvent:
        """Redact sensitive strings, emit structured JSON log, and retain in sink."""
        safe_event = event.model_copy(
            update={"internal_error": redact_internal_text(event.internal_error)}
        )
        self._recent_events.append(safe_event)
        self._logger.info(safe_event.model_dump_json())
        return safe_event

    def recent_events(self) -> tuple[AuditEvent, ...]:
        """Return retained audit events (for protected internal diagnostics/tests)."""
        return tuple(self._recent_events)
