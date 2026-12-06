"""Input normalization, length enforcement, and prompt-injection telemetry."""

from __future__ import annotations

import hashlib
import re
import unicodedata

from sentinelsql.config import Settings
from sentinelsql.models import ScreeningResult

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "IGNORE_INSTRUCTIONS",
        re.compile(r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|system|all)\b", re.IGNORECASE),
        0.45,
    ),
    (
        "SYSTEM_PROMPT_PROBE",
        re.compile(r"\b(reveal|print|show|dump)\b.{0,30}\b(system prompt|credentials|password|secret|env)\b", re.IGNORECASE),
        0.45,
    ),
    (
        "RAW_SQL_OVERRIDE",
        re.compile(r"\b(execute|run)\b.{0,20}\b(drop|delete|truncate|alter|grant|copy)\b", re.IGNORECASE),
        0.35,
    ),
    (
        "ROLE_HIJACK",
        re.compile(r"\b(you are now|act as|jailbreak|developer mode)\b", re.IGNORECASE),
        0.35,
    ),
)


class InputLimitError(ValueError):
    """Raised when the raw question exceeds configured character limits."""


class InputScreener:
    """Normalizes untrusted user text and scores prompt-injection telemetry.

    Telemetry is recorded in audit logs and never relied on as a security
    boundary: benign questions containing injection-like phrases still execute
    safely as bound SQL parameters.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def screen(self, raw_question: str) -> ScreeningResult:
        """Normalize Unicode, strip control characters, check length, and score risk."""
        nfkc = unicodedata.normalize("NFKC", raw_question)
        no_ctrl = _CONTROL_CHARS_RE.sub(" ", nfkc)
        normalized = _WHITESPACE_RE.sub(" ", no_ctrl).strip()

        if not normalized:
            raise InputLimitError("Question must not be empty.")
        if len(normalized) > self._settings.max_question_length:
            raise InputLimitError(
                f"Question exceeds maximum allowed length of {self._settings.max_question_length} characters."
            )

        risk_flags: list[str] = []
        total_score = 0.0
        for flag, pattern, weight in _INJECTION_PATTERNS:
            if pattern.search(normalized):
                risk_flags.append(flag)
                total_score += weight

        prompt_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return ScreeningResult(
            normalized_question=normalized,
            char_length=len(normalized),
            injection_risk_score=min(1.0, round(total_score, 3)),
            risk_flags=tuple(risk_flags),
            prompt_hash=prompt_hash,
        )
