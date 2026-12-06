"""Result guard: column masking, safe serialization, payload caps, and safe export."""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import math
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any
from uuid import UUID

from sentinelsql.config import Settings
from sentinelsql.models import (
    AuditWarning,
    ExecutionResult,
    OutputFormat,
    SecurityContext,
)

_FORMULA_TRIGGER_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def serialize_db_value(value: Any) -> Any:
    """Convert PostgreSQL-native Python values into strict JSON-safe primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        as_float = float(value)
        return as_float if math.isfinite(as_float) else str(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "<binary>"
    if isinstance(value, (list, tuple)):
        return [serialize_db_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): serialize_db_value(v) for k, v in value.items()}
    return str(value)


def mask_value(value: Any, policy: str) -> Any:
    """Apply configured column masking strategy to a serialized cell value."""
    if value is None:
        return None
    text_val = str(value)
    if policy == "redact":
        return "***REDACTED***"
    if policy == "hash":
        digest = hashlib.sha256(text_val.encode("utf-8")).hexdigest()[:12]
        return f"hash:{digest}"
    if policy == "partial_email":
        if "@" in text_val:
            local, domain = text_val.split("@", 1)
            prefix = local[0] if local else "*"
            return f"{prefix}***@{domain}"
        return "***"
    if policy == "last4":
        if len(text_val) <= 4:
            return "****"
        return "*" * (len(text_val) - 4) + text_val[-4:]
    return "***REDACTED***"


def neutralize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection in CSV export cells."""
    if value is None:
        return ""
    text_val = str(value)
    if text_val.startswith(_FORMULA_TRIGGER_PREFIXES) or text_val.lstrip(" \t").startswith(
        ("=", "+", "-", "@")
    ):
        return f"'{text_val}"
    return text_val


def render_csv(columns: tuple[str, ...], rows: tuple[dict[str, Any], ...]) -> str:
    """Render RFC 4180 CSV with formula-injection neutralization."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([neutralize_csv_cell(col) for col in columns])
    for row in rows:
        writer.writerow([neutralize_csv_cell(row.get(col)) for col in columns])
    return buf.getvalue()


def render_html(columns: tuple[str, ...], rows: tuple[dict[str, Any], ...]) -> str:
    """Render contextually escaped HTML table."""
    parts = ["<table><thead><tr>"]
    for col in columns:
        parts.append(f"<th>{html.escape(str(col), quote=True)}</th>")
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for col in columns:
            val = row.get(col)
            cell_text = "" if val is None else str(val)
            parts.append(f"<td>{html.escape(cell_text, quote=True)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def render_json(columns: tuple[str, ...], rows: tuple[dict[str, Any], ...]) -> str:
    """Render strict JSON payload (rejecting NaN/Infinity)."""
    return json.dumps(
        {"columns": list(columns), "rows": list(rows)},
        allow_nan=False,
        separators=(",", ":"),
    )


class ResultGuard:
    """Masks sensitive columns, enforces payload byte caps, and formats safe output."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def guard(
        self,
        execution_result: ExecutionResult,
        security_context: SecurityContext,
        canonical_sql: str,
        output_format: OutputFormat,
        warnings: tuple[AuditWarning, ...] = (),
    ) -> tuple[
        tuple[str, ...],
        tuple[dict[str, Any], ...],
        int,
        bool,
        str | None,
        str,
        tuple[AuditWarning, ...],
    ]:
        """Return guarded ``(columns, rows, row_count, truncated, sql, export, warnings)``."""
        columns = execution_result.columns
        masked_rows: list[dict[str, Any]] = []
        mask_map = security_context.masked_columns

        for raw_row in execution_result.rows:
            guarded_row: dict[str, Any] = {}
            for col in columns:
                serialized = serialize_db_value(raw_row.get(col))
                policy = mask_map.get(col.lower())
                guarded_row[col] = mask_value(serialized, policy) if policy else serialized
            masked_rows.append(guarded_row)

        truncated = execution_result.truncated
        out_warnings = list(warnings)

        # Enforce maximum JSON payload size cap
        kept_rows: list[dict[str, Any]] = []
        running_bytes = 2
        for row in masked_rows:
            row_bytes = len(json.dumps(row, allow_nan=False, separators=(",", ":")).encode("utf-8")) + 1
            if running_bytes + row_bytes > self._settings.max_payload_bytes:
                truncated = True
                if not any(w.code == "PAYLOAD_SIZE_CAPPED" for w in out_warnings):
                    out_warnings.append(
                        AuditWarning(
                            code="PAYLOAD_SIZE_CAPPED",
                            message="Result rows were truncated to stay within the response size limit.",
                            details={"max_payload_bytes": self._settings.max_payload_bytes},
                        )
                    )
                break
            kept_rows.append(row)
            running_bytes += row_bytes

        final_rows = tuple(kept_rows)
        visible_sql = canonical_sql if security_context.can_view_sql else None

        if output_format == "csv":
            rendered = render_csv(columns, final_rows)
        elif output_format == "html":
            rendered = render_html(columns, final_rows)
        else:
            rendered = render_json(columns, final_rows)

        return (
            columns,
            final_rows,
            len(final_rows),
            truncated,
            visible_sql,
            rendered,
            tuple(out_warnings),
        )
