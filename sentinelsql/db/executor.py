"""Isolated query executor trusting only AST-validated plans."""

from __future__ import annotations

import json
import time
from typing import Any

import sqlglot
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlglot import exp

from sentinelsql.config import Settings
from sentinelsql.db.engine import ReadOnlyDatabaseEngine
from sentinelsql.models import (
    ExecutionResult,
    SecurityContext,
    ValidatedPlan,
    ValidationErrorCategory,
)

# PostgreSQL SQLSTATE codes that represent safe, query-shape/typing errors
# eligible for bounded LLM repair (never timeouts, auth, or system errors).
_RECOVERABLE_SQLSTATES = frozenset({"42703", "42803", "42883", "42P10"})


class RecoverableExecutionError(RuntimeError):
    """Safe query error (type mismatch, grouping error) eligible for bounded repair."""

    def __init__(
        self,
        safe_message: str,
        repair_hint: str,
        category: ValidationErrorCategory = ValidationErrorCategory.RECOVERABLE_SYNTAX,
    ) -> None:
        super().__init__(safe_message)
        self.safe_message = safe_message
        self.repair_hint = repair_hint
        self.category = category


class InternalExecutionError(RuntimeError):
    """Timeout, cost-cap, or unexpected DB error kept internal from users and LLM."""

    def __init__(self, code: str, internal_detail: str) -> None:
        super().__init__(code)
        self.code = code
        self.internal_detail = internal_detail


def _with_probe_limit(canonical_sql: str, probe_limit: int) -> str:
    """Return SQL with outermost LIMIT set to ``probe_limit`` (effective_limit + 1)."""
    tree = sqlglot.parse_one(canonical_sql, read="postgres")
    tree.set("limit", exp.Limit(expression=exp.Literal.number(probe_limit)))
    return tree.sql(dialect="postgres", normalize=True)


def _extract_sqlstate(exc: SQLAlchemyError) -> str | None:
    orig = getattr(exc, "orig", None)
    if orig is None:
        return None
    sqlstate = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)
    return str(sqlstate) if sqlstate else None


def _extract_explain_total_cost(explain_payload: Any) -> float | None:
    if isinstance(explain_payload, str):
        explain_payload = json.loads(explain_payload)
    if isinstance(explain_payload, list) and explain_payload:
        plan_obj = explain_payload[0].get("Plan")
        if isinstance(plan_obj, dict) and "Total Cost" in plan_obj:
            return float(plan_obj["Total Cost"])
    return None


class IsolatedQueryExecutor:
    """Executes only ``ValidatedPlan`` objects inside read-only PostgreSQL transactions."""

    def __init__(
        self,
        db_engine: ReadOnlyDatabaseEngine,
        settings: Settings,
        *,
        enable_explain_cost_gate: bool = True,
    ) -> None:
        self._db = db_engine
        self._settings = settings
        self._enable_explain_cost_gate = enable_explain_cost_gate

    def execute(
        self,
        plan: ValidatedPlan,
        security_context: SecurityContext,
    ) -> ExecutionResult:
        """Run optional EXPLAIN cost gate and execute parameterized SQL with truncation probe."""
        tenant_id = security_context.tenant_id if self._settings.multi_tenant_rls else None
        probe_sql = _with_probe_limit(plan.canonical_sql, plan.effective_limit + 1)
        start = time.perf_counter()

        try:
            with self._db.readonly_transaction(tenant_id=tenant_id) as conn:
                if self._enable_explain_cost_gate:
                    explain_row = conn.execute(
                        text(f"EXPLAIN (FORMAT JSON) {plan.canonical_sql}"),
                        plan.parameters,
                    ).scalar()
                    total_cost = _extract_explain_total_cost(explain_row)
                    if total_cost is not None and total_cost > self._settings.max_explain_cost:
                        raise InternalExecutionError(
                            code="QUERY_COST_EXCEEDED",
                            internal_detail=(
                                f"Estimated cost {total_cost} exceeded cap "
                                f"{self._settings.max_explain_cost}"
                            ),
                        )

                result = conn.execute(text(probe_sql), plan.parameters)
                columns = tuple(map(str, result.keys()))
                raw_rows = result.fetchmany(plan.effective_limit + 1)

        except InternalExecutionError:
            raise
        except SQLAlchemyError as exc:
            sqlstate = _extract_sqlstate(exc)
            if sqlstate == "57014":
                raise InternalExecutionError(
                    code="QUERY_TIMEOUT",
                    internal_detail=f"PostgreSQL statement timeout (sqlstate={sqlstate})",
                ) from exc
            if sqlstate and (sqlstate.startswith("22") or sqlstate in _RECOVERABLE_SQLSTATES):
                raise RecoverableExecutionError(
                    safe_message="Query failed due to a SQL typing or grouping mismatch.",
                    repair_hint=f"Fix PostgreSQL query error (SQLSTATE {sqlstate}): ensure types, casts, and GROUP BY expressions match.",
                ) from exc
            raise InternalExecutionError(
                code="DATABASE_EXECUTION_ERROR",
                internal_detail=f"{type(exc).__name__} (sqlstate={sqlstate})",
            ) from exc

        db_latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        truncated = len(raw_rows) > plan.effective_limit
        kept_rows = raw_rows[: plan.effective_limit]
        row_dicts = tuple(dict(zip(columns, row, strict=False)) for row in kept_rows)

        return ExecutionResult(
            columns=columns,
            rows=row_dicts,
            row_count=len(row_dicts),
            truncated=truncated,
            db_latency_ms=db_latency_ms,
        )
