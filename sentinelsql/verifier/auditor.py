"""Result verifier producing non-blocking data quality and fan-out warnings."""

from __future__ import annotations

from typing import Any

from sentinelsql.models import AuditWarning, ExecutionResult, ValidatedPlan


def _freeze_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze_value(v)) for k, v in value.items()))
    return repr(value)


class ResultVerifier:
    """Audits returned rows for empty sets, null density, truncation, and fan-out."""

    def __init__(self, null_ratio_threshold: float = 0.5) -> None:
        self._null_ratio_threshold = null_ratio_threshold

    def verify(
        self,
        result: ExecutionResult,
        plan: ValidatedPlan,
    ) -> tuple[AuditWarning, ...]:
        """Inspect ``result`` and return non-blocking ``AuditWarning`` items."""
        warnings: list[AuditWarning] = []

        if result.row_count == 0:
            warnings.append(
                AuditWarning(
                    code="EMPTY_RESULT",
                    message="Query executed successfully but returned zero matching rows.",
                )
            )
            return tuple(warnings)

        if result.truncated:
            warnings.append(
                AuditWarning(
                    code="RESULT_TRUNCATED",
                    message=f"Results were capped at {plan.effective_limit} rows.",
                    details={"effective_limit": plan.effective_limit},
                )
            )

        heavily_null_cols: list[str] = []
        for col in result.columns:
            null_count = sum(1 for row in result.rows if row.get(col) is None)
            if null_count / result.row_count >= self._null_ratio_threshold:
                heavily_null_cols.append(col)

        if heavily_null_cols:
            warnings.append(
                AuditWarning(
                    code="HIGH_NULL_RATIO",
                    message="One or more columns contain >= 50% NULL values.",
                    details={"columns": heavily_null_cols},
                )
            )

        if result.row_count >= 2:
            frozen_rows = {
                tuple((col, _freeze_value(row.get(col))) for col in result.columns)
                for row in result.rows
            }
            duplicate_count = result.row_count - len(frozen_rows)
            if duplicate_count > 0:
                warnings.append(
                    AuditWarning(
                        code="DUPLICATE_ROWS_DETECTED",
                        message="Result set contains duplicate rows.",
                        details={"duplicate_count": duplicate_count},
                    )
                )
                if plan.join_count > 0 and duplicate_count / result.row_count >= 0.25:
                    warnings.append(
                        AuditWarning(
                            code="POTENTIAL_JOIN_FANOUT",
                            message=(
                                "High duplicate ratio across joined tables may indicate a join fan-out."
                            ),
                            details={
                                "join_count": plan.join_count,
                                "duplicate_count": duplicate_count,
                            },
                        )
                    )

        return tuple(warnings)
