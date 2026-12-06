"""Strongly typed domain models for SentinelSQL pipeline stages."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ScalarParam = str | int | float | bool | None
OutputFormat = Literal["json", "html", "csv"]


class ValidationErrorCategory(StrEnum):
    """Distinguishes non-retryable security violations from bounded-repair errors."""

    SECURITY_VIOLATION = "SECURITY_VIOLATION"
    RECOVERABLE_SYNTAX = "RECOVERABLE_SYNTAX"
    RECOVERABLE_SCHEMA = "RECOVERABLE_SCHEMA"
    RECOVERABLE_POLICY = "RECOVERABLE_POLICY"


class QueryRequest(BaseModel):
    """Untrusted user query payload accepted at the gateway."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1)
    output_format: OutputFormat = "json"


class ScreeningResult(BaseModel):
    """Output of the input screener (telemetry only, never sole defense)."""

    model_config = ConfigDict(frozen=True)

    normalized_question: str
    char_length: int
    injection_risk_score: float = Field(ge=0.0, le=1.0)
    risk_flags: tuple[str, ...] = ()
    prompt_hash: str


class ColumnMetadata(BaseModel):
    """Permission-filtered PostgreSQL column metadata (excludes comments & samples)."""

    model_config = ConfigDict(frozen=True)

    name: str
    data_type: str
    is_nullable: bool = True
    is_primary_key: bool = False


class ForeignKeyRef(BaseModel):
    """Directed foreign-key relationship between two approved tables."""

    model_config = ConfigDict(frozen=True)

    column: str
    ref_schema: str
    ref_table: str
    ref_column: str


class TableMetadata(BaseModel):
    """Approved PostgreSQL table or curated view exposed to the planner."""

    model_config = ConfigDict(frozen=True)

    schema_name: str
    table_name: str
    table_type: Literal["BASE TABLE", "VIEW"] = "BASE TABLE"
    columns: tuple[ColumnMetadata, ...]
    foreign_keys: tuple[ForeignKeyRef, ...] = ()

    @property
    def qualified_name(self) -> str:
        """Return ``schema.table`` identifier."""
        return f"{self.schema_name}.{self.table_name}"

    def column_names(self) -> frozenset[str]:
        """Return lower-cased column names available on this table."""
        return frozenset(c.name.lower() for c in self.columns)


class MetricDefinition(BaseModel):
    """Human-approved business metric definition for consistent SQL generation."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    sql_expression: str
    required_tables: tuple[str, ...]
    tags: tuple[str, ...] = ()
    version: str = "v1"


class FewShotExample(BaseModel):
    """Approved question-to-SQL example scoped to permitted tables."""

    model_config = ConfigDict(frozen=True)

    question: str
    sql_template: str
    parameters: dict[str, ScalarParam] = Field(default_factory=dict)
    required_tables: tuple[str, ...] = ()


class SchemaCatalogSnapshot(BaseModel):
    """Permission-filtered schema, approved metrics, and deterministic version hashes."""

    model_config = ConfigDict(frozen=True)

    tables: tuple[TableMetadata, ...]
    metrics: tuple[MetricDefinition, ...] = ()
    examples: tuple[FewShotExample, ...] = ()
    schema_version_hash: str
    metric_version_hash: str

    def get_table(self, schema_name: str, table_name: str) -> TableMetadata | None:
        """Look up a permitted table by exact schema and table name."""
        s = schema_name.lower()
        t = table_name.lower()
        for tbl in self.tables:
            if tbl.schema_name.lower() == s and tbl.table_name.lower() == t:
                return tbl
        return None

    def find_tables_by_name(self, table_name: str) -> list[TableMetadata]:
        """Find all permitted tables matching an unqualified table name."""
        t = table_name.lower()
        return [tbl for tbl in self.tables if tbl.table_name.lower() == t]

    def to_prompt_context(self) -> str:
        """Render clean, comment-free metadata and approved metrics for the LLM."""
        lines: list[str] = ["PERMITTED TABLES AND VIEWS:"]
        for tbl in self.tables:
            cols = ", ".join(
                f"{c.name} ({c.data_type}{' PK' if c.is_primary_key else ''})"
                for c in tbl.columns
            )
            lines.append(f"- {tbl.qualified_name} [{tbl.table_type}]: {cols}")
            for fk in tbl.foreign_keys:
                lines.append(
                    f"    FK: {tbl.qualified_name}.{fk.column} -> "
                    f"{fk.ref_schema}.{fk.ref_table}.{fk.ref_column}"
                )

        if self.metrics:
            lines.append("\nAPPROVED BUSINESS METRICS:")
            for m in self.metrics:
                lines.append(
                    f"- {m.name}: {m.description} | SQL: {m.sql_expression} "
                    f"| Tables: {', '.join(m.required_tables)}"
                )

        if self.examples:
            lines.append("\nAPPROVED EXAMPLES:")
            for ex in self.examples:
                lines.append(
                    f"- Q: {ex.question}\n  SQL: {ex.sql_template}\n  Params: {ex.parameters}"
                )
        return "\n".join(lines)


class QueryDraft(BaseModel):
    """Structured output returned by the untrusted LLM reasoning service."""

    model_config = ConfigDict(extra="forbid")

    sql_template: str = ""
    parameters: dict[str, ScalarParam] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str | None = None
    used_metrics: list[str] = Field(default_factory=list)
    sensitive_query: bool = False

    @field_validator("parameters")
    @classmethod
    def _validate_scalar_params(cls, value: dict[str, Any]) -> dict[str, ScalarParam]:
        import math

        validated: dict[str, ScalarParam] = {}
        for k, v in value.items():
            if not isinstance(k, str) or not k.isidentifier():
                raise ValueError(f"Invalid parameter name: {k!r}")
            if v is not None and not isinstance(v, (str, int, float, bool)):
                raise ValueError(f"Parameter {k!r} must be a scalar value.")
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"Parameter {k!r} must be a finite float.")
            validated[k] = v
        return validated


class ValidatedPlan(BaseModel):
    """AST-validated, rewritten query plan safe for execution and Plan Cache storage."""

    model_config = ConfigDict(frozen=True)

    canonical_sql: str
    parameters: dict[str, ScalarParam]
    referenced_tables: tuple[str, ...]
    referenced_columns: tuple[str, ...]
    effective_limit: int
    is_time_dependent: bool
    ast_depth: int
    join_count: int
    sensitive_query: bool = False
    assumptions: tuple[str, ...] = ()
    used_metrics: tuple[str, ...] = ()
    policy_version: str
    schema_version_hash: str
    metric_version_hash: str


class ValidationFailure(BaseModel):
    """Structured rejection from the deterministic AST validator."""

    model_config = ConfigDict(frozen=True)

    category: ValidationErrorCategory
    code: str
    safe_message: str
    repair_hint: str | None = None

    @property
    def is_security_violation(self) -> bool:
        """Return True if this failure must abort immediately without retry."""
        return self.category == ValidationErrorCategory.SECURITY_VIOLATION


class ValidationResult(BaseModel):
    """Discriminated result returned by ASTValidator.validate()."""

    model_config = ConfigDict(frozen=True)

    is_valid: bool
    plan: ValidatedPlan | None = None
    failure: ValidationFailure | None = None


class AuditWarning(BaseModel):
    """Non-blocking data quality warning attached by ResultVerifier."""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ExecutionResult(BaseModel):
    """Raw output from IsolatedQueryExecutor before guarding/masking."""

    model_config = ConfigDict(frozen=True)

    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    row_count: int
    truncated: bool
    db_latency_ms: float


class GuardedResponse(BaseModel):
    """Final safe response returned to CLI or FastAPI clients."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    status: Literal["success", "clarification_needed", "rejected", "error"]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    columns: tuple[str, ...] = ()
    rows: tuple[dict[str, Any], ...] = ()
    row_count: int = 0
    truncated: bool = False
    assumptions: tuple[str, ...] = ()
    warnings: tuple[AuditWarning, ...] = ()
    clarification_question: str | None = None
    error_message: str | None = None
    sql: str | None = None
    rendered_export: str | None = None
    output_format: OutputFormat = "json"
    plan_cache_hit: bool = False
    result_cache_hit: bool = False
    repair_attempts: int = 0
    total_latency_ms: float = 0.0
