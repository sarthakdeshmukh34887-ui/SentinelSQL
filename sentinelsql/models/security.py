"""Immutable server-side SecurityContext constructed strictly at the trusted gateway."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SecurityContext(BaseModel):
    """Server-side authorization and policy context for a single request.

    Clients and the LLM never construct or mutate this object. Every cache key,
    schema lookup, AST validation, RLS session setting, and output masking
    decision derives from this immutable context.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    roles: tuple[str, ...] = Field(default=("analyst",))
    permissions: frozenset[str] = Field(default=frozenset({"query:execute", "export:csv"}))
    allowed_schemas: tuple[str, ...] = Field(default=("public",))
    allowed_tables: tuple[str, ...] = Field(default_factory=tuple)
    restricted_columns: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    masked_columns: dict[str, Literal["redact", "hash", "partial_email", "last4"]] = Field(
        default_factory=dict
    )
    row_ceiling: int = Field(default=500, ge=1, le=10000)
    can_view_sql: bool = False
    allow_result_cache: bool = True
    row_level_attributes: dict[str, str] = Field(default_factory=dict)

    @field_validator("roles", "allowed_schemas", "allowed_tables", mode="before")
    @classmethod
    def _normalize_tuple(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, (list, tuple, set, frozenset)):
            return tuple(sorted({str(v).strip().lower() for v in value if str(v).strip()}))
        raise ValueError("Expected sequence of strings")

    @field_validator("restricted_columns", mode="before")
    @classmethod
    def _normalize_restricted_columns(cls, value: object) -> dict[str, tuple[str, ...]]:
        if not isinstance(value, dict):
            raise TypeError("restricted_columns must be a mapping")
        normalized: dict[str, tuple[str, ...]] = {}
        for table_key, cols in value.items():
            t_norm = str(table_key).strip().lower()
            normalized[t_norm] = tuple(sorted({str(c).strip().lower() for c in cols if str(c).strip()}))
        return dict(sorted(normalized.items()))

    @field_validator("masked_columns", mode="before")
    @classmethod
    def _normalize_masked_columns(cls, value: object) -> dict[str, str]:
        if not isinstance(value, dict):
            raise TypeError("masked_columns must be a mapping")
        return {
            str(k).strip().lower(): str(v).strip().lower()
            for k, v in sorted(value.items())
        }

    def is_table_permitted(self, schema_name: str, table_name: str) -> bool:
        """Return True if the caller may access ``schema_name.table_name``."""
        s = schema_name.strip().lower()
        t = table_name.strip().lower()
        if s not in self.allowed_schemas:
            return False
        if not self.allowed_tables:
            return False
        fq = f"{s}.{t}"
        return fq in self.allowed_tables or t in self.allowed_tables

    def get_restricted_columns(self, schema_name: str, table_name: str) -> frozenset[str]:
        """Return restricted column names for ``schema_name.table_name``."""
        s = schema_name.strip().lower()
        t = table_name.strip().lower()
        cols: set[str] = set()
        cols.update(self.restricted_columns.get(f"{s}.{t}", ()))
        cols.update(self.restricted_columns.get(t, ()))
        cols.update(self.restricted_columns.get("*", ()))
        return frozenset(cols)

    def authorization_scope_hash(self) -> str:
        """Compute deterministic SHA-256 hash of the caller's full authorization scope."""
        payload = {
            "tenant_id": self.tenant_id,
            "roles": list(self.roles),
            "permissions": sorted(self.permissions),
            "allowed_schemas": list(self.allowed_schemas),
            "allowed_tables": list(self.allowed_tables),
            "restricted_columns": {k: list(v) for k, v in sorted(self.restricted_columns.items())},
            "masked_columns": dict(sorted(self.masked_columns.items())),
            "row_ceiling": self.row_ceiling,
            "can_view_sql": self.can_view_sql,
            "allow_result_cache": self.allow_result_cache,
            "row_level_attributes": dict(sorted(self.row_level_attributes.items())),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
