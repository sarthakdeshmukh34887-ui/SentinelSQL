"""Permission-filtered PostgreSQL schema introspection and version hashing."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from typing import Protocol

from sqlalchemy import text

from sentinelsql.config import Settings
from sentinelsql.db.engine import ReadOnlyDatabaseEngine
from sentinelsql.models import (
    ColumnMetadata,
    ForeignKeyRef,
    SchemaCatalogSnapshot,
    SecurityContext,
    TableMetadata,
)

BLOCKED_SYSTEM_SCHEMAS = frozenset(
    {
        "pg_catalog",
        "information_schema",
        "pg_toast",
    }
)


def is_system_schema(schema_name: str) -> bool:
    """Return True if ``schema_name`` is a PostgreSQL internal/system schema."""
    s = schema_name.strip().lower()
    return s in BLOCKED_SYSTEM_SCHEMAS or s.startswith("pg_")


def compute_schema_version_hash(tables: Sequence[TableMetadata]) -> str:
    """Compute a deterministic SHA-256 hash of a permission-filtered schema."""
    normalized = []
    for tbl in sorted(tables, key=lambda t: (t.schema_name.lower(), t.table_name.lower())):
        normalized.append(
            {
                "schema": tbl.schema_name.lower(),
                "table": tbl.table_name.lower(),
                "type": tbl.table_type,
                "columns": [
                    {
                        "name": c.name.lower(),
                        "data_type": c.data_type.lower(),
                        "is_nullable": c.is_nullable,
                        "is_primary_key": c.is_primary_key,
                    }
                    for c in sorted(tbl.columns, key=lambda col: col.name.lower())
                ],
                "foreign_keys": [
                    {
                        "column": fk.column.lower(),
                        "ref_schema": fk.ref_schema.lower(),
                        "ref_table": fk.ref_table.lower(),
                        "ref_column": fk.ref_column.lower(),
                    }
                    for fk in sorted(
                        tbl.foreign_keys,
                        key=lambda f: (f.column.lower(), f.ref_schema.lower(), f.ref_table.lower()),
                    )
                ],
            }
        )
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def filter_tables_for_context(
    tables: Sequence[TableMetadata],
    security_context: SecurityContext,
    allowed_schemas_config: Sequence[str],
) -> tuple[TableMetadata, ...]:
    """Filter table, column, and FK metadata strictly to the caller's permissions."""
    config_schemas = {s.strip().lower() for s in allowed_schemas_config if not is_system_schema(s)}
    permitted_tables: list[TableMetadata] = []
    permitted_keys: set[tuple[str, str]] = set()
    restricted_map: dict[tuple[str, str], frozenset[str]] = {}

    for tbl in tables:
        s = tbl.schema_name.lower()
        t = tbl.table_name.lower()
        if s not in config_schemas or is_system_schema(s):
            continue
        if security_context.is_table_permitted(s, t):
            permitted_keys.add((s, t))
            restricted_map[(s, t)] = security_context.get_restricted_columns(s, t)

    for tbl in sorted(tables, key=lambda x: (x.schema_name.lower(), x.table_name.lower())):
        key = (tbl.schema_name.lower(), tbl.table_name.lower())
        if key not in permitted_keys:
            continue
        restricted_cols = restricted_map[key]
        filtered_cols = tuple(
            col for col in tbl.columns if col.name.lower() not in restricted_cols
        )
        if not filtered_cols:
            continue

        filtered_fks = tuple(
            fk
            for fk in tbl.foreign_keys
            if fk.column.lower() not in restricted_cols
            and (fk.ref_schema.lower(), fk.ref_table.lower()) in permitted_keys
            and fk.ref_column.lower()
            not in restricted_map.get((fk.ref_schema.lower(), fk.ref_table.lower()), frozenset())
        )
        permitted_tables.append(
            TableMetadata(
                schema_name=tbl.schema_name.lower(),
                table_name=tbl.table_name.lower(),
                table_type=tbl.table_type,
                columns=filtered_cols,
                foreign_keys=filtered_fks,
            )
        )

    return tuple(permitted_tables)


class SchemaProvider(Protocol):
    """Protocol for schema metadata sources (live PostgreSQL or static fixtures)."""

    def get_tables(self, security_context: SecurityContext) -> tuple[TableMetadata, ...]:
        """Return permission-filtered table metadata for ``security_context``."""
        ...


class StaticSchemaProvider:
    """In-memory schema provider enforcing identical permission filtering."""

    def __init__(
        self,
        tables: Sequence[TableMetadata],
        allowed_schemas: Sequence[str] = ("public",),
    ) -> None:
        self._tables = tuple(tables)
        self._allowed_schemas = tuple(allowed_schemas)

    def get_tables(self, security_context: SecurityContext) -> tuple[TableMetadata, ...]:
        return filter_tables_for_context(
            self._tables,
            security_context=security_context,
            allowed_schemas_config=self._allowed_schemas,
        )


class PostgresSchemaIntrospector:
    """Introspects only approved PostgreSQL tables/views, keys, and column types.

    Explicitly excludes table/column comments, sample rows, credentials, and
    system catalogs so untrusted database text cannot enter LLM prompts.
    """

    def __init__(self, db_engine: ReadOnlyDatabaseEngine, settings: Settings) -> None:
        self._db = db_engine
        self._settings = settings

    def get_tables(self, security_context: SecurityContext) -> tuple[TableMetadata, ...]:
        config_schemas = {
            s.strip().lower() for s in self._settings.allowed_schemas if not is_system_schema(s)
        }
        target_schemas = sorted(
            s for s in security_context.allowed_schemas if s in config_schemas
        )
        if not target_schemas or not security_context.allowed_tables:
            return ()

        tenant_id = security_context.tenant_id if self._settings.multi_tenant_rls else None
        with self._db.readonly_transaction(tenant_id=tenant_id) as conn:
            table_rows = conn.execute(
                text(
                    """
                    SELECT table_schema, table_name, table_type
                    FROM information_schema.tables
                    WHERE table_schema = ANY(:schemas)
                      AND table_type IN ('BASE TABLE', 'VIEW')
                    ORDER BY table_schema, table_name
                    """
                ),
                {"schemas": target_schemas},
            ).fetchall()

            col_rows = conn.execute(
                text(
                    """
                    SELECT table_schema, table_name, column_name, data_type, is_nullable
                    FROM information_schema.columns
                    WHERE table_schema = ANY(:schemas)
                    ORDER BY table_schema, table_name, ordinal_position
                    """
                ),
                {"schemas": target_schemas},
            ).fetchall()

            pk_rows = conn.execute(
                text(
                    """
                    SELECT kcu.table_schema, kcu.table_name, kcu.column_name
                    FROM information_schema.table_constraints tc
                    JOIN information_schema.key_column_usage kcu
                      ON tc.constraint_name = kcu.constraint_name
                     AND tc.table_schema = kcu.table_schema
                    WHERE tc.constraint_type = 'PRIMARY KEY'
                      AND tc.table_schema = ANY(:schemas)
                    """
                ),
                {"schemas": target_schemas},
            ).fetchall()

            fk_rows = conn.execute(
                text(
                    """
                    SELECT
                        kcu.table_schema,
                        kcu.table_name,
                        kcu.column_name,
                        ccu.table_schema AS ref_schema,
                        ccu.table_name AS ref_table,
                        ccu.column_name AS ref_column
                    FROM information_schema.table_constraints tc
                    JOIN information_schema.key_column_usage kcu
                      ON tc.constraint_name = kcu.constraint_name
                     AND tc.table_schema = kcu.table_schema
                    JOIN information_schema.constraint_column_usage ccu
                      ON ccu.constraint_name = tc.constraint_name
                     AND ccu.table_schema = tc.table_schema
                    WHERE tc.constraint_type = 'FOREIGN KEY'
                      AND tc.table_schema = ANY(:schemas)
                    """
                ),
                {"schemas": target_schemas},
            ).fetchall()

        pk_set = {(str(r[0]).lower(), str(r[1]).lower(), str(r[2]).lower()) for r in pk_rows}

        cols_by_table: dict[tuple[str, str], list[ColumnMetadata]] = defaultdict(list)
        for r in col_rows:
            s, t, c, dtype, nullable = (
                str(r[0]).lower(),
                str(r[1]).lower(),
                str(r[2]).lower(),
                str(r[3]).lower(),
                str(r[4]).upper() == "YES",
            )
            cols_by_table[(s, t)].append(
                ColumnMetadata(
                    name=c,
                    data_type=dtype,
                    is_nullable=nullable,
                    is_primary_key=(s, t, c) in pk_set,
                )
            )

        fks_by_table: dict[tuple[str, str], list[ForeignKeyRef]] = defaultdict(list)
        for r in fk_rows:
            s, t = str(r[0]).lower(), str(r[1]).lower()
            fks_by_table[(s, t)].append(
                ForeignKeyRef(
                    column=str(r[2]).lower(),
                    ref_schema=str(r[3]).lower(),
                    ref_table=str(r[4]).lower(),
                    ref_column=str(r[5]).lower(),
                )
            )

        raw_tables: list[TableMetadata] = []
        for r in table_rows:
            s, t, ttype = str(r[0]).lower(), str(r[1]).lower(), str(r[2]).upper()
            raw_tables.append(
                TableMetadata(
                    schema_name=s,
                    table_name=t,
                    table_type="VIEW" if ttype == "VIEW" else "BASE TABLE",
                    columns=tuple(cols_by_table.get((s, t), ())),
                    foreign_keys=tuple(fks_by_table.get((s, t), ())),
                )
            )

        return filter_tables_for_context(
            raw_tables,
            security_context=security_context,
            allowed_schemas_config=self._settings.allowed_schemas,
        )


class SchemaCatalog:
    """Combines permission-filtered schema metadata, approved metrics, and examples."""

    def __init__(
        self,
        schema_provider: SchemaProvider,
        metric_catalog: MetricCatalog | None = None,
        few_shot_catalog: FewShotCatalog | None = None,
    ) -> None:
        from sentinelsql.catalog.metrics import FewShotCatalog, MetricCatalog

        self._schema_provider = schema_provider
        self._metric_catalog = metric_catalog or MetricCatalog()
        self._few_shot_catalog = few_shot_catalog or FewShotCatalog()

    def build_snapshot(self, security_context: SecurityContext) -> SchemaCatalogSnapshot:
        """Build an immutable, version-hashed catalog snapshot for ``security_context``."""
        tables = self._schema_provider.get_tables(security_context)
        permitted_qualified = {tbl.qualified_name.lower() for tbl in tables}
        permitted_unqualified = {tbl.table_name.lower() for tbl in tables}

        metrics = self._metric_catalog.filter_for_tables(
            permitted_qualified, permitted_unqualified
        )
        examples = self._few_shot_catalog.filter_for_tables(
            permitted_qualified, permitted_unqualified
        )
        return SchemaCatalogSnapshot(
            tables=tables,
            metrics=metrics,
            examples=examples,
            schema_version_hash=compute_schema_version_hash(tables),
            metric_version_hash=self._metric_catalog.version_hash(metrics),
        )


# Type-checking forward imports resolved at runtime inside SchemaCatalog.__init__
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentinelsql.catalog.metrics import FewShotCatalog, MetricCatalog
