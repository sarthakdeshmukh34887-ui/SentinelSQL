"""Permission-filtered PostgreSQL schema and approved metric catalog."""

from sentinelsql.catalog.metrics import FewShotCatalog, MetricCatalog
from sentinelsql.catalog.schema import (
    BLOCKED_SYSTEM_SCHEMAS,
    PostgresSchemaIntrospector,
    SchemaCatalog,
    SchemaProvider,
    StaticSchemaProvider,
    compute_schema_version_hash,
    filter_tables_for_context,
    is_system_schema,
)

__all__ = [
    "BLOCKED_SYSTEM_SCHEMAS",
    "FewShotCatalog",
    "MetricCatalog",
    "PostgresSchemaIntrospector",
    "SchemaCatalog",
    "SchemaProvider",
    "StaticSchemaProvider",
    "compute_schema_version_hash",
    "filter_tables_for_context",
    "is_system_schema",
]
