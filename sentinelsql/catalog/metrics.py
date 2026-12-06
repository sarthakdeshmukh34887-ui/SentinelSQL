"""Approved business metric memory and safe few-shot example repositories."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from sentinelsql.models import FewShotExample, MetricDefinition


def _tables_all_permitted(
    required_tables: Sequence[str],
    permitted_qualified: set[str],
    permitted_unqualified: set[str],
) -> bool:
    for tbl in required_tables:
        norm = tbl.strip().lower()
        if "." in norm:
            if norm not in permitted_qualified:
                return False
        elif norm not in permitted_unqualified:
            return False
    return True


class MetricCatalog:
    """Stores human-approved business metrics for consistent SQL generation."""

    def __init__(self, metrics: Sequence[MetricDefinition] = ()) -> None:
        self._metrics = tuple(metrics)

    def filter_for_tables(
        self,
        permitted_qualified: set[str],
        permitted_unqualified: set[str],
    ) -> tuple[MetricDefinition, ...]:
        """Return only metrics whose required tables are all permitted."""
        return tuple(
            m
            for m in sorted(self._metrics, key=lambda x: x.name.lower())
            if _tables_all_permitted(m.required_tables, permitted_qualified, permitted_unqualified)
        )

    @staticmethod
    def version_hash(metrics: Sequence[MetricDefinition]) -> str:
        """Compute deterministic SHA-256 version hash for the active metrics."""
        payload = [
            {
                "name": m.name.lower(),
                "description": m.description,
                "sql_expression": m.sql_expression,
                "required_tables": sorted(t.lower() for t in m.required_tables),
                "version": m.version,
            }
            for m in sorted(metrics, key=lambda x: x.name.lower())
        ]
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class FewShotCatalog:
    """Stores curated, approved NL-to-SQL examples filtered by caller permissions."""

    def __init__(self, examples: Sequence[FewShotExample] = ()) -> None:
        self._examples = tuple(examples)

    def filter_for_tables(
        self,
        permitted_qualified: set[str],
        permitted_unqualified: set[str],
    ) -> tuple[FewShotExample, ...]:
        """Return only examples whose required tables are all permitted."""
        return tuple(
            ex
            for ex in self._examples
            if _tables_all_permitted(ex.required_tables, permitted_qualified, permitted_unqualified)
        )
