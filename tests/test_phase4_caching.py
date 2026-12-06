"""Phase 4 tests: Two-tier HMAC caching, single-flight locks, isolation, and revalidation."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr

from sentinelsql.audit import AuditLogger
from sentinelsql.cache import (
    InMemoryTTLCacheBackend,
    RedisCacheBackend,
    TwoTierCacheManager,
)
from sentinelsql.catalog import SchemaCatalog, StaticSchemaProvider
from sentinelsql.config import Settings
from sentinelsql.db import IsolatedQueryExecutor, ReadOnlyDatabaseEngine
from sentinelsql.guard import ResultGuard
from sentinelsql.llm import MockLLMProvider
from sentinelsql.models import (
    ColumnMetadata,
    QueryDraft,
    QueryRequest,
    SecurityContext,
    TableMetadata,
)
from sentinelsql.orchestrator import AgentOrchestrator
from sentinelsql.screening import InputScreener
from sentinelsql.validator import ASTValidator
from sentinelsql.verifier import ResultVerifier


@pytest.fixture
def cache_tables() -> tuple[TableMetadata, ...]:
    return (
        TableMetadata(
            schema_name="public",
            table_name="orders",
            columns=(
                ColumnMetadata(name="id", data_type="integer", is_primary_key=True),
                ColumnMetadata(name="status", data_type="text"),
                ColumnMetadata(name="total_cents", data_type="bigint"),
            ),
        ),
    )


@pytest.fixture
def base_ctx() -> SecurityContext:
    return SecurityContext(
        tenant_id="tenant_alpha",
        user_id="user_1",
        allowed_schemas=("public",),
        allowed_tables=("public.orders",),
        row_ceiling=100,
        can_view_sql=True,
    )


def _setup_cached_pipeline(
    settings: Settings,
    tables: tuple[TableMetadata, ...],
    rows: list[tuple[object, ...]],
    columns: list[str],
    llm_handler=None,
    *,
    delay_sec: float = 0.0,
):
    counts = {"llm": 0, "db": 0}
    lock = threading.Lock()

    def _wrapped_handler(catalog, q, repair_feedback):
        if delay_sec:
            time.sleep(delay_sec)
        with lock:
            counts["llm"] += 1
        if llm_handler:
            return llm_handler(catalog, q, repair_feedback)
        return QueryDraft(
            sql_template="SELECT id, status, total_cents FROM public.orders WHERE status = :status",
            parameters={"status": "paid"},
            assumptions=["Paid orders only"],
        )

    mock_tx = MagicMock()
    mock_tx.is_active = True
    mock_conn = MagicMock()
    mock_conn.begin.return_value = mock_tx

    def execute_side_effect(stmt, params=None):
        sql = str(stmt)
        res = MagicMock()
        if sql.startswith("SET TRANSACTION") or "set_config" in sql:
            return res
        if sql.startswith("EXPLAIN"):
            res.scalar.return_value = [{"Plan": {"Total Cost": 5.0}}]
            return res
        if delay_sec:
            time.sleep(delay_sec)
        with lock:
            counts["db"] += 1
        res.keys.return_value = columns
        res.fetchmany.return_value = rows
        return res

    mock_conn.execute.side_effect = execute_side_effect
    mock_engine = MagicMock()
    mock_engine.connect.return_value.__enter__.return_value = mock_conn

    db = ReadOnlyDatabaseEngine(settings=settings, engine=mock_engine)
    backend = InMemoryTTLCacheBackend()
    cache = TwoTierCacheManager(settings=settings, backend=backend)
    orch = AgentOrchestrator(
        settings=settings,
        screener=InputScreener(settings),
        catalog=SchemaCatalog(StaticSchemaProvider(tables)),
        llm_provider=MockLLMProvider(handler=_wrapped_handler),
        validator=ASTValidator(settings),
        executor=IsolatedQueryExecutor(db, settings),
        verifier=ResultVerifier(),
        guard=ResultGuard(settings),
        audit_logger=AuditLogger(),
        cache_manager=cache,
    )
    return orch, cache, backend, counts


class TestCacheBackendsAndKeyIsolation:
    def test_inmemory_ttl_and_redis_adapter(self) -> None:
        mem = InMemoryTTLCacheBackend(max_entries=2)
        mem.set("a", "1", ttl_seconds=60)
        mem.set("b", "2", ttl_seconds=60)
        assert mem.get("a") == "1"
        mem.set("c", "3", ttl_seconds=60)  # evicts oldest ("a")
        assert mem.get("a") is None
        assert mem.get("c") == "3"

        mem.set("short", "val", ttl_seconds=1)
        # Force expiration check with tiny sleep
        time.sleep(1.05)
        assert mem.get("short") is None

        mock_redis = MagicMock()
        mock_redis.get.return_value = b"cached_json"
        adapter = RedisCacheBackend(client=mock_redis)
        adapter.set("k1", "v1", ttl_seconds=30)
        mock_redis.setex.assert_called_once_with("k1", 30, "v1")
        assert adapter.get("k1") == "cached_json"
        adapter.delete("k1")
        mock_redis.delete.assert_called_once_with("k1")

    def test_hmac_keys_isolate_tenants_roles_and_versions(
        self,
        cache_tables: tuple[TableMetadata, ...],
        base_ctx: SecurityContext,
    ) -> None:
        s1 = Settings(_env_file=None, cache_hmac_secret=SecretStr("secret-1"))
        s2 = Settings(_env_file=None, cache_hmac_secret=SecretStr("secret-2"))
        s_policy = Settings(
            _env_file=None,
            cache_hmac_secret=SecretStr("secret-1"),
            policy_version="v2",
            masking_policy_version="v2",
            freshness_token="epoch_2",
        )

        m1 = TwoTierCacheManager(s1)
        m2 = TwoTierCacheManager(s2)
        m_pol = TwoTierCacheManager(s_policy)

        snap = SchemaCatalog(StaticSchemaProvider(cache_tables)).build_snapshot(base_ctx)
        other_tenant = base_ctx.model_copy(update={"tenant_id": "tenant_beta"})
        other_role = base_ctx.model_copy(update={"roles": ("finance",)})

        k_base = m1.build_plan_key(base_ctx, "show orders", snap, "mock-v1")
        assert k_base != m1.build_plan_key(other_tenant, "show orders", snap, "mock-v1")
        assert k_base != m1.build_plan_key(other_role, "show orders", snap, "mock-v1")
        assert k_base != m2.build_plan_key(base_ctx, "show orders", snap, "mock-v1")
        assert k_base != m_pol.build_plan_key(base_ctx, "show orders", snap, "mock-v1")


class TestTwoTierPipelineCaching:
    def test_plan_and_result_cache_hits_and_format_rerendering(
        self,
        cache_tables: tuple[TableMetadata, ...],
        base_ctx: SecurityContext,
    ) -> None:
        settings = Settings(_env_file=None)
        orch, _, _, counts = _setup_cached_pipeline(
            settings,
            cache_tables,
            rows=[(1, "=CMD|calc", 500)],
            columns=["id", "status", "total_cents"],
        )

        r1 = orch.handle(QueryRequest(question="Show paid orders", output_format="json"), base_ctx)
        assert r1.status == "success"
        assert r1.plan_cache_hit is False
        assert r1.result_cache_hit is False
        assert counts == {"llm": 1, "db": 1}

        # Second request hits BOTH Plan Cache and Result Cache, even with CSV format
        r2 = orch.handle(QueryRequest(question="Show paid orders", output_format="csv"), base_ctx)
        assert r2.status == "success"
        assert r2.plan_cache_hit is True
        assert r2.result_cache_hit is True
        assert "'=CMD|calc" in (r2.rendered_export or "")
        assert counts == {"llm": 1, "db": 1}

        # Different tenant must NOT hit tenant_alpha's caches
        other_ctx = base_ctx.model_copy(update={"tenant_id": "tenant_beta"})
        r3 = orch.handle(QueryRequest(question="Show paid orders"), other_ctx)
        assert r3.plan_cache_hit is False
        assert r3.result_cache_hit is False
        assert counts == {"llm": 2, "db": 2}

    def test_empty_result_set_is_cached_as_valid_hit(
        self,
        cache_tables: tuple[TableMetadata, ...],
        base_ctx: SecurityContext,
    ) -> None:
        settings = Settings(_env_file=None)
        orch, _, _, counts = _setup_cached_pipeline(
            settings,
            cache_tables,
            rows=[],
            columns=["id", "status", "total_cents"],
        )

        r1 = orch.handle(QueryRequest(question="Show paid orders"), base_ctx)
        assert r1.row_count == 0
        assert any(w.code == "EMPTY_RESULT" for w in r1.warnings)
        assert r1.result_cache_hit is False

        r2 = orch.handle(QueryRequest(question="Show paid orders"), base_ctx)
        assert r2.row_count == 0
        assert r2.plan_cache_hit is True
        assert r2.result_cache_hit is True
        assert counts == {"llm": 1, "db": 1}

    def test_time_dependent_and_sensitive_queries_bypass_result_cache(
        self,
        cache_tables: tuple[TableMetadata, ...],
        base_ctx: SecurityContext,
    ) -> None:
        settings = Settings(_env_file=None)

        def time_handler(catalog, q, fb):
            return QueryDraft(
                sql_template="SELECT id, CURRENT_DATE AS today FROM public.orders",
                parameters={},
            )

        orch, _, _, counts = _setup_cached_pipeline(
            settings,
            cache_tables,
            rows=[(1, "2026-12-05")],
            columns=["id", "today"],
            llm_handler=time_handler,
        )

        r1 = orch.handle(QueryRequest(question="Orders today"), base_ctx)
        r2 = orch.handle(QueryRequest(question="Orders today"), base_ctx)
        assert r1.plan_cache_hit is False
        assert r2.plan_cache_hit is True
        assert r2.result_cache_hit is False
        assert counts == {"llm": 1, "db": 2}

    def test_mandatory_revalidation_rejects_poisoned_or_revoked_cached_plan(
        self,
        cache_tables: tuple[TableMetadata, ...],
        base_ctx: SecurityContext,
    ) -> None:
        settings = Settings(_env_file=None)
        orch, cache, backend, counts = _setup_cached_pipeline(
            settings,
            cache_tables,
            rows=[(1, "paid", 100)],
            columns=["id", "status", "total_cents"],
        )

        snap = SchemaCatalog(StaticSchemaProvider(cache_tables)).build_snapshot(base_ctx)
        plan_key = cache.build_plan_key(base_ctx, "Show orders", snap, "mock-deterministic-v1")
        # Simulate tampered/revoked entry stored under the plan key
        cache.set_plan(plan_key, QueryDraft(sql_template="SELECT * FROM pg_catalog.pg_tables"))

        resp = orch.handle(QueryRequest(question="Show orders"), base_ctx)
        assert resp.status == "rejected"
        assert counts["db"] == 0
        assert backend.get(plan_key) is None

        # Also verify revoking a table changes scope key so old cached plans never match
        orch.handle(QueryRequest(question="Show paid orders"), base_ctx)
        revoked_ctx = base_ctx.model_copy(update={"allowed_tables": ()})
        resp_revoked = orch.handle(QueryRequest(question="Show paid orders"), revoked_ctx)
        assert resp_revoked.status == "rejected"

    def test_single_flight_prevents_duplicate_concurrent_llm_and_db_calls(
        self,
        cache_tables: tuple[TableMetadata, ...],
        base_ctx: SecurityContext,
    ) -> None:
        settings = Settings(_env_file=None)
        orch, _, _, counts = _setup_cached_pipeline(
            settings,
            cache_tables,
            rows=[(1, "paid", 250)],
            columns=["id", "status", "total_cents"],
            delay_sec=0.05,
        )

        def worker(_):
            return orch.handle(QueryRequest(question="Concurrent paid orders"), base_ctx)

        with ThreadPoolExecutor(max_workers=5) as pool:
            responses = list(pool.map(worker, range(5)))

        assert all(r.status == "success" for r in responses)
        assert counts["llm"] == 1
        assert counts["db"] == 1
        assert sum(1 for r in responses if r.result_cache_hit) == 4
