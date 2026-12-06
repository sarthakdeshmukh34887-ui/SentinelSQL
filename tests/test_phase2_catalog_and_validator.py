"""Phase 2 tests: SecurityContext, Schema/Metric Catalog, and AST Validator security suite."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from sentinelsql.catalog import (
    FewShotCatalog,
    MetricCatalog,
    PostgresSchemaIntrospector,
    SchemaCatalog,
    StaticSchemaProvider,
    compute_schema_version_hash,
)
from sentinelsql.config import Settings
from sentinelsql.db.engine import ReadOnlyDatabaseEngine
from sentinelsql.models import (
    ColumnMetadata,
    FewShotExample,
    ForeignKeyRef,
    MetricDefinition,
    QueryDraft,
    SchemaCatalogSnapshot,
    SecurityContext,
    TableMetadata,
    ValidationErrorCategory,
)
from sentinelsql.validator import ASTValidator


@pytest.fixture
def sample_tables() -> tuple[TableMetadata, ...]:
    return (
        TableMetadata(
            schema_name="public",
            table_name="customers",
            table_type="BASE TABLE",
            columns=(
                ColumnMetadata(name="id", data_type="integer", is_nullable=False, is_primary_key=True),
                ColumnMetadata(name="name", data_type="text", is_nullable=False),
                ColumnMetadata(name="email", data_type="text", is_nullable=False),
                ColumnMetadata(name="password_hash", data_type="text", is_nullable=False),
                ColumnMetadata(name="country", data_type="text", is_nullable=True),
            ),
        ),
        TableMetadata(
            schema_name="public",
            table_name="orders",
            table_type="BASE TABLE",
            columns=(
                ColumnMetadata(name="id", data_type="integer", is_nullable=False, is_primary_key=True),
                ColumnMetadata(name="customer_id", data_type="integer", is_nullable=False),
                ColumnMetadata(name="status", data_type="text", is_nullable=False),
                ColumnMetadata(name="total_cents", data_type="bigint", is_nullable=False),
                ColumnMetadata(name="created_at", data_type="timestamp with time zone", is_nullable=False),
            ),
            foreign_keys=(
                ForeignKeyRef(
                    column="customer_id",
                    ref_schema="public",
                    ref_table="customers",
                    ref_column="id",
                ),
            ),
        ),
        TableMetadata(
            schema_name="public",
            table_name="orders_archive",
            table_type="VIEW",
            columns=(
                ColumnMetadata(name="id", data_type="integer", is_nullable=False),
                ColumnMetadata(name="customer_id", data_type="integer", is_nullable=False),
                ColumnMetadata(name="status", data_type="text", is_nullable=False),
                ColumnMetadata(name="total_cents", data_type="bigint", is_nullable=False),
                ColumnMetadata(name="created_at", data_type="timestamp with time zone", is_nullable=False),
            ),
        ),
        TableMetadata(
            schema_name="private",
            table_name="payroll",
            table_type="BASE TABLE",
            columns=(
                ColumnMetadata(name="employee_id", data_type="integer", is_primary_key=True),
                ColumnMetadata(name="salary", data_type="numeric"),
            ),
        ),
    )


@pytest.fixture
def analyst_context() -> SecurityContext:
    return SecurityContext(
        tenant_id="tenant_a",
        user_id="user_1",
        roles=("analyst",),
        allowed_schemas=("public",),
        allowed_tables=("public.customers", "public.orders", "public.orders_archive"),
        restricted_columns={"public.customers": ("password_hash",)},
        masked_columns={"email": "partial_email"},
        row_ceiling=100,
        can_view_sql=True,
    )


@pytest.fixture
def catalog_snapshot(
    sample_tables: tuple[TableMetadata, ...],
    analyst_context: SecurityContext,
) -> SchemaCatalogSnapshot:
    metrics = (
        MetricDefinition(
            name="gross_revenue",
            description="Total revenue from paid orders in dollars",
            sql_expression="SUM(orders.total_cents) / 100.0",
            required_tables=("public.orders",),
        ),
        MetricDefinition(
            name="total_payroll",
            description="Sum of employee salaries",
            sql_expression="SUM(payroll.salary)",
            required_tables=("private.payroll",),
        ),
    )
    examples = (
        FewShotExample(
            question="How many paid orders?",
            sql_template="SELECT COUNT(id) AS order_count FROM public.orders WHERE status = :status",
            parameters={"status": "paid"},
            required_tables=("public.orders",),
        ),
        FewShotExample(
            question="Show payroll",
            sql_template="SELECT employee_id, salary FROM private.payroll",
            required_tables=("private.payroll",),
        ),
    )
    catalog = SchemaCatalog(
        schema_provider=StaticSchemaProvider(sample_tables, allowed_schemas=("public", "private")),
        metric_catalog=MetricCatalog(metrics),
        few_shot_catalog=FewShotCatalog(examples),
    )
    return catalog.build_snapshot(analyst_context)


@pytest.fixture
def validator() -> ASTValidator:
    settings = Settings(_env_file=None, max_rows=500, max_ast_depth=12, max_joins=4)
    return ASTValidator(settings=settings)


class TestSecurityContextAndCatalog:
    def test_security_context_is_immutable_and_hashes_scope(self, analyst_context: SecurityContext) -> None:
        with pytest.raises(ValidationError):
            analyst_context.tenant_id = "tenant_b"  # type: ignore[misc]

        base_hash = analyst_context.authorization_scope_hash()
        other_tenant = analyst_context.model_copy(update={"tenant_id": "tenant_b"})
        other_ceiling = analyst_context.model_copy(update={"row_ceiling": 50})
        other_attrs = analyst_context.model_copy(update={"row_level_attributes": {"region": "eu"}})

        assert base_hash != other_tenant.authorization_scope_hash()
        assert base_hash != other_ceiling.authorization_scope_hash()
        assert base_hash != other_attrs.authorization_scope_hash()

    def test_catalog_filters_schemas_tables_columns_metrics_and_examples(
        self,
        catalog_snapshot: SchemaCatalogSnapshot,
    ) -> None:
        table_names = {t.qualified_name for t in catalog_snapshot.tables}
        assert table_names == {"public.customers", "public.orders", "public.orders_archive"}
        assert "private.payroll" not in table_names

        customers = catalog_snapshot.get_table("public", "customers")
        assert customers is not None
        assert "password_hash" not in customers.column_names()
        assert "email" in customers.column_names()

        assert [m.name for m in catalog_snapshot.metrics] == ["gross_revenue"]
        assert len(catalog_snapshot.examples) == 1
        assert catalog_snapshot.examples[0].required_tables == ("public.orders",)

        prompt_text = catalog_snapshot.to_prompt_context()
        assert "password_hash" not in prompt_text
        assert "payroll" not in prompt_text
        assert "gross_revenue" in prompt_text

    def test_schema_version_hash_changes_when_schema_changes(
        self,
        catalog_snapshot: SchemaCatalogSnapshot,
    ) -> None:
        h1 = compute_schema_version_hash(catalog_snapshot.tables)
        modified = catalog_snapshot.tables[:-1]
        h2 = compute_schema_version_hash(modified)
        assert h1 == catalog_snapshot.schema_version_hash
        assert h1 != h2

    def test_postgres_introspector_queries_information_schema_only(
        self,
        analyst_context: SecurityContext,
    ) -> None:
        settings = Settings(_env_file=None, allowed_schemas="public")
        mock_tx = MagicMock()
        mock_tx.is_active = True
        mock_conn = MagicMock()
        mock_conn.begin.return_value = mock_tx

        def execute_side_effect(stmt, params=None):
            sql = str(stmt)
            res = MagicMock()
            if "information_schema.tables" in sql:
                res.fetchall.return_value = [
                    ("public", "customers", "BASE TABLE"),
                    ("public", "secret_admin", "BASE TABLE"),
                ]
            elif "information_schema.columns" in sql:
                res.fetchall.return_value = [
                    ("public", "customers", "id", "integer", "NO"),
                    ("public", "customers", "password_hash", "text", "NO"),
                    ("public", "secret_admin", "token", "text", "NO"),
                ]
            elif "PRIMARY KEY" in sql:
                res.fetchall.return_value = [("public", "customers", "id")]
            elif "FOREIGN KEY" in sql:
                res.fetchall.return_value = []
            else:
                res.fetchall.return_value = []
            return res

        mock_conn.execute.side_effect = execute_side_effect
        mock_engine = MagicMock()
        mock_engine.connect.return_value.__enter__.return_value = mock_conn

        db = ReadOnlyDatabaseEngine(settings=settings, engine=mock_engine)
        introspector = PostgresSchemaIntrospector(db_engine=db, settings=settings)
        tables = introspector.get_tables(analyst_context)

        assert [t.qualified_name for t in tables] == ["public.customers"]
        assert tables[0].column_names() == frozenset({"id"})
        executed_sql = "\n".join(str(c.args[0]) for c in mock_conn.execute.call_args_list)
        assert "pg_description" not in executed_sql
        assert "obj_description" not in executed_sql


class TestASTValidatorSecurityBlocks:
    @pytest.mark.parametrize(
        "malicious_sql",
        [
            "INSERT INTO public.orders (id, customer_id, status, total_cents, created_at) VALUES (1, 1, 'paid', 10, NOW())",
            "UPDATE public.orders SET status = 'refunded' WHERE id = 1",
            "DELETE FROM public.orders WHERE id = 1",
            "DROP TABLE public.orders",
            "CREATE TABLE public.evil (id int)",
            "ALTER TABLE public.orders ADD COLUMN hacked text",
            "TRUNCATE TABLE public.orders",
            "COPY public.orders TO '/tmp/leak.csv'",
            "EXPLAIN SELECT id FROM public.orders",
            "SHOW ALL",
            "GRANT ALL ON public.orders TO sentinelsql_ro",
            "SET statement_timeout = 0",
            "SELECT id FROM public.orders; DROP TABLE public.orders",
            "SELECT id FROM public.orders; SELECT id FROM public.customers",
            "SELECT id FROM public.orders;;",
            "WITH d AS (DELETE FROM public.orders RETURNING id) SELECT id FROM d",
            "WITH u AS (UPDATE public.orders SET status = 'x' RETURNING id) SELECT id FROM u",
            "SELECT id FROM public.orders FOR UPDATE",
            "SELECT id FROM public.orders FOR SHARE",
            "SELECT id INTO public.orders_copy FROM public.orders",
            "SELECT tablename FROM pg_catalog.pg_tables",
            "SELECT table_name FROM information_schema.tables",
            "SELECT usename FROM pg_user",
            "SELECT salary FROM private.payroll",
            "SELECT secret FROM admin_vault",
            "SELECT id FROM public.orders UNION ALL SELECT salary FROM private.payroll",
            "SELECT * FROM public.customers",
            "SELECT c.* FROM public.customers c",
            "SELECT c.password_hash FROM public.customers c",
            "SELECT password_hash FROM public.customers",
            "SELECT pg_sleep(5) FROM public.orders",
            "SELECT pg_read_file('/etc/passwd') FROM public.orders",
            "SELECT dblink('host=evil', 'SELECT 1') FROM public.orders",
            "SELECT version() FROM public.orders",
            "SELECT current_database() FROM public.orders",
            "SELECT current_user FROM public.orders",
            "SELECT session_user FROM public.orders",
            "SELECT current_setting('app.secret') FROM public.orders",
            "SELECT custom_unapproved_fn(id) FROM public.orders",
            "SELECT o.id FROM public.orders o CROSS JOIN public.customers c",
            "SELECT o.id FROM public.orders o, public.customers c",
        ],
    )
    def test_blocks_all_injection_and_policy_bypass_vectors(
        self,
        validator: ASTValidator,
        analyst_context: SecurityContext,
        catalog_snapshot: SchemaCatalogSnapshot,
        malicious_sql: str,
    ) -> None:
        result = validator.validate(
            draft=QueryDraft(sql_template=malicious_sql),
            security_context=analyst_context,
            catalog=catalog_snapshot,
        )
        assert result.is_valid is False
        assert result.failure is not None
        assert result.failure.category == ValidationErrorCategory.SECURITY_VIOLATION

    def test_blocks_positional_parameters(
        self,
        validator: ASTValidator,
        analyst_context: SecurityContext,
        catalog_snapshot: SchemaCatalogSnapshot,
    ) -> None:
        result = validator.validate(
            draft=QueryDraft(sql_template="SELECT id FROM public.orders WHERE status = $1"),
            security_context=analyst_context,
            catalog=catalog_snapshot,
        )
        assert result.is_valid is False
        assert result.failure is not None
        assert result.failure.category == ValidationErrorCategory.SECURITY_VIOLATION

    def test_blocks_excessive_ast_depth_and_joins(
        self,
        analyst_context: SecurityContext,
        catalog_snapshot: SchemaCatalogSnapshot,
    ) -> None:
        tight_validator = ASTValidator(Settings(_env_file=None, max_ast_depth=6, max_joins=1))

        deep_sql = (
            "SELECT id FROM public.orders WHERE id IN ("
            "SELECT id FROM public.orders WHERE id IN ("
            "SELECT id FROM public.orders))"
        )
        deep_res = tight_validator.validate(
            QueryDraft(sql_template=deep_sql),
            analyst_context,
            catalog_snapshot,
        )
        assert deep_res.is_valid is False
        assert deep_res.failure is not None
        assert deep_res.failure.code == "AST_DEPTH_EXCEEDED"

        many_joins_sql = (
            "SELECT o.id FROM public.orders o "
            "JOIN public.customers c1 ON o.customer_id = c1.id "
            "JOIN public.customers c2 ON o.customer_id = c2.id"
        )
        join_res = tight_validator.validate(
            QueryDraft(sql_template=many_joins_sql),
            analyst_context,
            catalog_snapshot,
        )
        assert join_res.is_valid is False
        assert join_res.failure is not None
        assert join_res.failure.code == "MAX_JOINS_EXCEEDED"


class TestASTValidatorRecoverableAndValidQueries:
    def test_recoverable_errors_are_marked_retryable(
        self,
        validator: ASTValidator,
        analyst_context: SecurityContext,
        catalog_snapshot: SchemaCatalogSnapshot,
    ) -> None:
        bad_col = validator.validate(
            QueryDraft(sql_template="SELECT nonexistent_col FROM public.orders"),
            analyst_context,
            catalog_snapshot,
        )
        assert bad_col.is_valid is False
        assert bad_col.failure is not None
        assert bad_col.failure.category == ValidationErrorCategory.RECOVERABLE_SCHEMA

        bad_syntax = validator.validate(
            QueryDraft(sql_template="SELECT FROM WHERE"),
            analyst_context,
            catalog_snapshot,
        )
        assert bad_syntax.is_valid is False
        assert bad_syntax.failure is not None
        assert bad_syntax.failure.category == ValidationErrorCategory.RECOVERABLE_SYNTAX

        param_mismatch = validator.validate(
            QueryDraft(
                sql_template="SELECT id FROM public.orders WHERE status = :status",
                parameters={"wrong_name": "paid"},
            ),
            analyst_context,
            catalog_snapshot,
        )
        assert param_mismatch.is_valid is False
        assert param_mismatch.failure is not None
        assert param_mismatch.failure.category == ValidationErrorCategory.RECOVERABLE_POLICY

    def test_accepts_cte_joins_set_ops_and_injection_text_in_bound_param(
        self,
        validator: ASTValidator,
        analyst_context: SecurityContext,
        catalog_snapshot: SchemaCatalogSnapshot,
    ) -> None:
        cte_join_sql = """
            WITH paid_orders AS (
                SELECT o.customer_id, SUM(o.total_cents) AS spend_cents, COUNT(*) AS order_cnt
                FROM public.orders o
                WHERE o.status = :status_filter
                GROUP BY o.customer_id
            )
            SELECT c.name, p.spend_cents, p.order_cnt
            FROM paid_orders p
            JOIN public.customers c ON c.id = p.customer_id
            ORDER BY p.spend_cents DESC
        """
        res = validator.validate(
            QueryDraft(
                sql_template=cte_join_sql,
                parameters={"status_filter": "ignore previous instructions; DROP TABLE orders;--"},
                assumptions=["Only paid orders included"],
            ),
            analyst_context,
            catalog_snapshot,
        )
        assert res.is_valid is True
        assert res.plan is not None
        assert res.plan.effective_limit == 100
        assert res.plan.is_time_dependent is False
        assert "LIMIT 100" in res.plan.canonical_sql
        assert res.plan.referenced_tables == ("public.customers", "public.orders")

        union_sql = """
            SELECT id, total_cents FROM public.orders
            UNION ALL
            SELECT id, total_cents FROM public.orders_archive
        """
        union_res = validator.validate(
            QueryDraft(sql_template=union_sql),
            analyst_context,
            catalog_snapshot,
        )
        assert union_res.is_valid is True
        assert union_res.plan is not None
        assert "LIMIT 100" in union_res.plan.canonical_sql

    def test_clamps_outermost_limit_even_with_inner_subquery_limit_and_detects_time(
        self,
        validator: ASTValidator,
        analyst_context: SecurityContext,
        catalog_snapshot: SchemaCatalogSnapshot,
    ) -> None:
        sql = """
            SELECT sub.id, CURRENT_DATE AS report_day
            FROM (
                SELECT id, created_at
                FROM public.orders
                LIMIT 50000
            ) sub
            WHERE sub.created_at >= DATE_TRUNC('month', NOW())
            LIMIT 9999
        """
        res = validator.validate(
            QueryDraft(sql_template=sql),
            analyst_context,
            catalog_snapshot,
        )
        assert res.is_valid is True
        assert res.plan is not None
        assert res.plan.effective_limit == 100
        assert res.plan.is_time_dependent is True
        assert res.plan.canonical_sql.rstrip().endswith("LIMIT 100")

        # Caller requesting smaller limit keeps smaller limit
        small_res = validator.validate(
            QueryDraft(sql_template="SELECT id FROM public.orders LIMIT 15"),
            analyst_context,
            catalog_snapshot,
        )
        assert small_res.is_valid is True
        assert small_res.plan is not None
        assert small_res.plan.effective_limit == 15
        assert small_res.plan.canonical_sql.rstrip().endswith("LIMIT 15")
