"""Phase 1 tests: configuration hygiene, engine isolation, and PostgreSQL connectivity."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr
from sqlalchemy.exc import ProgrammingError

from sentinelsql.config import Settings
from sentinelsql.db.engine import (
    ReadOnlyDatabaseEngine,
    build_connect_args,
)


class TestConfigurationSecurity:
    """Verify secrets never leak via repr, summary, or placeholder detection."""

    def test_secrets_are_redacted_in_repr_and_summary(self) -> None:
        settings = Settings(
            db_name="analytics_db",
            db_user="sentinelsql_ro",
            db_password=SecretStr("super-secret-pg-pass"),
            cache_hmac_secret=SecretStr("super-secret-hmac-key"),
            llm_api_key=SecretStr("sk-super-secret-llm-key"),
        )

        rendered_repr = repr(settings)
        summary = settings.redacted_summary()
        rendered_summary = str(summary)

        assert "super-secret-pg-pass" not in rendered_repr
        assert "super-secret-hmac-key" not in rendered_repr
        assert "sk-super-secret-llm-key" not in rendered_repr
        assert "super-secret-pg-pass" not in rendered_summary
        assert "super-secret-hmac-key" not in rendered_summary
        assert "sk-super-secret-llm-key" not in rendered_summary
        assert summary["db_user"] == "sentinelsql_ro"
        assert summary["db_name"] == "analytics_db"

    def test_placeholder_detection_and_allowed_schemas_parsing(self) -> None:
        default_settings = Settings(_env_file=None)
        assert default_settings.has_live_db_config() is False

        configured = Settings(
            _env_file=None,
            db_name="prod_readonly",
            db_password=SecretStr("real-password-123"),
            allowed_schemas="public, reporting ",
        )
        assert configured.has_live_db_config() is True
        assert configured.allowed_schemas == ("public", "reporting")

    def test_sqlalchemy_url_uses_psycopg3_and_configured_fields(self) -> None:
        settings = Settings(
            _env_file=None,
            db_host="db.internal",
            db_port=5433,
            db_name="warehouse",
            db_user="sentinelsql_ro",
            db_password=SecretStr("pw!@#"),
        )
        url = settings.build_sqlalchemy_url()
        assert url.drivername == "postgresql+psycopg"
        assert url.host == "db.internal"
        assert url.port == 5433
        assert url.database == "warehouse"
        assert url.username == "sentinelsql_ro"
        assert url.password == "pw!@#"


class TestReadOnlyEngineIsolation:
    """Verify connection arguments, transaction wrappers, and write rejection."""

    def test_connect_args_enforce_readonly_and_timeouts(self) -> None:
        settings = Settings(
            _env_file=None,
            db_sslmode="require",
            db_connect_timeout_seconds=7,
            db_statement_timeout_ms=4500,
            db_lock_timeout_ms=900,
            db_idle_in_tx_timeout_ms=3000,
        )
        args = build_connect_args(settings)

        assert args["sslmode"] == "require"
        assert args["connect_timeout"] == 7
        assert args["application_name"] == "sentinelsql_ro"
        assert "default_transaction_read_only=on" in args["options"]
        assert "statement_timeout=4500" in args["options"]
        assert "lock_timeout=900" in args["options"]
        assert "idle_in_transaction_session_timeout=3000" in args["options"]

    def test_readonly_transaction_sets_read_only_tenant_and_rolls_back(self) -> None:
        settings = Settings(_env_file=None, multi_tenant_rls=True)

        mock_tx = MagicMock()
        mock_tx.is_active = True
        mock_conn = MagicMock()
        mock_conn.begin.return_value = mock_tx
        mock_engine = MagicMock()
        mock_engine.connect.return_value.__enter__.return_value = mock_conn

        db = ReadOnlyDatabaseEngine(settings=settings, engine=mock_engine)

        with (
            pytest.raises(ValueError, match="tenant_id is required"),
            db.readonly_transaction(tenant_id=None),
        ):
            pass

        with db.readonly_transaction(tenant_id="tenant_42") as conn:
            assert conn is mock_conn

        executed_sql = [str(call.args[0]) for call in mock_conn.execute.call_args_list]
        assert any("SET TRANSACTION READ ONLY" in sql for sql in executed_sql)
        assert any("set_config('app.current_tenant_id', :tenant_id, true)" in sql for sql in executed_sql)
        mock_tx.rollback.assert_called_once()
        mock_tx.commit.assert_not_called()

    def test_verify_write_rejected_handles_pg_readonly_error(self) -> None:
        settings = Settings(_env_file=None)
        mock_tx = MagicMock()
        mock_tx.is_active = True
        mock_conn = MagicMock()
        mock_conn.begin.return_value = mock_tx

        def execute_side_effect(stmt, *args, **kwargs):
            if "CREATE TABLE" in str(stmt):
                raise ProgrammingError("CREATE TABLE ...", {}, Exception("cannot execute CREATE TABLE in a read-only transaction"))
            return MagicMock()

        mock_conn.execute.side_effect = execute_side_effect
        mock_engine = MagicMock()
        mock_engine.connect.return_value.__enter__.return_value = mock_conn

        db = ReadOnlyDatabaseEngine(settings=settings, engine=mock_engine)
        probe = db.verify_write_rejected()

        assert probe.write_rejected is True
        assert probe.error_type == "ProgrammingError"
        mock_tx.rollback.assert_called_once()


class TestLivePostgreSQLConnectivity:
    """Live PostgreSQL integration check (runs automatically when `.env` is configured)."""

    def test_live_readonly_connection_and_write_rejection(self) -> None:
        settings = Settings()
        if not settings.has_live_db_config():
            pytest.skip(
                "Live PostgreSQL not configured yet: run db/setup_readonly_role.sql in pgAdmin "
                "and populate `.env` from `.env.example`."
            )

        db = ReadOnlyDatabaseEngine(settings=settings)
        try:
            tenant_id = "tenant_probe" if settings.multi_tenant_rls else None
            status = db.check_connectivity(tenant_id=tenant_id)
            assert status.connected is True
            assert status.current_user == settings.db_user
            assert status.current_user != "postgres"
            assert status.transaction_read_only == "on"

            probe = db.verify_write_rejected(tenant_id=tenant_id)
            assert probe.write_rejected is True
        finally:
            db.dispose()
