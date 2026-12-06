"""Isolated, pooled read-only PostgreSQL engine and transaction boundary."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import SQLAlchemyError

from sentinelsql.config import Settings


@dataclass(frozen=True, slots=True)
class ConnectivityStatus:
    """Verified PostgreSQL session state returned by connectivity probes."""

    connected: bool
    current_user: str
    current_database: str
    transaction_read_only: str
    server_version: str


@dataclass(frozen=True, slots=True)
class WriteProbeResult:
    """Outcome of verifying PostgreSQL rejects writes under the read-only role."""

    write_rejected: bool
    error_type: str
    message: str


def build_connect_args(settings: Settings) -> dict[str, Any]:
    """Construct psycopg3 connection arguments enforcing timeouts, SSL, and read-only mode."""
    pg_options = (
        "-c default_transaction_read_only=on "
        f"-c statement_timeout={settings.db_statement_timeout_ms} "
        f"-c lock_timeout={settings.db_lock_timeout_ms} "
        f"-c idle_in_transaction_session_timeout={settings.db_idle_in_tx_timeout_ms}"
    )
    connect_args: dict[str, Any] = {
        "connect_timeout": settings.db_connect_timeout_seconds,
        "sslmode": settings.db_sslmode,
        "application_name": "sentinelsql_ro",
        "options": pg_options,
    }
    if settings.db_sslrootcert:
        connect_args["sslrootcert"] = settings.db_sslrootcert
    return connect_args


def create_readonly_engine(settings: Settings) -> Engine:
    """Create a pooled SQLAlchemy Engine configured exclusively for read-only execution."""
    return create_engine(
        settings.build_sqlalchemy_url(),
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout_seconds,
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args=build_connect_args(settings),
    )


class ReadOnlyDatabaseEngine:
    """Trusted restricted database boundary wrapping a pooled read-only PostgreSQL engine.

    Every query executes inside an explicit ``READ ONLY`` transaction that always rolls
    back on exit, with optional transaction-local tenant context for PostgreSQL RLS.
    """

    def __init__(self, settings: Settings, engine: Engine | None = None) -> None:
        self._settings = settings
        self._engine = engine or create_readonly_engine(settings)

    @property
    def engine(self) -> Engine:
        """Expose underlying SQLAlchemy Engine for metadata inspection or executor use."""
        return self._engine

    @contextmanager
    def readonly_transaction(self, tenant_id: str | None = None) -> Iterator[Connection]:
        """Open a pooled connection inside an explicit READ ONLY transaction.

        Args:
            tenant_id: Server-side authenticated tenant ID for RLS when multi-tenancy
                is enabled. Never sourced from client input or LLM output.
        """
        if self._settings.multi_tenant_rls and not (tenant_id and tenant_id.strip()):
            raise ValueError("tenant_id is required when multi_tenant_rls is enabled.")

        with self._engine.connect() as conn:
            tx = conn.begin()
            try:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                if tenant_id is not None:
                    normalized_tenant = tenant_id.strip()
                    if not normalized_tenant:
                        raise ValueError("tenant_id must be a non-empty string.")
                    conn.execute(
                        text("SELECT set_config('app.current_tenant_id', :tenant_id, true)"),
                        {"tenant_id": normalized_tenant},
                    )
                yield conn
            finally:
                # Always roll back on exit; a read-only executor must never commit state.
                if tx.is_active:
                    tx.rollback()

    def check_connectivity(self, tenant_id: str | None = None) -> ConnectivityStatus:
        """Verify PostgreSQL connectivity and read-only transaction enforcement."""
        with self.readonly_transaction(tenant_id=tenant_id) as conn:
            row = conn.execute(
                text(
                    "SELECT current_user, current_database(), "
                    "current_setting('transaction_read_only'), version()"
                )
            ).one()
        return ConnectivityStatus(
            connected=True,
            current_user=str(row[0]),
            current_database=str(row[1]),
            transaction_read_only=str(row[2]),
            server_version=str(row[3]),
        )

    def verify_write_rejected(self, tenant_id: str | None = None) -> WriteProbeResult:
        """Attempt a benign DDL write and assert PostgreSQL rejects it."""
        try:
            with self.readonly_transaction(tenant_id=tenant_id) as conn:
                conn.execute(text("CREATE TABLE _sentinelsql_write_probe (id integer)"))
        except SQLAlchemyError as exc:
            return WriteProbeResult(
                write_rejected=True,
                error_type=type(exc).__name__,
                message="PostgreSQL rejected write operation as expected.",
            )

        raise RuntimeError(
            "SECURITY VIOLATION: PostgreSQL permitted a write operation on the read-only engine."
        )

    def dispose(self) -> None:
        """Dispose all pooled connections cleanly."""
        self._engine.dispose()
