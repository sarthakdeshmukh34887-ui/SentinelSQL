"""Interactive CLI entry point for SentinelSQL (development & testing)."""

from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from sentinelsql.audit import AuditLogger
from sentinelsql.cache import TwoTierCacheManager
from sentinelsql.catalog import PostgresSchemaIntrospector, SchemaCatalog
from sentinelsql.config import Settings, get_settings
from sentinelsql.db import IsolatedQueryExecutor, ReadOnlyDatabaseEngine
from sentinelsql.guard import ResultGuard
from sentinelsql.llm import create_llm_provider
from sentinelsql.models import OutputFormat, QueryRequest, SecurityContext
from sentinelsql.orchestrator import AgentOrchestrator
from sentinelsql.screening import InputScreener
from sentinelsql.validator import ASTValidator
from sentinelsql.verifier import ResultVerifier

app = typer.Typer(
    name="sentinelsql",
    help="SentinelSQL CLI — secure natural-language-to-PostgreSQL agent.",
    no_args_is_help=True,
)
console = Console()


def _build_dev_security_context(
    settings: Settings,
    allowed_tables: list[str],
    tenant_id: str,
    user_id: str,
    can_view_sql: bool,
    row_ceiling: int | None,
) -> SecurityContext:
    return SecurityContext(
        tenant_id=tenant_id,
        user_id=user_id,
        roles=("cli_developer",),
        allowed_schemas=settings.allowed_schemas,
        allowed_tables=tuple(allowed_tables),
        row_ceiling=row_ceiling or settings.max_rows,
        can_view_sql=can_view_sql,
    )


def _build_orchestrator(settings: Settings) -> tuple[AgentOrchestrator, ReadOnlyDatabaseEngine]:
    db_engine = ReadOnlyDatabaseEngine(settings)
    orchestrator = AgentOrchestrator(
        settings=settings,
        screener=InputScreener(settings),
        catalog=SchemaCatalog(PostgresSchemaIntrospector(db_engine, settings)),
        llm_provider=create_llm_provider(settings),
        validator=ASTValidator(settings),
        executor=IsolatedQueryExecutor(db_engine, settings),
        verifier=ResultVerifier(),
        guard=ResultGuard(settings),
        audit_logger=AuditLogger(),
        cache_manager=TwoTierCacheManager(settings),
    )
    return orchestrator, db_engine


def _render_response(response) -> None:
    if response.status == "clarification_needed":
        console.print(Panel(response.clarification_question or "", title="Clarification Needed", border_style="yellow"))
    elif response.status in {"rejected", "error"}:
        console.print(Panel(response.error_message or "Request rejected.", title=response.status.upper(), border_style="red"))
    else:
        if response.output_format in {"csv", "html"} and response.rendered_export is not None:
            console.print(response.rendered_export)
        elif response.rows:
            table = Table(title=f"Results ({response.row_count} rows)")
            for col in response.columns:
                table.add_column(col)
            for row in response.rows:
                table.add_row(*["" if row.get(c) is None else str(row.get(c)) for c in response.columns])
            console.print(table)
        else:
            console.print("[dim]0 rows returned.[/dim]")

    if response.assumptions:
        console.print("[bold]Assumptions:[/bold] " + "; ".join(response.assumptions))
    if response.warnings:
        for w in response.warnings:
            console.print(f"[yellow]Warning [{w.code}]:[/yellow] {w.message}")
    if response.sql:
        console.print(Panel(response.sql, title="Validated SQL", border_style="cyan"))
    console.print(
        f"[dim]request_id={response.request_id} plan_cache={response.plan_cache_hit} "
        f"result_cache={response.result_cache_hit} repairs={response.repair_attempts} "
        f"latency_ms={response.total_latency_ms}[/dim]"
    )


@app.command("check-db")
def check_db(tenant_id: str | None = typer.Option(None, help="Tenant ID if RLS is enabled.")) -> None:
    """Verify read-only PostgreSQL connectivity and confirm writes are rejected."""
    settings = get_settings()
    if not settings.has_live_db_config():
        console.print(
            "[red]Live PostgreSQL is not configured yet.[/red] Run db/setup_readonly_role.sql in pgAdmin "
            "and populate `.env` from `.env.example`."
        )
        raise typer.Exit(code=1)

    db = ReadOnlyDatabaseEngine(settings)
    try:
        effective_tenant = tenant_id or ("tenant_probe" if settings.multi_tenant_rls else None)
        status = db.check_connectivity(tenant_id=effective_tenant)
        probe = db.verify_write_rejected(tenant_id=effective_tenant)
        console.print(
            Panel(
                f"Connected as: {status.current_user}\n"
                f"Database: {status.current_database}\n"
                f"transaction_read_only: {status.transaction_read_only}\n"
                f"Write probe rejected: {probe.write_rejected} ({probe.error_type})",
                title="PostgreSQL Read-Only Verification",
                border_style="green",
            )
        )
    finally:
        db.dispose()


@app.command("ask")
def ask(
    question: Annotated[str, typer.Argument(help="Plain-English question.")],
    table: Annotated[
        list[str],
        typer.Option("--table", "-t", help="Permitted schema.table allowlist entry."),
    ],
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", "-f", help="json | csv | html"),
    ] = "json",
    tenant_id: Annotated[
        str,
        typer.Option(help="Server-side tenant ID for CLI session."),
    ] = "default_tenant",
    user_id: Annotated[
        str,
        typer.Option(help="Server-side user ID for CLI session."),
    ] = "cli_user",
    view_sql: Annotated[
        bool,
        typer.Option("--view-sql/--no-view-sql", help="Display validated SQL."),
    ] = True,
    row_ceiling: Annotated[
        int | None,
        typer.Option(help="Optional row cap <= SENTINELSQL_MAX_ROWS."),
    ] = None,
) -> None:
    """Run a single natural-language question through SentinelSQL."""
    settings = get_settings()
    orchestrator, db = _build_orchestrator(settings)
    ctx = _build_dev_security_context(settings, table, tenant_id, user_id, view_sql, row_ceiling)
    try:
        resp = orchestrator.handle(QueryRequest(question=question, output_format=output_format), ctx)
        _render_response(resp)
    finally:
        db.dispose()


@app.command("repl")
def repl(
    table: Annotated[
        list[str],
        typer.Option("--table", "-t", help="Permitted schema.table allowlist entry."),
    ],
    tenant_id: Annotated[
        str,
        typer.Option(help="Server-side tenant ID for CLI session."),
    ] = "default_tenant",
    user_id: Annotated[
        str,
        typer.Option(help="Server-side user ID for CLI session."),
    ] = "cli_user",
    view_sql: Annotated[
        bool,
        typer.Option("--view-sql/--no-view-sql", help="Display validated SQL."),
    ] = True,
) -> None:
    """Interactive development/testing CLI REPL."""
    settings = get_settings()
    orchestrator, db = _build_orchestrator(settings)
    ctx = _build_dev_security_context(settings, table, tenant_id, user_id, view_sql, None)
    console.print("[bold green]SentinelSQL CLI REPL[/bold green] (type 'exit' or 'quit' to stop)")
    try:
        while True:
            question = typer.prompt("sentinelsql>")
            if question.strip().lower() in {"exit", "quit"}:
                break
            resp = orchestrator.handle(QueryRequest(question=question), ctx)
            _render_response(resp)
    finally:
        db.dispose()


@app.command("serve")
def serve(
    host: Annotated[str | None, typer.Option(help="Bind host (defaults to SENTINELSQL_API_HOST).")] = None,
    port: Annotated[int | None, typer.Option(help="Bind port (defaults to SENTINELSQL_API_PORT).")] = None,
) -> None:
    """Start the FastAPI REST gateway and browser Web Console."""
    import uvicorn

    from sentinelsql.api import create_app

    settings = get_settings()
    bind_host = host or settings.api_host
    bind_port = port or settings.api_port
    console.print(f"[green]Starting SentinelSQL FastAPI gateway on http://{bind_host}:{bind_port}/[/green]")
    uvicorn.run(create_app(settings=settings), host=bind_host, port=bind_port)


def main() -> None:
    """CLI entrypoint."""
    app()
