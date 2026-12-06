"""Production FastAPI REST gateway and browser-based client console."""

import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from fastapi.responses import HTMLResponse

from sentinelsql.audit import AuditLogger
from sentinelsql.cache import TwoTierCacheManager
from sentinelsql.catalog import PostgresSchemaIntrospector, SchemaCatalog
from sentinelsql.config import Settings, get_settings
from sentinelsql.db import IsolatedQueryExecutor, ReadOnlyDatabaseEngine
from sentinelsql.guard import ResultGuard
from sentinelsql.llm import create_llm_provider
from sentinelsql.models import GuardedResponse, QueryRequest, SecurityContext
from sentinelsql.orchestrator import AgentOrchestrator
from sentinelsql.screening import InputScreener
from sentinelsql.validator import ASTValidator
from sentinelsql.verifier import ResultVerifier

_WEB_CONSOLE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SentinelSQL Console</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --err: #ef4444; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }
    .container { max-width: 1000px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 1.6rem; }
    .subtitle { color: var(--muted); margin-bottom: 20px; font-size: 0.92rem; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; }
    input, textarea { width: 100%; background: #0b1220; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 0.95rem; }
    textarea { min-height: 82px; resize: vertical; }
    .row { display: flex; gap: 10px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
    button { background: var(--accent); color: #082f49; border: 0; border-radius: 8px; padding: 10px 16px; font-weight: 600; cursor: pointer; }
    button.secondary { background: #334155; color: var(--text); }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .badges { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
    .badge { font-size: 0.78rem; padding: 4px 8px; border-radius: 999px; background: #0b1220; border: 1px solid var(--border); color: var(--muted); }
    .badge.ok { color: var(--ok); border-color: #166534; }
    .badge.warn { color: var(--warn); border-color: #92400e; }
    .badge.err { color: var(--err); border-color: #991b1b; }
    table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.9rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--accent); font-weight: 600; }
    pre { background: #0b1220; border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow-x: auto; font-size: 0.85rem; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <h1>SentinelSQL</h1>
    <div class="subtitle">Read-only, AST-validated natural-language-to-PostgreSQL gateway (FastAPI REST API).</div>

    <div class="card">
      <label for="apiKey">API Key (<code>X-API-Key</code>)</label>
      <input id="apiKey" type="password" placeholder="Enter your SentinelSQL API key (e.g. dev-analyst-key)" value="dev-analyst-key" />
      <label for="question" style="margin-top: 12px;">Ask a question about your data</label>
      <textarea id="question" placeholder="e.g., How many paid orders were placed?"></textarea>
      <div class="row">
        <button id="runBtn" onclick="runQuery()">Run Query</button>
        <button class="secondary" onclick="downloadCsv()">Export Safe CSV</button>
      </div>
    </div>

    <div id="output" class="card hidden">
      <div id="badges" class="badges"></div>
      <div id="message"></div>
      <div id="assumptions"></div>
      <div id="warnings"></div>
      <div id="tableWrap"></div>
      <div id="sqlWrap" class="hidden">
        <label style="margin-top: 12px;">Validated Canonical SQL</label>
        <pre id="sqlBox"></pre>
      </div>
    </div>
  </div>

  <script>
    function clearEl(el) { while (el.firstChild) el.removeChild(el.firstChild); }
    function addBadge(parent, text, cls) {
      const s = document.createElement("span");
      s.className = "badge" + (cls ? " " + cls : "");
      s.textContent = text;
      parent.appendChild(s);
    }

    async function runQuery() {
      const apiKey = document.getElementById("apiKey").value.trim();
      const question = document.getElementById("question").value.trim();
      if (!question) return;

      const btn = document.getElementById("runBtn");
      btn.disabled = true;
      try {
        const res = await fetch("/v1/query", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-API-Key": apiKey },
          body: JSON.stringify({ question, output_format: "json" })
        });
        const data = await res.json();
        renderResponse(res.status, data);
      } finally {
        btn.disabled = false;
      }
    }

    async function downloadCsv() {
      const apiKey = document.getElementById("apiKey").value.trim();
      const question = document.getElementById("question").value.trim();
      if (!question) return;
      const res = await fetch("/v1/query/export.csv", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-API-Key": apiKey },
        body: JSON.stringify({ question, output_format: "csv" })
      });
      if (!res.ok) {
        const err = await res.json();
        renderResponse(res.status, err);
        return;
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "sentinelsql_export.csv";
      a.click();
      URL.revokeObjectURL(url);
    }

    function renderResponse(httpStatus, data) {
      const out = document.getElementById("output");
      const badges = document.getElementById("badges");
      const msg = document.getElementById("message");
      const assumptions = document.getElementById("assumptions");
      const warnings = document.getElementById("warnings");
      const tableWrap = document.getElementById("tableWrap");
      const sqlWrap = document.getElementById("sqlWrap");
      const sqlBox = document.getElementById("sqlBox");

      out.classList.remove("hidden");
      [badges, msg, assumptions, warnings, tableWrap].forEach(clearEl);
      sqlWrap.classList.add("hidden");

      if (httpStatus >= 400) {
        addBadge(badges, "HTTP " + httpStatus, "err");
        msg.textContent = data.detail || "Request failed.";
        return;
      }

      const statusCls = data.status === "success" ? "ok" : (data.status === "clarification_needed" ? "warn" : "err");
      addBadge(badges, "status: " + data.status, statusCls);
      addBadge(badges, "rows: " + data.row_count);
      addBadge(badges, "plan_cache: " + data.plan_cache_hit);
      addBadge(badges, "result_cache: " + data.result_cache_hit);
      addBadge(badges, "repairs: " + data.repair_attempts);
      addBadge(badges, "latency: " + data.total_latency_ms + " ms");

      if (data.clarification_question) {
        const p = document.createElement("p");
        p.textContent = "Clarification needed: " + data.clarification_question;
        msg.appendChild(p);
      } else if (data.error_message) {
        const p = document.createElement("p");
        p.textContent = data.error_message;
        msg.appendChild(p);
      }

      if (data.assumptions && data.assumptions.length) {
        const p = document.createElement("p");
        p.textContent = "Assumptions: " + data.assumptions.join("; ");
        assumptions.appendChild(p);
      }

      if (data.warnings && data.warnings.length) {
        data.warnings.forEach(w => {
          const p = document.createElement("p");
          p.style.color = "#f59e0b";
          p.textContent = "[" + w.code + "] " + w.message;
          warnings.appendChild(p);
        });
      }

      if (data.rows && data.rows.length && data.columns && data.columns.length) {
        const tbl = document.createElement("table");
        const thead = document.createElement("thead");
        const trH = document.createElement("tr");
        data.columns.forEach(col => {
          const th = document.createElement("th");
          th.textContent = col;
          trH.appendChild(th);
        });
        thead.appendChild(trH);
        tbl.appendChild(thead);

        const tbody = document.createElement("tbody");
        data.rows.forEach(row => {
          const tr = document.createElement("tr");
          data.columns.forEach(col => {
            const td = document.createElement("td");
            const v = row[col];
            td.textContent = v === null || v === undefined ? "" : String(v);
            tr.appendChild(td);
          });
          tbody.appendChild(tr);
        });
        tbl.appendChild(tbody);
        tableWrap.appendChild(tbl);
      }

      if (data.sql) {
        sqlWrap.classList.remove("hidden");
        sqlBox.textContent = data.sql;
      }
    }
  </script>
</body>
</html>
"""


class SlidingWindowRateLimiter:
    """Thread-safe per-caller sliding-window rate limiter."""

    def __init__(self, limit_per_minute: int) -> None:
        self._limit = limit_per_minute
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check_and_record(self, caller_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._hits[caller_key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self._limit:
                return False
            q.append(now)
            return True


class AuthRegistry:
    """Server-side API key -> immutable SecurityContext mapping."""

    def __init__(self, key_map: dict[str, SecurityContext]) -> None:
        self._keys = dict(key_map)

    def resolve(self, api_key: str | None) -> SecurityContext:
        if not api_key or api_key not in self._keys:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
            )
        return self._keys[api_key]


def create_app(
    *,
    settings: Settings | None = None,
    orchestrator: AgentOrchestrator | None = None,
    auth_registry: AuthRegistry | None = None,
) -> FastAPI:
    """Build the FastAPI gateway with strict server-side auth and rate limiting."""
    cfg = settings or get_settings()
    rate_limiter = SlidingWindowRateLimiter(cfg.api_rate_limit_per_minute)
    registry = auth_registry or AuthRegistry(
        {
            "dev-analyst-key": SecurityContext(
                tenant_id="default_tenant",
                user_id="dev_analyst",
                roles=("analyst",),
                allowed_schemas=cfg.allowed_schemas,
                allowed_tables=cfg.dev_allowed_tables,
                row_ceiling=cfg.max_rows,
                can_view_sql=True,
            )
        }
    )

    owned_db: ReadOnlyDatabaseEngine | None = None
    if orchestrator is None:
        owned_db = ReadOnlyDatabaseEngine(cfg)
        orch = AgentOrchestrator(
            settings=cfg,
            screener=InputScreener(cfg),
            catalog=SchemaCatalog(PostgresSchemaIntrospector(owned_db, cfg)),
            llm_provider=create_llm_provider(cfg),
            validator=ASTValidator(cfg),
            executor=IsolatedQueryExecutor(owned_db, cfg),
            verifier=ResultVerifier(),
            guard=ResultGuard(cfg),
            audit_logger=AuditLogger(),
            cache_manager=TwoTierCacheManager(cfg),
        )
    else:
        orch = orchestrator

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if owned_db is not None:
                owned_db.dispose()

    api = FastAPI(
        title="SentinelSQL Gateway",
        version="0.1.0",
        description="Secure natural-language-to-PostgreSQL REST API (no direct client DB/SQL access).",
        lifespan=lifespan,
    )

    def _authenticate_and_limit(
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> SecurityContext:
        ctx = registry.resolve(x_api_key)
        caller_key = f"{ctx.tenant_id}:{ctx.user_id}"
        if not rate_limiter.check_and_record(caller_key):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please wait before retrying.",
            )
        return ctx

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    def web_console() -> HTMLResponse:
        """Serve self-contained browser console communicating solely via FastAPI REST endpoints."""
        return HTMLResponse(content=_WEB_CONSOLE_HTML)

    @api.get("/health")
    def health() -> dict[str, object]:
        """Non-sensitive service health status."""
        return {
            "status": "ok",
            "env": cfg.env,
            "database_id": cfg.database_id,
            "cache_backend": cfg.cache_backend,
            "llm_provider": cfg.llm_provider,
        }

    @api.post("/v1/query", response_model=GuardedResponse)
    def query(
        body: QueryRequest,
        security_context: Annotated[SecurityContext, Depends(_authenticate_and_limit)],
    ) -> GuardedResponse:
        """Execute a natural-language question through the trusted orchestrator."""
        return orch.handle(body, security_context, request_id=str(uuid.uuid4()))

    @api.post("/v1/query/export.csv")
    def export_csv(
        body: QueryRequest,
        security_context: Annotated[SecurityContext, Depends(_authenticate_and_limit)],
    ) -> Response:
        """Execute query and return formula-neutralized CSV attachment."""
        csv_req = body.model_copy(update={"output_format": "csv"})
        resp = orch.handle(csv_req, security_context, request_id=str(uuid.uuid4()))
        if resp.status != "success":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=resp.error_message or resp.clarification_question or "Export unavailable.",
            )
        return Response(
            content=resp.rendered_export or "",
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="sentinelsql_export.csv"'},
        )

    return api
