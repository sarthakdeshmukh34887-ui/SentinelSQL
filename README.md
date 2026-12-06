# SentinelSQL

A secure, self-verifying natural-language-to-SQL agent for PostgreSQL designed around strict trust boundaries.

## Architecture Principles

- **Zero Direct DB Access for the LLM:** The model only receives filtered schema metadata, approved metrics, and isolated user text. It returns structured parameterized query drafts.
- **Deterministic Enforcement:** Every query passes PostgreSQL-aware AST validation, allowlists, complexity caps, and outermost row-limit clamping before execution.
- **Least-Privilege PostgreSQL Role:** Connects via a dedicated read-only PostgreSQL user (`sentinelsql_ro`), never pgAdmin or superuser credentials.
- **Interfaces:** Exclusively **CLI** (development/testing) and **FastAPI REST API** (production). Future web or mobile frontends must communicate solely through the FastAPI gateway.

## Phase 1 Quickstart

1. Run `db/setup_readonly_role.sql` in **pgAdmin** as an administrator against your target database (after replacing placeholder names and password).
2. Copy `.env.example` to `.env` and populate your read-only role password, database name, and HMAC secret.
3. Run tests:
   ```bash
   uv run pytest
   ```
