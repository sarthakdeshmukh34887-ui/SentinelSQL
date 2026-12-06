-- ============================================================================
-- SentinelSQL: Manual PostgreSQL Least-Privilege Read-Only Role Setup
-- ============================================================================
-- Run this script in pgAdmin Query Tool as a database administrator (e.g.
-- `postgres`), connected to your TARGET database.
--
-- BEFORE RUNNING:
--   1. Replace `your_database_name` with your actual database name.
--   2. Replace `CHANGE_ME_STRONG_READONLY_PASSWORD` with a strong password
--      and place that same password into your local `.env` file.
--   3. Review Section 4 and explicitly grant SELECT only on approved tables
--      or curated views (never grant access to sensitive/credential tables).
-- ============================================================================

-- ----------------------------------------------------------------------------
-- 1. Create dedicated least-privilege read-only role
-- ----------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'sentinelsql_ro') THEN
        CREATE ROLE sentinelsql_ro WITH
            LOGIN
            PASSWORD 'postgres'
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOREPLICATION
            NOBYPASSRLS
            CONNECTION LIMIT 15;
    END IF;
END
$$;

-- ----------------------------------------------------------------------------
-- 2. Enforce read-only transactions & timeouts at the PostgreSQL role level
--    (Defense-in-depth alongside SentinelSQL connection/transaction settings)
-- ----------------------------------------------------------------------------
ALTER ROLE sentinelsql_ro SET default_transaction_read_only = on;
ALTER ROLE sentinelsql_ro SET statement_timeout = '5000ms';
ALTER ROLE sentinelsql_ro SET lock_timeout = '1000ms';
ALTER ROLE sentinelsql_ro SET idle_in_transaction_session_timeout = '5000ms';
ALTER ROLE sentinelsql_ro SET search_path = public;

-- ----------------------------------------------------------------------------
-- 3. Minimal database and schema privileges (NO public schema write access)
-- ----------------------------------------------------------------------------
-- Replace `your_database_name` with your actual database name:
-- REVOKE ALL ON DATABASE your_database_name FROM PUBLIC;
-- GRANT CONNECT ON DATABASE your_database_name TO sentinelsql_ro;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA public FROM sentinelsql_ro;
GRANT USAGE ON SCHEMA public TO sentinelsql_ro;

-- Ensure future tables created by admins are NOT automatically readable
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    REVOKE ALL ON TABLES FROM sentinelsql_ro;

-- ----------------------------------------------------------------------------
-- 4. Grant SELECT ONLY on approved tables or curated views
--    Prefer curated views that omit PII, secrets, or internal columns!
-- ----------------------------------------------------------------------------
-- EXAMPLE A: Grant SELECT on a curated view that excludes sensitive columns
-- CREATE OR REPLACE VIEW public.v_customers_safe AS
--     SELECT id, company_name, plan_tier, country, created_at
--     FROM public.customers;
-- GRANT SELECT ON public.v_customers_safe TO sentinelsql_ro;

-- EXAMPLE B: Grant SELECT on specific approved analytical tables
-- GRANT SELECT ON public.orders, public.order_items, public.products TO sentinelsql_ro;

-- IMPORTANT: Explicitly ensure NO dangerous server-side roles are held
-- (pg_read_server_files, pg_write_server_files, pg_execute_server_program)
-- are NOT granted by default and must never be granted to sentinelsql_ro.

-- ----------------------------------------------------------------------------
-- 5. OPTIONAL: Multi-Tenant Row-Level Security (RLS) Template
--    Enable if multiple tenants share tables. SentinelSQL sets the
--    transaction-local variable via:
--      SELECT set_config('app.current_tenant_id', :tenant_id, true);
--    derived strictly from the server-side SecurityContext.
-- ----------------------------------------------------------------------------
-- ALTER TABLE public.orders ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE public.orders FORCE ROW LEVEL SECURITY;
--
-- DROP POLICY IF EXISTS orders_tenant_isolation ON public.orders;
-- CREATE POLICY orders_tenant_isolation ON public.orders
--     FOR SELECT
--     TO sentinelsql_ro
--     USING (
--         NULLIF(current_setting('app.current_tenant_id', true), '') IS NOT NULL
--         AND tenant_id::text = current_setting('app.current_tenant_id', true)
--     );

-- ----------------------------------------------------------------------------
-- 6. Networking & SSL Guidance (postgresql.conf & pg_hba.conf)
-- ----------------------------------------------------------------------------
-- Local Windows PostgreSQL:
--   - Keep listen_addresses = 'localhost' in postgresql.conf.
--   - Connect with SENTINELSQL_DB_HOST=localhost and SSLMODE=prefer (or disable).
-- Docker container -> Host PostgreSQL (or compose network):
--   - Bind only to Docker bridge / internal compose network (never 0.0.0.0 public).
--   - Use host.docker.internal or the compose service name as DB_HOST.
-- Remote PostgreSQL:
--   - Require TLS: ssl = on in postgresql.conf, `hostssl` entries in pg_hba.conf.
--   - Set SENTINELSQL_DB_SSLMODE=require (or verify-full with DB_SSLROOTCERT).
--   - Restrict pg_hba.conf CIDR strictly to the SentinelSQL application host IP.
-- ============================================================================
