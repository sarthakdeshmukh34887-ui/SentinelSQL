"""Typed, environment-backed configuration for SentinelSQL."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy.engine import URL

_PLACEHOLDER_DB_NAMES = {"", "your_database_name"}
_PLACEHOLDER_PASSWORDS = {"", "CHANGE_ME_STRONG_READONLY_PASSWORD"}


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`.

    All credentials and cryptographic secrets use ``SecretStr`` so they are
    automatically masked in representations and never emitted in diagnostics.
    """

    model_config = SettingsConfigDict(
        env_prefix="SENTINELSQL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Environment & identity
    env: Literal["development", "staging", "production", "test"] = "development"
    database_id: str = Field(default="primary_pg", min_length=1)

    # PostgreSQL least-privilege read-only connection
    db_host: str = Field(default="localhost", min_length=1)
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = Field(default="your_database_name")
    db_user: str = Field(default="sentinelsql_ro", min_length=1)
    db_password: SecretStr = Field(default=SecretStr("CHANGE_ME_STRONG_READONLY_PASSWORD"))
    db_sslmode: Literal["disable", "allow", "prefer", "require", "verify-ca", "verify-full"] = (
        "prefer"
    )
    db_sslrootcert: str | None = Field(default=None)

    # Pool & execution timeouts
    db_pool_size: int = Field(default=5, ge=1, le=100)
    db_max_overflow: int = Field(default=5, ge=0, le=100)
    db_pool_timeout_seconds: int = Field(default=10, ge=1, le=120)
    db_connect_timeout_seconds: int = Field(default=5, ge=1, le=60)
    db_statement_timeout_ms: int = Field(default=5000, ge=100, le=60000)
    db_lock_timeout_ms: int = Field(default=1000, ge=50, le=30000)
    db_idle_in_tx_timeout_ms: int = Field(default=5000, ge=100, le=60000)

    # Query & payload caps
    max_rows: int = Field(default=500, ge=1, le=10000)
    max_ast_depth: int = Field(default=12, ge=1, le=50)
    max_joins: int = Field(default=6, ge=0, le=25)
    max_explain_cost: float = Field(default=100000.0, gt=0.0)
    max_payload_bytes: int = Field(default=524288, ge=1024, le=10485760)
    max_question_length: int = Field(default=1000, ge=10, le=10000)

    # Security, policy & multi-tenancy
    policy_version: str = Field(default="v1", min_length=1)
    masking_policy_version: str = Field(default="v1", min_length=1)
    freshness_token: str = Field(default="default", min_length=1)
    multi_tenant_rls: bool = False
    allowed_schemas: Annotated[tuple[str, ...], NoDecode] = ("public",)
    dev_allowed_tables: Annotated[tuple[str, ...], NoDecode] = ()

    # Two-tier secure cache
    cache_backend: Literal["memory", "redis"] = "memory"
    redis_url: SecretStr = Field(default=SecretStr("redis://localhost:6379/0"))
    cache_hmac_secret: SecretStr = Field(
        default=SecretStr("CHANGE_ME_GENERATE_64_HEX_CHARACTER_HMAC_SECRET")
    )
    plan_cache_ttl_seconds: int = Field(default=21600, ge=1)
    result_cache_ttl_seconds: int = Field(default=120, ge=1)

    # Swappable LLM provider (untrusted)
    llm_provider: Literal["mock", "openai", "anthropic", "gemini"] = "mock"
    llm_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    llm_api_key: SecretStr = Field(default=SecretStr("CHANGE_ME_LLM_API_KEY"))
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    prompt_version: str = Field(default="v1", min_length=1)

    # FastAPI gateway settings
    api_rate_limit_per_minute: int = Field(default=30, ge=1, le=10000)
    api_host: str = Field(default="127.0.0.1", min_length=1)
    api_port: int = Field(default=8000, ge=1, le=65535)

    @field_validator("db_sslrootcert", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("allowed_schemas", mode="before")
    @classmethod
    def _parse_allowed_schemas(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, str):
            parts = tuple(s.strip() for s in value.split(",") if s.strip())
            return parts or ("public",)
        if isinstance(value, (list, tuple)):
            parts = tuple(str(s).strip() for s in value if str(s).strip())
            return parts or ("public",)
        raise ValueError("allowed_schemas must be a comma-separated string or sequence")

    @field_validator("dev_allowed_tables", mode="before")
    @classmethod
    def _parse_dev_allowed_tables(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, str):
            return tuple(s.strip().lower() for s in value.split(",") if s.strip())
        if isinstance(value, (list, tuple)):
            return tuple(str(s).strip().lower() for s in value if str(s).strip())
        raise ValueError("dev_allowed_tables must be a comma-separated string or sequence")

    def build_sqlalchemy_url(self) -> URL:
        """Build a SQLAlchemy PostgreSQL URL without string-interpolating secrets."""
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.db_user,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )

    def has_live_db_config(self) -> bool:
        """Return True if non-placeholder PostgreSQL credentials appear configured."""
        return (
            self.db_name.strip() not in _PLACEHOLDER_DB_NAMES
            and self.db_password.get_secret_value().strip() not in _PLACEHOLDER_PASSWORDS
        )

    def redacted_summary(self) -> dict[str, Any]:
        """Return non-secret configuration telemetry safe for internal diagnostics."""
        return {
            "env": self.env,
            "database_id": self.database_id,
            "db_host": self.db_host,
            "db_port": self.db_port,
            "db_name": self.db_name,
            "db_user": self.db_user,
            "db_sslmode": self.db_sslmode,
            "db_pool_size": self.db_pool_size,
            "db_statement_timeout_ms": self.db_statement_timeout_ms,
            "max_rows": self.max_rows,
            "multi_tenant_rls": self.multi_tenant_rls,
            "allowed_schemas": list(self.allowed_schemas),
            "cache_backend": self.cache_backend,
            "policy_version": self.policy_version,
            "masking_policy_version": self.masking_policy_version,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
