"""HMAC-keyed two-tier cache manager with single-flight concurrency locks."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from pydantic import ValidationError

from sentinelsql.cache.backends import (
    CacheBackend,
    InMemoryTTLCacheBackend,
    RedisCacheBackend,
)
from sentinelsql.config import Settings
from sentinelsql.models import (
    GuardedResponse,
    QueryDraft,
    SchemaCatalogSnapshot,
    SecurityContext,
    ValidatedPlan,
)


class SingleFlightLockManager:
    """Per-key mutual exclusion preventing duplicate concurrent LLM/DB work."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, tuple[threading.Lock, int]] = {}

    @contextmanager
    def acquire(self, key: str) -> Iterator[None]:
        with self._guard:
            lock, refcount = self._locks.get(key, (threading.Lock(), 0))
            self._locks[key] = (lock, refcount + 1)

        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._guard:
                cur_lock, cur_count = self._locks[key]
                if cur_count <= 1:
                    del self._locks[key]
                else:
                    self._locks[key] = (cur_lock, cur_count - 1)


class TwoTierCacheManager:
    """Manages isolated Tier-1 Plan Cache and Tier-2 Result Cache."""

    def __init__(
        self,
        settings: Settings,
        backend: CacheBackend | None = None,
    ) -> None:
        self._settings = settings
        self._backend: CacheBackend = backend or create_cache_backend(settings)
        self._hmac_key = settings.cache_hmac_secret.get_secret_value().encode("utf-8")
        self._single_flight = SingleFlightLockManager()

    def _hmac_digest(self, payload: dict[str, object]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hmac.new(self._hmac_key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()

    @contextmanager
    def single_flight(self, key: str) -> Iterator[None]:
        """Acquire a per-key single-flight lock."""
        with self._single_flight.acquire(key):
            yield

    def build_plan_key(
        self,
        security_context: SecurityContext,
        normalized_question: str,
        catalog: SchemaCatalogSnapshot,
        model_name: str,
    ) -> str:
        """Compute HMAC-keyed Tier-1 Plan Cache key scoped to tenant & permissions."""
        digest = self._hmac_digest(
            {
                "tier": "plan",
                "tenant_id": security_context.tenant_id,
                "auth_scope_hash": security_context.authorization_scope_hash(),
                "normalized_question": normalized_question,
                "database_id": self._settings.database_id,
                "schema_version_hash": catalog.schema_version_hash,
                "metric_version_hash": catalog.metric_version_hash,
                "dialect": "postgres",
                "model_version": model_name,
                "prompt_version": self._settings.prompt_version,
                "policy_version": self._settings.policy_version,
            }
        )
        return f"sentinelsql:plan:{digest}"

    def build_result_key(
        self,
        security_context: SecurityContext,
        plan: ValidatedPlan,
    ) -> str:
        """Compute HMAC-keyed Tier-2 Result Cache key scoped to tenant & masking policy."""
        sql_hash = hashlib.sha256(plan.canonical_sql.encode("utf-8")).hexdigest()
        params_canonical = json.dumps(plan.parameters, sort_keys=True, separators=(",", ":"))
        params_hash = hashlib.sha256(params_canonical.encode("utf-8")).hexdigest()

        digest = self._hmac_digest(
            {
                "tier": "result",
                "tenant_id": security_context.tenant_id,
                "auth_scope_hash": security_context.authorization_scope_hash(),
                "canonical_sql_hash": sql_hash,
                "bound_parameters_hash": params_hash,
                "freshness_token": self._settings.freshness_token,
                "masking_policy_version": self._settings.masking_policy_version,
            }
        )
        return f"sentinelsql:result:{digest}"

    def get_plan(self, key: str) -> QueryDraft | None:
        raw = self._backend.get(key)
        if raw is None:
            return None
        try:
            return QueryDraft.model_validate_json(raw)
        except ValidationError:
            self._backend.delete(key)
            return None

    def set_plan(self, key: str, validated_draft: QueryDraft) -> None:
        self._backend.set(
            key,
            validated_draft.model_dump_json(),
            ttl_seconds=self._settings.plan_cache_ttl_seconds,
        )

    def delete_plan(self, key: str) -> None:
        self._backend.delete(key)

    def get_result(self, key: str) -> GuardedResponse | None:
        raw = self._backend.get(key)
        if raw is None:
            return None
        try:
            return GuardedResponse.model_validate_json(raw)
        except ValidationError:
            self._backend.delete(key)
            return None

    def set_result(self, key: str, response: GuardedResponse) -> None:
        self._backend.set(
            key,
            response.model_dump_json(),
            ttl_seconds=self._settings.result_cache_ttl_seconds,
        )

    def delete_result(self, key: str) -> None:
        self._backend.delete(key)


def create_cache_backend(settings: Settings) -> CacheBackend:
    """Create configured cache backend (in-memory or Redis)."""
    if settings.cache_backend == "redis":
        return RedisCacheBackend(redis_url=settings.redis_url.get_secret_value())
    return InMemoryTTLCacheBackend()
