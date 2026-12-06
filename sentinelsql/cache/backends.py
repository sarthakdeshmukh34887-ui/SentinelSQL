"""Swappable cache backends (in-memory TTL for MVP, Redis for scale)."""

from __future__ import annotations

import threading
import time
from typing import Protocol


class CacheBackend(Protocol):
    """Protocol for key-value TTL cache backends."""

    def get(self, key: str) -> str | None:
        """Retrieve cached serialized payload if present and unexpired."""
        ...

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        """Store serialized payload with a positive TTL in seconds."""
        ...

    def delete(self, key: str) -> None:
        """Remove an entry from the cache if present."""
        ...


class InMemoryTTLCacheBackend:
    """Thread-safe in-memory TTL cache backend with bounded capacity."""

    def __init__(self, max_entries: int = 10000) -> None:
        self._max_entries = max_entries
        self._lock = threading.RLock()
        self._store: dict[str, tuple[str, float]] = {}

    def get(self, key: str) -> str | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if now >= expires_at:
                del self._store[key]
                return None
            return value

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + ttl_seconds
        with self._lock:
            if len(self._store) >= self._max_entries and key not in self._store:
                self._evict_one_locked()
            self._store[key] = (value, expires_at)

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def _evict_one_locked(self) -> None:
        now = time.monotonic()
        expired_keys = [k for k, (_, exp) in self._store.items() if now >= exp]
        if expired_keys:
            for k in expired_keys:
                del self._store[k]
            return
        oldest_key = next(iter(self._store), None)
        if oldest_key is not None:
            del self._store[oldest_key]


class RedisCacheBackend:
    """Redis adapter for distributed two-tier caching."""

    def __init__(self, redis_url: str | None = None, client: object | None = None) -> None:
        if client is not None:
            self._client = client
        else:
            import redis

            if not redis_url:
                raise ValueError("redis_url is required when client is not provided.")
            self._client = redis.Redis.from_url(redis_url, decode_responses=True)

    def get(self, key: str) -> str | None:
        val = self._client.get(key)  # type: ignore[attr-defined]
        if isinstance(val, bytes):
            return val.decode("utf-8")
        return val  # type: ignore[return-value]

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        self._client.setex(key, ttl_seconds, value)  # type: ignore[attr-defined]

    def delete(self, key: str) -> None:
        self._client.delete(key)  # type: ignore[attr-defined]
