"""FastAPI REST gateway entry point for production clients."""

from sentinelsql.api.gateway import (
    AuthRegistry,
    SlidingWindowRateLimiter,
    create_app,
)

__all__ = [
    "AuthRegistry",
    "SlidingWindowRateLimiter",
    "create_app",
]
