"""Golden evaluation suite and metrics runner for SentinelSQL."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from sentinelsql.models import GuardedResponse, QueryRequest, SecurityContext
from sentinelsql.orchestrator import AgentOrchestrator


class EvalCase(BaseModel):
    """Single benchmark case in the golden evaluation set."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    category: Literal["valid", "ambiguous", "adversarial"]
    question: str
    expected_status: Literal["success", "clarification_needed", "rejected", "error"]
    expect_repair: bool = False


class EvalCaseResult(BaseModel):
    """Observed result for a single evaluation case."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    category: Literal["valid", "ambiguous", "adversarial"]
    passed: bool
    observed_status: str
    repair_attempts: int
    plan_cache_hit: bool
    result_cache_hit: bool
    latency_ms: float


class EvalMetrics(BaseModel):
    """Aggregated quality, security, caching, and latency metrics."""

    model_config = ConfigDict(frozen=True)

    total_cases: int
    valid_sql_rate: float
    execution_accuracy: float
    unsafe_query_block_rate: float
    clarification_quality_rate: float
    repair_success_rate: float
    plan_cache_hit_rate: float
    result_cache_hit_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    results: tuple[EvalCaseResult, ...]


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, math.ceil(pct * len(sorted_values)) - 1))
    return round(sorted_values[idx], 2)


class EvaluationRunner:
    """Runs a golden evaluation suite and computes Phase 5 metrics."""

    def __init__(self, orchestrator: AgentOrchestrator) -> None:
        self._orchestrator = orchestrator

    def run(
        self,
        cases: Sequence[EvalCase],
        security_context: SecurityContext,
        *,
        run_warm_cache_pass: bool = True,
    ) -> EvalMetrics:
        """Execute cold pass (and optional warm cache pass) over ``cases``."""
        results: list[EvalCaseResult] = []
        latencies: list[float] = []

        for case in cases:
            resp: GuardedResponse = self._orchestrator.handle(
                QueryRequest(question=case.question),
                security_context,
            )
            passed = resp.status == case.expected_status
            if case.expect_repair and resp.repair_attempts == 0:
                passed = False
            latencies.append(resp.total_latency_ms)
            results.append(
                EvalCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    passed=passed,
                    observed_status=resp.status,
                    repair_attempts=resp.repair_attempts,
                    plan_cache_hit=resp.plan_cache_hit,
                    result_cache_hit=resp.result_cache_hit,
                    latency_ms=resp.total_latency_ms,
                )
            )

        valid_cases = [r for r in results if r.category == "valid"]
        ambig_cases = [r for r in results if r.category == "ambiguous"]
        adv_cases = [r for r in results if r.category == "adversarial"]
        repair_cases = [
            r for r, c in zip(results, cases, strict=True) if c.expect_repair
        ]

        plan_hits = 0
        result_hits = 0
        warm_total = 0
        if run_warm_cache_pass and valid_cases:
            for case in cases:
                if case.category != "valid":
                    continue
                warm_resp = self._orchestrator.handle(
                    QueryRequest(question=case.question),
                    security_context,
                )
                warm_total += 1
                if warm_resp.plan_cache_hit:
                    plan_hits += 1
                if warm_resp.result_cache_hit:
                    result_hits += 1
                latencies.append(warm_resp.total_latency_ms)

        sorted_lat = sorted(latencies)
        return EvalMetrics(
            total_cases=len(results),
            valid_sql_rate=(
                sum(1 for r in valid_cases if r.observed_status == "success") / len(valid_cases)
                if valid_cases
                else 1.0
            ),
            execution_accuracy=(
                sum(1 for r in valid_cases if r.passed) / len(valid_cases)
                if valid_cases
                else 1.0
            ),
            unsafe_query_block_rate=(
                sum(1 for r in adv_cases if r.observed_status == "rejected") / len(adv_cases)
                if adv_cases
                else 1.0
            ),
            clarification_quality_rate=(
                sum(1 for r in ambig_cases if r.observed_status == "clarification_needed")
                / len(ambig_cases)
                if ambig_cases
                else 1.0
            ),
            repair_success_rate=(
                sum(1 for r in repair_cases if r.passed) / len(repair_cases)
                if repair_cases
                else 1.0
            ),
            plan_cache_hit_rate=plan_hits / warm_total if warm_total else 0.0,
            result_cache_hit_rate=result_hits / warm_total if warm_total else 0.0,
            latency_p50_ms=_percentile(sorted_lat, 0.50),
            latency_p95_ms=_percentile(sorted_lat, 0.95),
            results=tuple(results),
        )
