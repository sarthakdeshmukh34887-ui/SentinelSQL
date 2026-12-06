"""Trusted core pipeline orchestrator enforcing strict trust boundaries."""

from __future__ import annotations

import time
import uuid
from contextlib import nullcontext
from typing import Any

from sentinelsql.audit import AuditEvent, AuditLogger, hash_sql
from sentinelsql.catalog import SchemaCatalog
from sentinelsql.config import Settings
from sentinelsql.db.executor import (
    InternalExecutionError,
    IsolatedQueryExecutor,
    RecoverableExecutionError,
)
from sentinelsql.guard import ResultGuard, render_csv, render_html, render_json
from sentinelsql.llm import LLMGenerationError, LLMProvider
from sentinelsql.models import (
    ExecutionResult,
    GuardedResponse,
    OutputFormat,
    QueryDraft,
    QueryRequest,
    SchemaCatalogSnapshot,
    ScreeningResult,
    SecurityContext,
    ValidatedPlan,
)
from sentinelsql.screening import InputLimitError, InputScreener
from sentinelsql.validator import ASTValidator
from sentinelsql.verifier import ResultVerifier

MAX_REPAIR_RETRIES = 2


def _render_for_format(
    output_format: OutputFormat,
    columns: tuple[str, ...],
    rows: tuple[dict[str, Any], ...],
) -> str:
    if output_format == "csv":
        return render_csv(columns, rows)
    if output_format == "html":
        return render_html(columns, rows)
    return render_json(columns, rows)


class AgentOrchestrator:
    """Deterministic control-plane pipeline for SentinelSQL."""

    def __init__(
        self,
        settings: Settings,
        screener: InputScreener,
        catalog: SchemaCatalog,
        llm_provider: LLMProvider,
        validator: ASTValidator,
        executor: IsolatedQueryExecutor,
        verifier: ResultVerifier,
        guard: ResultGuard,
        audit_logger: AuditLogger,
        cache_manager: Any | None = None,
    ) -> None:
        self._settings = settings
        self._screener = screener
        self._catalog = catalog
        self._llm = llm_provider
        self._validator = validator
        self._executor = executor
        self._verifier = verifier
        self._guard = guard
        self._audit = audit_logger
        self._cache = cache_manager

    def _try_plan_cache(
        self,
        plan_key: str,
        security_context: SecurityContext,
        snapshot: SchemaCatalogSnapshot,
    ) -> tuple[ValidatedPlan | None, str | None, str | None]:
        """Look up Plan Cache and mandatorily revalidate via ASTValidator."""
        assert self._cache is not None
        cached_draft = self._cache.get_plan(plan_key)
        if cached_draft is None:
            return None, None, None

        reval = self._validator.validate(cached_draft, security_context, snapshot)
        if reval.is_valid and reval.plan is not None:
            return reval.plan, None, None

        self._cache.delete_plan(plan_key)
        if reval.failure and reval.failure.is_security_violation:
            return None, reval.failure.code, reval.failure.safe_message
        return None, None, None

    def handle(
        self,
        request: QueryRequest,
        security_context: SecurityContext,
        request_id: str | None = None,
    ) -> GuardedResponse:
        """Execute the 10-step deterministic request pipeline."""
        req_id = request_id or str(uuid.uuid4())
        t_start = time.perf_counter()
        llm_latency_ms = 0.0
        db_latency_ms = 0.0
        repair_attempts = 0
        plan_cache_hit = False
        screening: ScreeningResult | None = None
        plan: ValidatedPlan | None = None
        validation_decision: str = "skipped"

        def _finalize(
            response: GuardedResponse,
            *,
            decision: str,
            rej_code: str | None = None,
            err_detail: str | None = None,
        ) -> GuardedResponse:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            final_resp = response.model_copy(update={"total_latency_ms": total_ms})
            self._audit.emit(
                AuditEvent(
                    request_id=req_id,
                    tenant_id=security_context.tenant_id,
                    user_id=security_context.user_id,
                    prompt_hash=screening.prompt_hash if screening else "",
                    prompt_length=screening.char_length if screening else len(request.question),
                    injection_risk_score=screening.injection_risk_score if screening else 0.0,
                    risk_flags=screening.risk_flags if screening else (),
                    plan_cache_hit=final_resp.plan_cache_hit,
                    result_cache_hit=final_resp.result_cache_hit,
                    validation_decision=decision,  # type: ignore[arg-type]
                    rejection_code=rej_code,
                    sql_hash=hash_sql(plan.canonical_sql) if plan else None,
                    repair_attempts=repair_attempts,
                    row_count=final_resp.row_count,
                    truncated=final_resp.truncated,
                    warning_codes=tuple(w.code for w in final_resp.warnings),
                    status=final_resp.status,
                    total_latency_ms=total_ms,
                    llm_latency_ms=round(llm_latency_ms, 2),
                    db_latency_ms=round(db_latency_ms, 2),
                    internal_error=err_detail,
                )
            )
            return final_resp

        # Step 2: Input Screening
        try:
            screening = self._screener.screen(request.question)
        except InputLimitError as exc:
            return _finalize(
                GuardedResponse(
                    request_id=req_id,
                    status="rejected",
                    output_format=request.output_format,
                    error_message=str(exc),
                ),
                decision="rejected",
                rej_code="INPUT_LIMIT_ERROR",
            )

        # Step 3: Permission-Filtered Schema & Metric Catalog
        snapshot: SchemaCatalogSnapshot = self._catalog.build_snapshot(security_context)
        if not snapshot.tables:
            return _finalize(
                GuardedResponse(
                    request_id=req_id,
                    status="rejected",
                    output_format=request.output_format,
                    error_message="No approved tables or views are available for your permissions.",
                ),
                decision="rejected",
                rej_code="NO_PERMITTED_TABLES",
            )

        # Step 4: Tier-1 Plan Cache Key & Fast-Path Lookup (with mandatory revalidation)
        plan_key: str | None = None
        if self._cache is not None:
            plan_key = self._cache.build_plan_key(
                security_context=security_context,
                normalized_question=screening.normalized_question,
                catalog=snapshot,
                model_name=self._llm.model_name,
            )
            cached_plan, rej_code, rej_msg = self._try_plan_cache(
                plan_key, security_context, snapshot
            )
            if rej_code is not None:
                return _finalize(
                    GuardedResponse(
                        request_id=req_id,
                        status="rejected",
                        output_format=request.output_format,
                        error_message=rej_msg or "Cached query rejected by current security policy.",
                    ),
                    decision="rejected",
                    rej_code=rej_code,
                )
            if cached_plan is not None:
                plan = cached_plan
                plan_cache_hit = True
                validation_decision = "approved"

        # Steps 5, 6, 7, 8, 9, 10: Planning, Validation, Result Cache, Execution, Guarding
        repair_feedback: str | None = None
        while True:
            if plan is None:
                lock_ctx = (
                    self._cache.single_flight(plan_key)
                    if (self._cache is not None and plan_key is not None and repair_feedback is None)
                    else nullcontext()
                )
                with lock_ctx:
                    if self._cache is not None and plan_key is not None and repair_feedback is None:
                        cached_plan, rej_code, rej_msg = self._try_plan_cache(
                            plan_key, security_context, snapshot
                        )
                        if rej_code is not None:
                            return _finalize(
                                GuardedResponse(
                                    request_id=req_id,
                                    status="rejected",
                                    output_format=request.output_format,
                                    error_message=rej_msg or "Cached query rejected by policy.",
                                ),
                                decision="rejected",
                                rej_code=rej_code,
                            )
                        if cached_plan is not None:
                            plan = cached_plan
                            plan_cache_hit = True
                            validation_decision = "approved"

                    while plan is None:
                        t_llm = time.perf_counter()
                        try:
                            draft = self._llm.generate_draft(
                                catalog=snapshot,
                                normalized_question=screening.normalized_question,
                                repair_feedback=repair_feedback,
                            )
                        except LLMGenerationError as exc:
                            llm_latency_ms += (time.perf_counter() - t_llm) * 1000.0
                            return _finalize(
                                GuardedResponse(
                                    request_id=req_id,
                                    status="error",
                                    output_format=request.output_format,
                                    error_message="Unable to generate a valid query plan. Please rephrase.",
                                ),
                                decision="skipped",
                                err_detail=str(exc),
                            )
                        llm_latency_ms += (time.perf_counter() - t_llm) * 1000.0

                        if draft.needs_clarification:
                            return _finalize(
                                GuardedResponse(
                                    request_id=req_id,
                                    status="clarification_needed",
                                    output_format=request.output_format,
                                    clarification_question=(
                                        draft.clarification_question
                                        or "Could you clarify the metric or time window you want?"
                                    ),
                                    assumptions=tuple(draft.assumptions),
                                ),
                                decision="clarification",
                            )

                        val_res = self._validator.validate(draft, security_context, snapshot)
                        if not val_res.is_valid or val_res.plan is None:
                            failure = val_res.failure
                            assert failure is not None
                            if failure.is_security_violation:
                                return _finalize(
                                    GuardedResponse(
                                        request_id=req_id,
                                        status="rejected",
                                        output_format=request.output_format,
                                        error_message=failure.safe_message,
                                    ),
                                    decision="rejected",
                                    rej_code=failure.code,
                                )
                            if repair_attempts < MAX_REPAIR_RETRIES:
                                repair_attempts += 1
                                repair_feedback = (
                                    f"Category: {failure.category.value}. "
                                    f"{failure.safe_message} {failure.repair_hint or ''}".strip()
                                )
                                continue
                            return _finalize(
                                GuardedResponse(
                                    request_id=req_id,
                                    status="error",
                                    output_format=request.output_format,
                                    error_message="Unable to validate a safe SQL query after repair attempts.",
                                ),
                                decision="rejected",
                                rej_code=failure.code,
                            )

                        plan = val_res.plan
                        validation_decision = "approved"
                        if self._cache is not None and plan_key is not None:
                            self._cache.set_plan(
                                plan_key,
                                QueryDraft(
                                    sql_template=plan.canonical_sql,
                                    parameters=dict(plan.parameters),
                                    assumptions=list(plan.assumptions),
                                    used_metrics=list(plan.used_metrics),
                                    sensitive_query=plan.sensitive_query,
                                ),
                            )

            assert plan is not None
            cacheable_result = (
                self._cache is not None
                and security_context.allow_result_cache
                and not plan.sensitive_query
                and not plan.is_time_dependent
            )
            result_key = (
                self._cache.build_result_key(security_context=security_context, plan=plan)
                if cacheable_result and self._cache is not None
                else None
            )

            # Step 7: Tier-2 Result Cache Lookup (fast path)
            if self._cache is not None and result_key is not None:
                cached_payload = self._cache.get_result(result_key)
                if cached_payload is not None:
                    return _finalize(
                        cached_payload.model_copy(
                            update={
                                "request_id": req_id,
                                "output_format": request.output_format,
                                "rendered_export": _render_for_format(
                                    request.output_format,
                                    cached_payload.columns,
                                    cached_payload.rows,
                                ),
                                "plan_cache_hit": plan_cache_hit,
                                "result_cache_hit": True,
                                "repair_attempts": repair_attempts,
                            }
                        ),
                        decision=validation_decision,
                    )

            # Step 7b & 8: Single-flight guarded execution + verification + guarding
            res_lock_ctx = (
                self._cache.single_flight(result_key)
                if (self._cache is not None and result_key is not None)
                else nullcontext()
            )
            try:
                with res_lock_ctx:
                    if self._cache is not None and result_key is not None:
                        cached_payload = self._cache.get_result(result_key)
                        if cached_payload is not None:
                            return _finalize(
                                cached_payload.model_copy(
                                    update={
                                        "request_id": req_id,
                                        "output_format": request.output_format,
                                        "rendered_export": _render_for_format(
                                            request.output_format,
                                            cached_payload.columns,
                                            cached_payload.rows,
                                        ),
                                        "plan_cache_hit": plan_cache_hit,
                                        "result_cache_hit": True,
                                        "repair_attempts": repair_attempts,
                                    }
                                ),
                                decision=validation_decision,
                            )

                    exec_result: ExecutionResult = self._executor.execute(plan, security_context)
                    db_latency_ms += exec_result.db_latency_ms

                    # Step 9: Result Verifier (never sends raw rows to LLM)
                    warnings = self._verifier.verify(exec_result, plan)

                    # Step 10: Result Guard & Safe Renderer
                    (
                        columns,
                        rows,
                        row_count,
                        truncated,
                        visible_sql,
                        rendered_export,
                        final_warnings,
                    ) = self._guard.guard(
                        execution_result=exec_result,
                        security_context=security_context,
                        canonical_sql=plan.canonical_sql,
                        output_format=request.output_format,
                        warnings=warnings,
                    )

                    response = GuardedResponse(
                        request_id=req_id,
                        status="success",
                        columns=columns,
                        rows=rows,
                        row_count=row_count,
                        truncated=truncated,
                        assumptions=plan.assumptions,
                        warnings=final_warnings,
                        sql=visible_sql,
                        rendered_export=rendered_export,
                        output_format=request.output_format,
                        plan_cache_hit=plan_cache_hit,
                        result_cache_hit=False,
                        repair_attempts=repair_attempts,
                    )

                    if self._cache is not None and result_key is not None:
                        self._cache.set_result(result_key, response)

                    return _finalize(response, decision=validation_decision)

            except RecoverableExecutionError as exc:
                if repair_attempts < MAX_REPAIR_RETRIES:
                    repair_attempts += 1
                    repair_feedback = (
                        f"Category: {exc.category.value}. {exc.safe_message} {exc.repair_hint}"
                    )
                    plan = None
                    continue
                return _finalize(
                    GuardedResponse(
                        request_id=req_id,
                        status="error",
                        output_format=request.output_format,
                        error_message="Unable to execute the query safely. Please rephrase your question.",
                    ),
                    decision=validation_decision,
                    rej_code="EXECUTION_REPAIR_EXHAUSTED",
                    err_detail=exc.repair_hint,
                )
            except InternalExecutionError as exc:
                return _finalize(
                    GuardedResponse(
                        request_id=req_id,
                        status="error",
                        output_format=request.output_format,
                        error_message="Query execution failed or timed out. Please try a narrower query.",
                    ),
                    decision=validation_decision,
                    rej_code=exc.code,
                    err_detail=exc.internal_detail,
                )
