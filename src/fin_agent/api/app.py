"""FastAPI-приложение: POST /ask и GET /health."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from fin_agent.agent.orchestrator import FinanceAgentOrchestrator
from fin_agent.bootstrap import build_runtime
from fin_agent.config import Settings
from fin_agent.schemas import AskRequest, AskResponse
from fin_agent.tools.payment_draft import PaymentDraftStore


def create_app(
    orchestrator: FinanceAgentOrchestrator | None = None,
    settings: Settings | None = None,
    draft_store: PaymentDraftStore | None = None,
) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if orchestrator is not None:
            app.state.orchestrator = orchestrator
            app.state.settings = cfg
            app.state.draft_store = draft_store or PaymentDraftStore()
        else:
            runtime = build_runtime(cfg)
            app.state.orchestrator = runtime.orchestrator
            app.state.settings = runtime.settings
            app.state.draft_store = runtime.draft_store
        yield

    app = FastAPI(
        title="Fin-Agent API",
        version="0.1.0",
        description="Финансовый ИИ-агент по данным 1С и регламентам (read-only).",
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = [err.get("msg", "Ошибка валидации") for err in exc.errors()]
        raw_question = ""
        if isinstance(exc.body, dict) and "question" in exc.body:
            raw_question = str(exc.body.get("question") or "")
        elif isinstance(exc.body, str):
            raw_question = exc.body

        trace_id: str
        agent: FinanceAgentOrchestrator | None = getattr(app.state, "orchestrator", None)
        if agent is not None and request.url.path == "/ask":
            trace = agent.record_rejected_request(raw_question, errors)
            trace_id = trace.trace_id
        else:
            trace_id = uuid.uuid4().hex[:12]

        payload = AskResponse(
            answer="Некорректный входной запрос.",
            status="error",
            calculations=[],
            sources=[],
            warnings=errors,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=payload.model_dump(mode="json"),
            headers={"X-Trace-Id": trace_id},
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/drafts/{draft_id}")
    def get_payment_draft(draft_id: str) -> JSONResponse:
        """Read-only просмотр черновика платежа для ручного согласования (human approval)."""
        store: PaymentDraftStore = app.state.draft_store
        doc = store.get(draft_id)
        if doc is None:
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={"error": f"Черновик платежа '{draft_id}' не найден."},
            )
        return JSONResponse(status_code=status.HTTP_200_OK, content=doc.model_dump(mode="json"))

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest, response: Response) -> AskResponse | JSONResponse:
        active_settings: Settings = app.state.settings
        agent: FinanceAgentOrchestrator = app.state.orchestrator
        if len(request.question) > active_settings.max_question_length:
            warn = (
                f"Длина вопроса ({len(request.question)}) превышает лимит "
                f"{active_settings.max_question_length} симв."
            )
            trace = agent.record_rejected_request(request.question, [warn])
            payload = AskResponse(
                answer="Некорректный входной запрос.",
                status="error",
                calculations=[],
                sources=[],
                warnings=[warn],
            )
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                content=payload.model_dump(mode="json"),
                headers={"X-Trace-Id": trace.trace_id},
            )
        ask_resp, trace = agent.ask_with_trace(request.question)
        response.headers["X-Trace-Id"] = trace.trace_id
        return ask_resp

    return app


app = create_app()
