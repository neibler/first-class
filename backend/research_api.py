"""Research HTTP route; no model initialization at import time."""

import json
import queue
import threading

from fastapi import APIRouter, HTTPException, Request

from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from backend.research_schemas import (
    ResearchErrorResponse,
    ResearchRequest,
    ResearchResponse,
)
from backend.research_service import ResearchFailure, coverage, run_research

router = APIRouter()


@router.get(
    "/research/coverage",
    responses={code: {"model": ResearchErrorResponse} for code in (503,)},
)
def research_coverage() -> dict:
    """First and last news date in the DB; requests outside it are refused."""
    try:
        return coverage()
    except ResearchFailure as exc:
        raise HTTPException(
            status_code=exc.status,
            detail={"code": exc.code, "message": exc.message},
        ) from None


@router.post(
    "/research",
    response_model=ResearchResponse,
    responses={
        code: {"model": ResearchErrorResponse} for code in (422, 500, 502, 503, 504)
    },
)
def research(request: ResearchRequest) -> ResearchResponse:
    """Return research and execution summaries, including no-evidence results."""
    try:
        return run_research(request)
    except ResearchFailure as exc:
        raise HTTPException(
            status_code=exc.status,
            detail={"code": exc.code, "message": exc.message},
        ) from None


@router.post("/research/stream")
def research_stream(request: ResearchRequest) -> StreamingResponse:
    """The same research as POST /research, sent while it runs (NDJSON lines).

    {"type": "log", "line": ...} for each step summary as it finishes, then one
    {"type": "result", "data": <POST /research body>} or
    {"type": "error", "status": ..., "code": ..., "message": ...}.
    Leaving the page does not stop the work: a finished answer is still cached.
    """
    events: queue.Queue = queue.Queue()

    def work():
        try:
            response = run_research(
                request, on_log=lambda line: events.put({"type": "log", "line": line})
            )
            events.put({"type": "result", "data": response.model_dump(mode="json")})
        except ResearchFailure as exc:
            events.put(
                {
                    "type": "error",
                    "status": exc.status,
                    "code": exc.code,
                    "message": exc.message,
                }
            )
        except Exception:
            events.put(
                {
                    "type": "error",
                    "status": 500,
                    "code": "research_failed",
                    "message": "리서치 처리 중 오류가 발생했습니다.",
                }
            )

    threading.Thread(target=work, daemon=True).start()

    def lines():
        while True:
            event = events.get()
            yield json.dumps(event, ensure_ascii=False) + "\n"
            if event["type"] != "log":
                return

    return StreamingResponse(lines(), media_type="application/x-ndjson")


async def validation_error(request: Request, exc: RequestValidationError):
    if request.url.path in ("/research", "/research/stream"):
        # Pydantic's default errors echo input, including forbidden secret fields.
        return JSONResponse(
            status_code=422,
            content={
                "detail": {
                    "code": "invalid_research_request",
                    "message": "질문과 기준일(YYYY-MM-DD)을 확인하세요.",
                }
            },
        )
    return await request_validation_exception_handler(request, exc)
