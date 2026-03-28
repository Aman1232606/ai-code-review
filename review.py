"""
routers/review.py — API endpoints for code review.

Endpoints
---------
POST /api/v1/review          Submit code for a full AI review.
GET  /api/v1/review/languages List supported languages.

Design notes
------------
* Routers are intentionally thin: they validate HTTP concerns (status codes,
  error responses) and delegate all business logic to the service layer.
* All exceptions from the service layer are caught here and translated into
  appropriate HTTP responses so callers always receive structured JSON.
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, HTTPException, status

from schemas import ErrorResponse, Language, ReviewRequest, ReviewResponse
from ai_service import AIServiceError, analyse_code

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# POST /review
# ---------------------------------------------------------------------------

@router.post(
    "/review",
    response_model=ReviewResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyse code for bugs, bad practices, and inefficiencies",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request payload"},
        422: {"description": "Validation error (FastAPI built-in)"},
        502: {"model": ErrorResponse, "description": "AI backend error"},
    },
)
async def review_code(payload: ReviewRequest) -> ReviewResponse:
    """
    Submit source code for an AI-powered review.

    The response includes:
    - **summary** — overall quality assessment
    - **issues** — list of bugs, bad practices, inefficiencies (sorted by severity)
    - **improved_code** — complete rewritten version
    - **improved_code_explanation** — description of every change made
    """
    start = time.perf_counter()

    logger.info(
        "Review requested | language=%s | code_length=%d chars",
        payload.language.value,
        len(payload.code),
    )

    try:
        result = await analyse_code(
            code=payload.code,
            language=payload.language,
            context=payload.context,
        )
    except AIServiceError as exc:
        logger.error("AI service error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        )
    except Exception as exc:
        logger.exception("Unexpected error during code review")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred. Please try again.",
        )

    elapsed = time.perf_counter() - start
    logger.info(
        "Review complete | issues=%d | elapsed=%.2fs",
        len(result.issues),
        elapsed,
    )

    return result


# ---------------------------------------------------------------------------
# GET /review/languages
# ---------------------------------------------------------------------------

@router.get(
    "/review/languages",
    summary="List supported programming languages",
    response_model=list[str],
)
async def list_languages() -> list[str]:
    """Return the languages the tool can review."""
    return [lang.value for lang in Language]
