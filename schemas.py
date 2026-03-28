"""
models/schemas.py — Pydantic data models for the Code Review API.

These models validate incoming requests and shape outgoing responses.
FastAPI uses them automatically for documentation and serialisation.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Language(str, Enum):
    """Supported programming languages."""
    python = "python"
    javascript = "javascript"


class Severity(str, Enum):
    """Issue severity levels."""
    critical = "critical"   # crashes / security holes
    warning  = "warning"    # bad practices / logic smells
    info     = "info"       # style / minor inefficiencies


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class ReviewRequest(BaseModel):
    """Payload the client sends when requesting a code review."""

    code: str = Field(
        ...,
        min_length=1,
        max_length=50_000,
        description="Source code to be reviewed.",
        examples=["def add(a, b):\n    return a + b"],
    )
    language: Language = Field(
        ...,
        description="Programming language of the submitted code.",
    )
    context: Optional[str] = Field(
        None,
        max_length=1_000,
        description="Optional description of what the code is supposed to do.",
    )

    @field_validator("code")
    @classmethod
    def code_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("code must not be blank or whitespace-only")
        return v


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------

class Issue(BaseModel):
    """A single identified problem in the submitted code."""

    severity: Severity
    category: str = Field(
        ...,
        description="Category such as 'Bug', 'Performance', 'Security', 'Style'.",
    )
    line: Optional[int] = Field(
        None,
        description="Approximate line number where the issue occurs (1-indexed).",
    )
    title: str = Field(..., description="Short, human-readable title.")
    explanation: str = Field(..., description="Detailed explanation of the problem.")
    suggestion: str = Field(..., description="Concrete recommendation for fixing it.")


class ReviewResponse(BaseModel):
    """Full analysis returned to the client."""

    language: Language
    summary: str = Field(
        ...,
        description="High-level executive summary of the code quality.",
    )
    issues: List[Issue] = Field(
        default_factory=list,
        description="Ordered list of issues, most severe first.",
    )
    improved_code: str = Field(
        ...,
        description="Rewritten version of the code with all issues fixed.",
    )
    improved_code_explanation: str = Field(
        ...,
        description="Explanation of every change made in the improved version.",
    )


class ErrorResponse(BaseModel):
    """Standard error shape returned on 4xx / 5xx responses."""

    detail: str
    code: Optional[str] = None
