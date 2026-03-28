"""
services/ai_service.py — AI integration layer.

This module is the single place where the application talks to an LLM.
It supports two backends:

  1. Real OpenAI API  — used when OPENAI_API_KEY is set in the environment.
  2. Built-in mock    — used automatically when no key is present, so the
                        project works out-of-the-box without any API credits.

Design principles
-----------------
* All prompting logic lives here, keeping routers thin.
* The JSON schema for the AI response is embedded in the system prompt so
  the model always returns structured data we can parse directly.
* Errors from the AI layer are raised as domain exceptions; the router
  converts them to HTTP responses.
"""

from __future__ import annotations

import json
import logging
import os
import textwrap
from typing import Any, Dict

from schemas import Issue, Language, ReviewResponse, Severity

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert senior software engineer specialising in code review,
    debugging, and best practices for Python and JavaScript.

    When given code to review you MUST respond with a single valid JSON object
    that matches EXACTLY this schema — no markdown fences, no extra keys:

    {
      "summary": "<string: 2–4 sentence executive summary of overall code quality>",
      "issues": [
        {
          "severity": "<critical|warning|info>",
          "category": "<Bug|Performance|Security|Style|Maintainability>",
          "line": <integer or null>,
          "title": "<short title>",
          "explanation": "<detailed explanation>",
          "suggestion": "<concrete fix recommendation>"
        }
      ],
      "improved_code": "<full rewritten code as a string>",
      "improved_code_explanation": "<prose explaining every change made>"
    }

    Rules:
    - List issues from most to least severe.
    - improved_code must be a complete, runnable replacement — not a diff.
    - improved_code_explanation must reference each issue fixed.
    - Return valid JSON only. No preamble, no trailing text.
""").strip()


USER_PROMPT_TEMPLATE = textwrap.dedent("""
    Language: {language}
    {context_section}

    Code to review:
    ```{language}
    {code}
    ```
""").strip()


# ---------------------------------------------------------------------------
# Domain exceptions
# ---------------------------------------------------------------------------

class AIServiceError(Exception):
    """Raised when the AI backend returns an unusable response."""


# ---------------------------------------------------------------------------
# Mock backend (no API key required)
# ---------------------------------------------------------------------------

def _mock_review(code: str, language: Language) -> Dict[str, Any]:
    """
    Return a hard-coded but plausible review so the project runs without
    an OpenAI key. In production this branch is never hit.
    """
    logger.warning("OPENAI_API_KEY not set — using mock AI response.")

    # Detect a handful of common issues heuristically
    issues = []
    lines = code.splitlines()

    for i, line in enumerate(lines, start=1):
        stripped = line.strip()

        # Python: bare except
        if language == Language.python and stripped.startswith("except:"):
            issues.append({
                "severity": "warning",
                "category": "Bug",
                "line": i,
                "title": "Bare `except` clause",
                "explanation": (
                    "A bare `except:` catches every exception including "
                    "KeyboardInterrupt and SystemExit, making the program "
                    "hard to interrupt and masking unexpected errors."
                ),
                "suggestion": (
                    "Replace with `except Exception as e:` (or a more "
                    "specific exception type) and log or re-raise `e`."
                ),
            })

        # Python: print instead of logging
        if language == Language.python and "print(" in stripped:
            issues.append({
                "severity": "info",
                "category": "Style",
                "line": i,
                "title": "Use logging instead of print()",
                "explanation": (
                    "`print()` is not configurable and cannot be silenced "
                    "in production without code changes."
                ),
                "suggestion": (
                    "Import the `logging` module and replace `print()` "
                    "with `logging.info()` / `logging.debug()`."
                ),
            })

        # JS: var declaration
        if language == Language.javascript and stripped.startswith("var "):
            issues.append({
                "severity": "warning",
                "category": "Style",
                "line": i,
                "title": "Avoid `var` — use `const` or `let`",
                "explanation": (
                    "`var` has function scope and is hoisted, which leads "
                    "to subtle bugs in loops and closures."
                ),
                "suggestion": (
                    "Use `const` for values that never change and `let` "
                    "for values that do."
                ),
            })

        # JS: == instead of ===
        if language == Language.javascript and "==" in stripped and "===" not in stripped:
            issues.append({
                "severity": "warning",
                "category": "Bug",
                "line": i,
                "title": "Use `===` instead of `==`",
                "explanation": (
                    "The `==` operator performs type coercion, e.g. "
                    '`0 == "0"` is `true`, which is rarely the intended behaviour.'
                ),
                "suggestion": "Replace `==` with `===` (and `!=` with `!==`).",
            })

    if not issues:
        issues.append({
            "severity": "info",
            "category": "Style",
            "line": None,
            "title": "No obvious issues detected (mock mode)",
            "explanation": (
                "The heuristic mock analyser found no common patterns. "
                "Connect a real OpenAI key for a full AI-powered review."
            ),
            "suggestion": "Set OPENAI_API_KEY in your .env file.",
        })

    improved = (
        "# Improved version — connect OpenAI for a real rewrite\n"
        + code
    )

    return {
        "summary": (
            "Mock review complete. "
            f"{len(issues)} issue(s) detected by the heuristic analyser. "
            "Set OPENAI_API_KEY for a full AI-powered review with an "
            "improved code rewrite."
        ),
        "issues": issues,
        "improved_code": improved,
        "improved_code_explanation": (
            "This is a mock response. The code above is unchanged. "
            "A real OpenAI-powered review would rewrite the code fixing "
            "every identified issue and explain each change in detail."
        ),
    }


# ---------------------------------------------------------------------------
# OpenAI backend
# ---------------------------------------------------------------------------

async def _openai_review(
    code: str,
    language: Language,
    context: str | None,
) -> Dict[str, Any]:
    """Call the OpenAI Chat Completions API and return parsed JSON."""
    try:
        from openai import AsyncOpenAI  # lazy import — not required if mocking
    except ImportError as exc:
        raise AIServiceError(
            "openai package is not installed. Run: pip install openai"
        ) from exc

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise AIServiceError("OPENAI_API_KEY environment variable is not set.")

    client = AsyncOpenAI(api_key=api_key)

    context_section = (
        f"Context: {context}" if context else ""
    )
    user_prompt = USER_PROMPT_TEMPLATE.format(
        language=language.value,
        context_section=context_section,
        code=code,
    )

    logger.info("Sending code review request to OpenAI (language=%s)", language.value)

    try:
        response = await client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.2,        # low temperature → more consistent output
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        logger.exception("OpenAI API call failed")
        raise AIServiceError(f"OpenAI request failed: {exc}") from exc

    raw = response.choices[0].message.content
    logger.debug("Raw OpenAI response: %s", raw[:500])

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AIServiceError(
            f"AI returned non-JSON content: {raw[:200]}"
        ) from exc


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

async def analyse_code(
    code: str,
    language: Language,
    context: str | None = None,
) -> ReviewResponse:
    """
    Analyse the submitted code and return a structured ReviewResponse.

    Automatically falls back to the mock backend when OPENAI_API_KEY is
    absent, so the project works with zero configuration.
    """
    api_key = os.getenv("OPENAI_API_KEY")

    if api_key:
        raw = await _openai_review(code, language, context)
    else:
        raw = _mock_review(code, language)

    # ── Parse and validate the raw dict into our Pydantic model ──────────
    try:
        issues = [
            Issue(
                severity=Severity(item["severity"]),
                category=item["category"],
                line=item.get("line"),
                title=item["title"],
                explanation=item["explanation"],
                suggestion=item["suggestion"],
            )
            for item in raw.get("issues", [])
        ]

        return ReviewResponse(
            language=language,
            summary=raw["summary"],
            issues=issues,
            improved_code=raw["improved_code"],
            improved_code_explanation=raw["improved_code_explanation"],
        )

    except (KeyError, ValueError) as exc:
        raise AIServiceError(
            f"AI response was missing required fields: {exc}"
        ) from exc
