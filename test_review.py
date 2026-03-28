"""
tests/test_review.py — Test suite for the Code Review API.

Tests cover:
  - Schema validation (good & bad inputs)
  - Mock AI service logic
  - API endpoint behaviour (happy path + error cases)

Run with:
    cd backend
    pytest tests/ -v
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

# ── Ensure the backend package root is on sys.path ──────────────────────
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from main import app
from schemas import Language, ReviewRequest, Severity
from ai_service import _mock_review


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    """Synchronous ASGI test client (no server required)."""
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# 1. Schema / Pydantic validation
# ---------------------------------------------------------------------------

class TestReviewRequestSchema:
    def test_valid_python(self):
        r = ReviewRequest(code="print('hello')", language=Language.python)
        assert r.language == Language.python

    def test_valid_javascript(self):
        r = ReviewRequest(code="console.log('hi')", language=Language.javascript)
        assert r.language == Language.javascript

    def test_blank_code_raises(self):
        with pytest.raises(Exception):
            ReviewRequest(code="   ", language=Language.python)

    def test_empty_code_raises(self):
        with pytest.raises(Exception):
            ReviewRequest(code="", language=Language.python)

    def test_optional_context(self):
        r = ReviewRequest(
            code="x = 1",
            language=Language.python,
            context="Assigns integer to x",
        )
        assert r.context == "Assigns integer to x"


# ---------------------------------------------------------------------------
# 2. Mock AI service
# ---------------------------------------------------------------------------

class TestMockReview:
    def test_returns_required_keys(self):
        result = _mock_review("print('hello')", Language.python)
        assert "summary" in result
        assert "issues" in result
        assert "improved_code" in result
        assert "improved_code_explanation" in result

    def test_detects_bare_except(self):
        code = "try:\n    pass\nexcept:\n    pass"
        result = _mock_review(code, Language.python)
        titles = [i["title"] for i in result["issues"]]
        assert any("except" in t.lower() for t in titles)

    def test_detects_print_statement(self):
        code = "print('debugging')"
        result = _mock_review(code, Language.python)
        titles = [i["title"] for i in result["issues"]]
        assert any("print" in t.lower() or "logging" in t.lower() for t in titles)

    def test_detects_var_in_js(self):
        code = "var x = 10;"
        result = _mock_review(code, Language.javascript)
        titles = [i["title"] for i in result["issues"]]
        assert any("var" in t.lower() for t in titles)

    def test_detects_double_equals_in_js(self):
        code = "if (x == 0) { return true; }"
        result = _mock_review(code, Language.javascript)
        titles = [i["title"] for i in result["issues"]]
        assert any("===" in t or "==" in t for t in titles)

    def test_clean_code_returns_info_issue(self):
        code = "const x = 1;"
        result = _mock_review(code, Language.javascript)
        severities = [i["severity"] for i in result["issues"]]
        # No critical or warning — only info
        assert all(s == "info" for s in severities)

    def test_issues_have_required_fields(self):
        result = _mock_review("print('x')", Language.python)
        for issue in result["issues"]:
            assert "severity" in issue
            assert "category" in issue
            assert "title" in issue
            assert "explanation" in issue
            assert "suggestion" in issue


# ---------------------------------------------------------------------------
# 3. API Endpoints
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


class TestLanguagesEndpoint:
    def test_returns_list(self, client):
        resp = client.get("/api/v1/review/languages")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert "python" in data
        assert "javascript" in data


class TestReviewEndpoint:
    def test_python_review_happy_path(self, client):
        resp = client.post(
            "/api/v1/review",
            json={"code": "print('hello')", "language": "python"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "summary" in data
        assert "issues" in data
        assert isinstance(data["issues"], list)
        assert "improved_code" in data
        assert "improved_code_explanation" in data

    def test_javascript_review_happy_path(self, client):
        resp = client.post(
            "/api/v1/review",
            json={"code": "var x = 1;", "language": "javascript"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["language"] == "javascript"

    def test_with_context(self, client):
        resp = client.post(
            "/api/v1/review",
            json={
                "code": "def add(a, b): return a + b",
                "language": "python",
                "context": "A helper that adds two numbers.",
            },
        )
        assert resp.status_code == 200

    def test_empty_code_returns_422(self, client):
        resp = client.post(
            "/api/v1/review",
            json={"code": "", "language": "python"},
        )
        assert resp.status_code == 422

    def test_blank_code_returns_422(self, client):
        resp = client.post(
            "/api/v1/review",
            json={"code": "   ", "language": "python"},
        )
        assert resp.status_code == 422

    def test_unsupported_language_returns_422(self, client):
        resp = client.post(
            "/api/v1/review",
            json={"code": "SELECT 1", "language": "sql"},
        )
        assert resp.status_code == 422

    def test_missing_language_returns_422(self, client):
        resp = client.post(
            "/api/v1/review",
            json={"code": "x = 1"},
        )
        assert resp.status_code == 422

    def test_response_issue_severity_values(self, client):
        resp = client.post(
            "/api/v1/review",
            json={"code": "print('test')\nexcept:\n  pass", "language": "python"},
        )
        assert resp.status_code == 200
        valid = {"critical", "warning", "info"}
        for issue in resp.json()["issues"]:
            assert issue["severity"] in valid
