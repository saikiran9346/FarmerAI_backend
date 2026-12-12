"""Automated security tests for Phase D: sandboxed code_interpreter & Firebase JWT auth."""

import os
import sys
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main
from agents.convo_agent import (
    ConversationalAgent,
    GuardrailDecision,
    OrchestratorDecision,
    TitleDescription,
)
from agents.notification_service import NotificationService
from agents.summary_service import ArtefactItem, ArtefactList, ArtefactSummaryService
from tests.test_phase_a import FakeStructuredChatModel, SAMPLE_TOOLS
from utils.sandbox import execute_python_safely
from utils.tool_utils import tool_executor_sync


def test_sandbox_executes_financial_math_and_allows_math_module():
    code = (
        "import math\n"
        "P = 500000\n"
        "r = 0.08 / 12\n"
        "n = 60\n"
        "emi = P * r * math.pow(1 + r, n) / (math.pow(1 + r, n) - 1)\n"
        "print(round(emi, 2))\n"
    )
    out = tool_executor_sync("code_interpreter", {"code": code})
    assert out == "10138.2"


def test_sandbox_blocks_os_imports_file_io_eval_and_dunder_escapes():
    malicious_payloads = [
        "import os\nprint(os.environ)",
        "from subprocess import run\nrun(['whoami'])",
        "print(open('.env').read())",
        "eval('1+1')",
        "exec('import os')",
        "print(().__class__.__bases__[0].__subclasses__())",
        "__import__('os').system('echo pwned')",
    ]
    for payload in malicious_payloads:
        out = execute_python_safely(payload)
        assert "blocked by sandbox policy" in out.lower(), f"Payload was not blocked: {payload} -> {out}"


def test_sandbox_enforces_timeout_on_infinite_loops():
    out = execute_python_safely("while True:\n    pass\n", timeout_seconds=0.5)
    assert "timed out" in out.lower()


def _setup_mocked_app(monkeypatch):
    def responder(schema, messages):
        if schema is OrchestratorDecision:
            return OrchestratorDecision(type="final_response", response="Hello secure farmer!")
        if schema is GuardrailDecision:
            return GuardrailDecision(passed=True)
        if schema is TitleDescription:
            return TitleDescription(title="Secure Chat", description="Auth test.")
        if schema is ArtefactList:
            return ArtefactList(
                artefacts=[
                    ArtefactItem(
                        artefact_name="User_Crop",
                        value="Cotton",
                        type="user_attribute",
                        source="User Message",
                    )
                ]
            )
        return "Advisory ok"

    fake_llm = FakeStructuredChatModel(responder=responder)
    mock_redis = MagicMock()
    mock_redis.get_conversation_context.return_value = ([], None)
    mock_redis.save_new_messages.return_value = True
    mock_redis.get_user_conversations.return_value = ["conv_1"]
    mock_redis.delete_conversation.return_value = True

    monkeypatch.setattr(
        main,
        "conversational_agent",
        ConversationalAgent("gemini-3.5-flash-lite", SAMPLE_TOOLS, lambda n, a: "ok", llm=fake_llm),
    )
    monkeypatch.setattr(main, "summary_service", ArtefactSummaryService("gemini-3.5-flash-lite", llm=fake_llm))
    monkeypatch.setattr(main, "notification_service", NotificationService("gemini-3.5-flash-lite", llm=fake_llm))
    monkeypatch.setattr(main, "redis_manager", mock_redis)
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "farmerai-8cb32")


def test_auth_rejects_missing_and_invalid_tokens_but_keeps_health_public(monkeypatch):
    _setup_mocked_app(monkeypatch)
    monkeypatch.setattr("utils.auth.google_id_token.verify_firebase_token", MagicMock(side_effect=ValueError("bad token")))

    client = TestClient(main.app)

    # /health stays public
    h = client.get("/health")
    assert h.status_code == 200

    # Protected routes reject missing Bearer token with 401
    assert client.post("/chat", json={"query": "Hi"}).status_code == 401
    assert client.get("/conversations/user_1").status_code == 401
    assert client.delete("/conversations/user_1/conv_1").status_code == 401
    assert client.post("/conversation/artefacts", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 401

    # Invalid Bearer token returns 401
    bad = client.post(
        "/chat",
        json={"query": "Hi"},
        headers={"Authorization": "Bearer fake.invalid.jwt"},
    )
    assert bad.status_code == 401


def test_auth_allows_valid_token_and_blocks_cross_user_idor(monkeypatch):
    _setup_mocked_app(monkeypatch)
    monkeypatch.setattr(
        "utils.auth.google_id_token.verify_firebase_token",
        MagicMock(return_value={"user_id": "firebase_uid_1"}),
    )

    client = TestClient(main.app)
    headers = {"Authorization": "Bearer valid.mock.jwt"}

    # Matching user works
    ok_chat = client.post(
        "/chat",
        json={"query": "Hi", "user_id": "firebase_uid_1", "conversation_id": "conv_1"},
        headers=headers,
    )
    assert ok_chat.status_code == 200
    assert ok_chat.json()["success"] is True

    ok_list = client.get("/conversations/firebase_uid_1", headers=headers)
    assert ok_list.status_code == 200
    assert ok_list.json()["user_id"] == "firebase_uid_1"

    # Cross-user access (IDOR attempt) is blocked with 403 Forbidden
    idor_chat = client.post(
        "/chat",
        json={"query": "Hi", "user_id": "other_user_2"},
        headers=headers,
    )
    assert idor_chat.status_code == 403

    idor_history = client.get("/conversations/other_user_2/conv_1", headers=headers)
    assert idor_history.status_code == 403

    idor_delete = client.delete("/conversations/other_user_2/conv_1", headers=headers)
    assert idor_delete.status_code == 403
