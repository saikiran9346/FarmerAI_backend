"""Automated unit and workflow evaluation tests for Phase A upgrades."""

import os
import sys
from typing import Any, Callable, Dict, List
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main
from agents.agrifact_agent import AgrifactAgent
from agents.convo_agent import (
    ConversationalAgent,
    GuardrailDecision,
    OrchestratorDecision,
    TitleDescription,
)
from agents.financial_agent import FinancialAgent
from agents.notification_service import NotificationService
from agents.summary_service import ArtefactItem, ArtefactList, ArtefactSummaryService
from config import AgentConfig
from utils.base import SubAgentDecision, ToolCallItem
from utils.llm_factory import get_langfuse_callbacks, invoke_structured, invoke_text


class FakeStructuredChatModel(BaseChatModel):
    """Deterministic fake BaseChatModel supporting invoke() and with_structured_output()."""

    responder: Callable[[Any, Any], Any]
    calls: List[Dict[str, Any]] = []

    @property
    def _llm_type(self) -> str:
        return "fake-structured-chat-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append({"schema": None, "messages": messages})
        out = self.responder(None, messages)
        text = out if isinstance(out, str) else str(out)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def with_structured_output(self, schema: type[BaseModel], **kwargs):
        def _run(messages, config=None):
            self.calls.append({"schema": schema.__name__, "messages": messages})
            return self.responder(schema, messages)

        return RunnableLambda(_run)


SAMPLE_TOOLS = AgentConfig()._get_fallback_tools() + [
    {"name": "disease", "description": "Plant disease diagnosis", "inputSchema": {"image_url": "string"}},
    {"name": "agri_fact_search", "description": "Agri search", "inputSchema": {"query": "string"}},
]


def test_tool_scoping_and_injected_executor():
    recorded_tools: List[tuple[str, Dict[str, Any]]] = []

    def fake_executor(name: str, args: Dict[str, Any]) -> str:
        recorded_tools.append((name, args))
        return "10138.20"

    step = {"n": 0}

    def fin_responder(schema, messages):
        step["n"] += 1
        if step["n"] == 1:
            return SubAgentDecision(
                type="tool_calls",
                tool_calls=[ToolCallItem(name="code_interpreter", arguments_json='{"code": "print(10138.20)"}')],
            )
        return SubAgentDecision(type="final_response", response="Your monthly EMI is Rs 10,138.20.")

    fin_llm = FakeStructuredChatModel(responder=fin_responder)
    fin_agent = FinancialAgent(fin_llm, SAMPLE_TOOLS, fake_executor)
    agri_agent = AgrifactAgent(fin_llm, SAMPLE_TOOLS, fake_executor)

    fin_tool_names = {t["name"] for t in fin_agent.tool_descriptions}
    agri_tool_names = {t["name"] for t in agri_agent.tool_descriptions}

    assert "code_interpreter" in fin_tool_names
    assert "disease" not in fin_tool_names
    assert "soil" not in fin_tool_names

    assert "disease" in agri_tool_names
    assert "soil" in agri_tool_names
    assert "code_interpreter" not in agri_tool_names

    result = fin_agent.run("Calculate EMI for 5 lakh loan")
    assert recorded_tools == [("code_interpreter", {"code": "print(10138.20)"})]
    assert result["last_response"]["response"] == "Your monthly EMI is Rs 10,138.20."


def test_subagent_max_steps_guardrail_prevents_infinite_loop():
    calls = {"count": 0}

    def infinite_tool_responder(schema, messages):
        calls["count"] += 1
        return SubAgentDecision(
            type="tool_calls",
            tool_calls=[ToolCallItem(name="weather", arguments_json='{"lat": 17.9, "lon": 79.5}')],
        )

    llm = FakeStructuredChatModel(responder=infinite_tool_responder)
    agent = AgrifactAgent(llm, SAMPLE_TOOLS, lambda n, a: "29C clear", max_steps=3)
    result = agent.run("Weather in Warangal")

    assert result["step_count"] == 3
    assert result["last_response"]["type"] == "final_response"
    assert "29C clear" in result["last_response"]["response"]


def test_orchestrator_routes_to_financial_and_sets_agent_used():
    def responder(schema, messages):
        if schema is TitleDescription:
            return TitleDescription(title="Loan EMI Query", description="Farmer asks about EMI calculation.")
        if schema is GuardrailDecision:
            return GuardrailDecision(passed=True)
        if schema is SubAgentDecision:
            has_tool_msg = any(
                "[Tool Results]" in str(m.get("content") if isinstance(m, dict) else getattr(m, "content", ""))
                for m in messages
            )
            if not has_tool_msg:
                return SubAgentDecision(
                    type="tool_calls",
                    tool_calls=[ToolCallItem(name="code_interpreter", arguments_json='{"code": "print(10138.2)"}')],
                )
            return SubAgentDecision(type="final_response", response="EMI is 10138.20 per month.")
        if schema is OrchestratorDecision:
            last_content = messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content
            if "financial_agent provided this information" in last_content:
                return OrchestratorDecision(
                    type="final_response",
                    response="Your monthly EMI for a 5 lakh loan is ₹10,138.20.",
                )
            return OrchestratorDecision(
                type="agent_call",
                agent="financial_agent",
                query="Calculate EMI for 5 lakh loan",
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    fake_llm = FakeStructuredChatModel(responder=responder)
    convo = ConversationalAgent(
        model_name="gemini-3.8-flash",
        tool_descriptions=SAMPLE_TOOLS,
        tool_executor_func=lambda n, a: "10138.2",
        llm=fake_llm,
    )
    out = convo.run_chat("Calculate EMI for 5 lakh loan", [], None, new_conversation=True)

    assert out["agent_used"] == "financial"
    assert "10,138.20" in out["response"]
    assert out["title"] == "Loan EMI Query"


def test_orchestrator_direct_greeting_stays_conversational():
    def responder(schema, messages):
        if schema is OrchestratorDecision:
            return OrchestratorDecision(type="final_response", response="Hello! How can I help your farm?")
        if schema is TitleDescription:
            return TitleDescription(title="Farmer Greeting", description="Initial greeting.")
        raise AssertionError(f"Unexpected schema: {schema}")

    fake_llm = FakeStructuredChatModel(responder=responder)
    convo = ConversationalAgent(
        model_name="gemini-3.8-flash",
        tool_descriptions=SAMPLE_TOOLS,
        tool_executor_func=lambda n, a: "",
        llm=fake_llm,
        enable_llm_guardrail=False,
    )
    out = convo.run_chat("Hello", [], None, new_conversation=True)
    assert out["agent_used"] == "conversational"
    assert out["response"] == "Hello! How can I help your farm?"


def test_guardrail_self_reflection_fixes_wrong_language_on_retry():
    orchestrator_attempts = {"n": 0}

    def responder(schema, messages):
        if schema is OrchestratorDecision:
            orchestrator_attempts["n"] += 1
            if orchestrator_attempts["n"] == 1:
                # Wrongly answers in English to a Telugu user query
                return OrchestratorDecision(
                    type="final_response",
                    response="You should use balanced NPK fertilizer for cotton.",
                )
            # Corrected Telugu response after guardrail feedback
            return OrchestratorDecision(
                type="final_response",
                response="పత్తి పంటకు సమతుల్య NPK ఎరువులు వాడండి.",
            )
        if schema is GuardrailDecision:
            return GuardrailDecision(passed=True)
        raise AssertionError(f"Unexpected schema: {schema}")

    fake_llm = FakeStructuredChatModel(responder=responder)
    convo = ConversationalAgent(
        model_name="gemini-3.8-flash",
        tool_descriptions=SAMPLE_TOOLS,
        tool_executor_func=lambda n, a: "",
        llm=fake_llm,
        enable_llm_guardrail=False,
    )
    out = convo.run_chat("నా పత్తి పంటకు ఏ ఎరువు వాడాలి?", [], None, new_conversation=False)
    assert orchestrator_attempts["n"] == 2
    assert "పత్తి" in out["response"]


def test_rate_limit_fallback_from_primary_to_secondary():
    class RateLimitedLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "rate-limited"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("429 ResourceExhausted")

        def with_structured_output(self, schema, **kwargs):
            def _boom(_messages, config=None):
                raise RuntimeError("429 ResourceExhausted")

            return RunnableLambda(_boom)

    fallback = FakeStructuredChatModel(
        responder=lambda schema, msgs: (
            TitleDescription(title="Fallback Worked", description="Recovered via fallback.")
            if schema is TitleDescription
            else "Fallback text response"
        )
    )

    td = invoke_structured(
        primary_llm=RateLimitedLLM(),
        schema=TitleDescription,
        messages=[{"role": "user", "content": "test"}],
        fallback_llm=fallback,
    )
    assert td.title == "Fallback Worked"

    txt = invoke_text(
        primary_llm=RateLimitedLLM(),
        messages=[{"role": "user", "content": "test"}],
        fallback_llm=fallback,
    )
    assert txt == "Fallback text response"


def test_summary_service_structured_artefacts_and_conditional_langfuse(monkeypatch):
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    assert get_langfuse_callbacks() == []

    fake_llm = FakeStructuredChatModel(
        responder=lambda schema, msgs: (
            ArtefactList(
                artefacts=[
                    ArtefactItem(
                        artefact_name="User_Crop",
                        value="Cotton",
                        type="user_attribute",
                        source="User Message",
                    )
                ]
            )
            if schema is ArtefactList
            else "Summary text"
        )
    )
    service = ArtefactSummaryService("gemini-3.8-flash", llm=fake_llm)
    arts = service.get_artefacts([{"role": "user", "content": "I grow cotton"}])
    assert arts == [
        {
            "artefact_name": "User_Crop",
            "value": "Cotton",
            "type": "user_attribute",
            "source": "User Message",
        }
    ]
    assert service.get_summary([{"role": "user", "content": "I grow cotton"}]) == "Summary text"


def test_fastapi_chat_propagates_agent_used_and_artefacts(monkeypatch):
    def responder(schema, messages):
        if schema is OrchestratorDecision:
            last = messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content
            if "agrifact_agent provided this information" in last:
                return OrchestratorDecision(type="final_response", response="Warangal weather is 30C and clear.")
            return OrchestratorDecision(type="agent_call", agent="agrifact_agent", query="Weather in Warangal")
        if schema is SubAgentDecision:
            return SubAgentDecision(type="final_response", response="30C and clear.")
        if schema is GuardrailDecision:
            return GuardrailDecision(passed=True)
        if schema is TitleDescription:
            return TitleDescription(title="Warangal Weather", description="Weather inquiry.")
        if schema is ArtefactList:
            return ArtefactList(
                artefacts=[
                    ArtefactItem(
                        artefact_name="User_District",
                        value="Warangal",
                        type="location_status",
                        source="User Message",
                    )
                ]
            )
        return "Take precaution for cotton in Warangal."

    fake_llm = FakeStructuredChatModel(responder=responder)
    mock_redis = MagicMock()
    mock_redis.get_conversation_context.return_value = ([], None)
    mock_redis.save_new_messages.return_value = True

    monkeypatch.setattr(
        main,
        "conversational_agent",
        ConversationalAgent("gemini-3.8-flash", SAMPLE_TOOLS, lambda n, a: "ok", llm=fake_llm),
    )
    monkeypatch.setattr(main, "summary_service", ArtefactSummaryService("gemini-3.8-flash", llm=fake_llm))
    monkeypatch.setattr(main, "notification_service", NotificationService("gemini-3.8-flash", llm=fake_llm))
    monkeypatch.setattr(main, "redis_manager", mock_redis)
    monkeypatch.setenv("REQUIRE_AUTH", "false")

    client = TestClient(main.app)
    res = client.post("/chat", json={"query": "Weather in Warangal", "user_id": "u1", "conversation_id": "c1"})
    assert res.status_code == 200
    body = res.json()
    assert body["success"] is True
    assert body["agent_used"] == "agrifact"
    assert "30C" in body["response"]

    art_res = client.post("/conversation/artefacts", json={"messages": [{"role": "user", "content": "I am in Warangal"}]})
    assert art_res.status_code == 200
    assert art_res.json()["artefacts"][0]["value"] == "Warangal"

    notif_res = client.post(
        "/notification",
        json={
            "user_id": "u1",
            "conversation_id": "c1",
            "artefacts": art_res.json()["artefacts"],
            "event_article": "Heat advisory in Warangal",
        },
    )
    assert notif_res.status_code == 200
    assert notif_res.json()["success"] is True
