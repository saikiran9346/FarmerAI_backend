"""Automated tests for Phase B: async LangGraph, SSE streaming, async Redis SET index, and Open-Meteo fallback."""

import asyncio
import json
import os
import sys
from typing import Any, Dict, List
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
from agents.summary_service import ArtefactSummaryService
from services.background_tasks import update_conversation_summary_task
from services.redis_conversation_manager import AsyncRedisConversationManager
from tests.test_phase_a import FakeStructuredChatModel, SAMPLE_TOOLS
from utils.base import SubAgentDecision, ToolCallItem
from utils.tool_utils import tool_executor


class FakeAsyncRedis:
    """In-memory async Redis double that forbids O(N) KEYS scans."""

    def __init__(self):
        self.strings: Dict[str, str] = {}
        self.lists: Dict[str, List[str]] = {}
        self.sets: Dict[str, set] = {}

    async def ping(self):
        return True

    async def keys(self, *_args, **_kwargs):
        raise AssertionError("KEYS command must never be called; use SET indexing!")

    async def get(self, key: str):
        return self.strings.get(key)

    async def set(self, key: str, value: str, ex: int = None):
        self.strings[key] = value
        return True

    async def smembers(self, key: str):
        return set(self.sets.get(key, set()))

    async def srem(self, key: str, *members):
        s = self.sets.setdefault(key, set())
        removed = 0
        for m in members:
            if m in s:
                s.remove(m)
                removed += 1
        return removed

    def pipeline(self):
        return _FakeAsyncPipeline(self)


class _FakeAsyncPipeline:
    def __init__(self, store: FakeAsyncRedis):
        self.store = store
        self.ops: List[Any] = []

    def lrange(self, key: str, start: int, end: int):
        def _op():
            lst = self.store.lists.get(key, [])
            if start < 0:
                return lst[start:] if end == -1 else lst[start : end + 1]
            return lst[start:] if end == -1 else lst[start : end + 1]

        self.ops.append(_op)
        return self

    def get(self, key: str):
        self.ops.append(lambda: self.store.strings.get(key))
        return self

    def rpush(self, key: str, value: str):
        self.ops.append(lambda: self.store.lists.setdefault(key, []).append(value))
        return self

    def ltrim(self, key: str, start: int, end: int):
        def _op():
            lst = self.store.lists.get(key, [])
            if start < 0 and end == -1:
                self.store.lists[key] = lst[start:]
            return True

        self.ops.append(_op)
        return self

    def expire(self, _key: str, _ttl: int):
        self.ops.append(lambda: True)
        return self

    def set(self, key: str, value: str, ex: int = None):
        def _op():
            self.store.strings[key] = value
            return True

        self.ops.append(_op)
        return self

    def sadd(self, key: str, *members):
        def _op():
            s = self.store.sets.setdefault(key, set())
            for m in members:
                s.add(m)
            return len(members)

        self.ops.append(_op)
        return self

    def srem(self, key: str, *members):
        def _op():
            s = self.store.sets.setdefault(key, set())
            for m in members:
                s.discard(m)
            return True

        self.ops.append(_op)
        return self

    def exists(self, key: str):
        self.ops.append(lambda: 1 if (key in self.store.lists or key in self.store.strings) else 0)
        return self

    def delete(self, *keys):
        def _op():
            count = 0
            for k in keys:
                if k in self.store.lists:
                    del self.store.lists[k]
                    count += 1
                if k in self.store.strings:
                    del self.store.strings[k]
                    count += 1
            return count

        self.ops.append(_op)
        return self

    async def execute(self):
        return [op() for op in self.ops]


def test_async_redis_manager_set_indexing_and_sliding_window():
    async def _run():
        fake = FakeAsyncRedis()
        mgr = AsyncRedisConversationManager(redis_client=fake)
        assert await mgr.ping() is True

        # Save 12 messages to c1 -> trims to last 10
        msgs = [{"role": "user", "content": f"m{i}"} for i in range(12)]
        assert await mgr.save_new_messages("u1", "c1", msgs) is True
        assert await mgr.save_new_messages("u1", "c2", [{"role": "user", "content": "hi"}]) is True

        history, summary = await mgr.get_conversation_context("u1", "c1")
        assert len(history) == 10
        assert history[0]["content"] == "m2"
        assert summary is None

        convs = set(await mgr.get_user_conversations("u1"))
        assert convs == {"c1", "c2"}

        # Simulate TTL expiration of c2 -> get_user_conversations prunes stale SET entry
        del fake.lists["conversation:u1:c2:messages"]
        assert await mgr.get_user_conversations("u1") == ["c1"]
        assert "c2" not in fake.sets["user:u1:conversations"]

        assert await mgr.delete_conversation("u1", "c1") is True
        assert await mgr.get_user_conversations("u1") == []

    asyncio.run(_run())


def test_async_agent_execution_and_background_summary():
    async def _run():
        async def async_tool_exec(name: str, args: Dict[str, Any]) -> str:
            await asyncio.sleep(0)
            return "10138.20"

        def responder(schema, messages):
            if schema is OrchestratorDecision:
                last = messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content
                if "financial_agent provided this information" in last:
                    return OrchestratorDecision(type="final_response", response="EMI is Rs 10,138.20.")
                return OrchestratorDecision(type="agent_call", agent="financial_agent", query="EMI 5L")
            if schema is SubAgentDecision:
                has_tool = any("[Tool Results]" in str(m.get("content", "")) for m in messages)
                if not has_tool:
                    return SubAgentDecision(
                        type="tool_calls",
                        tool_calls=[ToolCallItem(name="code_interpreter", arguments_json='{"code": "print(10138.2)"}')],
                    )
                return SubAgentDecision(type="final_response", response="10138.20")
            if schema is GuardrailDecision:
                return GuardrailDecision(passed=True)
            if schema is TitleDescription:
                return TitleDescription(title="Loan EMI", description="EMI calc")
            return "Rolling summary updated."

        fake_llm = FakeStructuredChatModel(responder=responder)
        convo = ConversationalAgent("gemini-3.5-flash-lite", SAMPLE_TOOLS, async_tool_exec, llm=fake_llm)
        out = await convo.arun_chat("EMI for 5 lakh?", [], None, new_conversation=True)
        assert out["agent_used"] == "financial"
        assert "10,138.20" in out["response"]

        # Test async background summary task
        fake = FakeAsyncRedis()
        mgr = AsyncRedisConversationManager(redis_client=fake)
        await mgr.save_new_messages("u1", "c1", [{"role": "user", "content": f"m{i}"} for i in range(9)])
        summ = ArtefactSummaryService("gemini-3.5-flash-lite", llm=fake_llm)
        await update_conversation_summary_task(mgr, summ, "u1", "c1")
        assert await mgr.get_conversation_summary("u1", "c1") == "Rolling summary updated."

    asyncio.run(_run())


def test_weather_tool_falls_back_to_open_meteo_when_mcp_fails(monkeypatch):
    def broken_ws(*_args, **_kwargs):
        raise ConnectionError("MCP 404")

    class FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def get(self, url, params=None):
            if "geocoding-api.open-meteo.com" in url:
                return FakeResp({"results": [{"latitude": 17.97, "longitude": 79.59, "name": "Warangal", "admin1": "Telangana", "country": "India"}]})
            return FakeResp({"current": {"temperature_2m": 31.5, "relative_humidity_2m": 60}, "daily": {"precipitation_sum": [2.0, 0.0, 0.0]}})

    monkeypatch.setattr("utils.tool_utils.websockets.connect", broken_ws)
    monkeypatch.setattr("utils.tool_utils.httpx.AsyncClient", FakeAsyncClient)

    res = asyncio.run(tool_executor("weather", {"location": "Warangal"}))
    data = json.loads(res)
    assert data["source"] == "open-meteo-live"
    assert "Warangal" in data["location"]
    assert data["current"]["temperature_2m"] == 31.5


def test_sse_chat_stream_endpoint_emits_status_tokens_and_done(monkeypatch):
    def responder(schema, messages):
        if schema is OrchestratorDecision:
            last = messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content
            if "agrifact_agent provided this information" in last:
                return OrchestratorDecision(
                    type="final_response",
                    response="Warangal has clear skies at 31C today for your cotton crop.",
                )
            return OrchestratorDecision(type="agent_call", agent="agrifact_agent", query="Weather in Warangal")
        if schema is SubAgentDecision:
            return SubAgentDecision(type="final_response", response="31C and clear.")
        if schema is GuardrailDecision:
            return GuardrailDecision(passed=True)
        if schema is TitleDescription:
            return TitleDescription(title="Warangal Weather", description="Crop weather check.")
        return "ok"

    fake_llm = FakeStructuredChatModel(responder=responder)
    fake_redis = FakeAsyncRedis()
    async_mgr = AsyncRedisConversationManager(redis_client=fake_redis)

    monkeypatch.setattr(
        main,
        "conversational_agent",
        ConversationalAgent("gemini-3.5-flash-lite", SAMPLE_TOOLS, lambda n, a: "ok", llm=fake_llm),
    )
    monkeypatch.setattr(main, "summary_service", ArtefactSummaryService("gemini-3.5-flash-lite", llm=fake_llm))
    monkeypatch.setattr(main, "notification_service", NotificationService("gemini-3.5-flash-lite", llm=fake_llm))
    monkeypatch.setattr(main, "redis_manager", async_mgr)
    monkeypatch.setenv("REQUIRE_AUTH", "false")

    client = TestClient(main.app)
    res = client.post("/chat/stream", json={"query": "Weather in Warangal?", "user_id": "u1", "conversation_id": "c_stream"})
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")

    body = res.text
    assert "event: status" in body
    assert "event: token" in body
    assert "event: done" in body
    assert '"agent_used": "agrifact"' in body

    # Verify streamed conversation was saved into async Redis
    hist, _ = asyncio.run(async_mgr.get_conversation_context("u1", "c_stream"))
    assert len(hist) == 2
