"""Automated tests for Phase C: durable SQLAlchemy store, L1/L2 hybrid memory, profile injection, and WeatherAlertWorker."""

import asyncio
import json
import os
import sys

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
from services.alert_worker import WeatherAlertWorker
from services.database import DurableMemoryStore
from services.memory_coordinator import HybridMemoryManager
from services.redis_conversation_manager import AsyncRedisConversationManager
from tests.test_phase_a import FakeStructuredChatModel, SAMPLE_TOOLS
from tests.test_phase_b import FakeAsyncRedis


def test_hybrid_memory_recovers_after_redis_ttl_expiry_and_works_without_redis(tmp_path):
    db_file = tmp_path / "test_hybrid.db"

    async def _run():
        db = DurableMemoryStore(f"sqlite+aiosqlite:///{db_file.as_posix()}")
        await db.init_db()
        fake_redis = FakeAsyncRedis()
        l1 = AsyncRedisConversationManager(redis_client=fake_redis)
        hybrid = HybridMemoryManager(redis_manager=l1, db_store=db)

        await hybrid.save_new_messages(
            "u1",
            "conv_1",
            [
                {"role": "user", "content": "I grow cotton in Warangal", "timestamp": "t1"},
                {"role": "assistant", "content": "Got it!", "timestamp": "t2"},
            ],
            title="Cotton Inquiry",
            description="Cotton details",
            agent_used="conversational",
        )
        await hybrid.update_conversation_summary("u1", "conv_1", "Farmer grows cotton in Warangal.")

        # Simulate 24h Redis expiration wiping L1 keys
        fake_redis.lists.clear()
        fake_redis.strings.clear()

        # Hybrid manager recovers from L2 DB and re-hydrates L1 Redis
        msgs, summ = await hybrid.get_conversation_context("u1", "conv_1")
        assert len(msgs) == 2
        assert msgs[0]["content"] == "I grow cotton in Warangal"
        assert summ == "Farmer grows cotton in Warangal."
        assert len(fake_redis.lists.get("conversation:u1:conv_1:messages", [])) == 2

        # Also test DB-only mode (redis_manager=None)
        db_only = HybridMemoryManager(redis_manager=None, db_store=db)
        assert await db_only.get_user_conversations("u1") == ["conv_1"]
        assert await db_only.delete_conversation("u1", "conv_1") is True
        assert await db_only.get_user_conversations("u1") == []

        await db.close()

    asyncio.run(_run())


def test_persistent_farmer_profile_injected_into_new_conversation(tmp_path, monkeypatch):
    db_file = tmp_path / "test_profile.db"
    seen_system_prompts = []

    def responder(schema, messages):
        if schema is OrchestratorDecision:
            sys_msg = messages[0]["content"] if isinstance(messages[0], dict) else messages[0].content
            seen_system_prompts.append(sys_msg)
            return OrchestratorDecision(type="final_response", response="For your 6 acres of cotton in Warangal, apply balanced NPK.")
        if schema is GuardrailDecision:
            return GuardrailDecision(passed=True)
        if schema is TitleDescription:
            return TitleDescription(title="Fertilizer Advice", description="Cotton nutrition guidance.")
        return "Alert text"

    fake_llm = FakeStructuredChatModel(responder=responder)

    async def _seed_and_setup():
        db = DurableMemoryStore(f"sqlite+aiosqlite:///{db_file.as_posix()}")
        await db.init_db()
        await db.upsert_farmer_profile(
            "u_farmer",
            [
                {"artefact_name": "User_Crop", "value": "Cotton"},
                {"artefact_name": "User_Land_Size", "value": "6 acres"},
                {"artefact_name": "User_District", "value": "Warangal"},
                {"artefact_name": "User_Loan_Amount", "value": "5 lakh"},
            ],
        )
        return db

    db = asyncio.run(_seed_and_setup())
    hybrid = HybridMemoryManager(redis_manager=None, db_store=db)

    monkeypatch.setattr(
        main,
        "conversational_agent",
        ConversationalAgent("gemini-3.5-flash-lite", SAMPLE_TOOLS, lambda n, a: "ok", llm=fake_llm),
    )
    monkeypatch.setattr(main, "summary_service", ArtefactSummaryService("gemini-3.5-flash-lite", llm=fake_llm))
    monkeypatch.setattr(main, "notification_service", NotificationService("gemini-3.5-flash-lite", llm=fake_llm))
    monkeypatch.setattr(main, "db_store", db)
    monkeypatch.setattr(main, "redis_manager", hybrid)
    monkeypatch.setenv("REQUIRE_AUTH", "false")

    client = TestClient(main.app)

    # Brand new conversation should receive persisted profile in system prompt
    res = client.post(
        "/chat",
        json={"query": "What fertilizer should I apply?", "user_id": "u_farmer", "conversation_id": "brand_new_conv"},
    )
    assert res.status_code == 200
    assert res.json()["success"] is True
    assert seen_system_prompts
    assert "Cotton" in seen_system_prompts[0]
    assert "Warangal" in seen_system_prompts[0]
    assert "6 acres" in seen_system_prompts[0]

    prof_res = client.get("/profile/u_farmer")
    assert prof_res.status_code == 200
    assert prof_res.json()["profile"]["district"] == "Warangal"

    asyncio.run(db.close())


def test_weather_alert_worker_deduplicates_districts_and_cooldowns(tmp_path, monkeypatch):
    db_file = tmp_path / "test_alerts.db"
    weather_calls = []

    async def fake_weather(args):
        loc = args["location"]
        weather_calls.append(loc)
        if loc == "Warangal":
            return json.dumps(
                {
                    "current": {"temperature_2m": 29, "relative_humidity_2m": 82, "wind_speed_10m": 18, "precipitation": 4.2, "weather_code": 61},
                    "daily_3day_forecast": {"precipitation_probability_max": [80, 60, 20], "precipitation_sum": [18.0, 6.0, 0.0], "temperature_2m_max": [31, 30, 32], "temperature_2m_min": [22, 21, 21]},
                }
            )
        return json.dumps(
            {
                "current": {"temperature_2m": 26, "relative_humidity_2m": 45, "wind_speed_10m": 8, "precipitation": 0.0, "weather_code": 0},
                "daily_3day_forecast": {"precipitation_probability_max": [5, 10, 5], "precipitation_sum": [0.0, 0.0, 0.0], "temperature_2m_max": [29, 30, 30], "temperature_2m_min": [18, 19, 19]},
            }
        )

    fake_llm = FakeStructuredChatModel(
        responder=lambda schema, msgs: "Heavy rain expected in Warangal; inspect drainage for your cotton fields."
    )

    async def _run():
        db = DurableMemoryStore(f"sqlite+aiosqlite:///{db_file.as_posix()}")
        await db.init_db()
        await db.upsert_farmer_profile("f1", [{"artefact_name": "User_District", "value": "Warangal"}, {"artefact_name": "User_Crop", "value": "Cotton"}])
        await db.upsert_farmer_profile("f2", [{"artefact_name": "User_District", "value": "Warangal"}, {"artefact_name": "User_Crop", "value": "Paddy"}])
        await db.upsert_farmer_profile("f3", [{"artefact_name": "User_District", "value": "Kurnool"}, {"artefact_name": "User_Crop", "value": "Groundnut"}])

        notif = NotificationService("gemini-3.5-flash-lite", llm=fake_llm)
        worker = WeatherAlertWorker(db_store=db, notification_service=notif, weather_fetcher=fake_weather)

        alerts = await worker.run_once(force=False)
        # Fetched once per unique district (Warangal + Kurnool), alerted both Warangal farmers, skipped mild Kurnool
        assert sorted(weather_calls) == ["Kurnool", "Warangal"]
        assert len(alerts) == 2

        # Cooldown prevents duplicate alerts on next poll
        second_run = await worker.run_once(force=False)
        assert second_run == []

        # Alert endpoints
        f1_alerts = await db.get_user_alerts("f1")
        assert len(f1_alerts) == 1
        assert f1_alerts[0]["is_read"] is False
        assert await db.mark_alert_read("f1", f1_alerts[0]["id"]) is True
        assert (await db.get_user_alerts("f1", unread_only=True)) == []

        await db.close()

    asyncio.run(_run())


def test_email_alert_service_and_worker_delivery_with_firebase_email(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from services.email_service import EmailAlertService

    db_file = tmp_path / "test_email_alerts.db"
    sent_payloads = []

    class FakeResp:
        status_code = 200
        text = '{"id": "email_123"}'

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, url, headers=None, json=None):
            sent_payloads.append({"url": url, "headers": headers, "json": json})
            return FakeResp()

    monkeypatch.setenv("RESEND_API_KEY", "re_test_key")
    monkeypatch.setattr("services.email_service.httpx.AsyncClient", FakeAsyncClient)

    async def fake_weather(_args):
        return json.dumps(
            {
                "current": {"temperature_2m": 30, "relative_humidity_2m": 80, "wind_speed_10m": 20, "precipitation": 3.0, "weather_code": 61},
                "daily_3day_forecast": {"precipitation_probability_max": [75, 50, 10], "precipitation_sum": [15.0, 5.0, 0.0], "temperature_2m_max": [31, 30, 32], "temperature_2m_min": [22, 21, 22]},
            }
        )

    fake_llm = FakeStructuredChatModel(
        responder=lambda schema, msgs: "Heavy rain expected in Warangal; protect your cotton crop."
    )

    async def _setup():
        db = DurableMemoryStore(f"sqlite+aiosqlite:///{db_file.as_posix()}")
        await db.init_db()
        await db.upsert_farmer_profile(
            "u_mail",
            [{"artefact_name": "User_District", "value": "Warangal"}, {"artefact_name": "User_Crop", "value": "Cotton"}],
            email="farmer@example.com",
        )
        return db

    db = asyncio.run(_setup())
    email_svc = EmailAlertService()
    notif = NotificationService("gemini-3.5-flash-lite", llm=fake_llm)
    worker = WeatherAlertWorker(
        db_store=db,
        notification_service=notif,
        weather_fetcher=fake_weather,
        email_service=email_svc,
    )

    # First run sends real Resend email
    created = asyncio.run(worker.run_once(target_user_id="u_mail", force=True))
    assert len(created) == 1
    assert created[0]["email_sent"] is True
    assert created[0]["email_provider"] == "resend"
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["json"]["to"] == ["farmer@example.com"]
    assert "Warangal" in sent_payloads[0]["json"]["subject"]

    # Test toggling off via FastAPI endpoint with verified Firebase claims
    monkeypatch.setattr(main, "db_store", db)
    monkeypatch.setattr(main, "alert_worker", worker)
    monkeypatch.setattr(main, "email_service", email_svc)
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "farmerai-8cb32")
    monkeypatch.setattr(
        "utils.auth.google_id_token.verify_firebase_token",
        MagicMock(return_value={"user_id": "u_mail", "email": "farmer@example.com"}),
    )

    client = TestClient(main.app)
    headers = {"Authorization": "Bearer valid.jwt"}
    toggle_res = client.post("/profile/u_mail/email-alerts", json={"enabled": False}, headers=headers)
    assert toggle_res.status_code == 200
    assert toggle_res.json()["profile"]["email_alerts_enabled"] is False

    # Refresh after disabling should save in-app alert WITHOUT sending email
    refresh_res = client.post("/alerts/u_mail/refresh", headers=headers)
    assert refresh_res.status_code == 200
    assert refresh_res.json()["email_sent"] is False
    assert len(sent_payloads) == 1

    asyncio.run(db.close())
