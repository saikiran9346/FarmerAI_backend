"""Automated tests for Phase E: multimodal crop image diagnosis & payload safeguards."""

import asyncio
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
from services.database import DurableMemoryStore
from services.memory_coordinator import HybridMemoryManager
from tests.test_phase_a import FakeStructuredChatModel, SAMPLE_TOOLS


def test_crop_image_upload_routes_to_agrifact_and_avoids_storing_base64(tmp_path, monkeypatch):
    db_file = tmp_path / "test_vision.db"
    captured_vision_messages = []

    def responder(schema, messages):
        if schema is None:
            # Multimodal HumanMessage passed to AgrifactAgent.aanalyze_image()
            captured_vision_messages.append(messages)
            return "Likely Early Blight on cotton/tomato leaf. Use neem oil spray and consult an agricultural officer."
        if schema is OrchestratorDecision:
            return OrchestratorDecision(
                type="final_response",
                response="Early blight symptoms detected. Spray neem oil and confirm dosage with your local agri officer.",
            )
        if schema is GuardrailDecision:
            return GuardrailDecision(passed=True)
        if schema is TitleDescription:
            return TitleDescription(title="Leaf Disease Check", description="Uploaded leaf diagnosis.")
        return "ok"

    fake_llm = FakeStructuredChatModel(responder=responder)

    async def _init_db():
        db = DurableMemoryStore(f"sqlite+aiosqlite:///{db_file.as_posix()}")
        await db.init_db()
        return db

    db = asyncio.run(_init_db())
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
    fake_data_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

    res = client.post(
        "/chat",
        json={
            "query": "What is wrong with this leaf?",
            "user_id": "u_img",
            "conversation_id": "conv_img",
            "image_data": fake_data_url,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["success"] is True
    assert body["agent_used"] == "agrifact"
    assert "blight" in body["response"].lower()

    # Verify multimodal image_url block reached vision model
    assert len(captured_vision_messages) == 1
    human_msg = captured_vision_messages[0][0]
    assert any(
        isinstance(part, dict) and part.get("type") == "image_url" and part["image_url"]["url"] == fake_data_url
        for part in human_msg.content
    )

    # Verify raw base64 string is NOT stored in DB history
    hist, _ = asyncio.run(hybrid.get_conversation_context("u_img", "conv_img"))
    assert len(hist) == 2
    assert hist[0]["content"].startswith("[Uploaded crop image]")
    assert "data:image/png;base64" not in hist[0]["content"]

    # Reject oversized payloads (> 8 MB)
    huge = client.post(
        "/chat",
        json={
            "query": "Check leaf",
            "user_id": "u_img",
            "conversation_id": "conv_img",
            "image_data": "x" * 8_000_001,
        },
    )
    assert huge.status_code == 400

    asyncio.run(db.close())
