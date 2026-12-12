"""FastAPI service for FarmerAI / CapOne Agents (Async + Two-Tier Memory + Background Alerts)."""

import asyncio
from contextlib import asynccontextmanager
import inspect
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

# Ensure UTF-8 output encoding on Windows for currency symbols (like ₹) and emojis
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agents.convo_agent import ConversationalAgent
from agents.notification_service import NotificationService
from agents.summary_service import ArtefactSummaryService
from config import AgentConfig
from services.alert_worker import WeatherAlertWorker
from services.background_tasks import (
    extract_and_persist_profile_task,
    update_conversation_summary_task,
)
from services.database import DurableMemoryStore
from services.email_service import EmailAlertService
from services.memory_coordinator import HybridMemoryManager
from services.redis_conversation_manager import AsyncRedisConversationManager
from utils.auth import resolve_authorized_user_id, verify_firebase_claims, verify_firebase_token
from utils.tool_utils import tool_executor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global service singletons
conversational_agent: Optional[ConversationalAgent] = None
summary_service: Optional[ArtefactSummaryService] = None
notification_service: Optional[NotificationService] = None
redis_manager: Optional[Any] = None
db_store: Optional[DurableMemoryStore] = None
alert_worker: Optional[WeatherAlertWorker] = None
email_service: Optional[EmailAlertService] = None


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def _load_farmer_profile(user_id: str) -> Optional[Dict[str, Any]]:
    if redis_manager is not None and hasattr(redis_manager, "get_farmer_profile"):
        try:
            res = await _maybe_await(redis_manager.get_farmer_profile(user_id))
            if isinstance(res, dict):
                return res
        except Exception:
            pass
    if db_store is not None:
        return await db_store.get_farmer_profile(user_id)
    return None


async def _save_turn(
    user_id: str,
    conversation_id: str,
    new_messages: List[Dict[str, Any]],
    title: Optional[str] = None,
    description: Optional[str] = None,
    agent_used: Optional[str] = None,
) -> bool:
    if isinstance(redis_manager, HybridMemoryManager):
        return await redis_manager.save_new_messages(
            user_id,
            conversation_id,
            new_messages,
            title=title,
            description=description,
            agent_used=agent_used,
        )
    return bool(await _maybe_await(redis_manager.save_new_messages(user_id, conversation_id, new_messages)))


async def _sync_verified_email(user_id: str, email: Optional[str]) -> None:
    """Persist verified Firebase user email on first login/chat if not already stored."""
    if not email or db_store is None:
        return
    try:
        prof = await db_store.get_farmer_profile(user_id)
        if not prof or not prof.get("email"):
            await db_store.set_email_alert_preferences(user_id, email=email)
    except Exception as exc:
        logger.debug("Email sync skipped for %s: %s", user_id, exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize agents, durable DB, optional L1 Redis, email service, and alert worker."""
    global conversational_agent, summary_service, notification_service, redis_manager, db_store, alert_worker, email_service

    l1_redis: Optional[AsyncRedisConversationManager] = None
    try:
        logger.info("Starting CapOne Agents service...")
        config = AgentConfig.from_env()
        logger.info("Using model: %s (fallback: %s)", config.model_name, config.fallback_model_name)

        tool_descriptions = await config.fetch_tools()
        logger.info("Loaded %d tools: %s", len(tool_descriptions), [t["name"] for t in tool_descriptions])

        conversational_agent = ConversationalAgent(
            model_name=config.model_name,
            tool_descriptions=tool_descriptions,
            tool_executor_func=tool_executor,
            fallback_model_name=config.fallback_model_name,
            max_output_tokens=config.max_output_tokens,
        )
        summary_service = ArtefactSummaryService(
            model_name=config.model_name,
            fallback_model_name=config.fallback_model_name,
            max_output_tokens=config.max_output_tokens,
        )
        notification_service = NotificationService(
            model_name=config.model_name,
            fallback_model_name=config.fallback_model_name,
            max_output_tokens=config.max_output_tokens,
        )

        # L2 Durable SQLite / PostgreSQL store
        db_store = DurableMemoryStore()
        await db_store.init_db()

        # L1 Fast Redis hot cache (gracefully degrades to DB-only if Redis is unreachable)
        try:
            candidate_redis = AsyncRedisConversationManager()
            await candidate_redis.ping()
            l1_redis = candidate_redis
            logger.info("Async Redis L1 cache connected")
        except Exception as redis_exc:
            logger.warning("Redis unavailable (%s); running in durable DB-only mode.", redis_exc)
            l1_redis = None

        redis_manager = HybridMemoryManager(redis_manager=l1_redis, db_store=db_store)

        email_service = EmailAlertService()
        logger.info(
            "EmailAlertService initialized (configured=%s, provider=%s)",
            email_service.is_configured,
            email_service.active_provider,
        )

        # Autonomous background weather alert worker
        alert_worker = WeatherAlertWorker(
            db_store=db_store,
            notification_service=notification_service,
            email_service=email_service,
        )
        if os.getenv("ENABLE_ALERT_WORKER", "true").lower() == "true":
            alert_worker.start()

        logger.info("CapOne Agents service started successfully!")
    except Exception as exc:
        logger.error("Failed to start service: %s", exc)
        raise

    yield

    if alert_worker is not None:
        await alert_worker.stop()
    if l1_redis is not None:
        await l1_redis.close()
    if db_store is not None:
        await db_store.close()


app = FastAPI(
    title="CapOne Agents API",
    description="AI Agent Service for Agricultural and Financial Assistance",
    version="1.2.0",
    lifespan=lifespan,
)

# CORS middleware (restricted to configured frontend origins)
_default_origins = "http://localhost:5173,http://127.0.0.1:5173,https://farmer-ai-frontend.vercel.app"
_allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AgentRequest(BaseModel):
    query: str = Field(..., description="User query/question", min_length=1)
    user_id: Optional[str] = Field(None, description="User's ID")
    conversation_id: Optional[str] = Field(None, description="Conversation identifier")
    session_id: Optional[str] = Field(None, description="Session identifier")
    user_location: Optional[str] = Field(None, description="User's location")
    image_data: Optional[str] = Field(None, description="Optional base64 data URL for crop/leaf image diagnosis")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional context")


class AgentResponse(BaseModel):
    success: bool = Field(...)
    response: str = Field(...)
    agent_used: Optional[str] = Field(None)
    session_id: Optional[str] = Field(None)
    title: Optional[str] = Field(None)
    description: Optional[str] = Field(None)
    error: Optional[str] = Field(None)


class SummaryRequest(BaseModel):
    messages: List[Dict[str, str]] = Field(...)
    previous_summary: Optional[str] = Field(None)
    session_id: Optional[str] = Field(None)


class SummaryResponse(BaseModel):
    success: bool = Field(...)
    summary: str = Field(...)
    session_id: Optional[str] = Field(None)
    error: Optional[str] = Field(None)


class ArtefactsRequest(BaseModel):
    messages: List[Dict[str, str]] = Field(...)
    session_id: Optional[str] = Field(None)


class ArtefactsResponse(BaseModel):
    success: bool = Field(...)
    artefacts: List[Dict[str, Any]] = Field(...)
    session_id: Optional[str] = Field(None)
    error: Optional[str] = Field(None)


class NotificationRequest(BaseModel):
    user_id: str = Field(...)
    conversation_id: str = Field(...)
    artefacts: List[Dict[str, Any]] = Field(...)
    event_article: str = Field(...)
    session_id: Optional[str] = Field(None)


class NotificationResponse(BaseModel):
    success: bool = Field(...)
    notification_message: str = Field(...)
    session_id: Optional[str] = Field(None)
    error: Optional[str] = Field(None)


class EmailAlertPreferenceRequest(BaseModel):
    email: Optional[str] = Field(None, description="Email address for proactive weather alerts")
    enabled: Optional[bool] = Field(None, description="Enable or disable email weather alerts")


class HealthResponse(BaseModel):
    status: str
    message: str
    tools_available: int
    version: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        tools_count = (
            len(conversational_agent.tool_descriptions)
            if conversational_agent is not None
            else len(AgentConfig.from_env()._get_fallback_tools())
        )
        return HealthResponse(
            status="healthy",
            message="CapOne Agents service is running",
            tools_available=tools_count,
            version="1.2.0",
        )
    except Exception as exc:
        logger.error("Health check failed: %s", exc)
        return HealthResponse(
            status="unhealthy",
            message=f"Service error: {exc}",
            tools_available=0,
            version="1.2.0",
        )


@app.post("/chat", response_model=AgentResponse)
async def chat_with_agent(
    request: AgentRequest,
    auth_claims: Optional[Dict[str, Optional[str]]] = Depends(verify_firebase_claims),
):
    """Non-blocking async chat endpoint with persistent profile injection and two-tier memory."""
    global conversational_agent, redis_manager, summary_service

    if not conversational_agent or not redis_manager:
        raise HTTPException(
            status_code=503,
            detail="Agent service not initialized. Please check service health.",
        )

    if request.image_data and len(request.image_data) > 8_000_000:
        raise HTTPException(status_code=400, detail="Uploaded image exceeds maximum allowed size (~6 MB).")

    verified_uid = auth_claims["uid"] if auth_claims else None
    verified_email = auth_claims.get("email") if auth_claims else None
    user_id = resolve_authorized_user_id(verified_uid, request.user_id)
    await _sync_verified_email(user_id, verified_email)
    try:
        conversation_id = request.conversation_id or request.session_id or "default"
        conversation_history, previous_summary = await _maybe_await(
            redis_manager.get_conversation_context(user_id, conversation_id)
        )
        farmer_profile = await _load_farmer_profile(user_id)
        new_conversation = not bool(conversation_history)

        chat_result = await conversational_agent.arun_chat(
            request.query,
            conversation_history,
            previous_summary,
            new_conversation,
            farmer_profile=farmer_profile,
            image_data=request.image_data,
        )
        agent_response = chat_result["response"]
        new_messages = chat_result["new_messages"]
        title = chat_result["title"]
        description = chat_result["description"]
        agent_used = chat_result.get("agent_used", "conversational")

        await _save_turn(user_id, conversation_id, new_messages, title=title, description=description, agent_used=agent_used)

        combined_msgs = list(conversation_history) + list(new_messages)
        if summary_service is not None:
            asyncio.create_task(
                extract_and_persist_profile_task(
                    redis_manager,
                    summary_service,
                    user_id,
                    combined_msgs,
                    email=verified_email,
                )
            )
            if len(combined_msgs) >= 10:
                asyncio.create_task(
                    update_conversation_summary_task(redis_manager, summary_service, user_id, conversation_id)
                )

        return AgentResponse(
            success=True,
            response=agent_response,
            agent_used=agent_used,
            session_id=request.session_id,
            title=title,
            description=description,
        )
    except Exception as exc:
        logger.error("Error processing request: %s", exc)
        return AgentResponse(
            success=False,
            response="I apologize, but I encountered an error processing your request. Please try again.",
            error=str(exc),
            session_id=request.session_id,
        )


def _format_sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/chat/stream")
async def stream_chat_with_agent(
    request: AgentRequest,
    auth_claims: Optional[Dict[str, Optional[str]]] = Depends(verify_firebase_claims),
):
    """Server-Sent Events (SSE) endpoint streaming agent status and response tokens."""
    global conversational_agent, redis_manager, summary_service

    if not conversational_agent or not redis_manager:
        raise HTTPException(
            status_code=503,
            detail="Agent service not initialized. Please check service health.",
        )

    if request.image_data and len(request.image_data) > 8_000_000:
        raise HTTPException(status_code=400, detail="Uploaded image exceeds maximum allowed size (~6 MB).")

    verified_uid = auth_claims["uid"] if auth_claims else None
    verified_email = auth_claims.get("email") if auth_claims else None
    user_id = resolve_authorized_user_id(verified_uid, request.user_id)
    await _sync_verified_email(user_id, verified_email)
    conversation_id = request.conversation_id or request.session_id or "default"

    async def event_generator():
        try:
            conversation_history, previous_summary = await _maybe_await(
                redis_manager.get_conversation_context(user_id, conversation_id)
            )
            farmer_profile = await _load_farmer_profile(user_id)
            new_conversation = not bool(conversation_history)

            async for item in conversational_agent.astream_chat(
                request.query,
                conversation_history,
                previous_summary,
                new_conversation,
                farmer_profile=farmer_profile,
                image_data=request.image_data,
            ):
                ev = item.get("event")
                if ev == "status":
                    yield _format_sse(
                        "status",
                        {
                            "stage": item.get("stage"),
                            "agent": item.get("agent"),
                            "message": item.get("message", ""),
                        },
                    )
                elif ev == "token":
                    yield _format_sse("token", {"text": item.get("text", "")})
                elif ev == "done":
                    data = item["data"]
                    new_messages = data["new_messages"]
                    agent_used = data.get("agent_used", "conversational")
                    await _save_turn(
                        user_id,
                        conversation_id,
                        new_messages,
                        title=data.get("title"),
                        description=data.get("description"),
                        agent_used=agent_used,
                    )

                    combined_msgs = list(conversation_history) + list(new_messages)
                    if summary_service is not None:
                        asyncio.create_task(
                            extract_and_persist_profile_task(
                                redis_manager,
                                summary_service,
                                user_id,
                                combined_msgs,
                                email=verified_email,
                            )
                        )
                        if len(combined_msgs) >= 10:
                            asyncio.create_task(
                                update_conversation_summary_task(redis_manager, summary_service, user_id, conversation_id)
                            )

                    yield _format_sse(
                        "done",
                        {
                            "success": True,
                            "response": data["response"],
                            "agent_used": agent_used,
                            "session_id": request.session_id,
                            "title": data.get("title"),
                            "description": data.get("description"),
                        },
                    )
        except Exception as exc:
            logger.error("Error in SSE chat stream: %s", exc)
            yield _format_sse(
                "error",
                {
                    "success": False,
                    "error": str(exc),
                    "response": "I apologize, but I encountered an error processing your request.",
                },
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/notification", response_model=NotificationResponse)
async def generate_notification(
    request: NotificationRequest,
    verified_uid: Optional[str] = Depends(verify_firebase_token),
):
    """Generate a concise notification from artefacts and an event article."""
    global notification_service
    if not notification_service:
        raise HTTPException(status_code=503, detail="Notification service not initialized. Please check service health.")

    resolve_authorized_user_id(verified_uid, request.user_id)
    try:
        if not isinstance(request.artefacts, list) or not request.event_article:
            raise HTTPException(status_code=400, detail="artefacts (list) and event_article (string) are required")

        notification_message = await notification_service.aget_notification(
            request.artefacts, request.event_article
        )
        return NotificationResponse(
            success=True,
            notification_message=notification_message,
            session_id=request.session_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error generating notification: %s", exc)
        return NotificationResponse(
            success=False,
            notification_message="",
            error=str(exc),
            session_id=request.session_id,
        )


@app.post("/conversation/summary", response_model=SummaryResponse)
async def create_summary(
    request: SummaryRequest,
    verified_uid: Optional[str] = Depends(verify_firebase_token),
):
    """Create a summary of the conversation."""
    global summary_service
    if not summary_service:
        raise HTTPException(status_code=503, detail="Summary service not initialized. Please check service health.")

    try:
        if not request.messages or not isinstance(request.messages, list):
            raise HTTPException(status_code=400, detail="Messages must be a non-empty list of message objects")
        summary = await summary_service.aget_summary(request.messages, request.previous_summary)
        return SummaryResponse(success=True, summary=summary, session_id=request.session_id)
    except Exception as exc:
        logger.error("Error creating summary: %s", exc)
        return SummaryResponse(success=False, summary="", error=str(exc), session_id=request.session_id)


@app.post("/conversation/artefacts", response_model=ArtefactsResponse)
async def get_artefacts(
    request: ArtefactsRequest,
    verified_uid: Optional[str] = Depends(verify_firebase_token),
):
    """Extract structured artefacts from the conversation and persist profile if authenticated."""
    global summary_service
    if not summary_service:
        raise HTTPException(status_code=503, detail="Summary service not initialized. Please check service health.")

    try:
        if not request.messages or not isinstance(request.messages, list):
            raise HTTPException(status_code=400, detail="Messages must be a non-empty list of message objects")

        artefacts_raw = await summary_service.aget_artefacts(request.messages)
        if isinstance(artefacts_raw, str):
            clean_content = artefacts_raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            artefacts = json.loads(clean_content)
        else:
            artefacts = artefacts_raw

        if verified_uid and artefacts and redis_manager is not None and hasattr(redis_manager, "upsert_farmer_profile"):
            try:
                await _maybe_await(redis_manager.upsert_farmer_profile(verified_uid, artefacts))
            except Exception as prof_exc:
                logger.warning("Could not persist extracted artefacts for %s: %s", verified_uid, prof_exc)

        return ArtefactsResponse(success=True, artefacts=artefacts, session_id=request.session_id)
    except Exception as exc:
        logger.error("Error extracting artefacts: %s", exc)
        return ArtefactsResponse(success=False, artefacts=[], error=str(exc), session_id=request.session_id)


@app.get("/profile/{user_id}")
async def get_farmer_profile(
    user_id: str,
    auth_claims: Optional[Dict[str, Optional[str]]] = Depends(verify_firebase_claims),
):
    """Get persistent cross-session farmer profile and email alert configuration."""
    verified_uid = auth_claims["uid"] if auth_claims else None
    verified_email = auth_claims.get("email") if auth_claims else None
    authorized_uid = resolve_authorized_user_id(verified_uid, user_id)
    await _sync_verified_email(authorized_uid, verified_email)
    profile = await _load_farmer_profile(authorized_uid)
    return {
        "success": True,
        "user_id": authorized_uid,
        "profile": profile,
        "email_configured": email_service.is_configured if email_service else False,
        "email_provider": email_service.active_provider if email_service else None,
    }


@app.post("/profile/{user_id}/email-alerts")
async def update_email_alert_preferences(
    user_id: str,
    request: EmailAlertPreferenceRequest,
    auth_claims: Optional[Dict[str, Optional[str]]] = Depends(verify_firebase_claims),
):
    """Update email address or toggle proactive email alerts for the farmer."""
    if db_store is None:
        raise HTTPException(status_code=503, detail="Database store not initialized")
    verified_uid = auth_claims["uid"] if auth_claims else None
    verified_email = auth_claims.get("email") if auth_claims else None
    authorized_uid = resolve_authorized_user_id(verified_uid, user_id)
    target_email = request.email if request.email is not None else verified_email
    profile = await db_store.set_email_alert_preferences(
        authorized_uid,
        email=target_email,
        enabled=request.enabled,
    )
    return {
        "success": True,
        "profile": profile,
        "email_configured": email_service.is_configured if email_service else False,
        "email_provider": email_service.active_provider if email_service else None,
    }


@app.get("/alerts/{user_id}")
async def get_user_alerts(
    user_id: str,
    unread_only: bool = False,
    verified_uid: Optional[str] = Depends(verify_firebase_token),
):
    """List proactive weather alerts generated for the farmer."""
    if db_store is None:
        raise HTTPException(status_code=503, detail="Database store not initialized")
    authorized_uid = resolve_authorized_user_id(verified_uid, user_id)
    alerts = await db_store.get_user_alerts(authorized_uid, unread_only=unread_only)
    return {"success": True, "user_id": authorized_uid, "alerts": alerts}


@app.post("/alerts/{user_id}/refresh")
async def refresh_user_alerts(
    user_id: str,
    auth_claims: Optional[Dict[str, Optional[str]]] = Depends(verify_firebase_claims),
):
    """Run live Open-Meteo weather check, generate advisory, and deliver email alert if enabled."""
    if alert_worker is None:
        raise HTTPException(status_code=503, detail="Alert worker not initialized")
    verified_uid = auth_claims["uid"] if auth_claims else None
    verified_email = auth_claims.get("email") if auth_claims else None
    authorized_uid = resolve_authorized_user_id(verified_uid, user_id)
    await _sync_verified_email(authorized_uid, verified_email)
    new_alerts = await alert_worker.run_once(target_user_id=authorized_uid, force=True)
    email_sent = any(a.get("email_sent") for a in new_alerts)
    return {
        "success": True,
        "user_id": authorized_uid,
        "alerts": new_alerts,
        "email_sent": email_sent,
        "email_configured": email_service.is_configured if email_service else False,
    }


@app.post("/alerts/{user_id}/{alert_id}/read")
async def mark_alert_read(
    user_id: str,
    alert_id: int,
    verified_uid: Optional[str] = Depends(verify_firebase_token),
):
    """Mark a proactive alert as read."""
    if db_store is None:
        raise HTTPException(status_code=503, detail="Database store not initialized")
    authorized_uid = resolve_authorized_user_id(verified_uid, user_id)
    updated = await db_store.mark_alert_read(authorized_uid, alert_id)
    return {"success": updated, "alert_id": alert_id}


@app.get("/tools")
async def list_available_tools():
    """List all available tools."""
    try:
        if conversational_agent is not None:
            tools = conversational_agent.tool_descriptions
        else:
            tools = await AgentConfig.from_env().fetch_tools()
        return {"success": True, "tools": tools, "count": len(tools)}
    except Exception as exc:
        logger.error("Error fetching tools: %s", exc)
        raise HTTPException(status_code=500, detail=f"Error fetching tools: {exc}")


@app.post("/tools/test")
async def test_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    verified_uid: Optional[str] = Depends(verify_firebase_token),
):
    """Test a specific tool with given arguments."""
    try:
        result = await tool_executor(tool_name, arguments)
        return {"success": True, "tool_name": tool_name, "arguments": arguments, "result": result}
    except Exception as exc:
        logger.error("Error testing tool %s: %s", tool_name, exc)
        return {"success": False, "tool_name": tool_name, "arguments": arguments, "error": str(exc)}


@app.delete("/conversations/{user_id}/{conversation_id}")
async def delete_conversation(
    user_id: str,
    conversation_id: str,
    verified_uid: Optional[str] = Depends(verify_firebase_token),
):
    """Delete a conversation from Redis and durable DB."""
    global redis_manager
    if not redis_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    authorized_uid = resolve_authorized_user_id(verified_uid, user_id)
    success = await _maybe_await(redis_manager.delete_conversation(authorized_uid, conversation_id))
    return {"success": success, "message": f"Conversation {'deleted' if success else 'not found'}"}


@app.get("/conversations/{user_id}")
async def get_user_conversations(
    user_id: str,
    verified_uid: Optional[str] = Depends(verify_firebase_token),
):
    """Get all conversation IDs for a user."""
    global redis_manager
    if not redis_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    authorized_uid = resolve_authorized_user_id(verified_uid, user_id)
    conversations = await _maybe_await(redis_manager.get_user_conversations(authorized_uid))
    return {"user_id": authorized_uid, "conversations": conversations}


@app.get("/conversations/{user_id}/{conversation_id}")
async def get_conversation_history(
    user_id: str,
    conversation_id: str,
    verified_uid: Optional[str] = Depends(verify_firebase_token),
):
    """Get messages and summary of a conversation."""
    global redis_manager
    if not redis_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    authorized_uid = resolve_authorized_user_id(verified_uid, user_id)
    messages, summary = await _maybe_await(
        redis_manager.get_conversation_context(authorized_uid, conversation_id)
    )
    return {
        "user_id": authorized_uid,
        "conversation_id": conversation_id,
        "messages": messages,
        "summary": summary,
    }


@app.get("/")
async def root():
    """Root endpoint with service information."""
    return {
        "message": "CapOne Agents API",
        "version": "1.2.0",
        "description": "AI Agent Service for Agricultural and Financial Assistance (Two-Tier Memory + Background Alerts)",
        "endpoints": {
            "health": "/health",
            "chat": "/chat",
            "chat_stream": "/chat/stream",
            "profile": "/profile/{user_id}",
            "alerts": "/alerts/{user_id}",
            "alerts_refresh": "/alerts/{user_id}/refresh",
            "create_summary": "/conversation/summary",
            "get_artefacts": "/conversation/artefacts",
            "delete_conversation": "/conversations/{user_id}/{conversation_id}",
            "get_user_conversations": "/conversations/{user_id}",
            "tools": "/tools",
            "docs": "/docs",
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 7000)),
        reload=os.getenv("DEBUG", "false").lower() == "true",
        log_level="info",
    )
