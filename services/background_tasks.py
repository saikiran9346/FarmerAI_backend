"""Asynchronous background tasks for rolling summarization and farmer profile extraction."""

import inspect
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


async def _maybe_await(val: Any) -> Any:
    return await val if inspect.isawaitable(val) else val


async def update_conversation_summary_task(
    memory_manager,
    summary_service,
    user_id: str,
    conversation_id: str,
):
    """Non-blocking background task to incrementally update the conversation summary."""
    try:
        messages, current_summary = await _maybe_await(
            memory_manager.get_conversation_context(user_id, conversation_id)
        )

        if len(messages) >= 8:
            if hasattr(summary_service, "aget_summary"):
                new_summary = await summary_service.aget_summary(messages, current_summary)
            else:
                new_summary = summary_service.get_summary(messages, current_summary)

            await _maybe_await(
                memory_manager.update_conversation_summary(user_id, conversation_id, new_summary)
            )
            logger.info("Updated summary for %s:%s", user_id, conversation_id)
    except Exception as exc:
        logger.error("Failed to update summary: %s", exc)


async def extract_and_persist_profile_task(
    memory_manager,
    summary_service,
    user_id: str,
    messages: List[Dict[str, str]],
    email: Optional[str] = None,
):
    """Background task to extract farmer profile artefacts and persist them across sessions."""
    try:
        if not messages or not hasattr(memory_manager, "upsert_farmer_profile"):
            return

        if hasattr(summary_service, "aget_artefacts"):
            artefacts = await summary_service.aget_artefacts(messages)
        else:
            artefacts = summary_service.get_artefacts(messages)

        if artefacts:
            try:
                await _maybe_await(memory_manager.upsert_farmer_profile(user_id, artefacts, email=email))
            except TypeError:
                await _maybe_await(memory_manager.upsert_farmer_profile(user_id, artefacts))
            logger.info("Persisted %d profile artefacts for user %s", len(artefacts), user_id)
    except Exception as exc:
        logger.error("Failed to persist farmer profile for %s: %s", user_id, exc)
