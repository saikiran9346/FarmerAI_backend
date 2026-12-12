"""Two-tier memory coordinator: L1 Redis hot cache + L2 durable SQL/Postgres storage."""

import logging
from typing import Any, Dict, List, Optional, Tuple

from services.database import DurableMemoryStore
from services.redis_conversation_manager import AsyncRedisConversationManager

logger = logging.getLogger(__name__)


class HybridMemoryManager:
    """Write-through + cache-aside coordinator across Redis (L1) and SQLite/PostgreSQL (L2)."""

    def __init__(
        self,
        redis_manager: Optional[AsyncRedisConversationManager],
        db_store: DurableMemoryStore,
    ):
        self.redis_manager = redis_manager
        self.db_store = db_store

    async def get_conversation_context(
        self, user_id: str, conversation_id: str
    ) -> Tuple[List[Dict[str, str]], Optional[str]]:
        """Read from L1 Redis; on miss or unavailability, load from L2 DB and re-hydrate L1."""
        if self.redis_manager is not None:
            messages, summary = await self.redis_manager.get_conversation_context(user_id, conversation_id)
            if messages:
                return messages, summary

        # L1 miss -> load durable history from L2 DB
        messages, summary = await self.db_store.get_conversation_context(user_id, conversation_id)
        if messages and self.redis_manager is not None:
            try:
                await self.redis_manager.save_new_messages(user_id, conversation_id, messages)
                if summary:
                    await self.redis_manager.update_conversation_summary(user_id, conversation_id, summary)
            except Exception as exc:
                logger.debug("Redis re-hydration skipped: %s", exc)
        return messages, summary

    async def save_new_messages(
        self,
        user_id: str,
        conversation_id: str,
        new_messages: List[Dict[str, Any]],
        title: Optional[str] = None,
        description: Optional[str] = None,
        agent_used: Optional[str] = None,
    ) -> bool:
        """Write-through to durable DB first, then update Redis hot cache."""
        await self.db_store.save_turn(
            user_id=user_id,
            conversation_id=conversation_id,
            new_messages=new_messages,
            title=title,
            description=description,
            agent_used=agent_used,
        )
        if self.redis_manager is not None:
            await self.redis_manager.save_new_messages(user_id, conversation_id, new_messages)
        return True

    async def update_conversation_summary(
        self, user_id: str, conversation_id: str, summary: str
    ) -> bool:
        await self.db_store.update_summary(user_id, conversation_id, summary)
        if self.redis_manager is not None:
            await self.redis_manager.update_conversation_summary(user_id, conversation_id, summary)
        return True

    async def get_user_conversations(self, user_id: str) -> List[str]:
        """Return durable conversation list from DB (never lost after 24h Redis TTL)."""
        return await self.db_store.list_user_conversations(user_id)

    async def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        db_deleted = await self.db_store.delete_conversation(user_id, conversation_id)
        redis_deleted = False
        if self.redis_manager is not None:
            redis_deleted = await self.redis_manager.delete_conversation(user_id, conversation_id)
        return db_deleted or redis_deleted

    async def get_farmer_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        return await self.db_store.get_farmer_profile(user_id)

    async def upsert_farmer_profile(
        self,
        user_id: str,
        artefacts: List[Dict[str, Any]],
        email: Optional[str] = None,
    ) -> Dict[str, Any]:
        return await self.db_store.upsert_farmer_profile(user_id, artefacts, email=email)

    async def set_email_alert_preferences(
        self,
        user_id: str,
        email: Optional[str] = None,
        enabled: Optional[bool] = None,
    ) -> Dict[str, Any]:
        return await self.db_store.set_email_alert_preferences(
            user_id, email=email, enabled=enabled
        )
