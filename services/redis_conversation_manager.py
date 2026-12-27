"""Sync and Async Redis conversation managers with bounded sliding windows and SET indexing."""

from datetime import datetime
import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import redis
import redis.asyncio as aioredis

logger = logging.getLogger(__name__)


def _build_redis_kwargs(redis_url: str) -> Dict[str, object]:
    kwargs: Dict[str, object] = {
        "decode_responses": True,
        "socket_timeout": 10,
        "socket_connect_timeout": 10,
    }
    if "railway.app" in redis_url or redis_url.startswith("rediss://"):
        kwargs["ssl_cert_reqs"] = None
    return kwargs


class RedisConversationManager:
    """Synchronous Redis manager (kept for CLI/script compatibility)."""

    def __init__(self):
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        self.redis_client = redis.from_url(redis_url, **_build_redis_kwargs(redis_url))
        self.message_ttl = 24 * 60 * 60
        self.max_messages = 10

        try:
            self.redis_client.ping()
            logger.info("Redis connection established: %s...", redis_url[:20])
        except Exception as e:
            logger.error("Failed to connect to Redis: %s", e)
            raise Exception(f"Redis connection failed: {e}")

    def _get_conversation_key(self, user_id: str, conversation_id: str, suffix: str) -> str:
        return f"conversation:{user_id}:{conversation_id}:{suffix}"

    def _get_user_set_key(self, user_id: str) -> str:
        return f"user:{user_id}:conversations"

    def get_conversation_context(self, user_id: str, conversation_id: str) -> Tuple[List[Dict[str, str]], Optional[str]]:
        try:
            messages_key = self._get_conversation_key(user_id, conversation_id, "messages")
            summary_key = self._get_conversation_key(user_id, conversation_id, "summary")

            pipe = self.redis_client.pipeline()
            pipe.lrange(messages_key, -self.max_messages, -1)
            pipe.get(summary_key)
            messages_data, previous_summary = pipe.execute()

            messages = []
            for msg_json in messages_data:
                try:
                    messages.append(json.loads(msg_json))
                except json.JSONDecodeError:
                    continue
            return messages, previous_summary
        except Exception as e:
            logger.error("Failed to get conversation context: %s", e)
            return [], None

    def save_new_messages(self, user_id: str, conversation_id: str, new_messages: List[Dict[str, str]]) -> bool:
        try:
            messages_key = self._get_conversation_key(user_id, conversation_id, "messages")
            lastupdate_key = self._get_conversation_key(user_id, conversation_id, "lastupdate")
            user_set_key = self._get_user_set_key(user_id)

            pipe = self.redis_client.pipeline()
            for message in new_messages:
                pipe.rpush(messages_key, json.dumps(message))
            pipe.ltrim(messages_key, -self.max_messages, -1)
            pipe.expire(messages_key, self.message_ttl)
            pipe.set(lastupdate_key, datetime.now().isoformat(), ex=self.message_ttl)
            pipe.sadd(user_set_key, conversation_id)
            pipe.expire(user_set_key, self.message_ttl)
            pipe.execute()
            return True
        except Exception as e:
            logger.error("Failed to save messages: %s", e)
            return False

    def update_conversation_summary(self, user_id: str, conversation_id: str, summary: str) -> bool:
        try:
            summary_key = self._get_conversation_key(user_id, conversation_id, "summary")
            self.redis_client.set(summary_key, summary, ex=self.message_ttl)
            return True
        except Exception as e:
            logger.error("Failed to update summary: %s", e)
            return False

    def get_conversation_summary(self, user_id: str, conversation_id: str) -> Optional[str]:
        try:
            summary_key = self._get_conversation_key(user_id, conversation_id, "summary")
            return self.redis_client.get(summary_key)
        except Exception as e:
            logger.error("Failed to get summary: %s", e)
            return None

    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        try:
            keys_to_delete = [
                self._get_conversation_key(user_id, conversation_id, "messages"),
                self._get_conversation_key(user_id, conversation_id, "summary"),
                self._get_conversation_key(user_id, conversation_id, "lastupdate"),
            ]
            pipe = self.redis_client.pipeline()
            pipe.delete(*keys_to_delete)
            pipe.srem(self._get_user_set_key(user_id), conversation_id)
            deleted_count, _ = pipe.execute()
            return deleted_count > 0
        except Exception as e:
            logger.error("Failed to delete conversation: %s", e)
            return False

    def get_user_conversations(self, user_id: str) -> List[str]:
        try:
            user_set_key = self._get_user_set_key(user_id)
            candidate_ids = list(self.redis_client.smembers(user_set_key))
            if not candidate_ids:
                return []

            pipe = self.redis_client.pipeline()
            for cid in candidate_ids:
                pipe.exists(self._get_conversation_key(user_id, cid, "messages"))
            exists_flags = pipe.execute()

            active: List[str] = []
            expired: List[str] = []
            for cid, exists in zip(candidate_ids, exists_flags):
                if exists:
                    active.append(cid)
                else:
                    expired.append(cid)
            if expired:
                self.redis_client.srem(user_set_key, *expired)
            return active
        except Exception as e:
            logger.error("Failed to get user conversations: %s", e)
            return []


class AsyncRedisConversationManager:
    """Non-blocking asyncio Redis manager using redis.asyncio and O(K) SET indexing."""

    def __init__(self, redis_client: Optional[aioredis.Redis] = None):
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        self.redis_url = redis_url
        self.redis_client = redis_client or aioredis.from_url(
            redis_url, **_build_redis_kwargs(redis_url)
        )
        self.message_ttl = 24 * 60 * 60
        self.max_messages = 10

    async def ping(self) -> bool:
        try:
            res = await self.redis_client.ping()
            logger.info("Async Redis connection established: %s...", self.redis_url[:20])
            return bool(res)
        except Exception as e:
            logger.error("Failed to connect to Redis: %s", e)
            raise Exception(f"Redis connection failed: {e}")

    async def close(self) -> None:
        try:
            await self.redis_client.aclose()
        except Exception:
            pass

    def _get_conversation_key(self, user_id: str, conversation_id: str, suffix: str) -> str:
        return f"conversation:{user_id}:{conversation_id}:{suffix}"

    def _get_user_set_key(self, user_id: str) -> str:
        return f"user:{user_id}:conversations"

    async def get_conversation_context(
        self, user_id: str, conversation_id: str
    ) -> Tuple[List[Dict[str, str]], Optional[str]]:
        try:
            messages_key = self._get_conversation_key(user_id, conversation_id, "messages")
            summary_key = self._get_conversation_key(user_id, conversation_id, "summary")

            pipe = self.redis_client.pipeline()
            pipe.lrange(messages_key, -self.max_messages, -1)
            pipe.get(summary_key)
            messages_data, previous_summary = await pipe.execute()

            messages: List[Dict[str, str]] = []
            for msg_json in messages_data:
                try:
                    messages.append(json.loads(msg_json))
                except json.JSONDecodeError:
                    logger.warning("Failed to parse message: %s", msg_json)
                    continue
            return messages, previous_summary
        except Exception as e:
            logger.error("Failed to get conversation context: %s", e)
            return [], None

    async def save_new_messages(
        self, user_id: str, conversation_id: str, new_messages: List[Dict[str, str]]
    ) -> bool:
        try:
            messages_key = self._get_conversation_key(user_id, conversation_id, "messages")
            lastupdate_key = self._get_conversation_key(user_id, conversation_id, "lastupdate")
            user_set_key = self._get_user_set_key(user_id)

            pipe = self.redis_client.pipeline()
            for message in new_messages:
                pipe.rpush(messages_key, json.dumps(message))
            pipe.ltrim(messages_key, -self.max_messages, -1)
            pipe.expire(messages_key, self.message_ttl)
            pipe.set(lastupdate_key, datetime.now().isoformat(), ex=self.message_ttl)
            pipe.sadd(user_set_key, conversation_id)
            pipe.expire(user_set_key, self.message_ttl)
            await pipe.execute()
            return True
        except Exception as e:
            logger.error("Failed to save messages: %s", e)
            return False

    async def update_conversation_summary(
        self, user_id: str, conversation_id: str, summary: str
    ) -> bool:
        try:
            summary_key = self._get_conversation_key(user_id, conversation_id, "summary")
            await self.redis_client.set(summary_key, summary, ex=self.message_ttl)
            return True
        except Exception as e:
            logger.error("Failed to update summary: %s", e)
            return False

    async def get_conversation_summary(
        self, user_id: str, conversation_id: str
    ) -> Optional[str]:
        try:
            summary_key = self._get_conversation_key(user_id, conversation_id, "summary")
            return await self.redis_client.get(summary_key)
        except Exception as e:
            logger.error("Failed to get summary: %s", e)
            return None

    async def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        try:
            keys_to_delete = [
                self._get_conversation_key(user_id, conversation_id, "messages"),
                self._get_conversation_key(user_id, conversation_id, "summary"),
                self._get_conversation_key(user_id, conversation_id, "lastupdate"),
            ]
            pipe = self.redis_client.pipeline()
            pipe.delete(*keys_to_delete)
            pipe.srem(self._get_user_set_key(user_id), conversation_id)
            deleted_count, _ = await pipe.execute()
            return deleted_count > 0
        except Exception as e:
            logger.error("Failed to delete conversation: %s", e)
            return False

    async def get_user_conversations(self, user_id: str) -> List[str]:
        """List active conversation IDs in O(K) via per-user Redis SET (no KEYS scan)."""
        try:
            user_set_key = self._get_user_set_key(user_id)
            candidate_ids = list(await self.redis_client.smembers(user_set_key))
            if not candidate_ids:
                return []

            pipe = self.redis_client.pipeline()
            for cid in candidate_ids:
                pipe.exists(self._get_conversation_key(user_id, cid, "messages"))
            exists_flags = await pipe.execute()

            active: List[str] = []
            expired: List[str] = []
            for cid, exists in zip(candidate_ids, exists_flags):
                if exists:
                    active.append(cid)
                else:
                    expired.append(cid)
            if expired:
                await self.redis_client.srem(user_set_key, *expired)
            return active
        except Exception as e:
            logger.error("Failed to get user conversations: %s", e)
            return []
