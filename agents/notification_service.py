"""Service for generating concise personalized agronomic/financial notifications."""

import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

from utils.llm_factory import ainvoke_text, build_llm_pair, get_langfuse_callbacks, invoke_text

load_dotenv()


class NotificationService:
    """Combines extracted farmer artefacts with external event context into a concise alert."""

    def __init__(
        self,
        model_name: str,
        fallback_model_name: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        llm: Optional[BaseChatModel] = None,
        fallback_llm: Optional[BaseChatModel] = None,
    ):
        if llm is not None:
            self.llm = llm
            self.fallback_llm = fallback_llm
        else:
            self.llm, self.fallback_llm = build_llm_pair(
                model_name=model_name,
                fallback_model_name=fallback_model_name,
                temperature=0.0,
                max_output_tokens=max_output_tokens,
            )

        self.notification_system_prompt = self._build_notification_system_prompt()

    def _build_notification_system_prompt(self) -> str:
        return (
            "You are an assistant that crafts a single concise notification for a user. "
            "You will be given: (1) a set of user artefacts representing needs, states, and context, "
            "and (2) an external event article text. "
            "Your task is to produce a short, actionable notification message (max 2 sentences) that:\n"
            "- Clearly explains why the event matters to this user given their artefacts\n"
            "- Mentions only the most relevant artefacts\n"
            "- Avoids jargon and is easy to understand\n"
            "- Contains no markdown or code blocks."
        )

    def get_notification(self, artefacts: List[Dict[str, Any]], event_article: str) -> str:
        user_prompt = (
            f"User artefacts: {artefacts}\n\n"
            f"Event article: {event_article}\n\n"
            "Return only the final notification message text."
        )

        messages = [
            {"role": "system", "content": self.notification_system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        callbacks = get_langfuse_callbacks()
        invoke_cfg = {"callbacks": callbacks} if callbacks else None
        return invoke_text(
            primary_llm=self.llm,
            messages=messages,
            fallback_llm=self.fallback_llm,
            config=invoke_cfg,
        )

    async def aget_notification(self, artefacts: List[Dict[str, Any]], event_article: str) -> str:
        user_prompt = (
            f"User artefacts: {artefacts}\n\n"
            f"Event article: {event_article}\n\n"
            "Return only the final notification message text."
        )

        messages = [
            {"role": "system", "content": self.notification_system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        callbacks = get_langfuse_callbacks()
        invoke_cfg = {"callbacks": callbacks} if callbacks else None
        return await ainvoke_text(
            primary_llm=self.llm,
            messages=messages,
            fallback_llm=self.fallback_llm,
            config=invoke_cfg,
        )
