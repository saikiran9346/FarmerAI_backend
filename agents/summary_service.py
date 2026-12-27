"""Conversation summarization and structured farmer profile artefact extraction."""

import logging
import os
import sys
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

load_dotenv()

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.llm_factory import (
    ainvoke_structured,
    ainvoke_text,
    build_llm_pair,
    get_langfuse_callbacks,
    invoke_structured,
    invoke_text,
)

logger = logging.getLogger(__name__)


class ArtefactItem(BaseModel):
    """Single structured fact extracted from a farmer conversation."""

    artefact_name: str = Field(..., description="Concise identifier like User_Crop, User_District, User_Loan_Amount")
    value: str = Field(..., description="Extracted value")
    type: str = Field(
        ...,
        description="Category: user_state, user_need, user_attribute, environmental_condition, program_information, deadline, or location_status",
    )
    source: str = Field(default="User Message", description="User Message, Assistant Message, or Inferred/External Context")
    description: Optional[str] = Field(default=None, description="Optional context or units")


class ArtefactList(BaseModel):
    """Structured container for extracted conversation artefacts."""

    artefacts: List[ArtefactItem] = Field(default_factory=list)


class ArtefactSummaryService:
    """Service for rolling conversation summaries and structured artefact extraction."""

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

        self.summary_system_prompt = self._build_summary_system_prompt()
        self.artefact_system_prompt = self._build_artefact_system_prompt()

    def _build_summary_system_prompt(self) -> str:
        return """You are an AI assistant designed to summarize conversations. You will be provided with a conversation thread and optionally a previous summary.
Generate a concise, accurate summary capturing:
- Main topic, purpose, and flow of discussion
- Critical entities (names, locations/districts, crops, land size, loan amounts, EMI, schemes, dates)
- Key problems identified, solutions proposed, and action items
If a previous summary is provided, merge and update it to reflect the new messages. Keep it brief and clear."""

    def _build_artefact_system_prompt(self) -> str:
        return """You are an AI assistant designed to extract critical structured "artefacts" from farmer conversation threads to build a memory profile for personalized alerts and dashboard display.

Extract discrete, factual, actionable details such as:
- Crops grown (artefact_name e.g. User_Crop)
- Land size / acres (artefact_name e.g. User_Land_Size)
- District / city / location (artefact_name e.g. User_District)
- Loan amount / KCC loan / EMI (artefact_name e.g. User_Loan_Amount, User_Loan_EMI, User_Has_KCC_Loan)
- User states/conditions (e.g. crop wilting, pest attack)
- User needs/goals, deadlines, or relevant government schemes

Return structured output matching ArtefactList."""

    def get_summary(self, messages: List[Dict[str, str]], previous_summary: Optional[str] = None) -> str:
        user_prompt = f"This is the conversation thread: {messages}"
        if previous_summary:
            user_prompt += f"\n\nThis is the previous summary of the conversation: {previous_summary}"

        msgs = [
            {"role": "system", "content": self.summary_system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        callbacks = get_langfuse_callbacks()
        invoke_cfg = {"callbacks": callbacks} if callbacks else None
        return invoke_text(
            primary_llm=self.llm,
            messages=msgs,
            fallback_llm=self.fallback_llm,
            config=invoke_cfg,
        )

    def get_artefacts(self, messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        user_prompt = f"This is the conversation thread: {messages}"
        msgs = [
            {"role": "system", "content": self.artefact_system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        callbacks = get_langfuse_callbacks()
        invoke_cfg = {"callbacks": callbacks} if callbacks else None
        try:
            result = invoke_structured(
                primary_llm=self.llm,
                schema=ArtefactList,
                messages=msgs,
                fallback_llm=self.fallback_llm,
                config=invoke_cfg,
            )
            return [item.model_dump(exclude_none=True) for item in result.artefacts]
        except Exception as exc:
            logger.error("Structured artefact extraction failed: %s", exc)
            return []

    async def aget_summary(self, messages: List[Dict[str, str]], previous_summary: Optional[str] = None) -> str:
        user_prompt = f"This is the conversation thread: {messages}"
        if previous_summary:
            user_prompt += f"\n\nThis is the previous summary of the conversation: {previous_summary}"

        msgs = [
            {"role": "system", "content": self.summary_system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        callbacks = get_langfuse_callbacks()
        invoke_cfg = {"callbacks": callbacks} if callbacks else None
        return await ainvoke_text(
            primary_llm=self.llm,
            messages=msgs,
            fallback_llm=self.fallback_llm,
            config=invoke_cfg,
        )

    async def aget_artefacts(self, messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        user_prompt = f"This is the conversation thread: {messages}"
        msgs = [
            {"role": "system", "content": self.artefact_system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        callbacks = get_langfuse_callbacks()
        invoke_cfg = {"callbacks": callbacks} if callbacks else None
        try:
            result = await ainvoke_structured(
                primary_llm=self.llm,
                schema=ArtefactList,
                messages=msgs,
                fallback_llm=self.fallback_llm,
                config=invoke_cfg,
            )
            return [item.model_dump(exclude_none=True) for item in result.artefacts]
        except Exception as exc:
            logger.error("Async structured artefact extraction failed: %s", exc)
            return []
