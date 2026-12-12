"""LLM factory, rate-limit fallback helpers, and conditional Langfuse callbacks."""

import logging
import os
from typing import Any, List, Optional, Tuple, Type, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _has_api_key_for_model(model_name: str) -> bool:
    """Return True if the required provider API key is present for model_name."""
    if model_name.startswith("groq/"):
        return bool(os.getenv("GROQ_API_KEY"))
    if model_name.startswith("gemini"):
        return bool(os.getenv("GOOGLE_API_KEY"))
    if model_name.startswith("gpt"):
        return bool(os.getenv("OPENAI_API_KEY"))
    return False


def build_chat_model(
    model_name: str,
    temperature: float = 0.0,
    max_output_tokens: Optional[int] = None,
) -> BaseChatModel:
    """Instantiate a LangChain BaseChatModel for Gemini, Groq, or OpenAI."""
    if model_name.startswith("groq/"):
        groq_model = model_name.removeprefix("groq/")
        kwargs: dict[str, Any] = {
            "model": groq_model,
            "temperature": temperature,
            "api_key": os.getenv("GROQ_API_KEY"),
            "max_retries": 1,
        }
        if max_output_tokens is not None:
            # Reasoning-capable Groq models share max_tokens with internal thinking tokens
            kwargs["max_tokens"] = max(max_output_tokens, 4096)
        return ChatGroq(**kwargs)

    if model_name.startswith("gemini"):
        kwargs = {
            "model": model_name,
            "temperature": temperature,
            "api_key": os.getenv("GOOGLE_API_KEY"),
            "max_retries": 1,
        }
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens
        return ChatGoogleGenerativeAI(**kwargs)

    if model_name.startswith("gpt"):
        kwargs = {
            "model": model_name,
            "temperature": temperature,
            "api_key": os.getenv("OPENAI_API_KEY"),
        }
        if max_output_tokens is not None:
            kwargs["max_tokens"] = max_output_tokens
        return ChatOpenAI(**kwargs)

    raise ValueError(
        f"Unsupported model_name '{model_name}'. Expected prefix 'gemini', 'groq/', or 'gpt'."
    )


def build_llm_pair(
    model_name: str,
    fallback_model_name: Optional[str] = None,
    temperature: float = 0.0,
    max_output_tokens: Optional[int] = None,
) -> Tuple[BaseChatModel, Optional[BaseChatModel]]:
    """Build primary LLM and optional fallback LLM (if configured with an API key)."""
    primary = build_chat_model(
        model_name=model_name,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    fallback: Optional[BaseChatModel] = None
    if (
        fallback_model_name
        and fallback_model_name != model_name
        and _has_api_key_for_model(fallback_model_name)
    ):
        try:
            fallback = build_chat_model(
                model_name=fallback_model_name,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            logger.info("Configured fallback LLM: %s", fallback_model_name)
        except Exception as exc:
            logger.warning("Could not initialize fallback LLM '%s': %s", fallback_model_name, exc)
    return primary, fallback


def get_langfuse_callbacks() -> List[Any]:
    """Return Langfuse CallbackHandler list when credentials exist, else empty list."""
    if not (os.getenv("LANGFUSE_SECRET_KEY") and os.getenv("LANGFUSE_PUBLIC_KEY")):
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception as exc:
        logger.warning("Langfuse callback disabled due to initialization error: %s", exc)
        return []


def _build_structured_runnable(llm: BaseChatModel, schema: Type[T]):
    """Build a structured-output runnable using provider-native JSON schema when available."""
    if isinstance(llm, ChatGroq):
        return llm.with_structured_output(schema, method="json_schema")
    return llm.with_structured_output(schema)


def invoke_structured(
    primary_llm: BaseChatModel,
    schema: Type[T],
    messages: List[Any],
    fallback_llm: Optional[BaseChatModel] = None,
    config: Optional[dict[str, Any]] = None,
) -> T:
    """Invoke LLM with Pydantic structured output, falling back on transient/rate-limit errors."""
    run_config = config if config is not None else {}
    try:
        structured = _build_structured_runnable(primary_llm, schema)
        result = structured.invoke(messages, config=run_config) if run_config else structured.invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
        raise ValueError(f"Unexpected structured output type: {type(result)}")
    except Exception as primary_err:
        if fallback_llm is None:
            raise
        logger.warning(
            "Primary LLM structured call failed (%s); retrying with fallback LLM.",
            primary_err,
        )
        structured_fb = _build_structured_runnable(fallback_llm, schema)
        fb_result = (
            structured_fb.invoke(messages, config=run_config)
            if run_config
            else structured_fb.invoke(messages)
        )
        if isinstance(fb_result, schema):
            return fb_result
        if isinstance(fb_result, dict):
            return schema.model_validate(fb_result)
        raise ValueError(f"Unexpected fallback structured output type: {type(fb_result)}")


def invoke_text(
    primary_llm: BaseChatModel,
    messages: List[Any],
    fallback_llm: Optional[BaseChatModel] = None,
    config: Optional[dict[str, Any]] = None,
) -> str:
    """Invoke LLM for plain text output, falling back on error when configured."""
    run_config = config if config is not None else {}
    try:
        resp = primary_llm.invoke(messages, config=run_config) if run_config else primary_llm.invoke(messages)
        content = getattr(resp, "content", resp)
        return content if isinstance(content, str) else str(content)
    except Exception as primary_err:
        if fallback_llm is None:
            raise
        logger.warning("Primary LLM call failed (%s); retrying with fallback LLM.", primary_err)
        resp = fallback_llm.invoke(messages, config=run_config) if run_config else fallback_llm.invoke(messages)
        content = getattr(resp, "content", resp)
        return content if isinstance(content, str) else str(content)


async def ainvoke_structured(
    primary_llm: BaseChatModel,
    schema: Type[T],
    messages: List[Any],
    fallback_llm: Optional[BaseChatModel] = None,
    config: Optional[dict[str, Any]] = None,
) -> T:
    """Async version of invoke_structured with automatic fallback."""
    run_config = config if config is not None else {}
    try:
        structured = _build_structured_runnable(primary_llm, schema)
        result = (
            await structured.ainvoke(messages, config=run_config)
            if run_config
            else await structured.ainvoke(messages)
        )
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
        raise ValueError(f"Unexpected structured output type: {type(result)}")
    except Exception as primary_err:
        if fallback_llm is None:
            raise
        logger.warning(
            "Primary async LLM structured call failed (%s); retrying with fallback LLM.",
            primary_err,
        )
        structured_fb = _build_structured_runnable(fallback_llm, schema)
        fb_result = (
            await structured_fb.ainvoke(messages, config=run_config)
            if run_config
            else await structured_fb.ainvoke(messages)
        )
        if isinstance(fb_result, schema):
            return fb_result
        if isinstance(fb_result, dict):
            return schema.model_validate(fb_result)
        raise ValueError(f"Unexpected fallback structured output type: {type(fb_result)}")


async def ainvoke_text(
    primary_llm: BaseChatModel,
    messages: List[Any],
    fallback_llm: Optional[BaseChatModel] = None,
    config: Optional[dict[str, Any]] = None,
) -> str:
    """Async version of invoke_text with automatic fallback."""
    run_config = config if config is not None else {}
    try:
        resp = (
            await primary_llm.ainvoke(messages, config=run_config)
            if run_config
            else await primary_llm.ainvoke(messages)
        )
        content = getattr(resp, "content", resp)
        return content if isinstance(content, str) else str(content)
    except Exception as primary_err:
        if fallback_llm is None:
            raise
        logger.warning("Primary async LLM call failed (%s); retrying with fallback LLM.", primary_err)
        resp = (
            await fallback_llm.ainvoke(messages, config=run_config)
            if run_config
            else await fallback_llm.ainvoke(messages)
        )
        content = getattr(resp, "content", resp)
        return content if isinstance(content, str) else str(content)
