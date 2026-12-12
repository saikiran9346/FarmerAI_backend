"""Shared base class and Pydantic schemas for sync and async LangGraph sub-agents."""

import inspect
import json
import logging
from typing import Any, Callable, Dict, List, Literal, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from utils.llm_factory import (
    ainvoke_structured,
    get_langfuse_callbacks,
    invoke_structured,
)

logger = logging.getLogger(__name__)


class ToolCallItem(BaseModel):
    """Structured representation of a single tool invocation."""

    name: str = Field(..., description="Exact name of the tool to invoke")
    arguments_json: Optional[str] = Field(
        default="{}",
        description="Valid JSON object string of arguments matching the tool's inputSchema",
    )


class SubAgentDecision(BaseModel):
    """Structured output contract for specialized sub-agents."""

    type: Literal["tool_calls", "final_response"] = Field(
        ...,
        description="Use 'tool_calls' when external data or calculation is needed, else 'final_response'",
    )
    tool_calls: Optional[List[ToolCallItem]] = Field(
        default_factory=list,
        description="List of tools to invoke when type is 'tool_calls'",
    )
    response: Optional[str] = Field(
        default="",
        description="Detailed final response when type is 'final_response'",
    )


class AgentState(BaseModel):
    """LangGraph state shared across sub-agent nodes."""

    messages: List[Dict[str, Any]] = Field(default_factory=list)
    last_response: Optional[Dict[str, Any]] = None
    step_count: int = 0


class BaseToolAgent:
    """Reusable LangGraph ReAct-style tool-calling agent (sync + async) with loop guardrails."""

    allowed_tools: List[str] = []

    def __init__(
        self,
        llm: BaseChatModel,
        tool_descriptions: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Any],
        fallback_llm: Optional[BaseChatModel] = None,
        max_steps: int = 4,
    ):
        self.llm = llm
        self.fallback_llm = fallback_llm
        self.max_steps = max_steps
        self.tool_executor = tool_executor
        self.tool_descriptions = [
            tool_desc
            for tool_desc in tool_descriptions
            if not self.allowed_tools or tool_desc.get("name") in self.allowed_tools
        ]
        self.system_prompt = self._build_system_prompt()
        self.app = self._build_workflow(async_mode=False)
        self.async_app = self._build_workflow(async_mode=True)

    def _build_system_prompt(self) -> str:
        """Build domain-specific system prompt; overridden by subclasses."""
        raise NotImplementedError("Subclasses must implement _build_system_prompt()")

    def _format_tools_info(self) -> str:
        return "\n".join(
            [
                f"Tool: {tool['name']}\n"
                f"Description: {tool.get('description', '')}\n"
                f"Parameters: {tool.get('inputSchema', {})}"
                for tool in self.tool_descriptions
            ]
        )

    def _build_workflow(self, async_mode: bool = False):
        """Compile the cyclic call_agent <-> execute_tools StateGraph."""
        workflow = StateGraph(AgentState)
        if async_mode:
            workflow.add_node("call_agent", self._acall_agent)
            workflow.add_node("execute_tools", self._aexecute_tools)
        else:
            workflow.add_node("call_agent", self._call_agent)
            workflow.add_node("execute_tools", self._execute_tools)
        workflow.set_entry_point("call_agent")
        workflow.add_conditional_edges(
            "call_agent",
            self._should_execute_tools,
            {"execute_tools": "execute_tools", "end": END},
        )
        workflow.add_edge("execute_tools", "call_agent")
        return workflow.compile()

    def build_workflow(self):
        return self._build_workflow(async_mode=False)

    def _prepare_agent_messages(self, state: AgentState) -> tuple[int, List[Dict[str, Any]], Optional[dict]]:
        next_step = state.step_count + 1
        llm_messages = list(state.messages)
        if next_step >= self.max_steps:
            llm_messages.append(
                {
                    "role": "user",
                    "content": (
                        "You have reached the tool-calling limit for this query. "
                        "Provide a 'final_response' now using the information already collected."
                    ),
                }
            )
        callbacks = get_langfuse_callbacks()
        invoke_cfg = {"callbacks": callbacks} if callbacks else None
        return next_step, llm_messages, invoke_cfg

    def _finalize_agent_step(
        self, state: AgentState, parsed_response: Dict[str, Any], next_step: int
    ) -> Dict[str, Any]:
        if parsed_response.get("type") == "tool_calls" and not parsed_response.get("tool_calls"):
            parsed_response["type"] = "final_response"
            if not parsed_response.get("response"):
                parsed_response["response"] = "I could not determine the required tool parameters."
        return {
            "messages": state.messages + [{"role": "assistant", "content": json.dumps(parsed_response)}],
            "last_response": parsed_response,
            "step_count": next_step,
        }

    def _call_agent(self, state: AgentState) -> Dict[str, Any]:
        next_step, llm_messages, invoke_cfg = self._prepare_agent_messages(state)
        try:
            decision = invoke_structured(
                primary_llm=self.llm,
                schema=SubAgentDecision,
                messages=llm_messages,
                fallback_llm=self.fallback_llm,
                config=invoke_cfg,
            )
            parsed_response = decision.model_dump()
        except Exception as exc:
            logger.error("%s structured LLM call failed: %s", self.__class__.__name__, exc)
            parsed_response = {
                "type": "final_response",
                "tool_calls": [],
                "response": "I encountered an error analyzing your request. Please try again.",
            }
        return self._finalize_agent_step(state, parsed_response, next_step)

    async def _acall_agent(self, state: AgentState) -> Dict[str, Any]:
        next_step, llm_messages, invoke_cfg = self._prepare_agent_messages(state)
        try:
            decision = await ainvoke_structured(
                primary_llm=self.llm,
                schema=SubAgentDecision,
                messages=llm_messages,
                fallback_llm=self.fallback_llm,
                config=invoke_cfg,
            )
            parsed_response = decision.model_dump()
        except Exception as exc:
            logger.error("%s async structured LLM call failed: %s", self.__class__.__name__, exc)
            parsed_response = {
                "type": "final_response",
                "tool_calls": [],
                "response": "I encountered an error analyzing your request. Please try again.",
            }
        return self._finalize_agent_step(state, parsed_response, next_step)

    def _parse_tool_arguments(self, tool_call: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(tool_call.get("arguments"), dict):
            return tool_call["arguments"]
        raw = tool_call.get("arguments_json", "{}")
        if isinstance(raw, dict):
            return raw
        try:
            parsed = json.loads(raw) if raw else {}
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            logger.warning("Invalid arguments_json '%s'; defaulting to empty dict.", raw)
            return {}

    def _build_tool_prompt(self, tool_results: List[str]) -> str:
        return (
            "[Tool Results]\n"
            + "\n".join(f"- {res}" for res in tool_results)
            + "\n\nAnalyze these tool results and provide a comprehensive final_response."
        )

    def _execute_tools(self, state: AgentState) -> Dict[str, Any]:
        import asyncio as _asyncio

        tool_results: List[str] = []
        tool_calls = (state.last_response or {}).get("tool_calls") or []

        for tool_call in tool_calls:
            tool_name = tool_call.get("name", "")
            arguments = self._parse_tool_arguments(tool_call)
            try:
                result = self.tool_executor(tool_name, arguments)
                if inspect.isawaitable(result):
                    result = _asyncio.run(result)
                tool_results.append(f"{tool_name}: {result}")
            except Exception as exc:
                tool_results.append(f"{tool_name}: Error - {exc}")

        return {
            "messages": state.messages + [{"role": "user", "content": self._build_tool_prompt(tool_results)}],
            "last_response": None,
        }

    async def _aexecute_tools(self, state: AgentState) -> Dict[str, Any]:
        tool_results: List[str] = []
        tool_calls = (state.last_response or {}).get("tool_calls") or []

        for tool_call in tool_calls:
            tool_name = tool_call.get("name", "")
            arguments = self._parse_tool_arguments(tool_call)
            try:
                result = self.tool_executor(tool_name, arguments)
                if inspect.isawaitable(result):
                    result = await result
                tool_results.append(f"{tool_name}: {result}")
            except Exception as exc:
                tool_results.append(f"{tool_name}: Error - {exc}")

        return {
            "messages": state.messages + [{"role": "user", "content": self._build_tool_prompt(tool_results)}],
            "last_response": None,
        }

    def _should_execute_tools(self, state: AgentState) -> str:
        if (
            state.last_response
            and state.last_response.get("type") == "tool_calls"
            and state.step_count < self.max_steps
        ):
            return "execute_tools"
        return "end"

    def _build_initial_run_args(self, input_message: str) -> tuple[AgentState, Dict[str, Any]]:
        initial_state = AgentState(
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": input_message},
            ]
        )
        callbacks = get_langfuse_callbacks()
        config: Dict[str, Any] = {"configurable": {"thread_id": "1"}}
        if callbacks:
            config["callbacks"] = callbacks
        return initial_state, config

    def _postprocess_final_state(self, final_state: Dict[str, Any]) -> Dict[str, Any]:
        last = final_state.get("last_response") or {}
        if last.get("type") != "final_response" or not last.get("response"):
            tool_outputs = [
                m["content"]
                for m in final_state.get("messages", [])
                if m.get("role") == "user" and str(m.get("content", "")).startswith("[Tool Results]")
            ]
            fallback_text = (
                "Here is the gathered information: " + " | ".join(tool_outputs)
                if tool_outputs
                else "I reached the processing limit before completing all steps. Please refine your question."
            )
            final_state["last_response"] = {
                "type": "final_response",
                "tool_calls": [],
                "response": fallback_text,
            }
        return final_state

    def run(self, input_message: str) -> Dict[str, Any]:
        """Run the sub-agent workflow synchronously."""
        initial_state, config = self._build_initial_run_args(input_message)
        final_state = self.app.invoke(initial_state, config=config)
        return self._postprocess_final_state(final_state)

    async def arun(self, input_message: str) -> Dict[str, Any]:
        """Run the sub-agent workflow asynchronously without blocking the event loop."""
        initial_state, config = self._build_initial_run_args(input_message)
        final_state = await self.async_app.ainvoke(initial_state, config=config)
        return self._postprocess_final_state(final_state)
