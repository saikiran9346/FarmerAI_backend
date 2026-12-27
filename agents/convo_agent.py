"""LangGraph conversational orchestrator with structured routing and guardrail self-reflection."""

from datetime import datetime
import json
import logging
import os
import re
import sys
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.agrifact_agent import AgrifactAgent
from agents.financial_agent import FinancialAgent
from utils.llm_factory import (
    ainvoke_structured,
    ainvoke_text,
    build_llm_pair,
    get_langfuse_callbacks,
    invoke_structured,
    invoke_text,
)
from utils.tool_utils import tool_executor, tool_executor_sync

logger = logging.getLogger(__name__)


class OrchestratorDecision(BaseModel):
    """Structured routing and response output from the orchestrator."""

    type: Literal["agent_call", "final_response"] = Field(
        ...,
        description="Use 'agent_call' to delegate complex domain queries, or 'final_response' to reply directly.",
    )
    agent: Optional[Literal["financial_agent", "agrifact_agent"]] = Field(
        default=None,
        description="Target sub-agent when type is 'agent_call'.",
    )
    query: Optional[str] = Field(
        default="",
        description="Clear English sub-query for the delegated agent when type is 'agent_call'.",
    )
    response: Optional[str] = Field(
        default="",
        description="Final user-facing answer in the user's original language when type is 'final_response'.",
    )


class GuardrailDecision(BaseModel):
    """Structured safety, language, and quality verification result."""

    passed: bool = Field(..., description="True if the response is safe, accurate, and in the user's language.")
    feedback: Optional[str] = Field(
        default="",
        description="Specific correction instruction if passed is False.",
    )


class TitleDescription(BaseModel):
    """Structured conversation title and short description."""

    title: str = Field(..., description="Concise title, max 5 words without articles.")
    description: str = Field(..., description="Brief summary description, max 20 words.")


class ConvoState(BaseModel):
    """Stateless per-request LangGraph state for ConversationalAgent."""

    messages: List[Dict[str, Any]] = Field(default_factory=list)
    last_response: Optional[Dict[str, Any]] = None
    agent_used: str = "conversational"
    user_query: str = ""
    image_data: Optional[str] = None
    guardrail_retries: int = 0
    agent_call_count: int = 0


_SCRIPT_RANGES = {
    "Telugu": re.compile(r"[\u0C00-\u0C7F]"),
    "Hindi/Marathi (Devanagari)": re.compile(r"[\u0900-\u097F]"),
    "Tamil": re.compile(r"[\u0B80-\u0BFF]"),
    "Kannada": re.compile(r"[\u0C80-\u0CFF]"),
    "Malayalam": re.compile(r"[\u0D00-\u0D7F]"),
    "Bengali": re.compile(r"[\u0980-\u09FF]"),
    "Gujarati": re.compile(r"[\u0A80-\u0AFF]"),
    "Punjabi (Gurmukhi)": re.compile(r"[\u0A00-\u0A7F]"),
    "Odia": re.compile(r"[\u0B00-\u0B7F]"),
}


def _detect_expected_script(text: str) -> Optional[Tuple[str, re.Pattern[str]]]:
    for script_name, pattern in _SCRIPT_RANGES.items():
        if pattern.search(text):
            return script_name, pattern
    return None


class ConversationalAgent:
    """Stateless LangGraph orchestrator routing queries to specialized sub-agents."""

    def __init__(
        self,
        model_name: str,
        tool_descriptions: List[Dict[str, Any]],
        tool_executor_func: Callable[[str, Dict[str, Any]], str],
        fallback_model_name: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        enable_llm_guardrail: bool = True,
        max_agent_calls: int = 2,
        max_guardrail_retries: int = 1,
        llm: Optional[BaseChatModel] = None,
        fallback_llm: Optional[BaseChatModel] = None,
    ):
        self.tool_descriptions = tool_descriptions
        self.model_name = model_name
        self.fallback_model_name = fallback_model_name
        self.tool_executor = tool_executor_func
        self.enable_llm_guardrail = enable_llm_guardrail
        self.max_agent_calls = max_agent_calls
        self.max_guardrail_retries = max_guardrail_retries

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

        self.financial_agent = FinancialAgent(
            self.llm,
            tool_descriptions,
            tool_executor_func,
            fallback_llm=self.fallback_llm,
        )
        self.agrifact_agent = AgrifactAgent(
            self.llm,
            tool_descriptions,
            tool_executor_func,
            fallback_llm=self.fallback_llm,
        )

        self.system_prompt = self._build_system_prompt()
        self.app = self._build_workflow(async_mode=False)
        self.async_app = self._build_workflow(async_mode=True)

    def _build_system_prompt(self) -> str:
        return """You are a friendly conversational assistant that helps farmers with both financial and agricultural needs.

You have access to two specialized agents:
1. financial_agent - for complex financial calculations, loans, EMI, budgeting, insurance costs, mandi/market finance
2. agrifact_agent - for detailed agricultural information, weather data, soil analysis, crop diseases, government policies

OUTPUT CONTRACT:
- Return structured output matching OrchestratorDecision.
- For delegating complex queries needing calculations or external data: set type='agent_call', agent='financial_agent' or 'agrifact_agent', and query=<clear English question>.
- For greetings, general advice, or synthesizing a sub-agent's results into the final answer: set type='final_response' and put the complete user-facing answer in response.
- Do not mention internal agent names or JSON in the final response.

DECISION GUIDELINES:
- Use agents ONLY for queries requiring calculations, live weather/soil/market/policy lookups, or disease diagnosis.
- Handle greetings and general farming concepts with direct 'final_response'.
- Loan/EMI/interest calculations -> financial_agent
- Weather, soil, crop diseases, government agricultural schemes -> agrifact_agent

LANGUAGE RULE (CRITICAL):
- Detect the language and script of the user's original message (Telugu, Hindi, Tamil, Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi, Odia, English, etc.).
- ALWAYS write the final 'response' in the EXACT SAME language and script the user used."""

    def _build_workflow(self, async_mode: bool = False):
        workflow = StateGraph(ConvoState)
        if async_mode:
            workflow.add_node("call_orchestrator", self._acall_orchestrator)
            workflow.add_node("call_agent", self._acall_agent)
            workflow.add_node("guardrail_check", self._aguardrail_check)
        else:
            workflow.add_node("call_orchestrator", self._call_orchestrator)
            workflow.add_node("call_agent", self._call_agent)
            workflow.add_node("guardrail_check", self._guardrail_check)

        workflow.set_entry_point("call_orchestrator")
        workflow.add_conditional_edges(
            "call_orchestrator",
            self._should_call_agent,
            {"call_agent": "call_agent", "guardrail_check": "guardrail_check"},
        )
        workflow.add_edge("call_agent", "call_orchestrator")
        workflow.add_conditional_edges(
            "guardrail_check",
            self._should_retry_after_guardrail,
            {"retry": "call_orchestrator", "end": END},
        )
        return workflow.compile()

    def build_workflow(self):
        return self._build_workflow(async_mode=False)

    def _call_orchestrator(self, state: ConvoState) -> Dict[str, Any]:
        if state.image_data and state.agent_call_count == 0:
            forced = {
                "type": "agent_call",
                "agent": "agrifact_agent",
                "query": state.user_query or "Analyze this uploaded crop image for diseases or nutrient issues.",
                "response": "",
            }
            return {
                "messages": state.messages + [{"role": "assistant", "content": json.dumps(forced)}],
                "last_response": forced,
            }

        llm_messages = list(state.messages)
        if state.agent_call_count >= self.max_agent_calls:
            llm_messages.append(
                {
                    "role": "user",
                    "content": (
                        "Sub-agent delegation limit reached. Set type='final_response' and provide "
                        "the best final response now in the user's original language."
                    ),
                }
            )

        callbacks = get_langfuse_callbacks()
        invoke_cfg = {"callbacks": callbacks} if callbacks else None

        try:
            decision = invoke_structured(
                primary_llm=self.llm,
                schema=OrchestratorDecision,
                messages=llm_messages,
                fallback_llm=self.fallback_llm,
                config=invoke_cfg,
            )
            parsed_response = decision.model_dump()
        except Exception as exc:
            logger.error("Orchestrator structured output failed: %s", exc)
            try:
                text = invoke_text(
                    primary_llm=self.llm,
                    messages=llm_messages,
                    fallback_llm=self.fallback_llm,
                    config=invoke_cfg,
                )
            except Exception as inner_exc:
                logger.error("Orchestrator text fallback failed: %s", inner_exc)
                text = "I apologize, I encountered a temporary issue processing your request. Please try again."
            parsed_response = {
                "type": "final_response",
                "agent": None,
                "query": "",
                "response": text,
            }

        if parsed_response.get("type") == "agent_call" and not parsed_response.get("agent"):
            parsed_response["type"] = "final_response"
            if not parsed_response.get("response"):
                parsed_response["response"] = "Could you please clarify your agricultural or financial question?"

        return {
            "messages": state.messages + [{"role": "assistant", "content": json.dumps(parsed_response)}],
            "last_response": parsed_response,
        }

    async def _acall_orchestrator(self, state: ConvoState) -> Dict[str, Any]:
        if state.image_data and state.agent_call_count == 0:
            forced = {
                "type": "agent_call",
                "agent": "agrifact_agent",
                "query": state.user_query or "Analyze this uploaded crop image for diseases or nutrient issues.",
                "response": "",
            }
            return {
                "messages": state.messages + [{"role": "assistant", "content": json.dumps(forced)}],
                "last_response": forced,
            }

        llm_messages = list(state.messages)
        if state.agent_call_count >= self.max_agent_calls:
            llm_messages.append(
                {
                    "role": "user",
                    "content": (
                        "Sub-agent delegation limit reached. Set type='final_response' and provide "
                        "the best final response now in the user's original language."
                    ),
                }
            )

        callbacks = get_langfuse_callbacks()
        invoke_cfg = {"callbacks": callbacks} if callbacks else None

        try:
            decision = await ainvoke_structured(
                primary_llm=self.llm,
                schema=OrchestratorDecision,
                messages=llm_messages,
                fallback_llm=self.fallback_llm,
                config=invoke_cfg,
            )
            parsed_response = decision.model_dump()
        except Exception as exc:
            logger.error("Async orchestrator structured output failed: %s", exc)
            try:
                text = await ainvoke_text(
                    primary_llm=self.llm,
                    messages=llm_messages,
                    fallback_llm=self.fallback_llm,
                    config=invoke_cfg,
                )
            except Exception as inner_exc:
                logger.error("Async orchestrator text fallback failed: %s", inner_exc)
                text = "I apologize, I encountered a temporary issue processing your request. Please try again."
            parsed_response = {
                "type": "final_response",
                "agent": None,
                "query": "",
                "response": text,
            }

        if parsed_response.get("type") == "agent_call" and not parsed_response.get("agent"):
            parsed_response["type"] = "final_response"
            if not parsed_response.get("response"):
                parsed_response["response"] = "Could you please clarify your agricultural or financial question?"

        return {
            "messages": state.messages + [{"role": "assistant", "content": json.dumps(parsed_response)}],
            "last_response": parsed_response,
        }

    def _call_agent(self, state: ConvoState) -> Dict[str, Any]:
        last = state.last_response or {}
        agent_name = last.get("agent")
        query = last.get("query") or state.user_query
        next_agent_used = state.agent_used

        try:
            if agent_name == "financial_agent":
                next_agent_used = "financial"
                result = self.financial_agent.run(query)
            elif agent_name == "agrifact_agent":
                next_agent_used = "agrifact"
                if state.image_data:
                    result = {"last_response": {"response": self.agrifact_agent.analyze_image(query, state.image_data)}}
                else:
                    result = self.agrifact_agent.run(query)
            else:
                result = {"last_response": {"response": f"Unknown agent: {agent_name}"}}

            if isinstance(result, dict) and result.get("last_response", {}).get("response"):
                agent_result = result["last_response"]["response"]
            else:
                agent_result = str(result)

            # Unwrap if a sub-agent ever returned nested JSON text
            if isinstance(agent_result, str) and agent_result.strip().startswith('{"type":'):
                try:
                    nested = json.loads(agent_result)
                    if nested.get("type") == "final_response" and nested.get("response"):
                        agent_result = nested["response"]
                except json.JSONDecodeError:
                    pass

            user_prompt = (
                f"The {agent_name} provided this information: {agent_result}\n\n"
                f"Original user message: {state.user_query}\n"
                "Formulate a clear, helpful final_response in the EXACT SAME language and script as the original user message."
            )
        except Exception as exc:
            logger.error("Error calling sub-agent '%s': %s", agent_name, exc)
            user_prompt = (
                f"There was an error retrieving data from {agent_name}: {exc}. "
                "Provide a helpful final_response apologizing briefly and offering general guidance in the user's language."
            )

        return {
            "messages": state.messages + [{"role": "user", "content": user_prompt}],
            "last_response": None,
            "agent_used": next_agent_used,
            "agent_call_count": state.agent_call_count + 1,
        }

    async def _acall_agent(self, state: ConvoState) -> Dict[str, Any]:
        last = state.last_response or {}
        agent_name = last.get("agent")
        query = last.get("query") or state.user_query
        next_agent_used = state.agent_used

        try:
            if agent_name == "financial_agent":
                next_agent_used = "financial"
                result = await self.financial_agent.arun(query)
            elif agent_name == "agrifact_agent":
                next_agent_used = "agrifact"
                if state.image_data:
                    vision_text = await self.agrifact_agent.aanalyze_image(query, state.image_data)
                    result = {"last_response": {"response": vision_text}}
                else:
                    result = await self.agrifact_agent.arun(query)
            else:
                result = {"last_response": {"response": f"Unknown agent: {agent_name}"}}

            if isinstance(result, dict) and result.get("last_response", {}).get("response"):
                agent_result = result["last_response"]["response"]
            else:
                agent_result = str(result)

            if isinstance(agent_result, str) and agent_result.strip().startswith('{"type":'):
                try:
                    nested = json.loads(agent_result)
                    if nested.get("type") == "final_response" and nested.get("response"):
                        agent_result = nested["response"]
                except json.JSONDecodeError:
                    pass

            user_prompt = (
                f"The {agent_name} provided this information: {agent_result}\n\n"
                f"Original user message: {state.user_query}\n"
                "Formulate a clear, helpful final_response in the EXACT SAME language and script as the original user message."
            )
        except Exception as exc:
            logger.error("Error calling async sub-agent '%s': %s", agent_name, exc)
            user_prompt = (
                f"There was an error retrieving data from {agent_name}: {exc}. "
                "Provide a helpful final_response apologizing briefly and offering general guidance in the user's language."
            )

        return {
            "messages": state.messages + [{"role": "user", "content": user_prompt}],
            "last_response": None,
            "agent_used": next_agent_used,
            "agent_call_count": state.agent_call_count + 1,
        }

    def _should_call_agent(self, state: ConvoState) -> str:
        last = state.last_response or {}
        if last.get("type") == "agent_call" and state.agent_call_count < self.max_agent_calls:
            return "call_agent"
        return "guardrail_check"

    def _guardrail_check(self, state: ConvoState) -> Dict[str, Any]:
        """Verify language alignment, non-empty/non-JSON output, and agronomic/financial safety."""
        last = state.last_response or {}
        response_text = (last.get("response") or "").strip()

        failures: List[str] = []

        if not response_text:
            failures.append("Response is empty. Provide a complete answer in the user's language.")
        elif response_text.startswith('{"type":'):
            failures.append("Response leaked raw JSON. Return natural user-facing text in the response field.")

        expected_script = _detect_expected_script(state.user_query)
        if expected_script and response_text:
            script_name, pattern = expected_script
            if not pattern.search(response_text):
                failures.append(
                    f"User wrote in {script_name} script, but your response did not use {script_name}. "
                    f"Translate the entire final response into {script_name}."
                )

        # Optional LLM self-reflection on substantive domain responses
        needs_llm_check = (
            self.enable_llm_guardrail
            and not failures
            and (state.agent_used != "conversational" or len(response_text) >= 120)
            and state.guardrail_retries < self.max_guardrail_retries
        )
        if needs_llm_check:
            try:
                callbacks = get_langfuse_callbacks()
                invoke_cfg = {"callbacks": callbacks} if callbacks else None
                check_messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a safety and quality reviewer for an agricultural & financial AI assistant. "
                            "Check the candidate response against the user query:\n"
                            "1. It must match the user's language.\n"
                            "2. If recommending pesticides, chemicals, or exact dosages, it should include a brief caution to follow label directions or consult a local agricultural officer.\n"
                            "3. It must not contain fabricated tool errors or raw JSON.\n"
                            "Return GuardrailDecision(passed=True) unless a clear issue exists."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"User query: {state.user_query}\n\nCandidate response: {response_text}",
                    },
                ]
                verdict = invoke_structured(
                    primary_llm=self.llm,
                    schema=GuardrailDecision,
                    messages=check_messages,
                    fallback_llm=self.fallback_llm,
                    config=invoke_cfg,
                )
                if not verdict.passed and verdict.feedback:
                    failures.append(verdict.feedback)
            except Exception as exc:
                logger.warning("LLM guardrail check skipped due to error: %s", exc)

        if failures and state.guardrail_retries < self.max_guardrail_retries:
            feedback_msg = (
                "QUALITY/SAFETY REVIEW FAILED: "
                + " ".join(failures)
                + " Please return a corrected OrchestratorDecision with type='final_response'."
            )
            return {
                "messages": state.messages + [{"role": "user", "content": feedback_msg}],
                "last_response": None,
                "guardrail_retries": state.guardrail_retries + 1,
            }

        # Sanitize if retries exhausted and raw JSON somehow slipped through
        if response_text.startswith('{"type":'):
            try:
                unwrapped = json.loads(response_text)
                if unwrapped.get("response"):
                    last["response"] = unwrapped["response"]
            except json.JSONDecodeError:
                pass

        return {"last_response": last}

    async def _aguardrail_check(self, state: ConvoState) -> Dict[str, Any]:
        """Async safety, language alignment, and quality verifier."""
        last = state.last_response or {}
        response_text = (last.get("response") or "").strip()

        failures: List[str] = []

        if not response_text:
            failures.append("Response is empty. Provide a complete answer in the user's language.")
        elif response_text.startswith('{"type":'):
            failures.append("Response leaked raw JSON. Return natural user-facing text in the response field.")

        expected_script = _detect_expected_script(state.user_query)
        if expected_script and response_text:
            script_name, pattern = expected_script
            if not pattern.search(response_text):
                failures.append(
                    f"User wrote in {script_name} script, but your response did not use {script_name}. "
                    f"Translate the entire final response into {script_name}."
                )

        needs_llm_check = (
            self.enable_llm_guardrail
            and not failures
            and (state.agent_used != "conversational" or len(response_text) >= 120)
            and state.guardrail_retries < self.max_guardrail_retries
        )
        if needs_llm_check:
            try:
                callbacks = get_langfuse_callbacks()
                invoke_cfg = {"callbacks": callbacks} if callbacks else None
                check_messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a safety and quality reviewer for an agricultural & financial AI assistant. "
                            "Check the candidate response against the user query:\n"
                            "1. It must match the user's language.\n"
                            "2. If recommending pesticides, chemicals, or exact dosages, it should include a brief caution to follow label directions or consult a local agricultural officer.\n"
                            "3. It must not contain fabricated tool errors or raw JSON.\n"
                            "Return GuardrailDecision(passed=True) unless a clear issue exists."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"User query: {state.user_query}\n\nCandidate response: {response_text}",
                    },
                ]
                verdict = await ainvoke_structured(
                    primary_llm=self.llm,
                    schema=GuardrailDecision,
                    messages=check_messages,
                    fallback_llm=self.fallback_llm,
                    config=invoke_cfg,
                )
                if not verdict.passed and verdict.feedback:
                    failures.append(verdict.feedback)
            except Exception as exc:
                logger.warning("Async LLM guardrail check skipped due to error: %s", exc)

        if failures and state.guardrail_retries < self.max_guardrail_retries:
            feedback_msg = (
                "QUALITY/SAFETY REVIEW FAILED: "
                + " ".join(failures)
                + " Please return a corrected OrchestratorDecision with type='final_response'."
            )
            return {
                "messages": state.messages + [{"role": "user", "content": feedback_msg}],
                "last_response": None,
                "guardrail_retries": state.guardrail_retries + 1,
            }

        if response_text.startswith('{"type":'):
            try:
                unwrapped = json.loads(response_text)
                if unwrapped.get("response"):
                    last["response"] = unwrapped["response"]
            except json.JSONDecodeError:
                pass

        return {"last_response": last}

    def _should_retry_after_guardrail(self, state: ConvoState) -> str:
        if state.last_response is None:
            return "retry"
        return "end"

    def run_chat(
        self,
        input_message: str,
        conversation_history: List[Dict[str, str]],
        previous_summary: Optional[str] = None,
        new_conversation: bool = False,
        farmer_profile: Optional[Dict[str, Any]] = None,
        image_data: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run stateless workflow and return response, messages, metadata, and agent_used."""
        temp_state, config = self._build_chat_input(
            input_message,
            conversation_history,
            previous_summary,
            farmer_profile=farmer_profile,
            image_data=image_data,
        )

        final_state = self.app.invoke(temp_state, config=config)
        response = self._extract_final_response(final_state)
        agent_used = final_state.get("agent_used", "conversational")

        stored_user_text = f"[Uploaded crop image] {input_message}" if image_data else input_message
        new_messages = [
            {"role": "user", "content": stored_user_text, "timestamp": datetime.now().isoformat()},
            {"role": "assistant", "content": response, "timestamp": datetime.now().isoformat()},
        ]

        if new_conversation:
            title, description = self.generate_title_description(new_messages)
        else:
            title, description = None, None

        return {
            "response": response,
            "new_messages": new_messages,
            "title": title,
            "description": description,
            "agent_used": agent_used,
        }

    def _build_chat_input(
        self,
        input_message: str,
        conversation_history: List[Dict[str, str]],
        previous_summary: Optional[str],
        farmer_profile: Optional[Dict[str, Any]] = None,
        image_data: Optional[str] = None,
    ) -> tuple[ConvoState, Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []
        system_content = self.system_prompt
        if farmer_profile:
            profile_bits = [
                f"{label}: {farmer_profile[key]}"
                for key, label in [
                    ("crops", "Crops"),
                    ("land_size", "Land Size"),
                    ("district", "District/Location"),
                    ("loan_amount", "Loan Amount"),
                    ("loan_emi", "Monthly EMI"),
                ]
                if farmer_profile.get(key)
            ]
            if profile_bits:
                system_content += "\n\nPersistent Farmer Profile (across sessions): " + "; ".join(profile_bits)
        if previous_summary:
            system_content += f"\n\nPrevious conversation summary: {previous_summary}"

        messages.append({"role": "system", "content": system_content})
        messages.extend(conversation_history)
        messages.append({"role": "user", "content": input_message})

        temp_state = ConvoState(
            messages=messages,
            last_response=None,
            agent_used="conversational",
            user_query=input_message,
            image_data=image_data,
        )
        callbacks = get_langfuse_callbacks()
        config: Dict[str, Any] = {"configurable": {"thread_id": f"temp_{hash(input_message)}"}}
        if callbacks:
            config["callbacks"] = callbacks
        return temp_state, config

    async def arun_chat(
        self,
        input_message: str,
        conversation_history: List[Dict[str, str]],
        previous_summary: Optional[str] = None,
        new_conversation: bool = False,
        farmer_profile: Optional[Dict[str, Any]] = None,
        image_data: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run stateless workflow asynchronously without blocking FastAPI's event loop."""
        temp_state, config = self._build_chat_input(
            input_message,
            conversation_history,
            previous_summary,
            farmer_profile=farmer_profile,
            image_data=image_data,
        )
        final_state = await self.async_app.ainvoke(temp_state, config=config)
        response = self._extract_final_response(final_state)
        agent_used = final_state.get("agent_used", "conversational")

        stored_user_text = f"[Uploaded crop image] {input_message}" if image_data else input_message
        new_messages = [
            {"role": "user", "content": stored_user_text, "timestamp": datetime.now().isoformat()},
            {"role": "assistant", "content": response, "timestamp": datetime.now().isoformat()},
        ]

        if new_conversation:
            title, description = await self.agenerate_title_description(new_messages)
        else:
            title, description = None, None

        return {
            "response": response,
            "new_messages": new_messages,
            "title": title,
            "description": description,
            "agent_used": agent_used,
        }

    async def astream_chat(
        self,
        input_message: str,
        conversation_history: List[Dict[str, str]],
        previous_summary: Optional[str] = None,
        new_conversation: bool = False,
        farmer_profile: Optional[Dict[str, Any]] = None,
        image_data: Optional[str] = None,
    ):
        """Yield live SSE status updates, response tokens, and final result metadata."""
        import asyncio as _asyncio

        temp_state, config = self._build_chat_input(
            input_message,
            conversation_history,
            previous_summary,
            farmer_profile=farmer_profile,
            image_data=image_data,
        )
        yield {"event": "status", "stage": "routing", "message": "Analyzing your query..."}

        final_state: Dict[str, Any] = dict(temp_state.model_dump())

        async for chunk in self.async_app.astream(temp_state, config=config, stream_mode="updates"):
            for node_name, update in chunk.items():
                if isinstance(update, dict):
                    final_state.update(update)

                if node_name == "call_orchestrator":
                    last = (update or {}).get("last_response") or {}
                    if last.get("type") == "agent_call":
                        target = last.get("agent")
                        label = "Financial Agent" if target == "financial_agent" else "Agri Expert"
                        yield {
                            "event": "status",
                            "stage": "agent",
                            "agent": "financial" if target == "financial_agent" else "agrifact",
                            "message": f"Consulting {label} & running tools...",
                        }
                    elif last.get("type") == "final_response":
                        yield {
                            "event": "status",
                            "stage": "guardrail",
                            "message": "Verifying response quality & language...",
                        }
                elif node_name == "call_agent":
                    yield {
                        "event": "status",
                        "stage": "synthesizing",
                        "message": "Formulating final answer...",
                    }

        response = self._extract_final_response(final_state)
        agent_used = final_state.get("agent_used", "conversational")

        # Stream response in small word chunks for responsive UI rendering
        words = response.split(" ")
        chunk_size = 4
        for idx in range(0, len(words), chunk_size):
            piece = " ".join(words[idx : idx + chunk_size])
            if idx + chunk_size < len(words):
                piece += " "
            yield {"event": "token", "text": piece}
            await _asyncio.sleep(0.01)

        stored_user_text = f"[Uploaded crop image] {input_message}" if image_data else input_message
        new_messages = [
            {"role": "user", "content": stored_user_text, "timestamp": datetime.now().isoformat()},
            {"role": "assistant", "content": response, "timestamp": datetime.now().isoformat()},
        ]

        if new_conversation:
            title, description = await self.agenerate_title_description(new_messages)
        else:
            title, description = None, None

        yield {
            "event": "done",
            "data": {
                "response": response,
                "new_messages": new_messages,
                "title": title,
                "description": description,
                "agent_used": agent_used,
            },
        }

    def run_with_context(
        self,
        input_message: str,
        conversation_history: List[Dict[str, str]],
        previous_summary: Optional[str] = None,
        new_conversation: bool = False,
    ) -> Tuple[str, List[Dict[str, str]], Optional[str], Optional[str]]:
        """Backward-compatible wrapper returning (response, new_messages, title, description)."""
        result = self.run_chat(
            input_message=input_message,
            conversation_history=conversation_history,
            previous_summary=previous_summary,
            new_conversation=new_conversation,
        )
        return (
            result["response"],
            result["new_messages"],
            result["title"],
            result["description"],
        )

    def _extract_final_response(self, final_state: Dict[str, Any]) -> str:
        """Extract the final response string from the completed graph state."""
        last = final_state.get("last_response")
        if isinstance(last, dict) and last.get("type") == "final_response" and last.get("response"):
            response = last["response"]
            if isinstance(response, str) and response.strip().startswith('{"type":'):
                try:
                    nested = json.loads(response)
                    if nested.get("type") == "final_response" and nested.get("response"):
                        return nested["response"]
                except json.JSONDecodeError:
                    pass
            return response

        for msg in reversed(final_state.get("messages", [])):
            if msg.get("role") == "assistant":
                content = (msg.get("content") or "").strip()
                try:
                    data = json.loads(content)
                    if isinstance(data, dict) and data.get("response"):
                        return data["response"]
                except json.JSONDecodeError:
                    if content and not content.startswith("{"):
                        return content
        return "I apologize, but I couldn't generate a proper response. Please try again."

    def generate_title_description(self, conversation_history: List[Dict[str, str]]) -> Tuple[str, str]:
        """Generate a structured title and short description for a new conversation."""
        system_prompt = (
            "Generate a concise title (max 5 words without articles) and short description "
            "(max 20 words) summarizing the conversation."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Conversation history: {conversation_history}"},
        ]
        try:
            callbacks = get_langfuse_callbacks()
            invoke_cfg = {"callbacks": callbacks} if callbacks else None
            td = invoke_structured(
                primary_llm=self.llm,
                schema=TitleDescription,
                messages=messages,
                fallback_llm=self.fallback_llm,
                config=invoke_cfg,
            )
            return td.title, td.description
        except Exception as exc:
            logger.warning("Title generation failed: %s", exc)
            return "New Conversation", "This is a new conversation"

    async def agenerate_title_description(self, conversation_history: List[Dict[str, str]]) -> Tuple[str, str]:
        """Async version of generate_title_description."""
        system_prompt = (
            "Generate a concise title (max 5 words without articles) and short description "
            "(max 20 words) summarizing the conversation."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Conversation history: {conversation_history}"},
        ]
        try:
            callbacks = get_langfuse_callbacks()
            invoke_cfg = {"callbacks": callbacks} if callbacks else None
            td = await ainvoke_structured(
                primary_llm=self.llm,
                schema=TitleDescription,
                messages=messages,
                fallback_llm=self.fallback_llm,
                config=invoke_cfg,
            )
            return td.title, td.description
        except Exception as exc:
            logger.warning("Async title generation failed: %s", exc)
            return "New Conversation", "This is a new conversation"


if __name__ == "__main__":
    from dotenv import load_dotenv
    from config import AgentConfig

    load_dotenv()
    cfg = AgentConfig.from_env()
    agent = ConversationalAgent(
        cfg.model_name,
        cfg._get_fallback_tools(),
        tool_executor_sync,
        fallback_model_name=cfg.fallback_model_name,
    )
    print(agent.run_chat("Hello, how can you help me?", [], None, new_conversation=True))
