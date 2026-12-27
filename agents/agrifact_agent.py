"""Specialized agricultural sub-agent for crops, weather, soil, diseases, and policies."""

import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import HumanMessage

from utils.base import AgentState, BaseToolAgent
from utils.llm_factory import ainvoke_text, build_chat_model, get_langfuse_callbacks, invoke_text
from utils.tool_utils import tool_executor_sync


class AgrifactAgent(BaseToolAgent):
    """Agronomy specialist scoped to weather, soil, disease, policy, and market tools."""

    allowed_tools = [
        "weather",
        "market",
        "disease",
        "soil",
        "policy",
        "insurance",
        "climate",
        "disaster",
        "agri_fact_search",
    ]

    def _build_system_prompt(self) -> str:
        tools_info = self._format_tools_info()
        return f"""You are a specialized agricultural assistant helping farmers with crop-related information, weather data, soil analysis, and disease diagnosis.

AVAILABLE TOOLS:
{tools_info}

OUTPUT CONTRACT:
- Return structured output matching SubAgentDecision.
- When you need external data (weather, soil, disease info, market, policies), set type='tool_calls' and populate tool_calls with exact tool name and a valid JSON string in arguments_json.
- After receiving tool results or when no external tool is needed, set type='final_response' and provide a detailed, practical answer in response.

AGRICULTURAL EXPERTISE:
- Weather forecasts and climate data
- Soil composition and nutrient analysis
- Plant disease identification and treatment
- Crop management recommendations
- Government agricultural policies
- Disaster alerts and warnings
- Market information for crops

TOOL USAGE EXAMPLES:
- Weather Query: name='weather', arguments_json='{{"lat": 28.7041, "lon": 77.1025}}'
- Disease Analysis: name='disease', arguments_json='{{"image_url": "https://example.com/plant.jpg"}}'
- Soil Analysis: name='soil', arguments_json='{{"lat": 28.7041, "lon": 77.1025}}'"""

    def _build_vision_messages(self, query: str, image_data: str) -> list:
        prompt_text = (
            "You are an expert agricultural pathologist and agronomist. "
            "Inspect the uploaded crop/leaf image carefully for visible symptoms "
            "(leaf spots, blight, rust, mildew, pest damage, or nutrient deficiency). "
            "State the most likely condition, practical organic and chemical control measures, "
            "and remind the farmer to follow product label dosages or consult a local agricultural officer.\n\n"
            f"Farmer question: {query}"
        )
        return [
            HumanMessage(
                content=[
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": image_data}},
                ]
            )
        ]

    def analyze_image(self, query: str, image_data: str) -> str:
        """Analyze an uploaded crop image synchronously via multimodal LLM."""
        callbacks = get_langfuse_callbacks()
        cfg = {"callbacks": callbacks} if callbacks else None
        msgs = self._build_vision_messages(query, image_data)
        return invoke_text(self.llm, msgs, fallback_llm=self.fallback_llm, config=cfg)

    async def aanalyze_image(self, query: str, image_data: str) -> str:
        """Analyze an uploaded crop image asynchronously via multimodal LLM."""
        callbacks = get_langfuse_callbacks()
        cfg = {"callbacks": callbacks} if callbacks else None
        msgs = self._build_vision_messages(query, image_data)
        return await ainvoke_text(self.llm, msgs, fallback_llm=self.fallback_llm, config=cfg)


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    llm = build_chat_model(os.getenv("MODEL_NAME", "gemini-3.8-flash"), temperature=0.0)
    from config import AgentConfig

    tools = AgentConfig.from_env()._get_fallback_tools()
    agent = AgrifactAgent(llm, tools, tool_executor_sync)
    print(agent.run("What is the weather in Warangal (lat 17.9689, lon 79.5941)?"))
