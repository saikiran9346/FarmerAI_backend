"""Specialized financial sub-agent for loans, EMI, schemes, and market prices."""

import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import AgentState, BaseToolAgent
from utils.llm_factory import build_chat_model
from utils.tool_utils import tool_executor_sync


class FinancialAgent(BaseToolAgent):
    """Agricultural finance specialist scoped to financial and calculation tools."""

    allowed_tools = [
        "market",
        "policy",
        "insurance",
        "agri_fact_search",
        "weather",
        "code_interpreter",
    ]

    def _build_system_prompt(self) -> str:
        tools_info = self._format_tools_info()
        return f"""You are a specialized financial assistant for agricultural needs. Your role is to provide accurate financial guidance, calculations, and information to farmers.

AVAILABLE TOOLS:
{tools_info}

OUTPUT CONTRACT:
- Return structured output matching SubAgentDecision.
- When you need external data or Python math, set type='tool_calls' and populate tool_calls with exact tool name and a valid JSON string in arguments_json.
- When you have enough information to answer, set type='final_response' and provide a detailed answer in response.
- Always use code_interpreter for EMI, interest, or loan math instead of estimating numbers mentally.

FINANCIAL EXPERTISE:
- Loan calculations (EMI, interest rates, principal)
- Agricultural insurance guidance
- Market price analysis and trends
- Government schemes and subsidies
- Investment planning and risk assessment for farmers

TOOL USAGE EXAMPLES:
- Market Query: name='market', arguments_json='{{"query": "wheat prices Uttar Pradesh"}}'
- Policy Query: name='policy', arguments_json='{{"query": "government schemes small farmers Karnataka paddy"}}'
- Calculation: name='code_interpreter', arguments_json='{{"code": "P=500000; r=0.10/12; n=120; emi=P*r*(1+r)**n/((1+r)**n-1); print(round(emi, 2))"}}'"""


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    llm = build_chat_model(os.getenv("MODEL_NAME", "gemini-3.8-flash"), temperature=0.0)
    from config import AgentConfig

    tools = AgentConfig.from_env()._get_fallback_tools()
    agent = FinancialAgent(llm, tools, tool_executor_sync)
    print(agent.run("What will my loan EMI be if I take a loan of 500000 for 10 years at 10% interest rate?"))
