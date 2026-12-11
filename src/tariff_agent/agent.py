from __future__ import annotations

from typing import Any

import mlflow
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from tariff_agent.config import get_settings
from tariff_agent.pricing_tool import lookup_precomputed_cost

SYSTEM_PROMPT = (
    "You are an energy tariff comparison assistant. "
    "Call calculate_annual_cost_tool whenever an annual consumption in kWh is mentioned. "
    "Ground your answer strictly in the returned tool results. "
    "Do not invent or recalculate prices manually."
)

_LLM_WITH_TOOLS = None


def _cfg_value(cfg: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if hasattr(cfg, name) and getattr(cfg, name) is not None:
            return getattr(cfg, name)
    return default


def _configure_mlflow() -> None:
    """Configure MLflow tracking URI, experiment, and LangChain/OpenAI autologging."""
    cfg = get_settings()
    tracking_uri = _cfg_value(cfg, "mlflow_tracking_uri", "MLFLOW_TRACKING_URI")
    experiment_name = _cfg_value(
        cfg,
        "mlflow_experiment_name",
        "MLFLOW_EXPERIMENT_NAME",
        default="energy-tariff-agent",
    )

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    if experiment_name:
        mlflow.set_experiment(experiment_name)

    # Enable LangChain/OpenAI autologging if available
    for autolog_fn in (
        getattr(getattr(mlflow, "langchain", None), "autolog", None),
        getattr(getattr(mlflow, "openai", None), "autolog", None),
    ):
        if callable(autolog_fn):
            try:
                autolog_fn(log_models=False)
            except TypeError:
                autolog_fn()
            except (RuntimeError, ImportError, AttributeError, ValueError, OSError) as exc:
                print(f"[MLflow autolog warning] {exc}")



@tool
def calculate_annual_cost_tool(annual_kwh: float, energy_type: str = "electricity") -> list[dict]:
    """Return precomputed annual and monthly energy tariff estimates for a given consumption in kWh."""
    return lookup_precomputed_cost(annual_kwh=annual_kwh, energy_type=energy_type)


def build_agent():
    """Build and cache a LangChain ChatOpenAI client configured for local/OpenAI endpoints."""
    global _LLM_WITH_TOOLS
    if _LLM_WITH_TOOLS is None:
        cfg = get_settings()
        model = _cfg_value(cfg, "llm_model", "LLM_MODEL", default="qwen3:1.7b")
        base_url = _cfg_value(cfg, "llm_base_url", "LLM_BASE_URL")
        api_key = _cfg_value(cfg, "llm_api_key", "LLM_API_KEY", default="ollama")
        temperature = float(_cfg_value(cfg, "llm_temperature", "LLM_TEMPERATURE", default=0.1))

        llm = ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
        )
        _LLM_WITH_TOOLS = llm.bind_tools([calculate_annual_cost_tool])
    return _LLM_WITH_TOOLS


def _invoke_llm_with_span(llm_with_tools: Any, messages: list[Any], span_name: str) -> Any:
    """Invoke the bound chat model inside an explicit MLflow LLM span."""
    with mlflow.start_span(name=span_name, span_type="LLM") as span:
        span.set_inputs({"message_count": len(messages), "last_role": getattr(messages[-1], "type", "unknown")})
        ai_msg = llm_with_tools.invoke(messages)
        span.set_outputs(
            {
                "content": str(getattr(ai_msg, "content", "") or ""),
                "tool_calls": getattr(ai_msg, "tool_calls", None) or [],
            }
        )
        return ai_msg


@mlflow.trace(name="run_tariff_agent")
def run_agent(user_prompt: str) -> str:
    """Execute one user prompt with LangChain tool calling backed by precomputed tiers."""
    _configure_mlflow()
    llm_with_tools = build_agent()
    tools_by_name = {"calculate_annual_cost_tool": calculate_annual_cost_tool}

    messages: list[Any] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    ai_msg = _invoke_llm_with_span(llm_with_tools, messages, span_name="llm_tool_decision")
    messages.append(ai_msg)

    tool_calls = getattr(ai_msg, "tool_calls", None) or []
    for tool_call in tool_calls:
        selected_tool = tools_by_name.get(tool_call["name"])
        if selected_tool is not None:
            tool_msg = selected_tool.invoke(tool_call)
            messages.append(tool_msg)

    if tool_calls:
        final_msg = _invoke_llm_with_span(llm_with_tools, messages, span_name="llm_final_response")
        return str(final_msg.content or "")

    return str(ai_msg.content or "")