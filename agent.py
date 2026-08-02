"""
agent.py — LangGraph ReAct-агент для доменної задачі
«Туристичний планувальник».

Граф:
    START -> agent -> (conditional) -> tools -> agent -> ... -> END

  - agent: LLM (з прив'язаними tools) вирішує, чи потрібен tool call,
           чи можна відповісти напряму. Тут же перевіряються захисні
           механізми (max_steps, timeout, loop detection) та ведеться
           JSON-логування кроку.
  - tools: виконує обраний(і) tool call(и) через ToolNode.
  - conditional edge (should_continue): якщо в останньому AIMessage є
           tool_calls -> "tools", інакше -> END.

LLM-провайдер обирається через параметр --provider (gemini/openai/mistral/
ollama) або можна передати власний `llm` в build_graph().
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict
from dotenv import load_dotenv

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from logger import TrajectoryLogger
from safety import MAX_STEPS, TIMEOUT_SECONDS, LoopDetector, TimeoutGuard
from tools import ALL_TOOLS

load_dotenv()
# ══════════════════════════════════════════════════════════════════
# Structured output
# ══════════════════════════════════════════════════════════════════
class TripAnswer(BaseModel):
    """Структурована фінальна відповідь агента."""

    answer: str = Field(description="Фінальна відповідь користувачу")
    confidence: float = Field(description="Впевненість агента у відповіді (0.0-1.0)")
    sources: list[str] = Field(
        default_factory=list, description="Список tools, використаних для формування відповіді"
    )

# ══════════════════════════════════════════════════════════════════
# Helper: витягнути чистий текст з content (Gemini 3.x повертає список
# content-блоків замість простого рядка)
# ══════════════════════════════════════════════════════════════════
def extract_text(content) -> str:
    """Витягнути чистий текст з content, який може бути рядком або
    списком content-блоків (як повертають моделі Gemini 3.x)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)

# ══════════════════════════════════════════════════════════════════
# State
# ══════════════════════════════════════════════════════════════════
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    step_count: int
    stop_reason: str  # "" | "max_steps" | "timeout" | "loop_detected" | "completed"


# ══════════════════════════════════════════════════════════════════
# Побудова графа
# ══════════════════════════════════════════════════════════════════
def build_graph(
    llm,
    logger: TrajectoryLogger | None = None,
    max_steps: int = MAX_STEPS,
    timeout_seconds: float = TIMEOUT_SECONDS,
):
    """Зібрати LangGraph ReAct-агента.

    Args:
        llm: LangChain chat-модель (ще без bind_tools).
        logger: TrajectoryLogger для запису кроків (опційно).
        max_steps: Ліміт ітерацій циклу agent<->tools.
        timeout_seconds: Загальний тайм-аут виконання запиту.

    Returns:
        Скомпільований LangGraph app.
    """
    llm_with_tools = llm.bind_tools(ALL_TOOLS)
    loop_detector = LoopDetector(max_repeats=3)
    timeout_guard = TimeoutGuard(timeout_seconds=timeout_seconds)

    def agent_node(state: AgentState) -> dict:
        step = state.get("step_count", 0)

        # --- Захисний механізм: timeout ---
        if timeout_guard.is_expired():
            msg = AIMessage(
                content=(
                    f"⏱️ Досягнуто тайм-аут виконання ({timeout_seconds}с). "
                    f"Повертаю часткову відповідь на основі {step} виконаних кроків."
                )
            )
            if logger:
                logger.log_step(step + 1, "agent", str(state["messages"][-1].content)[:200],
                                 msg.content, [])
            return {"messages": [msg], "step_count": step + 1, "stop_reason": "timeout"}

        # --- Захисний механізм: max_steps ---
        if step >= max_steps:
            msg = AIMessage(
                content=(
                    f"🛑 Досягнуто ліміт кроків ({max_steps}). "
                    f"Повертаю часткову відповідь на основі виконаних дій."
                )
            )
            if logger:
                logger.log_step(step + 1, "agent", str(state["messages"][-1].content)[:200],
                                 msg.content, [])
            return {"messages": [msg], "step_count": step + 1, "stop_reason": "max_steps"}

        # --- Виклик LLM ---
        print(f"\n🤖 [AGENT, крок {step + 1}] LLM аналізує повідомлення й вирішує, що робити далі...")
        response = llm_with_tools.invoke(state["messages"])

        tool_calls_info = []
        if getattr(response, "tool_calls", None):
            for tc in response.tool_calls:
                tool_calls_info.append({"name": tc["name"], "args": tc["args"]})
                print(f"   → Рішення: викликати tool `{tc['name']}` з аргументами {tc['args']}")
                # --- Захисний механізм: детекція зациклення ---
                if loop_detector.check(tc["name"], tc["args"]):
                    loop_msg = AIMessage(
                        content=(
                            f"🔁 Виявлено зациклення: tool '{tc['name']}' викликається "
                            f"повторно з однаковими аргументами. Зупиняю виконання."
                        )
                    )
                    print(f"   🔁 LoopDetector: {tc['name']} викликано 3 рази поспіль з тими самими аргументами — зупиняю.")
                    if logger:
                        logger.log_step(
                            step + 1, "agent",
                            str(state["messages"][-1].content)[:200],
                            loop_msg.content, tool_calls_info,
                        )
                    return {
                        "messages": [loop_msg],
                        "step_count": step + 1,
                        "stop_reason": "loop_detected",
                    }
        else:
            print(f"   → Рішення: відповісти напряму (без tool call) — цикл завершується.")

        if logger:
            last_input = str(state["messages"][-1].content)[:200]
            output_repr = extract_text(response.content) or f"tool_calls: {tool_calls_info}"
            logger.log_step(step + 1, "agent", last_input, str(output_repr), tool_calls_info)

        stop_reason = "completed" if not tool_calls_info else ""
        return {"messages": [response], "step_count": step + 1, "stop_reason": stop_reason}

    def tools_node_with_logging(state: AgentState) -> dict:
        """Обгортка над ToolNode для логування результатів tool-виконання."""
        tool_node = ToolNode(ALL_TOOLS)
        result = tool_node.invoke(state)
        for msg in result.get("messages", []):
            if hasattr(msg, "tool_call_id"):
                print(f"   ✅ Результат [{getattr(msg, 'name', 'tool')}]: {str(msg.content)[:200]}")
                if logger:
                    logger.log_step(
                        state.get("step_count", 0), "tools",
                        f"tool_call_id={msg.tool_call_id}",
                        str(msg.content)[:500], [],
                    )
        return result

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        last_msg = state["messages"][-1]
        if state.get("stop_reason") in ("max_steps", "timeout", "loop_detected"):
            return "__end__"
        if getattr(last_msg, "tool_calls", None):
            return "tools"
        return "__end__"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node_with_logging)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "__end__": END})
    graph.add_edge("tools", "agent")

    return graph.compile()


# ══════════════════════════════════════════════════════════════════
# Формування структурованої відповіді (formatter)
# ══════════════════════════════════════════════════════════════════
def format_structured_answer(llm, final_state: dict) -> TripAnswer:
    """Перетворити фінальне повідомлення агента у структурований TripAnswer
    через with_structured_output.
    """
    structured_llm = llm.with_structured_output(TripAnswer)
    last_content = extract_text(final_state["messages"][-1].content)
    used_tools = sorted(
        {
            tc["name"]
            for m in final_state["messages"]
            if getattr(m, "tool_calls", None)
            for tc in m.tool_calls
        }
    )
    prompt = (
        "Ось фінальна відповідь ReAct-агента користувачу:\n\n"
        f"{last_content}\n\n"
        f"Використані інструменти: {used_tools}\n\n"
        "Сформуй структуровану відповідь: answer (сам текст відповіді), "
        "confidence (0.0-1.0, наскільки відповідь повна та обґрунтована), "
        "sources (список використаних інструментів)."
    )
    return structured_llm.invoke(prompt)


# ══════════════════════════════════════════════════════════════════
# LLM-фабрика для різних провайдерів
# ══════════════════════════════════════════════════════════════════
def get_llm(provider: str = "gemini", temperature: float = 0.1):
    """Створити LangChain chat-модель для обраного провайдера.

    Провайдери: "gemini", "openai", "mistral", "ollama".
    Потребує відповідного встановленого пакету та налаштованого API-ключа
    (див. README.md).
    """
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4.1", temperature=temperature)
    if provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(model="mistral-large-latest", temperature=temperature)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model="llama3", temperature=temperature)
    raise ValueError(f"Невідомий провайдер: {provider}")


# ══════════════════════════════════════════════════════════════════
# Демонстраційний запуск
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys

    provider = sys.argv[1] if len(sys.argv) > 1 else "gemini"
    llm = get_llm(provider)

    logger = TrajectoryLogger()
    app = build_graph(llm, logger=logger)

    query = "Яка погода у Києві на 3 дні і що там варто подивитися з історичних місць?"
    print(f"📩 Запит користувача: {query}")
    result = app.invoke({"messages": [HumanMessage(content=query)], "step_count": 0, "stop_reason": ""})

    print("\n" + "=" * 70)
    print("✅ Фінальна відповідь:", extract_text(result["messages"][-1].content))
    print("Кроків виконано:", result["step_count"])
    print("Причина зупинки:", result.get("stop_reason"))

    structured = format_structured_answer(llm, result)
    print("\nСтруктурована відповідь:")
    print(structured.model_dump_json(indent=2))

    logger.save("results/trajectory.json")
