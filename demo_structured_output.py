"""
demo_structured_output.py — Демонстрація Завдання 2: 2-3 приклади, де агент
правильно використовує tools ТА формує структуровану відповідь (TripAnswer)
через with_structured_output.
"""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage

from agent import build_graph, format_structured_answer, get_llm
from logger import TrajectoryLogger

DEMO_QUERIES = [
    "Яка погода у Львові на 2 дні?",
    "Скільки коштуватиме подорож у Париж на 3 дні у форматі budget?",
    "Що подивитися в Римі з історичних місць та яка там погода?",
]


def run_demo():
    llm = get_llm("gemini")

    for i, query in enumerate(DEMO_QUERIES, start=1):
        print("=" * 70)
        print(f"ПРИКЛАД {i}: {query}")
        print("=" * 70)

        logger = TrajectoryLogger()
        app = build_graph(llm, logger=logger)
        result = app.invoke(
            {"messages": [HumanMessage(content=query)], "step_count": 0, "stop_reason": ""}
        )

        used_tools = [
            tc["name"]
            for m in result["messages"]
            if getattr(m, "tool_calls", None)
            for tc in m.tool_calls
        ]
        print(f"Викликані tools: {used_tools}")
        print(f"Кроків: {result['step_count']}, причина зупинки: {result.get('stop_reason')}")

        structured = format_structured_answer(llm, result)
        print("\nСтруктурована відповідь (TripAnswer):")
        print(structured.model_dump_json(indent=2))

        logger.save(f"results/trajectory_structured_demo_{i}.json")
        print()


if __name__ == "__main__":
    run_demo()