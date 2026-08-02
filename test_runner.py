"""
test_runner.py — Прогін 3-5 тест-кейсів різної складності та збір
результатів у test_results.json (Завдання 4).
"""

from __future__ import annotations

import argparse
import json
import time

from langchain_core.messages import HumanMessage

from agent import build_graph, extract_text, get_llm
from logger import TrajectoryLogger

TEST_CASES = [
    {
        "id": "TC-001",
        "query": "Яка погода у Києві?",
        "expected": "Інформація про поточну/прогнозовану погоду в Києві",
        "complexity": "simple",
    },
    {
        "id": "TC-002",
        "query": "Порівняй погоду у Києві та Львові на 2 дні",
        "expected": "Порівняння погоди двох міст (2 виклики get_weather)",
        "complexity": "medium",
    },
    {
        "id": "TC-003",
        "query": "Скільки коштуватиме подорож у Париж на 5 днів у форматі 'mid' і скільки це в євро?",
        "expected": "Оцінка бюджету + конвертація в EUR (2 tools: estimate_trip_budget, convert_currency)",
        "complexity": "medium",
    },
    {
        "id": "TC-004",
        "query": (
            "Сплануй подорож у Рим на 4 дні: яка там погода, що варто подивитися "
            "з історичних місць та який орієнтовний бюджет у форматі luxury?"
        ),
        "expected": "Комплексна відповідь: погода + атракції + бюджет (3 tools)",
        "complexity": "complex",
    },
    {
        "id": "TC-005",
        "query": "Яка столиця Австралії?",  # запит НЕ потребує жодного tool
        "expected": "Пряма відповідь без виклику tools (перевірка, що агент не викликає tool даремно)",
        "complexity": "simple",
    },
]


def run_tests(provider: str = "gemini", output_path: str = "results/test_results.json") -> list[dict]:
    llm = get_llm(provider)
    results = []

    for tc in TEST_CASES:
        print(f"Running {tc['id']}: {tc['query'][:60]}...")
        logger = TrajectoryLogger()
        app = build_graph(llm, logger=logger)
        start = time.monotonic()

        try:
            result = app.invoke(
                {"messages": [HumanMessage(content=tc["query"])], "step_count": 0, "stop_reason": ""}
            )
            actual = extract_text(result["messages"][-1].content)
            print(f"   → Відповідь: {actual}")
            steps = result["step_count"]
            stop_reason = result.get("stop_reason", "")
            status = "success" if stop_reason not in ("max_steps", "timeout", "loop_detected") else "partial"

            tool_calls = []
            for msg in result.get("messages", []):
                if getattr(msg, "tool_calls", None):
                    for call in msg.tool_calls:
                        tool_calls.append(call.get("name", "unknown"))
        except Exception as e:  # noqa: BLE001
            actual = f"Error: {e}"
            steps = -1
            status = "error"
            tool_calls = []
            stop_reason = "exception"

        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.save(f"results/trajectory_{tc['id']}.json")

        results.append(
            {
                "test_id": tc["id"],
                "query": tc["query"],
                "expected": tc["expected"],
                "actual": str(actual)[:500],
                "status": status,
                "stop_reason": stop_reason,
                "steps": steps,
                "tool_calls": tool_calls,
                "elapsed_ms": elapsed_ms,
                "complexity": tc["complexity"],
            }
        )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved: {output_path} ({len(results)} test cases)")
    for r in results:
        print(f"  {r['test_id']}: {r['status']} ({r['steps']} steps, {r['elapsed_ms']}ms)")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Прогнати тест-кейси ReAct-агента")
    parser.add_argument(
        "--provider", default="gemini", choices=["gemini", "openai", "mistral", "ollama"]
    )
    parser.add_argument("--output", default="results/test_results.json")
    args = parser.parse_args()

    run_tests(provider=args.provider, output_path=args.output)
