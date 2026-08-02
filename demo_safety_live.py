"""
demo_safety_live.py — Демонстрація захисних механізмів на РЕАЛЬНОМУ агенті
(а не в ізольованому unit-тесті з safety.py).

Показує:
  1. Що відбувається, коли досягнуто max_steps (штучно занижено до 1).
  2. Що відбувається, коли досягнуто timeout (штучно занижено до 0.01с).
  3. Демонстрацію LoopDetector на форсованому повторному виклику.

Запуск:
    python demo_safety_live.py
"""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage

from agent import build_graph, get_llm
from logger import TrajectoryLogger


def demo_max_steps():
    print("=" * 70)
    print("ДЕМО 1: max_steps (штучно занижено до 1)")
    print("=" * 70)
    llm = get_llm("gemini")
    logger = TrajectoryLogger()
    # Складний запит, що вимагає кількох tool calls — за 1 крок не встигне.
    app = build_graph(llm, logger=logger, max_steps=1)
    query = (
        "Сплануй подорож у Рим на 4 дні: яка там погода, що варто подивитися "
        "з історичних місць та який орієнтовний бюджет у форматі luxury?"
    )
    result = app.invoke(
        {"messages": [HumanMessage(content=query)], "step_count": 0, "stop_reason": ""}
    )
    print(f"Причина зупинки: {result.get('stop_reason')}")
    print(f"Кроків виконано: {result['step_count']}")
    print(f"Фінальне повідомлення: {result['messages'][-1].content}\n")
    logger.save("results/trajectory_demo_max_steps.json")
    print()


def demo_timeout():
    print("=" * 70)
    print("ДЕМО 2: timeout (штучно занижено до 0.01с)")
    print("=" * 70)
    llm = get_llm("gemini")
    logger = TrajectoryLogger()
    app = build_graph(llm, logger=logger, timeout_seconds=0.01)
    query = "Яка погода у Львові?"
    result = app.invoke(
        {"messages": [HumanMessage(content=query)], "step_count": 0, "stop_reason": ""}
    )
    print(f"Причина зупинки: {result.get('stop_reason')}")
    print(f"Кроків виконано: {result['step_count']}")
    print(f"Фінальне повідомлення: {result['messages'][-1].content}\n")
    logger.save("results/trajectory_demo_timeout.json")
    print()


def demo_loop_detection():
    print("=" * 70)
    print("ДЕМО 3: LoopDetector (форсована перевірка повторюваних викликів)")
    print("=" * 70)
    print(
        "LLM зазвичай сама не зациклюється на ідентичних викликах, тому тут "
        "напряму перевіряємо клас LoopDetector так, як його використовує agent_node "
        "у agent.py — це найнадійніший спосіб продемонструвати механізм детерміновано."
    )
    from safety import LoopDetector

    detector = LoopDetector(max_repeats=3)
    repeated_call = ("get_weather", {"city": "Kyiv", "days": 1})
    for i in range(1, 5):
        looped = detector.check(*repeated_call)
        print(f"  Виклик {i}: get_weather(city=Kyiv, days=1) -> loop_detected={looped}")
        if looped:
            print(
                "  🔁 Зациклення виявлено — саме так агент у agent.py зупинить "
                "виконання й поверне AIMessage з поясненням користувачу."
            )
            break
    print()


if __name__ == "__main__":
    demo_max_steps()
    demo_timeout()
    demo_loop_detection()
    print("Усі демонстрації завершено. Файли trajectory_demo_*.json збережено.")