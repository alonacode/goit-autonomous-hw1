"""
logger.py — Логування повної траєкторії виконання ReAct-агента у JSON.

TrajectoryLogger фіксує кожен крок (вузол agent або tools): вхід, вихід,
tool calls, timestamp та elapsed-час — це потрібно для post-mortem
аналізу, коли треба зрозуміти, чому агент дав неправильну відповідь.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any


class TrajectoryLogger:
    """Логер траєкторії виконання ReAct-агента."""

    def __init__(self):
        self.steps: list[dict[str, Any]] = []
        self.start_time = time.monotonic()

    def log_step(
        self,
        step_num: int,
        node: str,
        input_data: str,
        output_data: str,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        """Записати один крок виконання.

        Args:
            step_num: Номер кроку (наскрізна нумерація в межах запуску).
            node: Назва вузла графа ("agent" або "tools").
            input_data: Вхідні дані кроку (обрізаються до 500 символів).
            output_data: Вихідні дані кроку (обрізаються до 500 символів).
            tool_calls: Список викликаних tools (назва + аргументи), якщо є.
        """
        self.steps.append(
            {
                "step": step_num,
                "node": node,
                "input": str(input_data)[:500],
                "output": str(output_data)[:500],
                "tool_calls": tool_calls or [],
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                "elapsed_ms": int((time.monotonic() - self.start_time) * 1000),
            }
        )

    def save(self, filepath: str) -> None:
        """Зберегти повну траєкторію у JSON-файл (UTF-8, кирилиця не екранується)."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "total_steps": len(self.steps),
                    "total_time_ms": int((time.monotonic() - self.start_time) * 1000),
                    "trajectory": self.steps,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"Trajectory saved: {filepath} ({len(self.steps)} steps)")

    def reset(self) -> None:
        self.steps.clear()
        self.start_time = time.monotonic()


if __name__ == "__main__":
    # Швидка демонстрація
    logger = TrajectoryLogger()
    logger.log_step(1, "agent", "Яка погода у Києві?", "tool_call: get_weather(Kyiv)", [
        {"name": "get_weather", "args": {"city": "Kyiv", "days": 1}}
    ])
    logger.log_step(2, "tools", "get_weather(Kyiv, 1)", "Kyiv: 15°C, Хмарно (прогноз на 1 дн.)")
    logger.log_step(3, "agent", "observation: Kyiv 15°C", "Фінальна відповідь: у Києві 15°C, хмарно.")
    logger.save("demo_trajectory.json")
