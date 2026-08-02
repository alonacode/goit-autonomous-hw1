"""
safety.py — Захисні механізми для ReAct-агента:
  - MAX_STEPS: обмеження кількості ітерацій циклу agent<->tools.
  - TIMEOUT_SECONDS: загальний тайм-аут виконання одного запиту.
  - LoopDetector: детекція повторюваних tool calls (зациклення).
  - TimeoutGuard: допоміжний клас для перевірки загального часу виконання.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any


MAX_STEPS = 10
TIMEOUT_SECONDS = 90


class LoopDetector:
    """Детектор зациклення агента — виявляє повторювані виклики
    одного й того самого tool з однаковими аргументами.

    Логіка: якщо останні `max_repeats` викликів мають однаковий
    хеш (назва tool + відсортовані аргументи), вважаємо це зациклюванням.
    """

    def __init__(self, max_repeats: int = 3):
        self.recent_calls: list[str] = []
        self.max_repeats = max_repeats

    @staticmethod
    def _hash_call(tool_name: str, args: dict[str, Any]) -> str:
        payload = f"{tool_name}:{sorted(args.items())}"
        return hashlib.md5(payload.encode("utf-8")).hexdigest()

    def check(self, tool_name: str, args: dict[str, Any]) -> bool:
        """Зареєструвати виклик та перевірити, чи є зациклення.

        Returns:
            True, якщо останні `max_repeats` викликів ідентичні
            (тобто виявлено зациклення).
        """
        call_hash = self._hash_call(tool_name, args)
        self.recent_calls.append(call_hash)
        if len(self.recent_calls) >= self.max_repeats:
            last_n = self.recent_calls[-self.max_repeats:]
            if len(set(last_n)) == 1:
                return True
        return False

    def reset(self) -> None:
        self.recent_calls.clear()


class TimeoutGuard:
    """Простий тайм-аут-хелпер на базі time.monotonic().

    Використовується у вузлі agent для перевірки, чи не перевищено
    загальний ліміт часу виконання запиту.
    """

    def __init__(self, timeout_seconds: float = TIMEOUT_SECONDS):
        self.timeout_seconds = timeout_seconds
        self.start_time = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.start_time

    def is_expired(self) -> bool:
        return self.elapsed() >= self.timeout_seconds


if __name__ == "__main__":
    # Демонстрація LoopDetector
    print("=== Демонстрація LoopDetector ===")
    detector = LoopDetector(max_repeats=3)
    calls = [
        ("get_weather", {"city": "Kyiv", "days": 1}),
        ("get_weather", {"city": "Kyiv", "days": 1}),
        ("get_weather", {"city": "Kyiv", "days": 1}),
    ]
    for i, (name, args) in enumerate(calls, start=1):
        looped = detector.check(name, args)
        print(f"  Виклик {i}: {name}({args}) -> loop_detected={looped}")

    # Демонстрація TimeoutGuard
    print("\n=== Демонстрація TimeoutGuard ===")
    guard = TimeoutGuard(timeout_seconds=1.0)
    print(f"  Одразу після старту: expired={guard.is_expired()}")
    time.sleep(1.2)
    print(f"  Після сну 1.2с (ліміт 1.0с): expired={guard.is_expired()}")
