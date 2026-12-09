"""Захист агента: вузол guard і три перевірки — зациклення, тайм-аут прогону, ліміт кроків.

Правила й пріоритет описано в docs/agent.md, розділ «Захист — вузол guard».
"""

import time

from langchain_core.messages import AIMessage

import config

# ============================== Перевірки ==============================


def _find_repeat(messages: list) -> bool:
    """Чи є виклик з тим самим інструментом і аргументами, що вже був у попередніх відповідях."""
    tool_calls = []
    for message in messages:
        if isinstance(message, AIMessage):
            # виклики цієї ж відповіді порівнюємо лише з попередніми відповідями: два однакові
            # виклики в одній відповіді — зайвий виклик, а не зациклення
            current_tool_calls = []
            for tool_call in message.tool_calls:
                if (tool_call["name"], tool_call["args"]) in tool_calls:
                    return True
                current_tool_calls.append((tool_call["name"], tool_call["args"]))
            tool_calls.extend(current_tool_calls)
    return False


def _timed_out(started_at: float) -> bool:
    """Чи вичерпано час прогону; started_at — з time.monotonic()."""
    return time.monotonic() - started_at > config.AGENT_TIMEOUT_S


def _steps_exceeded(steps: int) -> bool:
    """Чи вичерпано ліміт викликів моделі."""
    return steps >= config.MAX_STEPS


# ============================== Вузол графа ==============================


def guard(state: dict) -> dict:
    """Вузол захисту: перша причина зупинки за пріоритетом loop → timeout → step_limit."""
    # без викликів модель уже відповіла: зупиняти нічого, навіть якщо ліміти вичерпано
    if not state["messages"][-1].tool_calls:
        return {}

    if _find_repeat(state["messages"]):
        return {"stop_reason": "loop"}

    if _timed_out(state["started_at"]):
        return {"stop_reason": "timeout"}

    if _steps_exceeded(state["steps"]):
        return {"stop_reason": "step_limit"}

    return {}
