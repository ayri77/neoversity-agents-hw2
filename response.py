"""Фінальна відповідь агента: джерела з історії, схема відповіді моделі та запит до неї."""

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from prompts import schema_fields


ANSWER_STATUSES = Literal["answered", "no_data", "unsupported", "needs_clarification"]
ANSWER_INSTRUCTION = "Оформи свою останню відповідь: заповни поля, текст відповіді не скорочуй. Поля:"
STOP_REASONS = {
    "loop": "Агента зупинено через зациклення.",
    "timeout": "Агента зупинено через тайм-аут.",
    "step_limit": "Агента зупинено через обмеження кількості кроків.",
}


def collect_sources(messages: list) -> list[dict]:
    """Успішні виклики інструментів у порядку викликів: tool, args і result дослівно.

    Виклик з помилкою або без результату (зупинив guard) — не джерело; порожній успішний — джерело.
    """
    tool_calls = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            tool_calls.extend(msg.tool_calls)

    tool_answers = [m for m in messages if isinstance(m, ToolMessage)]

    # результат шукаємо за id виклику: порядок результатів може не збігатися з порядком викликів
    by_id = {r.tool_call_id: r for r in tool_answers}

    tool_executed = []
    for call in tool_calls:
        answer = by_id.get(call["id"])
        if answer is not None and answer.status == "success":
            tool_executed.append({"tool": call["name"], "args": call["args"], "result": answer.content})

    return tool_executed


class ModelAnswer(BaseModel):
    """Відповідь користувачеві"""

    status: ANSWER_STATUSES = Field(
        description="Стан відповіді. answered - відповідь надано, "
        "no_data - дані за потрібний період не знайдено, "
        "unsupported - такого показника немає в інструментів, "
        "needs_clarification - потрібно уточнення"
    )
    answer: str = Field(description="Суть відповіді користувачеві.")
    confidence: float = Field(description="Оцінка впевненості у відповіді від 0 до 1", ge=0, le=1)
    clarification_question: str | None = Field(
        default=None, description="Уточнювальне запитання, лише якщо status = needs_clarification"
    )


def answer_request(messages: list) -> list:
    """Запит на структуровану відповідь: історія + прохання з описами полів ModelAnswer.

    Повертає новий список, щоб прохання не потрапило в історію графа. Описи полів — у тексті,
    бо без них gemma через Ollama плутала статуси (проба: 4 з 6 без описів, 6 з 6 з описами).
    """
    # описи беремо зі схеми, щоб не писати їх двічі
    text = ANSWER_INSTRUCTION + "\n" + schema_fields(ModelAnswer)

    return messages + [HumanMessage(text)]


def code_response(status: str, answer: str, sources: list) -> dict:
    """Відповідь від коду, без моделі (зупинив guard або сталася помилка): ті самі поля, що з ModelAnswer."""
    return {
        "status": status,
        "answer": answer,
        "confidence": 0.0,
        "clarification_question": None,
        "sources": sources,
    }
