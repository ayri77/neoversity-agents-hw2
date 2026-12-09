"""Вивід стану в консоль: _print_state(values, next_nodes) з plan_execute.

Тести перевіряють зміст, а не оформлення: що потрібне видно, нічого не падає, сирий вивід інструментів
не заливає екран. Порядок рядків, роздільники й підписи — на розсуд автора функції.
Форма values — та сама, що повертає graph.get_state(run_config).values.
"""

from test_plan_execute import step_entry

import plan_execute

QUERY = "Що змінилося в автозапуску за тиждень?"

# довгий сирий вивід інструмента; кінцевої мітки на екрані бути не повинно
RAW_RESULT = '{"sections": {"startup": {"removed": ["Notion"]}}}' + " " * 300 + "КІНЕЦЬ_СИРОГО_ВИВОДУ"
SOURCE = {"tool": "compare_snapshots", "args": {"sections": ["startup"]}, "result": RAW_RESULT}

STEP_1 = "Порівняти знімки автозапуску за тиждень"
STEP_2 = "Перевірити служби за той самий період"


def finished(stop_reason: str | None = None) -> dict:
    """Стан після responder: два кроки, фінальна відповідь."""
    return {
        "query": QUERY,
        "goal": "Мета",
        "plan": [],
        "replans": 0,
        "stop_reason": stop_reason,
        "past_steps": [
            step_entry(STEP_1, "Видалено Notion", duration_s=51.8, sources=[SOURCE]),
            step_entry(STEP_2, "Знімків служб немає", status="no_data", duration_s=12.3),
        ],
        "response": {
            "status": "answered",
            "answer": "За тиждень з автозапуску видалено Notion.",
            "confidence": 0.9,
            "clarification_question": None,
            "sources": [SOURCE],
            "stop_reason": stop_reason,
        },
    }


def printed(capsys, values: dict, next_nodes: tuple) -> str:
    plan_execute._print_state(values, next_nodes)
    return capsys.readouterr().out


# ============================== Прогін завершено ==============================


class TestFinished:
    def test_query_and_answer(self, capsys):
        out = printed(capsys, finished(), ())
        assert QUERY in out
        assert "За тиждень з автозапуску видалено Notion." in out

    def test_steps(self, capsys):
        # кожен крок: текст, статус і час — час лежить у записі кроку, а не в result
        out = printed(capsys, finished(), ())
        assert STEP_1 in out and STEP_2 in out
        assert "answered" in out and "no_data" in out
        assert "51.8" in out and "12.3" in out

    def test_tools(self, capsys):
        # який інструмент і з якими аргументами викликано
        out = printed(capsys, finished(), ())
        assert "compare_snapshots" in out
        assert "startup" in out

    def test_raw_tool_result_not_dumped(self, capsys):
        # повний вивід інструмента не друкується: або зовсім, або обрізаний
        out = printed(capsys, finished(), ())
        assert "КІНЕЦЬ_СИРОГО_ВИВОДУ" not in out

    def test_tab_not_literal(self, capsys):
        # табуляція — "\t"; "/t" надрукувався б як є
        out = printed(capsys, finished(), ())
        assert "/t" not in out


# ============================== Прогін зупинено лімітом ==============================


def test_stopped_shows_reason_and_answer(capsys):
    # responder і при зупинці пише, що вдалося зібрати, тож видно і причину, і відповідь
    out = printed(capsys, finished(stop_reason="step_limit"), ())
    assert "step_limit" in out or plan_execute.RUN_STOP_REASONS["step_limit"] in out
    assert "За тиждень з автозапуску видалено Notion." in out


# ============================== Прогін перервано ==============================


def test_interrupted_run(capsys):
    # перервано після executor: ключа response ще немає, далі має йти replanner
    values = {
        "query": QUERY,
        "goal": "Мета",
        "plan": [STEP_1, STEP_2],
        "replans": 0,
        "stop_reason": None,
        "past_steps": [step_entry(STEP_1, "Видалено Notion", duration_s=51.8)],
    }
    out = printed(capsys, values, ("replanner",))
    assert STEP_1 in out
    assert "replanner" in out


def test_empty_thread(capsys):
    # потоку немає (наприклад, одрук у thread_id): values порожній, але функція не падає і щось каже
    out = printed(capsys, {}, ())
    assert out.strip()
