"""Пам'ять графа: редьюсер past_steps, потоки (thread_id) і продовження з чекпойнта.

Тести написано до коду. Чекпойнтер тут — InMemorySaver: той самий журнал, що SqliteSaver, але в
пам'яті, тож тести не пишуть у справжню agent_state.db.
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from fakes import FakeModel
# модуль, а не імена з нього: поки add_or_reset і new_question не написано, падають лише ці тести,
# а не збирання всього набору
import plan_execute
from planning import Plan
from response import ModelAnswer
from test_plan_execute import decision, fake_executor

QUERY_1 = "Що змінилося в автозапуску за тиждень?"
QUERY_2 = "А що з драйверами?"


def thread(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def final(answer: str) -> ModelAnswer:
    return ModelAnswer(status="answered", answer=answer, confidence=0.8)


class FailOnceModel(FakeModel):
    """Перший виклик падає, як при обриві зв'язку з моделлю; далі відповідає по черзі."""

    def __init__(self, *replies: object) -> None:
        super().__init__(*replies)
        self.failed = False

    def invoke(self, request: object) -> object:
        if not self.failed:
            self.failed = True
            raise RuntimeError("зв'язок з моделлю зник")
        return super().invoke(request)


# ============================== Редьюсер ==============================


class TestReducer:
    def test_reducer_appends(self):
        assert plan_execute.add_or_reset([{"step": "крок 1"}], [{"step": "крок 2"}]) == [{"step": "крок 1"}, {"step": "крок 2"}]

    def test_reducer_resets(self):
        # None — сигнал «нове питання»: кроки попереднього питання прибираються
        assert plan_execute.add_or_reset([{"step": "крок 1"}], None) == []


# ============================== Нове питання ==============================


def test_new_question():
    # вхід нового питання: саме питання і скинуті робочі поля попереднього
    state = plan_execute.new_question(QUERY_2)

    assert state["query"] == QUERY_2
    assert state["plan"] == []
    assert state["past_steps"] is None
    assert state["replans"] == 0
    assert state["stop_reason"] is None


# ============================== Потоки ==============================


def test_second_question_same_thread():
    # друге питання в тому ж потоці бачить лише свої кроки, а не кроки першого
    graph = plan_execute.build_graph(
        FakeModel(Plan(goal="Мета 1", steps=["крок 1"]), Plan(goal="Мета 2", steps=["крок A"])),
        fake_executor("відповідь 1", "відповідь A")[0],
        FakeModel(decision("continue"), decision("continue")),
        FakeModel(final("Підсумок 1"), final("Підсумок 2")),
        checkpointer=InMemorySaver(),
    )
    graph.invoke(plan_execute.new_question(QUERY_1), thread("діалог"))
    result = graph.invoke(plan_execute.new_question(QUERY_2), thread("діалог"))

    assert [s["step"] for s in result["past_steps"]] == ["крок A"]
    assert result["query"] == QUERY_2
    assert result["response"]["answer"] == "Підсумок 2"


def test_threads_independent():
    # два потоки не змішуються: другий не бачить і не змінює стан першого
    graph = plan_execute.build_graph(
        FakeModel(Plan(goal="Мета 1", steps=["крок 1", "крок 2"]), Plan(goal="Мета 2", steps=["крок A"])),
        fake_executor("відповідь 1", "відповідь 2", "відповідь A")[0],
        FakeModel(decision("continue"), decision("continue"), decision("continue")),
        FakeModel(final("Підсумок 1"), final("Підсумок 2")),
        checkpointer=InMemorySaver(),
    )
    graph.invoke(plan_execute.new_question(QUERY_1), thread("перший"))
    graph.invoke(plan_execute.new_question(QUERY_2), thread("другий"))
    first = graph.get_state(thread("перший")).values

    assert first["query"] == QUERY_1
    assert [s["step"] for s in first["past_steps"]] == ["крок 1", "крок 2"]
    assert first["response"]["answer"] == "Підсумок 1"


# ============================== Продовження з чекпойнта ==============================


def test_resume_after_failure():
    # replanner падає після першого кроку; продовження з чекпойнта не повторює ні план, ні виконаний крок.
    # planner має лише одну відповідь: повторний виклик упав би на порожньому списку
    graph = plan_execute.build_graph(
        FakeModel(Plan(goal="Мета", steps=["крок 1", "крок 2"])),
        fake_executor("відповідь 1", "відповідь 2")[0],
        FailOnceModel(decision("continue"), decision("continue")),
        FakeModel(final("Підсумок")),
        checkpointer=InMemorySaver(),
    )
    with pytest.raises(RuntimeError):
        graph.invoke(plan_execute.new_question(QUERY_1), thread("діалог"))

    # у журналі — стан після кроку 1, далі має йти replanner
    saved = graph.get_state(thread("діалог"))
    assert [s["step"] for s in saved.values["past_steps"]] == ["крок 1"]
    assert saved.next == ("replanner",)

    result = graph.invoke(None, thread("діалог"))

    steps = result["past_steps"]
    assert [s["step"] for s in steps] == ["крок 1", "крок 2"]
    assert "відповідь 1" in str(steps[0]) and "відповідь 2" in str(steps[1])
    assert result["response"]["answer"] == "Підсумок"
