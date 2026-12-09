"""Пам'ять графа: редьюсер past_steps, потоки (thread_id) і продовження з чекпойнта.

Тести написано до коду. Чекпойнтер тут — InMemorySaver: той самий журнал, що SqliteSaver, але в
пам'яті, тож тести не пишуть у справжню agent_state.db.
"""

import pytest
from fakes import FakeModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_plan_execute import DONE, decision, fake_executor

# модуль, а не імена з нього: поки add_or_reset і new_question не написано, падають лише ці тести,
# а не збирання всього набору
import plan_execute
from planning import Plan
from response import ModelAnswer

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
        assert plan_execute.add_or_reset([{"step": "крок 1"}], [{"step": "крок 2"}]) == [
            {"step": "крок 1"},
            {"step": "крок 2"},
        ]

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


# ============================== Історія діалогу ==============================
#
# history — усі завершені питання потоку: {"query", "answer"}. Пише лише responder, тож перерване
# питання в історію не потрапляє. Редьюсер — operator.add: історія тільки дописується, не чиститься.
# Читає лише planner: останні 3 питання — парами повідомлень Human/AI між system і поточним питанням.


def asked(query: str, answer: str) -> dict:
    return {"query": query, "answer": answer}


def planner_state(history: list) -> dict:
    return {"query": QUERY_2, "plan": [], "past_steps": [], "history": history}


def kinds(messages: list) -> list[type]:
    return [type(message) for message in messages]


class TestHistory:
    def test_new_question_keeps_history(self):
        # вхід нового питання не містить history: інакше він би або нічого не дав, або зламав історію
        assert "history" not in plan_execute.new_question(QUERY_2)

    def test_responder_writes_history(self):
        result = plan_execute.responder(DONE, responder_llm=FakeModel(final("Підсумок")))
        assert result["history"] == [asked(DONE["query"], "Підсумок")]

    def test_off_topic_writes_history(self):
        # відповідь без моделі (план порожній) — теж відповідь користувачеві, тож теж в історію
        state = {"query": "Як приготувати борщ?", "plan": [], "past_steps": [], "replans": 0, "stop_reason": None}
        result = plan_execute.responder(state, responder_llm=FakeModel())
        assert result["history"] == [asked("Як приготувати борщ?", plan_execute.OFF_TOPIC_ANSWER)]

    def test_planner_first_question(self):
        # історії немає — запит як і раніше: system і питання
        llm = FakeModel(Plan(goal="Мета", steps=["крок 1"]))
        plan_execute.planner(planner_state([]), planner_llm=llm)
        assert kinds(llm.request) == [SystemMessage, HumanMessage]
        assert llm.request[-1].content == QUERY_2

    def test_planner_history_as_messages(self):
        llm = FakeModel(Plan(goal="Мета", steps=["крок 1"]))
        plan_execute.planner(planner_state([asked(QUERY_1, "Видалено Notion")]), planner_llm=llm)

        assert kinds(llm.request) == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
        assert [m.content for m in llm.request[1:]] == [QUERY_1, "Видалено Notion", QUERY_2]

    def test_planner_last_three(self):
        # з п'яти попередніх питань planner бачить лише три останні, у тому ж порядку
        history = [asked(f"питання {n}", f"відповідь {n}") for n in range(1, 6)]
        llm = FakeModel(Plan(goal="Мета", steps=["крок 1"]))
        plan_execute.planner(planner_state(history), planner_llm=llm)

        assert [m.content for m in llm.request[1:-1]] == [
            "питання 3",
            "відповідь 3",
            "питання 4",
            "відповідь 4",
            "питання 5",
            "відповідь 5",
        ]
        assert llm.request[-1].content == QUERY_2


def test_second_question_sees_first():
    # увесь шлях через граф і журнал: друге питання в потоці бачить перше разом з відповіддю
    planner_llm = FakeModel(Plan(goal="Мета 1", steps=["крок 1"]), Plan(goal="Мета 2", steps=["крок A"]))
    graph = plan_execute.build_graph(
        planner_llm,
        fake_executor("відповідь 1", "відповідь A")[0],
        FakeModel(decision("continue"), decision("continue")),
        FakeModel(final("Підсумок 1"), final("Підсумок 2")),
        checkpointer=InMemorySaver(),
    )
    graph.invoke(plan_execute.new_question(QUERY_1), thread("діалог"))
    result = graph.invoke(plan_execute.new_question(QUERY_2), thread("діалог"))

    # останній запит planner — для другого питання
    assert [m.content for m in planner_llm.request[1:]] == [QUERY_1, "Підсумок 1", QUERY_2]
    assert result["history"] == [asked(QUERY_1, "Підсумок 1"), asked(QUERY_2, "Підсумок 2")]


def test_failed_question_not_in_history():
    # питання впало посеред прогону — у history його немає, поки прогін не завершиться
    graph = plan_execute.build_graph(
        FakeModel(Plan(goal="Мета", steps=["крок 1", "крок 2"])),
        fake_executor("відповідь 1", "відповідь 2")[0],
        FailOnceModel(decision("continue"), decision("continue")),
        FakeModel(final("Підсумок")),
        checkpointer=InMemorySaver(),
    )
    with pytest.raises(RuntimeError):
        graph.invoke(plan_execute.new_question(QUERY_1), thread("діалог"))
    assert graph.get_state(thread("діалог")).values["history"] == []

    result = graph.invoke(None, thread("діалог"))
    assert result["history"] == [asked(QUERY_1, "Підсумок")]
