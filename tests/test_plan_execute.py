"""Тести графа planner → executor → replanner на підроблених моделях.

Тести planner і executor написано до коду: вони описують, що вузол має робити, і зелені стануть
разом з ним. Виконавець — справжній граф агента з ДЗ №1, підроблені лише моделі.
"""

from langchain_core.messages import AIMessage
from langgraph.graph import END
from langgraph.types import Command

from agent import LLM_TOOLS
from agent import build_graph as build_agent_graph
from fakes import FakeModel
from plan_execute import build_graph, executor, planner
from planning import Plan
from response import ModelAnswer
from tools import data_summary

QUERY = "Що змінилося в автозапуску за тиждень?"


def request_text(request) -> str:
    """Увесь текст запиту до моделі: рядок або список повідомлень."""
    if isinstance(request, str):
        return request
    return "\n".join(message.content for message in request)


def fake_executor(*answers: str) -> tuple:
    """Агент з ДЗ №1, що на кожен крок одразу відповідає без інструментів: граф і його модель."""
    llm = FakeModel(*[AIMessage(answer) for answer in answers])
    answer_llm = FakeModel(*[ModelAnswer(status="answered", answer=answer, confidence=0.9) for answer in answers])
    return build_agent_graph(llm, answer_llm), llm


def run(plan: Plan, *answers: str) -> dict:
    executor_graph, _ = fake_executor(*answers)
    graph = build_graph(FakeModel(plan), executor_graph)
    return graph.invoke({"query": QUERY, "plan": [], "past_steps": []})


# ============================== planner ==============================


class TestPlanner:
    def test_planner_plan(self):
        llm = FakeModel(Plan(goal="Мета", steps=["крок 1", "крок 2"]))
        result = planner({"query": QUERY, "plan": [], "past_steps": []}, planner_llm=llm)

        assert isinstance(result, Command)
        assert result.goto == "executor"
        assert result.update["goal"] == "Мета"
        assert result.update["plan"] == ["крок 1", "крок 2"]

    def test_planner_empty(self):
        llm = FakeModel(Plan(goal="Мета", steps=[]))
        result = planner({"query": QUERY, "plan": [], "past_steps": []}, planner_llm=llm)

        assert result.goto == END

    def test_planner_request(self):
        # у запиті: питання користувача, «меню» інструментів, описи полів Plan і зведення даних
        llm = FakeModel(Plan(goal="Мета", steps=["крок 1"]))
        planner({"query": QUERY, "plan": [], "past_steps": []}, planner_llm=llm)
        text = request_text(llm.request)

        assert QUERY in text
        assert all(tool.name in text for tool in LLM_TOOLS)
        assert all(field.description in text for field in Plan.model_fields.values())
        assert data_summary() in text


# ============================== executor ==============================

STATE = {"query": QUERY, "goal": "Мета", "plan": ["крок 1", "крок 2"], "past_steps": []}


class TestExecutor:
    def test_executor_step(self):
        # виконується перший крок плану, його підсумок — один новий запис у past_steps
        executor_graph, _ = fake_executor("відповідь 1")
        result = executor(STATE, executor_graph=executor_graph)

        [entry] = result["past_steps"]
        assert entry["step"] == "крок 1"
        assert "відповідь 1" in str(entry)

    def test_executor_request(self):
        # агент отримує текст кроку
        executor_graph, llm = fake_executor("відповідь 1")
        executor(STATE, executor_graph=executor_graph)

        assert "крок 1" in request_text(llm.request)

    def test_executor_no_messages(self):
        # внутрішня переписка агента лишається всередині: назовні лише підсумок кроку
        executor_graph, _ = fake_executor("відповідь 1")
        result = executor(STATE, executor_graph=executor_graph)

        assert "messages" not in result


# ============================== Граф ==============================


def test_graph_runs_plan():
    result = run(Plan(goal="Мета", steps=["крок 1", "крок 2"]), "відповідь 1", "відповідь 2")

    assert [s["step"] for s in result["past_steps"]] == ["крок 1", "крок 2"]
    assert "відповідь 2" in str(result["past_steps"][1])
    assert result["plan"] == []
    assert result["goal"] == "Мета"


def test_graph_empty_plan():
    # порожній план не доходить до executor
    result = run(Plan(goal="Мета", steps=[]))

    assert result["past_steps"] == []


def test_graph_edges():
    # пунктирні переходи Command теж мають бути на схемі: без анотації їх не видно
    graph = build_graph(FakeModel(), fake_executor()[0]).get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}

    assert edges == {
        ("__start__", "planner"),
        ("planner", "executor"),
        ("planner", "__end__"),
        ("executor", "replanner"),
        ("replanner", "executor"),
        ("replanner", "__end__"),
    }
