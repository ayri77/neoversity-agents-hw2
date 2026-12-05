"""Тести графа planner → executor → replanner на підробленій моделі.

Тести planner написано до коду: вони описують, що вузол має робити, і зелені стануть разом з ним.
"""

from langgraph.graph import END
from langgraph.types import Command

from agent import LLM_TOOLS
from fakes import FakeModel
from plan_execute import build_graph, planner
from planning import Plan
from tools import data_summary

QUERY = "Що змінилося в автозапуску за тиждень?"


def request_text(request) -> str:
    """Увесь текст запиту до моделі: рядок або список повідомлень."""
    if isinstance(request, str):
        return request
    return "\n".join(message.content for message in request)


def run(plan: Plan) -> dict:
    graph = build_graph(FakeModel(plan))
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


# ============================== Граф ==============================


def test_graph_runs_plan():
    result = run(Plan(goal="Мета", steps=["крок 1", "крок 2"]))

    assert [s["step"] for s in result["past_steps"]] == ["крок 1", "крок 2"]
    assert result["plan"] == []
    assert result["goal"] == "Мета"


def test_graph_empty_plan():
    # порожній план не доходить до executor
    result = run(Plan(goal="Мета", steps=[]))

    assert result["past_steps"] == []


def test_graph_edges():
    # пунктирні переходи Command теж мають бути на схемі: без анотації їх не видно
    graph = build_graph(FakeModel()).get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}

    assert edges == {
        ("__start__", "planner"),
        ("planner", "executor"),
        ("planner", "__end__"),
        ("executor", "replanner"),
        ("replanner", "executor"),
        ("replanner", "__end__"),
    }
