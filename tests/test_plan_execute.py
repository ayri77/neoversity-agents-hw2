"""Тести графа planner → executor → replanner → responder на підроблених моделях.

Тести вузлів написано до коду: вони описують, що вузол має робити, і зелені стануть разом з ним.
Виконавець — справжній граф агента з ДЗ №1, підроблені лише моделі.
"""

from fakes import FakeModel, SlowModel
from langchain_core.messages import AIMessage
from langgraph.types import Command

import config
from agent import LLM_TOOLS
from agent import build_graph as build_agent_graph
from plan_execute import OFF_TOPIC_ANSWER, RUN_STOP_REASONS, build_graph, executor, planner, replanner, responder
from planning import Plan, ReplanDecision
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


def decision(action: str, steps: list[str] | None = None) -> ReplanDecision:
    return ReplanDecision(reasoning="Міркування", action=action, updated_steps=steps)


def step_entry(
    step: str, answer: str, status: str = "answered", duration_s: float = 1.0, sources: list | None = None
) -> dict:
    """Запис у past_steps у тій формі, яку пише executor: крок, response агента з ДЗ №1 і час кроку."""
    result = {
        "status": status,
        "answer": answer,
        "confidence": 0.9,
        "clarification_question": None,
        "sources": sources or [],
    }
    return {"step": step, "result": result, "duration_s": duration_s}


# фінальна відповідь, яку повертає підроблена модель responder
FINAL = ModelAnswer(status="answered", answer="Підсумок", confidence=0.8)


def run(plan: Plan, decisions: list[ReplanDecision], *answers: str) -> dict:
    executor_graph, _ = fake_executor(*answers)
    graph = build_graph(FakeModel(plan), executor_graph, FakeModel(*decisions), FakeModel(FINAL))
    return graph.invoke({"query": QUERY, "plan": [], "past_steps": [], "replans": 0, "stop_reason": None})


# ============================== planner ==============================


class TestPlanner:
    def test_planner_plan(self):
        llm = FakeModel(Plan(goal="Мета", steps=["крок 1", "крок 2"]))
        result = planner({"query": QUERY, "plan": [], "past_steps": [], "history": []}, planner_llm=llm)

        assert isinstance(result, Command)
        assert result.goto == "executor"
        assert result.update["goal"] == "Мета"
        assert result.update["plan"] == ["крок 1", "крок 2"]

    def test_planner_empty(self):
        llm = FakeModel(Plan(goal="Мета", steps=[]))
        result = planner({"query": QUERY, "plan": [], "past_steps": [], "history": []}, planner_llm=llm)

        assert result.goto == "responder"

    def test_planner_request(self):
        # у запиті: питання користувача, «меню» інструментів, описи полів Plan і зведення даних
        llm = FakeModel(Plan(goal="Мета", steps=["крок 1"]))
        planner({"query": QUERY, "plan": [], "past_steps": [], "history": []}, planner_llm=llm)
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

    def test_executor_duration(self):
        # час кроку записано в секундах: модель агента відповідає через 50 мс, отже не менше 0.05
        llm = SlowModel(AIMessage("відповідь 1"))
        answer_llm = FakeModel(ModelAnswer(status="answered", answer="відповідь 1", confidence=0.9))
        result = executor(STATE, executor_graph=build_agent_graph(llm, answer_llm))

        [entry] = result["past_steps"]
        assert entry["duration_s"] >= 0.05


# ============================== replanner ==============================

# стан одразу після executor: «крок 1» виконано, але з плану його ще не прибрано — це робота replanner
AFTER_STEP_1 = {
    "query": QUERY,
    "goal": "Мета",
    "plan": ["крок 1", "крок 2"],
    "past_steps": [step_entry("крок 1", "відповідь 1")],
    "replans": 0,
}


class TestReplanner:
    def test_replanner_continue(self):
        # виконаний крок зникає з плану, далі — наступний
        result = replanner(AFTER_STEP_1, replanner_llm=FakeModel(decision("continue")))

        assert result.goto == "executor"
        assert result.update["plan"] == ["крок 2"]

    def test_replanner_continue_last(self):
        # continue після останнього кроку: кроків не лишилося, отже фінальна відповідь
        state = AFTER_STEP_1 | {"plan": ["крок 1"]}
        result = replanner(state, replanner_llm=FakeModel(decision("continue")))

        assert result.goto == "responder"

    def test_replanner_finish(self):
        # finish веде до фінальної відповіді, навіть якщо кроки ще лишилися
        result = replanner(AFTER_STEP_1, replanner_llm=FakeModel(decision("finish")))

        assert result.goto == "responder"

    def test_replanner_replan(self):
        # новий план замінює решту кроків, лічильник змін плану +1
        llm = FakeModel(decision("replan", ["новий крок"]))
        result = replanner(AFTER_STEP_1, replanner_llm=llm)

        assert result.goto == "executor"
        assert result.update["plan"] == ["новий крок"]
        assert result.update["replans"] == 1

    def test_replanner_replan_no_steps(self):
        # replan без нових кроків — помилка моделі; код м'яко виконує це як continue
        result = replanner(AFTER_STEP_1, replanner_llm=FakeModel(decision("replan")))

        assert result.goto == "executor"
        assert result.update["plan"] == ["крок 2"]
        assert result.update.get("replans", 0) == 0

    def test_replanner_limit(self):
        # межу змін плану тримає код: після MAX_REPLANS прохання replan виконується як continue
        state = AFTER_STEP_1 | {"replans": config.MAX_REPLANS}
        llm = FakeModel(decision("replan", ["новий крок"]))
        result = replanner(state, replanner_llm=llm)

        assert result.goto == "executor"
        assert result.update["plan"] == ["крок 2"]
        assert result.update.get("replans", config.MAX_REPLANS) == config.MAX_REPLANS

    def test_replanner_request(self):
        # модель бачить питання, мету, виконаний крок зі статусом і відповіддю, решту плану й описи полів
        state = AFTER_STEP_1 | {"past_steps": [step_entry("крок 1", "Даних за цей день немає.", "no_data")]}
        llm = FakeModel(decision("continue"))
        replanner(state, replanner_llm=llm)
        text = request_text(llm.request)

        assert QUERY in text
        assert "Мета" in text
        assert "крок 1" in text
        assert "no_data" in text
        assert "Даних за цей день немає." in text
        assert "крок 2" in text
        assert all(field.description in text for field in ReplanDecision.model_fields.values())


# FakeModel() без відповідей: якщо replanner усе ж покличе модель, тест упаде на pop з порожнього списку


class TestReplannerLimits:
    def test_step_limit(self):
        # виконано MAX_EXECUTED_STEPS кроків — до відповіді без виклику моделі; причина записана,
        # а в плані лишаються тільки невиконані кроки: їх назве responder
        past_steps = [step_entry(f"крок {i}", "відповідь") for i in range(config.MAX_EXECUTED_STEPS)]
        state = AFTER_STEP_1 | {"past_steps": past_steps}
        result = replanner(state, replanner_llm=FakeModel())

        assert result.goto == "responder"
        assert result.update["stop_reason"] == "step_limit"
        assert result.update["plan"] == ["крок 2"]

    def test_time_limit(self):
        # один крок вичерпав увесь бюджет часу
        state = AFTER_STEP_1 | {"past_steps": [step_entry("крок 1", "відповідь 1", duration_s=config.MAX_TOTAL_S)]}
        result = replanner(state, replanner_llm=FakeModel())

        assert result.goto == "responder"
        assert result.update["stop_reason"] == "time_limit"
        assert result.update["plan"] == ["крок 2"]

    def test_time_sum(self):
        # бюджет — сума всіх кроків: кожен окремо в межах, разом — ні
        half = config.MAX_TOTAL_S / 2
        past_steps = [
            step_entry("крок 0", "відповідь", duration_s=half),
            step_entry("крок 1", "відповідь", duration_s=half),
        ]
        state = AFTER_STEP_1 | {"past_steps": past_steps}
        result = replanner(state, replanner_llm=FakeModel())

        assert result.goto == "responder"
        assert result.update["stop_reason"] == "time_limit"

    def test_below_limits(self):
        # на крок і на секунду менше межі — рішення ухвалює модель, причини зупинки немає
        n = config.MAX_EXECUTED_STEPS - 1
        duration = (config.MAX_TOTAL_S - 1) / n
        past_steps = [step_entry(f"крок {i}", "відповідь", duration_s=duration) for i in range(n)]
        state = AFTER_STEP_1 | {"past_steps": past_steps}
        result = replanner(state, replanner_llm=FakeModel(decision("continue")))

        assert result.goto == "executor"
        assert result.update.get("stop_reason") is None


# ============================== responder ==============================

SOURCE_1 = {"tool": "compare_snapshots", "args": {}, "result": "додано OneDrive"}
SOURCE_2 = {"tool": "get_inventory", "args": {}, "result": "знімків немає"}

# стан наприкінці: обидва кроки виконано, план порожній
DONE = {
    "query": QUERY,
    "goal": "Мета",
    "plan": [],
    "past_steps": [
        step_entry("крок 1", "відповідь 1", sources=[SOURCE_1]),
        step_entry("крок 2", "Даних за цей день немає.", "no_data", sources=[SOURCE_2]),
    ],
    "replans": 0,
    "stop_reason": None,
}


class TestResponder:
    def test_responder_answer(self):
        # відповідь моделі за схемою ModelAnswer; джерела всіх кроків по порядку додає код
        response = responder(DONE, responder_llm=FakeModel(FINAL))["response"]

        assert response["status"] == "answered"
        assert response["answer"] == "Підсумок"
        assert response["sources"] == [SOURCE_1, SOURCE_2]
        assert response["stop_reason"] is None

    def test_responder_request(self):
        # модель бачить питання, мету, усі кроки зі статусами й відповідями та описи полів ModelAnswer
        llm = FakeModel(FINAL)
        responder(DONE, responder_llm=llm)
        text = request_text(llm.request)

        assert QUERY in text
        assert "Мета" in text
        assert "крок 1" in text and "відповідь 1" in text
        assert "no_data" in text and "Даних за цей день немає." in text
        assert all(field.description in text for field in ModelAnswer.model_fields.values())

    def test_responder_stopped(self):
        # прогін зупинив ліміт: модель знає причину й невиконані кроки, причина є і у відповіді
        state = DONE | {"stop_reason": "time_limit", "plan": ["крок 3"]}
        llm = FakeModel(FINAL)
        response = responder(state, responder_llm=llm)["response"]
        text = request_text(llm.request)

        assert RUN_STOP_REASONS["time_limit"] in text
        assert "крок 3" in text
        assert response["stop_reason"] == "time_limit"

    def test_responder_off_topic(self):
        # кроків не було — запит поза темою: відповідає код, модель не викликається
        state = DONE | {"past_steps": []}
        response = responder(state, responder_llm=FakeModel())["response"]

        assert response["status"] == "unsupported"
        assert response["answer"] == OFF_TOPIC_ANSWER
        assert response["sources"] == []


# ============================== Граф ==============================


def test_graph_runs_plan():
    plan = Plan(goal="Мета", steps=["крок 1", "крок 2"])
    result = run(plan, [decision("continue"), decision("continue")], "відповідь 1", "відповідь 2")

    assert [s["step"] for s in result["past_steps"]] == ["крок 1", "крок 2"]
    assert "відповідь 2" in str(result["past_steps"][1])
    assert result["plan"] == []
    assert result["goal"] == "Мета"
    assert result["stop_reason"] is None
    assert result["response"]["answer"] == "Підсумок"


def test_graph_replan():
    # після першого кроку план змінено: другим виконується новий крок, а не «крок 2»
    plan = Plan(goal="Мета", steps=["крок 1", "крок 2"])
    decisions = [decision("replan", ["новий крок"]), decision("continue")]
    result = run(plan, decisions, "відповідь 1", "відповідь 2")

    assert [s["step"] for s in result["past_steps"]] == ["крок 1", "новий крок"]
    assert result["replans"] == 1


def test_graph_finish():
    # finish після першого кроку: другий крок не виконується
    plan = Plan(goal="Мета", steps=["крок 1", "крок 2"])
    result = run(plan, [decision("finish")], "відповідь 1")

    assert [s["step"] for s in result["past_steps"]] == ["крок 1"]


def test_graph_step_limit(monkeypatch):
    # межа в один крок: після першого кроку граф зупиняється, хоча план мав два, а модель replanner мовчить
    monkeypatch.setattr(config, "MAX_EXECUTED_STEPS", 1)
    plan = Plan(goal="Мета", steps=["крок 1", "крок 2"])
    result = run(plan, [], "відповідь 1")

    assert [s["step"] for s in result["past_steps"]] == ["крок 1"]
    assert result["stop_reason"] == "step_limit"
    assert result["response"]["stop_reason"] == "step_limit"


def test_graph_empty_plan():
    # порожній план не доходить до executor, але відповідь користувач отримує
    result = run(Plan(goal="Мета", steps=[]), [])

    assert result["past_steps"] == []
    assert result["response"]["status"] == "unsupported"


def test_graph_edges():
    # пунктирні переходи Command теж мають бути на схемі: без анотації їх не видно
    graph = build_graph(FakeModel(), fake_executor()[0], FakeModel(), FakeModel()).get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}

    assert edges == {
        ("__start__", "planner"),
        ("planner", "executor"),
        ("planner", "responder"),
        ("executor", "replanner"),
        ("replanner", "executor"),
        ("replanner", "responder"),
        ("responder", "__end__"),
    }
