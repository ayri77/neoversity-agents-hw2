"""Людина в циклі (HITL): агент питає дозволу перед дією disable_startup_item.

Тести написано до коду: вони і є специфікація, зелені стануть разом з ним. Чекпойнтер — InMemorySaver,
моделі підроблені, файл оверлею тимчасовий (фікстура actions_file у conftest.py).

Контракт.

agent.py
- ACTION_TOOLS = {"disable_startup_item"} — інструменти-дії: перед ними граф питає людину.
  disable_startup_item є в LLM_TOOLS.
- route: зупинка guard — "respond"; серед викликів є дія — "review"; інші виклики — "tools"; без викликів — "respond".
- вузол review: для кожного виклику дії в останньому повідомленні, по черзі, interrupt(
  {"tool": назва, "args": аргументи, "id": id виклику}). Після першого reject далі не питає: виконано
  однаково не буде нічого, тож інші відповіді ні на що не вплинули б. Рішення людини (значення Command(resume=...)):
    {"action": "approve"}
    {"action": "edit", "args": {...}}        — нові аргументи накладаються на старі: args | edit["args"]
    {"action": "reject", "comment": "..."}   — comment необов'язковий
  * усі дії схвалено або виправлено → повідомлення моделі замінюється (той самий id) виправленими
    аргументами, далі "tools";
  * хоч одну відхилено → нічого не виконується: на КОЖЕН виклик цього повідомлення — ToolMessage
    (у відхиленого — коментар людини), далі "agent", і модель вирішує, що робити далі;
  * в обох випадках started_at скидається на time.monotonic(): час, поки людина думала,
    не зараховується агентові в AGENT_TIMEOUT_S.
- build_graph(llm, answer_llm, checkpointer=None): чекпойнтер потрібен лише цим тестам; у плані-виконавці
  підграф успадковує чекпойнтер батьківського графа.
- run_agent не ковтає паузу, і тут дві пастки:
  * у stream_mode="updates" пауза спершу приходить як оновлення {"__interrupt__": (...)} — не вузол,
    а кортеж; його треба пропустити, інакше розбір update падає з AttributeError ще до паузи;
  * далі stream кидає виняток GraphBubbleUp (з langgraph.errors): except Exception його ловить,
    тож перед ним потрібен except GraphBubbleUp: raise.

plan_execute.py
- parse_decision(args) — рішення з аргументів командного рядка (те, що після thread_id):
    ["--approve"] → {"action": "approve"}
    ["--reject"] / ["--reject", "коментар"] → {"action": "reject", "comment": "" / "коментар"}
    ["--edit", "Docker Desktop"] → {"action": "edit", "args": {"name": "Docker Desktop"}}
    інше → None
- _print_state(values, next_nodes, interrupts=()) — якщо граф чекає рішення, друкує інструмент,
  його аргументи і підказку, якими ключами відповісти (--approve, --reject, --edit).
"""

import importlib
import json
import time

import pytest
from fakes import FakeModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, Interrupt

import config
from planning import Plan, ReplanDecision
from response import ModelAnswer

CFG = {"configurable": {"thread_id": "hitl"}}
REASON = "стартує з системою, а грають рідко"


def agent_module():
    # імпорт у тесті: поки контракту немає, падають лише ці тести, а не збирання всього набору
    return importlib.import_module("agent")


def call(name: str, args: dict, call_id: str) -> dict:
    return {"name": name, "args": args, "id": call_id}


def disable_call(name: str = "Steam", call_id: str = "call_1") -> dict:
    return call("disable_startup_item", {"name": name, "reason": REASON}, call_id)


def ai(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def answered(text: str = "Готово") -> ModelAnswer:
    return ModelAnswer(status="answered", answer=text, confidence=0.9)


def start(*replies) -> tuple:
    """Граф агента з підробленою моделлю і чекпойнтером; перший прогін до паузи. Повертає граф і модель."""
    llm = FakeModel(*replies)
    graph = agent_module().build_graph(llm, FakeModel(answered()), checkpointer=InMemorySaver())
    graph.invoke(
        {
            "messages": [HumanMessage("вимкни Steam в автозапуску")],
            "steps": 0,
            "started_at": time.monotonic(),
            "stop_reason": None,
            "response": None,
        },
        CFG,
    )
    return graph, llm


def resume(graph, decision: dict) -> dict:
    return graph.invoke(Command(resume=decision), CFG)


def actions(path) -> list[str]:
    """Назви вимкнених елементів з оверлею; файлу немає — нічого не вимкнено."""
    if not path.exists():
        return []
    return [a["name"] for a in json.loads(path.read_text(encoding="utf-8"))["actions"]]


def tool_messages(state: dict) -> dict:
    """ToolMessage стану за id виклику."""
    return {m.tool_call_id: m for m in state["messages"] if isinstance(m, ToolMessage)}


# ============================== route і набір інструментів ==============================


class TestRoute:
    def test_action_goes_to_review(self):
        state = {"messages": [HumanMessage("q"), ai(disable_call())], "stop_reason": None}
        assert agent_module().route(state) == "review"

    def test_action_among_reads_goes_to_review(self):
        # дія разом із читанням в одному повідомленні — теж через людину
        message = ai(call("get_inventory", {"sections": ["startup"]}, "call_0"), disable_call())
        assert agent_module().route({"messages": [HumanMessage("q"), message], "stop_reason": None}) == "review"

    def test_read_goes_to_tools(self):
        message = ai(call("get_inventory", {"sections": ["startup"]}, "call_0"))
        assert agent_module().route({"messages": [HumanMessage("q"), message], "stop_reason": None}) == "tools"

    def test_stop_wins_over_action(self):
        # guard зупинив — дію навіть не пропонуємо людині
        state = {"messages": [HumanMessage("q"), ai(disable_call())], "stop_reason": "loop"}
        assert agent_module().route(state) == "respond"

    def test_action_tools(self):
        agent = agent_module()
        assert agent.ACTION_TOOLS == {"disable_startup_item"}
        assert "disable_startup_item" in {t.name for t in agent.LLM_TOOLS}


# ============================== пауза і три рішення ==============================


class TestReview:
    def test_pause_before_action(self, actions_file):
        graph, _ = start(ai(disable_call()))
        snapshot = graph.get_state(CFG)

        assert snapshot.next == ("review",)
        assert [i.value for i in snapshot.interrupts] == [
            {"tool": "disable_startup_item", "args": {"name": "Steam", "reason": REASON}, "id": "call_1"}
        ]
        # до рішення людини нічого не зроблено
        assert actions(actions_file) == []

    def test_approve(self, actions_file):
        graph, _ = start(ai(disable_call()), AIMessage("Steam вимкнено"))
        out = resume(graph, {"action": "approve"})

        assert actions(actions_file) == ["Steam"]
        assert json.loads(tool_messages(out)["call_1"].content)["status"] == "disabled"
        assert out["response"]["status"] == "answered"
        assert graph.get_state(CFG).next == ()

    def test_edit(self, actions_file):
        graph, _ = start(ai(disable_call()), AIMessage("Docker Desktop вимкнено"))
        out = resume(graph, {"action": "edit", "args": {"name": "Docker Desktop"}})

        assert actions(actions_file) == ["Docker Desktop"]
        # повідомлення моделі замінено, а не продубльовано; невиправлені аргументи збережено
        calls = [c for m in out["messages"] if isinstance(m, AIMessage) for c in m.tool_calls]
        assert calls == [disable_call("Docker Desktop") | {"type": "tool_call"}]

    def test_reject(self, actions_file):
        graph, llm = start(ai(disable_call()), AIMessage("Добре, Steam не чіпаю"))
        out = resume(graph, {"action": "reject", "comment": "Steam потрібен для роботи"})

        assert actions(actions_file) == []
        assert "Steam потрібен для роботи" in tool_messages(out)["call_1"].content
        # модель отримала відмову і відповіла далі сама
        assert llm.request[-1] == tool_messages(out)["call_1"]
        assert out["response"]["status"] == "answered"

    def test_reject_answers_every_call(self, actions_file):
        # відхилено дію в повідомленні з читанням: виконано нічого, але кожен виклик отримав відповідь —
        # інакше наступний запит до моделі невалідний (виклик без ToolMessage)
        message = ai(call("get_inventory", {"sections": ["startup"]}, "call_0"), disable_call())
        graph, _ = start(message, AIMessage("Добре"))
        out = resume(graph, {"action": "reject"})

        assert set(tool_messages(out)) == {"call_0", "call_1"}
        assert all('"sections"' not in m.content for m in tool_messages(out).values())
        assert actions(actions_file) == []

    def test_two_actions_two_questions(self, actions_file):
        # дві дії в одному повідомленні — два окремі питання, по черзі
        graph, _ = start(ai(disable_call("Steam", "call_1"), disable_call("Docker Desktop", "call_2")), AIMessage("ok"))
        assert graph.get_state(CFG).interrupts[0].value["id"] == "call_1"

        resume(graph, {"action": "approve"})
        assert graph.get_state(CFG).interrupts[0].value["id"] == "call_2"
        assert actions(actions_file) == []  # поки не відповіли на друге питання, не виконано нічого

        resume(graph, {"action": "approve"})
        # обидва виклики ToolNode виконує паралельно: порядок записів не гарантований, важливо, що обидва є
        assert sorted(actions(actions_file)) == ["Docker Desktop", "Steam"]

    def test_first_reject_stops_questions(self, actions_file):
        # перша дія відхилена — про другу не питаємо: однаково не виконається нічого
        graph, llm = start(
            ai(disable_call("Steam", "call_1"), disable_call("Docker Desktop", "call_2")), AIMessage("Добре")
        )
        out = resume(graph, {"action": "reject", "comment": "не треба"})

        assert graph.get_state(CFG).next == ()  # другого питання не було: граф дійшов до кінця
        assert actions(actions_file) == []
        # обидва виклики отримали відповідь; у першого — коментар людини, у другого — пояснення
        replies = tool_messages(out)
        assert set(replies) == {"call_1", "call_2"}
        assert "не треба" in replies["call_1"].content
        assert "не треба" not in replies["call_2"].content
        assert out["response"]["status"] == "answered"

    def test_waiting_not_counted_as_timeout(self, monkeypatch):
        # людина думала довше за AGENT_TIMEOUT_S: після рішення guard не має зупиняти агента за часом.
        # Після дії модель перевіряє результат ще одним викликом: guard перевіряє час лише тоді,
        # коли є виклик інструмента, тож без нього тест нічого б не ловив
        verify = ai(call("get_inventory", {"sections": ["startup"]}, "call_2"))
        graph, _ = start(ai(disable_call()), verify, AIMessage("Steam вимкнено"))
        real = time.monotonic
        monkeypatch.setattr(time, "monotonic", lambda: real() + config.AGENT_TIMEOUT_S + 60)

        out = resume(graph, {"action": "approve"})

        assert out["stop_reason"] is None
        assert out["response"]["status"] == "answered"


# ============================== у плані: пауза всередині executor ==============================


def test_plan_execute_pause_and_resume(actions_file):
    # executor викликає агента всередині себе: пауза має дійти до верхнього графа, а після рішення
    # прогін іде далі; planner не перезапускається (у підробленої моделі лише одна відповідь)
    import plan_execute

    executor_llm = FakeModel(ai(disable_call()), AIMessage("Steam вимкнено"))
    executor_graph = agent_module().build_graph(executor_llm, FakeModel(answered("Steam вимкнено")))
    graph = plan_execute.build_graph(
        FakeModel(Plan(goal="Вимкнути Steam", steps=["Вимкнути Steam в автозапуску"])),
        executor_graph,
        FakeModel(ReplanDecision(reasoning="усе зроблено", action="finish", updated_steps=None)),
        FakeModel(answered("Steam вимкнено")),
        checkpointer=InMemorySaver(),
    )

    graph.invoke(plan_execute.new_question("вимкни Steam"), CFG)
    snapshot = graph.get_state(CFG)
    assert snapshot.next == ("executor",)
    assert snapshot.interrupts[0].value["tool"] == "disable_startup_item"
    assert actions(actions_file) == []

    out = graph.invoke(Command(resume={"action": "approve"}), CFG)

    assert actions(actions_file) == ["Steam"]
    assert out["response"]["answer"] == "Steam вимкнено"
    assert [s["tool"] for s in out["past_steps"][0]["result"]["sources"]] == ["disable_startup_item"]


# ============================== командний рядок ==============================


@pytest.mark.parametrize(
    "args, expected",
    [
        (["--approve"], {"action": "approve"}),
        (["--reject"], {"action": "reject", "comment": ""}),
        (["--reject", "Steam потрібен"], {"action": "reject", "comment": "Steam потрібен"}),
        (["--edit", "Docker Desktop"], {"action": "edit", "args": {"name": "Docker Desktop"}}),
        # без лапок командний рядок ріже текст на слова: їх треба склеїти назад через пробіл
        (["--reject", "Steam", "потрібен"], {"action": "reject", "comment": "Steam потрібен"}),
        (["--edit", "Docker", "Desktop"], {"action": "edit", "args": {"name": "Docker Desktop"}}),
        (["--edit"], None),  # виправляти нема на що
        (["--show"], None),
        (["що в автозапуску?"], None),
    ],
)
def test_parse_decision(args, expected):
    import plan_execute

    assert plan_execute.parse_decision(args) == expected


def test_print_state_waiting(capsys):
    import plan_execute

    values = {"query": "вимкни Steam", "past_steps": [], "response": None}
    waiting = (
        Interrupt(value={"tool": "disable_startup_item", "args": {"name": "Steam", "reason": REASON}, "id": "call_1"}),
    )

    plan_execute._print_state(values, ("executor",), waiting)
    out = capsys.readouterr().out

    assert "disable_startup_item" in out
    assert "Steam" in out and REASON in out
    assert all(key in out for key in ("--approve", "--reject", "--edit"))
