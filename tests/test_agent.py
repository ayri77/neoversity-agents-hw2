"""Тести вузлів route, respond, agent і графа загалом без моделі: підроблені історії та відповіді."""

from datetime import datetime

import pytest
from langchain_core.messages import AIMessage, SystemMessage

import config
from agent import AgentState, PromptsError, agent, build_graph, prepare_agent, respond, route, run_agent
from histories import ai_call, history_no_call, history_no_repeat, history_repeat, history_sources
from prompts import SYSTEM_PROMPTS
from fakes import FakeModel, SlowModel
from response import STOP_REASONS, ModelAnswer, answer_request, collect_sources


# ============================== route ==============================


class TestRoute:
    @pytest.mark.parametrize(
        "stop_reason, messages, expected",
        [
            ("loop", history_repeat, "respond"),
            (None, history_no_repeat, "tools"),
            (None, history_no_call, "respond"),
        ],
    )
    def test_route(self, stop_reason, messages, expected):
        state = AgentState(messages=messages, stop_reason=stop_reason)
        assert route(state) == expected


# ============================== respond ==============================


class TestRespond:
    @pytest.mark.parametrize(
        "stop_reason",
        [
            ("loop"),
            ("timeout"),
            ("step_limit"),
        ],
    )
    def test_respond_stopped(self, stop_reason):
        llm = FakeModel(ModelAnswer(status="answered", answer="A", confidence=0.9))
        state = AgentState(messages=history_repeat, stop_reason=stop_reason)
        out = respond(state, llm)

        sources = collect_sources(history_repeat)

        assert llm.request is None
        assert out["response"]["status"] == stop_reason
        assert out["response"]["confidence"] == 0.0
        assert out["response"]["clarification_question"] is None
        assert out["response"]["sources"] == sources
        assert f": {len(sources)}." in out["messages"][0].content
        assert STOP_REASONS[stop_reason] in out["messages"][0].content
        assert out["messages"][0].content == out["response"]["answer"]
        assert len(out["messages"]) == 1
        assert isinstance(out["messages"][0], AIMessage)

    def test_respond_answer(self):
        llm = FakeModel(ModelAnswer(status="answered", answer="A", confidence=0.9))
        state = AgentState(messages=history_sources, stop_reason=None)
        out = respond(state, llm)
        assert llm.request == answer_request(history_sources)
        assert out["response"]["sources"] == collect_sources(history_sources)
        assert len(out["messages"]) == 1
        assert isinstance(out["messages"][0], AIMessage)
        assert out["messages"][0].content == "A"
        assert out["response"] == {
            "status": "answered",
            "answer": "A",
            "confidence": 0.9,
            "clarification_question": None,
            "sources": collect_sources(history_sources),
        }


# ============================== agent ==============================


def test_agent_ok(monkeypatch):
    monkeypatch.setitem(SYSTEM_PROMPTS, "test", "test prompt. current time: {current_date}")
    monkeypatch.setattr(config, "PROMPT_VERSION", "test")

    fake_answer = AIMessage("ok")

    llm = FakeModel(fake_answer)
    state = AgentState(messages=history_no_call, steps=3)
    out = agent(state, llm)

    assert isinstance(llm.request[0], SystemMessage)
    system_prompt = llm.request[0].content
    assert system_prompt == f"test prompt. current time: {config.now().strftime('%Y-%m-%d %H:%M')}"
    assert llm.request[1:] == history_no_call
    assert out["messages"] == [fake_answer]
    assert out["steps"] == 4


def test_agent_error(monkeypatch):
    monkeypatch.setattr(config, "PROMPT_VERSION", "fake")
    monkeypatch.setattr(config, "LLM_PROVIDER", "fake")

    with pytest.raises(PromptsError):
        prepare_agent()


# ============================== граф ==============================


def test_graph_ok():

    call = ai_call("get_inventory", {"sections": ["startup"]}, "call_1")
    llm = FakeModel(call, AIMessage("в автозапуску Steam"))

    answer_llm = FakeModel(ModelAnswer(status="answered", answer="A", confidence=0.9))

    graph = build_graph(llm, answer_llm)
    out = run_agent(graph, "що в автозапуску?")

    assert out["response"]["status"] == "answered"
    assert out["steps"] == 2
    assert len(out["response"]["sources"]) == 1
    assert out["response"]["sources"][0]["tool"] == "get_inventory"
    assert [e["node"] for e in out["events"]] == ["agent", "guard", "tools", "agent", "guard", "respond"]
    # повідомлення з подій підряд = історія без запитання: на цьому тримаються мітки часу траєкторії
    assert out["messages"][1:] == [m for e in out["events"] for m in e["messages"]]
    assert all(e["duration_ms"] >= 0 for e in out["events"])
    assert out["error"] is None


def test_graph_loop():

    call_1 = ai_call("get_inventory", {"sections": ["startup"]}, "call_1")
    # окремий об'єкт: те саме повідомлення двічі LangGraph замінить за id, а не додасть
    call_2 = ai_call("get_inventory", {"sections": ["startup"]}, "call_2")
    llm = FakeModel(call_1, call_2)

    answer_llm = FakeModel(ModelAnswer(status="answered", answer="A", confidence=0.9))

    graph = build_graph(llm, answer_llm)
    out = run_agent(graph, "що в автозапуску?")

    assert out["response"]["status"] == "loop"
    assert out["steps"] == 2
    assert len(out["response"]["sources"]) == 1
    assert answer_llm.request is None
    assert [e["node"] for e in out["events"]] == ["agent", "guard", "tools", "agent", "guard", "respond"]


def test_graph_duration():
    llm = SlowModel(AIMessage("в автозапуску Steam"))
    answer_llm = FakeModel(ModelAnswer(status="answered", answer="A", confidence=0.9))
    graph = build_graph(llm, answer_llm)

    before = datetime.now(config.timezone)
    out = run_agent(graph, "що в автозапуску?")
    after = datetime.now(config.timezone)

    assert out["events"][0]["duration_ms"] >= 40
    assert out["events"][1]["duration_ms"] < 40
    assert all(before <= datetime.fromisoformat(e["timestamp"]) <= after for e in out["events"])


def test_graph_error():
    # одна відповідь на два виклики: другий впаде з IndexError
    llm = FakeModel(ai_call("get_inventory", {"sections": ["startup"]}, "call_1"))
    answer_llm = FakeModel(ModelAnswer(status="answered", answer="A", confidence=0.9))
    graph = build_graph(llm, answer_llm)
    out = run_agent(graph, "що в автозапуску?")

    assert out["response"]["status"] == "error"
    assert "IndexError" in out["error"]
    assert len(out["response"]["sources"]) == 1
    assert [e["node"] for e in out["events"]] == ["agent", "guard", "tools", "error"]
    assert out["messages"][1:] == [m for e in out["events"] for m in e["messages"]]
    assert out["response"]["answer"] == out["messages"][-1].content
    assert all(e["duration_ms"] >= 0 for e in out["events"])
