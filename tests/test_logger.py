"""Тести траєкторії: типи й поля кроків, невідоме повідомлення, файл на диску."""

import json
from pathlib import Path

import histories
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import config
from logger import _trajectory_steps, save_trajectories


@pytest.mark.parametrize(
    "history, stop_reason, expected_steps",
    [
        (histories.history_no_call, None, ["user", "model", "tool", "final"]),
        (
            histories.history_repeat + [AIMessage("simple answer")],
            "loop",
            ["user", "model", "tool", "model", "final"],
        ),
        (histories.history_full, None, ["user", "model", "tool", "tool", "final"]),
    ],
)
def test_save_trajectory_type_steps(history: list, stop_reason: str, expected_steps):
    steps = _trajectory_steps(history, stop_reason, histories.make_events(history))
    assert [step["type"] for step in steps] == expected_steps


def test_save_trajectory_all_steps():
    steps = _trajectory_steps(histories.history_full, None, histories.events_full)
    assert steps == [
        {"n": 1, "type": "user", "query": "що в автозапуску і як навантажений процесор?"},
        {
            "n": 2,
            "type": "model",
            "thought": "Потрібні автозапуск і метрики",
            "calls": [
                {"id": "call_1", "tool": "get_inventory", "args": {"sections": ["startup"]}},
                {"id": "call_2", "tool": "get_resource_metrics", "args": {"metric": "cpu"}},
            ],
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            "reasoning": "sample reasoning",
            "node": "agent",
            "timestamp": "t1",
            "duration_ms": 100,
        },
        {
            "n": 3,
            "type": "tool",
            "call_id": "call_2",
            "tool": "get_resource_metrics",
            "status": "error",
            "output": "хибні аргументи",
            "node": "tools",
            "timestamp": "t3",
            "duration_ms": 20,
        },
        {
            "n": 4,
            "type": "tool",
            "call_id": "call_1",
            "tool": "get_inventory",
            "status": "success",
            "output": '{"startup": []}',
            "node": "tools",
            "timestamp": "t3",
            "duration_ms": 20,
        },
        {
            "n": 5,
            "type": "final",
            "answer": "В автозапуску порожньо",
            "stop_reason": None,
            "node": "respond",
            "timestamp": "t4",
            "duration_ms": 300,
        },
    ]


def test_save_trajectory_content_blocks():
    # деякі провайдери повертають content списком блоків; у траєкторію йде лише текст
    blocks = [
        {"type": "reasoning", "encrypted_content": "xxx"},
        {"type": "text", "text": "Відповідь"},
    ]
    history = [HumanMessage("запитання"), AIMessage(content=blocks), AIMessage(content=blocks)]

    steps = _trajectory_steps(history, None, histories.make_events(history))

    assert steps[1]["thought"] == "Відповідь"
    assert steps[2]["answer"] == "Відповідь"


def test_save_trajectory_unknown_step():
    history = [SystemMessage("sample")] + histories.history_no_call

    with pytest.raises(ValueError):
        _trajectory_steps(history, None, histories.make_events(history))


def test_save_trajectory_events_mismatch():
    with pytest.raises(ValueError):
        _trajectory_steps(histories.history_full, None, histories.events_full[:-1])


def test_save_trajectory_file(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(config, "RUNS_PATH", tmp_path)

    history = histories.history_no_call
    stop_reason = "loop"
    run_id = "test-run"

    run_data = histories.make_run(history, stop_reason)
    other_run = {**run_data, "id": "other_case"}
    save_trajectories([run_data, other_run], run_id)

    path = tmp_path / run_id / "trajectory.json"
    trajectory = json.loads(path.read_text(encoding="utf-8"))

    assert trajectory["run_id"] == run_id
    assert [c["case_id"] for c in trajectory["cases"]] == ["sample_case", "other_case"]
    assert len(trajectory["cases"][0]["steps"]) == len(history)
    assert trajectory["cases"][-1]["steps"][-1]["stop_reason"] == stop_reason
