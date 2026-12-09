"""Тести захисту: кожна перевірка окремо, пріоритет причин і guard загалом."""

import time

import pytest
from histories import (
    history_ABA,
    history_ABA_keys,
    history_no_call,
    history_no_repeat,
    history_repeat,
    history_repeat_diff_name,
    history_repeat_keys_order,
)

import config
from agent import AgentState
from safety import _find_repeat, _steps_exceeded, _timed_out, guard

# ============================== _find_repeat ==============================


class TestFindRepeat:
    @pytest.mark.parametrize(
        "messages, expected",
        [
            pytest.param(history_repeat, True, id="repeat"),
            pytest.param(history_no_repeat, False, id="no-repeat"),
            pytest.param(history_ABA, True, id="ABA"),
            pytest.param(history_ABA_keys, False, id="ABA-diff-keys"),
            pytest.param(history_repeat_keys_order, True, id="repeat-keys-order"),
            pytest.param(history_repeat_diff_name, False, id="diff-name"),
        ],
    )
    def test_find_repeat(self, messages, expected):
        assert _find_repeat(messages) == expected


# ============================== _timed_out ==============================


class TestTimedOut:
    @pytest.mark.parametrize(
        "elapsed, expected",
        [
            (1000, True),
            (50, False),
        ],
    )
    def test_timed_out(self, monkeypatch, elapsed, expected):
        monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)
        assert _timed_out(time.monotonic() - elapsed) == expected


# ============================== _steps_exceeded ==============================


class TestStepsExceeded:
    @pytest.mark.parametrize("steps, expected", [(10, True), (9, False)])
    def test_steps_exceeded(self, monkeypatch, steps, expected):
        monkeypatch.setattr(config, "MAX_STEPS", 10)
        assert _steps_exceeded(steps) == expected


# ============================== guard ==============================


class TestGuard:
    def test_guard_no_guard(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_STEPS", 10)
        monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)

        started_at = time.monotonic() - 200
        steps = 11

        state = AgentState(messages=history_no_call, steps=steps, started_at=started_at)
        assert guard(state) == {}

    def test_guard_guard_prioritise(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_STEPS", 10)
        monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)

        started_at = time.monotonic() - 200
        steps = 10

        state = AgentState(messages=history_repeat, steps=steps, started_at=started_at)
        assert guard(state) == {"stop_reason": "loop"}

    def test_guard_guard_ok(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_STEPS", 10)
        monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)

        started_at = time.monotonic() - 50
        steps = 9

        state = AgentState(messages=history_no_repeat, steps=steps, started_at=started_at)
        assert guard(state) == {}

    def test_guard_guard_timeout(self, monkeypatch):
        monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)
        monkeypatch.setattr(config, "MAX_STEPS", 10)

        started_at = time.monotonic() - 200

        state = AgentState(messages=history_no_repeat, steps=5, started_at=started_at)
        assert guard(state) == {"stop_reason": "timeout"}

    def test_guard_guard_maxsteps(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_STEPS", 10)
        monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)

        started_at = time.monotonic() - 50

        state = AgentState(messages=history_no_repeat, steps=10, started_at=started_at)
        assert guard(state) == {"stop_reason": "step_limit"}

    def test_guard_guard_maxsteps_timeout(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_STEPS", 10)
        monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)

        started_at = time.monotonic() - 200

        state = AgentState(messages=history_no_repeat, steps=10, started_at=started_at)
        assert guard(state) == {"stop_reason": "timeout"}
