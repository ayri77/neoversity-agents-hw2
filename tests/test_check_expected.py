"""Тести _check_expected: база, на якій усе проходить, + одна відмінність на рядок."""

import pytest
from histories import history_no_call
from langchain_core.messages import AIMessage

from test_runner import _check_expected

OUT = {
    "messages": history_no_call[:-1]
    + [AIMessage("В автозапуску: OneDrive, SecurityHealth, Docker Desktop. Дані застарілі.")],
    "steps": 2,
    "response": {"status": "answered"},
}
BASE_EXPECTED = {
    "tool_calls": ["get_inventory"],
    "max_steps": 5,
    "must_contain": ["OneDrive", "SecurityHealth", "Docker Desktop", "застар"],
    "must_not_contain": ["Notion"],
    "status": "answered",
}


@pytest.mark.parametrize(
    "changes, check_result",
    [
        pytest.param({}, {"success": True}, id="all-ok"),
        pytest.param(
            {"tool_calls": ["get_inventory", "compare_snapshots"]},
            {
                "tool_calls": {"expected": ["get_inventory", "compare_snapshots"], "real": ["get_inventory"]},
                "success": False,
            },
            id="tools",
        ),
        pytest.param({"must_contain": ["Steam"]}, {"must_contain": ["Steam"], "success": False}, id="contain-false"),
        pytest.param({"must_contain": ["onedrive"]}, {"success": True}, id="contain-true"),
        pytest.param(
            {"tool_calls": [], "tools_match": "exact"},
            {"tool_calls": {"expected": [], "real": ["get_inventory"]}, "success": False},
            id="contain-exact-false",
        ),
        pytest.param({"tool_calls": []}, {"success": True}, id="contain-default-true"),
        pytest.param(
            {"must_not_contain": ["onedrive"]},
            {"must_not_contain": ["onedrive"], "success": False},
            id="contain-must-not-contain-false",
        ),
        pytest.param(
            {"max_steps": 1},
            {"max_steps": {"expected": 1, "real": 2}, "success": False},
            id="max-steps-false",
        ),
        pytest.param({"max_steps": 2}, {"success": True}, id="max-steps-true"),
        pytest.param(
            {"status": "no_data"},
            {"status": {"expected": "no_data", "real": "answered"}, "success": False},
            id="status-false",
        ),
    ],
)
def test_check_expected(changes, check_result):
    # база + відмінність: значення з changes замінюють базові
    expected = {**BASE_EXPECTED, **changes}
    assert _check_expected(OUT, expected) == check_result
