"""Тести відповіді: джерела з історії, схема відповіді моделі та запит до неї."""

import pytest
from histories import history_full, history_no_repeat, history_sources
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from response import ANSWER_INSTRUCTION, ModelAnswer, answer_request, collect_sources

# ============================== Джерела ==============================


@pytest.mark.parametrize(
    "history, expected",
    [
        (
            history_sources,
            [
                {
                    "tool": "get_inventory",
                    "args": {"sections": ["startup"]},
                    "result": '{"startup": ["Steam"]}',
                },
                {"tool": "get_resource_metrics", "args": {"metrics": ["cpu"]}, "result": '{"cpu": 42}'},
                {"tool": "compare_snapshots", "args": {"sections": ["os"]}, "result": '{"sections": {}}'},
            ],
        ),
        (
            history_full,
            [{"tool": "get_inventory", "args": {"sections": ["startup"]}, "result": '{"startup": []}'}],
        ),
        (history_no_repeat, [{"tool": "get_inventory", "args": {"sections": ["startup"]}, "result": "{}"}]),
        ([], []),
    ],
)
def test_collect_sources(history: list, expected: list):
    assert collect_sources(history) == expected


# ============================== Схема відповіді ==============================


TEST_CASE = {"status": "answered", "answer": "answer test", "confidence": 0.5}


class TestModelAnswer:
    @pytest.mark.parametrize(
        "change",
        [
            {"confidence": 0},
            {"confidence": 1},
        ],
    )
    def test_response_confidence(self, change):
        answer = ModelAnswer(**{**TEST_CASE, **change})
        assert answer.confidence == change["confidence"]

    def test_response_pass(self):
        answer = ModelAnswer(**TEST_CASE)
        assert answer.clarification_question is None

    @pytest.mark.parametrize(
        "change",
        [
            {"status": "loop"},
            {"confidence": 1.1},
            {"confidence": -0.1},
        ],
    )
    def test_response_failed(self, change):
        with pytest.raises(ValidationError):
            ModelAnswer(**{**TEST_CASE, **change})

    @pytest.mark.parametrize(
        "field",
        ["status", "answer", "confidence"],
    )
    def test_response_required(self, field):
        # той самий набір без одного поля
        data = {k: v for k, v in TEST_CASE.items() if k != field}
        with pytest.raises(ValidationError):
            ModelAnswer(**data)


# ============================== Запит до моделі ==============================


def test_model_request():
    original_length = len(history_sources)
    result = answer_request(history_sources)

    assert result[:-1] == history_sources
    assert isinstance(result[-1], HumanMessage)
    assert ANSWER_INSTRUCTION in result[-1].content
    assert all(
        f"\n- {name}: {field['description']}" in result[-1].content
        for name, field in ModelAnswer.model_json_schema()["properties"].items()
    )
    assert original_length == len(result[:-1])
