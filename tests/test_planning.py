import pytest
from pydantic import ValidationError

from planning import Plan, ReplanDecision


PLAN = {"goal": "З'ясувати, що змінилося в автозавантаженні", "steps": ["Порівняти знімки"]}
DECISION = {"reasoning": "Даних досить", "action": "finish"}


# ============================== План ==============================


class TestPlan:
    def test_plan_pass(self):
        plan = Plan(**PLAN)
        assert plan.steps == ["Порівняти знімки"]

    @pytest.mark.parametrize("field", ["goal", "steps"])
    def test_plan_required(self, field):
        # той самий набір без одного поля
        data = {k: v for k, v in PLAN.items() if k != field}
        with pytest.raises(ValidationError):
            Plan(**data)


# ============================== Рішення replanner ==============================


class TestReplanDecision:
    def test_decision_pass(self):
        decision = ReplanDecision(**DECISION)
        assert decision.updated_steps is None

    @pytest.mark.parametrize("action", ["continue", "replan", "finish"])
    def test_decision_actions(self, action):
        decision = ReplanDecision(**{**DECISION, "action": action})
        assert decision.action == action

    def test_decision_failed(self):
        with pytest.raises(ValidationError):
            ReplanDecision(**{**DECISION, "action": "restart"})

    @pytest.mark.parametrize("field", ["reasoning", "action"])
    def test_decision_required(self, field):
        data = {k: v for k, v in DECISION.items() if k != field}
        with pytest.raises(ValidationError):
            ReplanDecision(**data)

    def test_reasoning_first(self):
        # модель заповнює поля в порядку схеми: міркування має йти перед рішенням
        assert list(ReplanDecision.model_json_schema()["properties"])[:2] == ["reasoning", "action"]
