import inspect

from agent import LLM_TOOLS
from planning import Plan, ReplanDecision
from prompts import schema_fields, tools_menu


# ============================== Описи полів ==============================


def test_schema_fields_plan():
    assert schema_fields(Plan) == (
        f"- goal: {Plan.model_fields['goal'].description}\n"
        f"- steps: {Plan.model_fields['steps'].description}"
    )


def test_schema_fields_order():
    # порядок рядків — порядок полів схеми: reasoning перед action
    names = [line.split(":")[0] for line in schema_fields(ReplanDecision).splitlines()]
    assert names == ["- reasoning", "- action", "- updated_steps"]


# ============================== Перелік інструментів ==============================


def test_tools_menu_names():
    menu = tools_menu(LLM_TOOLS)
    items = [line for line in menu.splitlines() if line.startswith("- ")]
    assert [item.split(":")[0] for item in items] == [f"- {tool.name}" for tool in LLM_TOOLS]


def test_tools_menu_full_description():
    # опис потрапляє цілком, без відступів docstring: кожен рядок після першого — рівно з двома пробілами
    menu_lines = tools_menu(LLM_TOOLS).splitlines()
    for tool in LLM_TOOLS:
        first, *rest = inspect.cleandoc(tool.description).splitlines()
        assert f"- {tool.name}: {first}" in menu_lines
        assert all("  " + line in menu_lines for line in rest if line)


def test_tools_menu_indent():
    # продовження опису зсунуте під назву: модель бачить, де закінчується один інструмент
    for line in tools_menu(LLM_TOOLS).splitlines():
        assert line == "" or line.startswith("- ") or line.startswith("  ")
