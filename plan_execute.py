import operator
from functools import partial
from typing import Annotated, Literal, TypedDict

from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langchain_core.messages import SystemMessage, HumanMessage

import config
from agent import _make_llm, LLM_TOOLS
from planning import Plan
from prompts import PLANNER_PROMPT, schema_fields, tools_menu
from tools import data_summary


class PlanExecuteState(TypedDict):
    """State of the plan execution."""
    query: str
    goal: str
    plan: list[str]
    past_steps: Annotated[list[dict], operator.add]
    response: dict | None


def planner(state: PlanExecuteState, planner_llm:Runnable) -> Command[Literal["executor", "__end__"]]:

    data_summary_results = data_summary()
    planner_prompt = PLANNER_PROMPT[config.PLANNER_PROMPT_VERSION]
    current_date = config.now().strftime("%Y-%m-%d %H:%M")

    system_text = planner_prompt.format(tools=tools_menu(LLM_TOOLS), fields=schema_fields(Plan), current_date=current_date, data_summary=data_summary_results)
    prompt = [SystemMessage(system_text), HumanMessage(state["query"])]

    result = planner_llm.invoke(prompt)

    if not result.steps:
        return Command(update={"plan": []}, goto=END)
    else:
        return Command(update={"goal": result.goal, "plan": result.steps}, goto="executor")


def executor(state: PlanExecuteState) -> dict:
    executed = state["plan"][0]
    print("Виконую крок:", executed)
    return {"past_steps": [{"step": executed, "result": ("виконано " + executed)}]}


def replanner(state: PlanExecuteState) -> Command[Literal["executor", "__end__"]]:
    rest_steps = state["plan"][1:]
    if "wrong_step" in rest_steps:
        rest_steps = [s for s in rest_steps if s != "wrong_step"] + ["right_step"]
    if not rest_steps:
        return Command(update={"plan": []}, goto=END)
    return Command(update={"plan": rest_steps}, goto="executor")    


def build_graph(planner_llm: Runnable) -> Runnable:
    """Граф planner → executor → replanner; planner_llm — модель зі схемою Plan.

    Ребер з planner і replanner немає: куди далі, кожен з них каже сам через Command.
    """
    builder = StateGraph(PlanExecuteState)

    # partial ховає анотацію Command від LangGraph, тож можливі переходи називаємо явно
    builder.add_node("planner", partial(planner, planner_llm=planner_llm), destinations=("executor", END))
    builder.add_node("executor", executor)
    builder.add_node("replanner", replanner)

    builder.add_edge(START, "planner")
    builder.add_edge("executor", "replanner")

    return builder.compile()


def main():
    # перший запит чекає, доки Ollama завантажить модель, тому тайм-аут холодного старту
    planner_llm = _make_llm(config.LLM_COLD_START_TIMEOUT, config.LLM_REASONING).with_structured_output(Plan)
    graph = build_graph(planner_llm)

    query = "Що змінилося в автозапуску за тиждень?"

    initial_state = {
        "query": query,
        "plan": [],
        "past_steps": []
    }
    result = graph.invoke(initial_state)
    print(result)

if __name__ == "__main__":
    main()

