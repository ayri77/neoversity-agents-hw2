import operator
import time
from functools import partial
from typing import Annotated, Literal, TypedDict

from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langchain_core.messages import SystemMessage, HumanMessage

import config
from agent import _make_llm, LLM_TOOLS, prepare_agent, run_agent
from planning import Plan, ReplanDecision
from prompts import PLANNER_PROMPT, REPLANNER_PROMPT, schema_fields, tools_menu
from tools import data_summary


class PlanExecuteState(TypedDict):
    """State of the plan execution."""
    query: str
    goal: str
    plan: list[str]
    past_steps: Annotated[list[dict], operator.add]
    replans: int  # скільки разів replanner уже змінив план; межа — config.MAX_REPLANS
    stop_reason: str | None  # чому прогін зупинив ліміт: "step_limit" / "time_limit"; None — не зупиняв
    response: dict | None


def _format_past_steps(past_steps: list) -> str:
    result = ""
    for ps in past_steps:
        result += f"Крок: {ps["step"]}\n"
        result += f"Результат ({ps["result"]["status"]}): {ps["result"]["answer"]}\n"
    
    return result


def planner(state: PlanExecuteState, planner_llm:Runnable) -> Command[Literal["executor", "__end__"]]:

    data_summary_results = data_summary()
    planner_prompt = PLANNER_PROMPT[config.PLANNER_PROMPT_VERSION]
    current_date = config.now().strftime("%Y-%m-%d %H:%M")

    system_text = planner_prompt.format(tools=tools_menu(LLM_TOOLS), fields=schema_fields(Plan), current_date=current_date, data_summary=data_summary_results)
    prompt = [SystemMessage(system_text), HumanMessage(state["query"])]

    out = planner_llm.invoke(prompt)

    if not out.steps:
        return Command(update={"plan": []}, goto=END)
    else:
        return Command(update={"goal": out.goal, "plan": out.steps}, goto="executor")


def executor(state: PlanExecuteState, executor_graph: Runnable) -> dict:

    step = state["plan"][0]

    task = "Потрібно виконати одну задачу з плану. Поточна ціль: " + state["goal"] + "\n"
    task += "Поточна задача: " + step + "\n"
    if state["past_steps"]:
        task += "Отримані результати попередніх кроків:\n"
        task += _format_past_steps(state["past_steps"])
    else:
        task += "До цього кроки не виконувались\n"

    start = time.perf_counter()
    out = run_agent(executor_graph, task)
    end = time.perf_counter()


    
    return {"past_steps": [{"step": step, "result": out["response"], "duration_s": end - start}]}


def replanner(state: PlanExecuteState, replanner_llm: Runnable) -> Command[Literal["executor", "__end__"]]:

    if sum(ps["duration_s"] for ps in state["past_steps"]) >= config.MAX_TOTAL_S:
        return Command(update={"stop_reason": "time_limit"}, goto=END)
    if len(state["past_steps"]) >= config.MAX_EXECUTED_STEPS:
        return Command(update={"stop_reason": "step_limit"}, goto=END)

    goal=state["goal"]
    previous_results = _format_past_steps(state["past_steps"])
    current_plan = "\n".join("- " + s for s in state["plan"][1:])
    current_date = config.now().strftime("%Y-%m-%d %H:%M")
    replanner_prompt = REPLANNER_PROMPT[config.REPLANNER_PROMPT_VERSION]

    system_text = replanner_prompt.format(
        tools=tools_menu(LLM_TOOLS), 
        fields=schema_fields(ReplanDecision), 
        previous_results=previous_results, 
        current_plan=current_plan, 
        current_date=current_date,
        goal=goal,
    )
    prompt = [SystemMessage(system_text), HumanMessage(state["query"])]

    out = replanner_llm.invoke(prompt)

    if out.action == "finish":
        return Command(update={"plan": []}, goto=END)

    if out.action == "replan" and out.updated_steps and state["replans"] < config.MAX_REPLANS:
        return Command(update={"plan": out.updated_steps, "replans": state["replans"]+1}, goto="executor")
    else:
        rest = state["plan"][1:]
        if not rest:
            return Command(update={"plan": []}, goto=END)
        else:
            return Command(update={"plan": rest}, goto="executor")


def build_graph(planner_llm: Runnable, executor_graph: Runnable, replanner_llm: Runnable) -> Runnable:
    """Граф planner → executor → replanner.

    planner_llm — модель зі схемою Plan; executor_graph — ReAct-агент з ДЗ №1, що виконує один крок;
    replanner_llm — модель зі схемою ReplanDecision.
    Ребер з planner і replanner немає: куди далі, кожен з них каже сам через Command.
    """
    builder = StateGraph(PlanExecuteState)

    # partial ховає анотацію Command від LangGraph, тож можливі переходи називаємо явно
    builder.add_node("planner", partial(planner, planner_llm=planner_llm), destinations=("executor", END))
    builder.add_node("executor", partial(executor, executor_graph=executor_graph))
    builder.add_node("replanner", partial(replanner, replanner_llm=replanner_llm), destinations=("executor", END))

    builder.add_edge(START, "planner")
    builder.add_edge("executor", "replanner")

    return builder.compile()


def main():
    # агент-виконавець з ДЗ №1: prepare_agent заодно прогріває модель окремим запитом
    executor_graph = prepare_agent()
    # план зі схемою і з міркуваннями: на gemma близько хвилини, тож тайм-аут з запасом
    planner_llm = _make_llm(config.LLM_COLD_START_TIMEOUT, config.LLM_REASONING).with_structured_output(Plan)
    # рішення після кроку — теж зі схемою і з міркуваннями, тож тайм-аут той самий
    replanner_llm = _make_llm(config.LLM_COLD_START_TIMEOUT, config.LLM_REASONING).with_structured_output(
        ReplanDecision
    )
    graph = build_graph(planner_llm, executor_graph, replanner_llm)

    query = "Що змінилося в автозапуску за тиждень?"

    initial_state = {
        "query": query,
        "plan": [],
        "past_steps": [],
        "replans": 0,
        "stop_reason": None,
    }
    result = graph.invoke(initial_state)
    print(result)

if __name__ == "__main__":
    main()

