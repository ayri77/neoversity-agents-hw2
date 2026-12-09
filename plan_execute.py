import operator
import sqlite3
import sys
import time
from functools import partial
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

import config
from agent import LLM_TOOLS, _make_llm, prepare_agent, run_agent
from planning import Plan, ReplanDecision
from prompts import PLANNER_PROMPT, REPLANNER_PROMPT, RESPONDER_PROMPT, schema_fields, tools_menu
from response import ModelAnswer, code_response
from tools import data_summary

# чому прогін зупинив ліміт — для запиту до responder; не плутати зі STOP_REASONS агента ДЗ №1 в response.py
RUN_STOP_REASONS = {
    "step_limit": "Прогін зупинено: вичерпано ліміт виконаних кроків плану.",
    "time_limit": "Прогін зупинено: вичерпано бюджет часу виконавця.",
}
OFF_TOPIC_ANSWER = "Запит не стосується ноутбука, його обладнання, програм чи продуктивності, тож план не складено."


def add_or_reset(old: list, new: list | None) -> list:
    return [] if new is None else old + new


class PlanExecuteState(TypedDict):
    """State of the plan execution."""

    query: str
    goal: str
    plan: list[str]
    past_steps: Annotated[list[dict], add_or_reset]
    replans: int  # скільки разів replanner уже змінив план; межа — config.MAX_REPLANS
    stop_reason: str | None  # чому прогін зупинив ліміт: "step_limit" / "time_limit"; None — не зупиняв
    response: dict | None
    history: Annotated[list[dict], operator.add]


def _format_past_steps(past_steps: list) -> str:
    result = ""
    for ps in past_steps:
        result += f"Крок: {ps['step']}\n"
        result += f"Результат ({ps['result']['status']}): {ps['result']['answer']}\n"

    return result


def planner(state: PlanExecuteState, planner_llm: Runnable) -> Command[Literal["executor", "responder"]]:

    data_summary_results = data_summary()
    planner_prompt = PLANNER_PROMPT[config.PLANNER_PROMPT_VERSION]
    current_date = config.now().strftime("%Y-%m-%d %H:%M")

    system_text = planner_prompt.format(
        tools=tools_menu(LLM_TOOLS),
        fields=schema_fields(Plan),
        current_date=current_date,
        data_summary=data_summary_results,
    )
    prompt = [SystemMessage(system_text)]
    for h in state["history"][-config.HISTORY_TURNS :]:
        prompt.append(HumanMessage(h["query"]))
        prompt.append(AIMessage(h["answer"]))

    prompt.append(HumanMessage(state["query"]))

    out = planner_llm.invoke(prompt)

    if not out.steps:
        return Command(update={"plan": []}, goto="responder")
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


def replanner(state: PlanExecuteState, replanner_llm: Runnable) -> Command[Literal["executor", "responder"]]:

    if sum(ps["duration_s"] for ps in state["past_steps"]) >= config.MAX_TOTAL_S:
        return Command(update={"stop_reason": "time_limit", "plan": state["plan"][1:]}, goto="responder")
    if len(state["past_steps"]) >= config.MAX_EXECUTED_STEPS:
        return Command(update={"stop_reason": "step_limit", "plan": state["plan"][1:]}, goto="responder")

    goal = state["goal"]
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
        return Command(update={"plan": []}, goto="responder")

    if out.action == "replan" and out.updated_steps and state["replans"] < config.MAX_REPLANS:
        return Command(update={"plan": out.updated_steps, "replans": state["replans"] + 1}, goto="executor")
    else:
        rest = state["plan"][1:]
        if not rest:
            return Command(update={"plan": []}, goto="responder")
        else:
            return Command(update={"plan": rest}, goto="executor")


def _stop_info(state: PlanExecuteState) -> str:
    """Чим закінчився прогін: штатно чи лімітом, і які кроки тоді лишилися невиконаними."""
    if not state["stop_reason"]:
        return "Прогін завершено штатно."
    lines = [RUN_STOP_REASONS[state["stop_reason"]]]
    if state["plan"]:
        lines.append("Не виконано кроки:")
        lines.extend("- " + step for step in state["plan"])
    return "\n".join(lines)


def responder(state: PlanExecuteState, responder_llm: Runnable) -> dict:
    """Фінальна відповідь користувачеві на все питання, за всіма кроками разом.

    Кроків не було (planner повернув порожній план) — відповідає код, без моделі, як у ДЗ №1.
    Інакше модель підсумовує кроки за схемою ModelAnswer, а джерела всіх кроків і причину зупинки
    додає код: їх модель не вигадує.
    """
    if not state["past_steps"]:
        return {
            "response": code_response("unsupported", OFF_TOPIC_ANSWER, []) | {"stop_reason": None},
            "history": [{"query": state["query"], "answer": OFF_TOPIC_ANSWER}],
        }

    system_text = RESPONDER_PROMPT[config.RESPONDER_PROMPT_VERSION].format(
        goal=state["goal"],
        previous_results=_format_past_steps(state["past_steps"]),
        stop_info=_stop_info(state),
        fields=schema_fields(ModelAnswer),
        current_date=config.now().strftime("%Y-%m-%d %H:%M"),
    )
    answer = responder_llm.invoke([SystemMessage(system_text), HumanMessage(state["query"])])

    sources = [source for step in state["past_steps"] for source in step["result"]["sources"]]
    return {
        "response": answer.model_dump() | {"sources": sources, "stop_reason": state["stop_reason"]},
        "history": [{"query": state["query"], "answer": answer.answer}],
    }


def build_graph(
    planner_llm: Runnable,
    executor_graph: Runnable,
    replanner_llm: Runnable,
    responder_llm: Runnable,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Runnable:
    """Граф planner → executor → replanner → responder.

    planner_llm — модель зі схемою Plan; executor_graph — ReAct-агент з ДЗ №1, що виконує один крок;
    replanner_llm — модель зі схемою ReplanDecision; responder_llm — модель зі схемою ModelAnswer.
    Ребер з planner і replanner немає: куди далі, кожен з них каже сам через Command.
    Усі шляхи до кінця проходять через responder: користувач завжди отримує відповідь.
    """
    builder = StateGraph(PlanExecuteState)

    # partial ховає анотацію Command від LangGraph, тож можливі переходи називаємо явно
    builder.add_node("planner", partial(planner, planner_llm=planner_llm), destinations=("executor", "responder"))
    builder.add_node("executor", partial(executor, executor_graph=executor_graph))
    builder.add_node(
        "replanner", partial(replanner, replanner_llm=replanner_llm), destinations=("executor", "responder")
    )
    builder.add_node("responder", partial(responder, responder_llm=responder_llm))

    builder.add_edge(START, "planner")
    builder.add_edge("executor", "replanner")
    builder.add_edge("responder", END)

    return builder.compile(checkpointer=checkpointer)


def new_question(query: str) -> dict:
    return {
        "query": query,
        "plan": [],
        "past_steps": None,
        "replans": 0,
        "stop_reason": None,
        "response": None,  # інакше на паузі нового питання друкується відповідь на попереднє
    }


def _print_state(values: dict, next_nodes: tuple, interrupts=()) -> None:
    if not values:
        print("По даному thread немає даних")
        return

    print("=" * 15)
    print(f"query = {values['query']}")
    print("=" * 5, " steps ", "=" * 5)
    for n, ps in enumerate(values["past_steps"], start=1):
        print(f"{n}. step = {ps['step']}; status = {ps['result']['status']} ({ps['duration_s']:.1f})")
        for src in ps["result"]["sources"]:
            print(f"\t{src['tool']} ({src['args']})")
    response = values.get("response")
    if next_nodes:
        print(f"next step: {next_nodes}")
    for i in interrupts:
        print(f"Виклик інструмента {i.value['tool']}({i.value['args']})")
        print("--approve | --reject [коментар] | --edit <назва>")
    if response is not None:
        if response["stop_reason"]:
            print(f"stopped = {response['stop_reason']}")
        print(f"response = {response['answer']}")


def parse_decision(args: list[str] | None) -> dict | None:
    if not args:
        return None
    if args[0] == "--approve":
        return {"action": "approve"}
    elif args[0] == "--reject":
        return {"action": "reject", "comment": " ".join(args[1:])}
    elif args[0] == "--edit" and len(args) > 1:
        return {"action": "edit", "args": {"name": " ".join(args[1:])}}
    else:
        return None


def main():
    # агент-виконавець з ДЗ №1: prepare_agent заодно прогріває модель окремим запитом
    executor_graph = prepare_agent()
    # план зі схемою і з міркуваннями: на gemma близько хвилини, тож тайм-аут з запасом
    planner_llm = _make_llm(config.LLM_COLD_START_TIMEOUT, config.LLM_REASONING).with_structured_output(Plan)
    # рішення після кроку — теж зі схемою і з міркуваннями, тож тайм-аут той самий
    replanner_llm = _make_llm(config.LLM_COLD_START_TIMEOUT, config.LLM_REASONING).with_structured_output(
        ReplanDecision
    )
    # фінальна відповідь у формі ДЗ №1: та сама схема ModelAnswer
    responder_llm = _make_llm(config.LLM_COLD_START_TIMEOUT, config.LLM_REASONING).with_structured_output(ModelAnswer)

    conn = sqlite3.connect(config.SQL_AGENT_STATE, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    graph = build_graph(planner_llm, executor_graph, replanner_llm, responder_llm, checkpointer)

    thread_id = sys.argv[1]
    run_config = {"configurable": {"thread_id": thread_id}}
    arg2 = sys.argv[2]
    decision = parse_decision(sys.argv[2:])
    if decision is not None:
        # відповідь людини на паузу в review: interrupt() поверне decision
        snapshot = graph.get_state(run_config)
        if not snapshot.interrupts:
            print("Підтверджувати нічого: граф не чекає рішення")
        else:
            graph.invoke(Command(resume=decision), run_config)
    elif arg2 == "--resume":
        snapshot = graph.get_state(run_config)
        if not snapshot.next:
            print("Продовжувати нічого: прогін завершено або потоку немає")
        else:
            graph.invoke(None, run_config)
    elif arg2 == "--show":
        ...
    else:
        initial_state = new_question(arg2)
        graph.invoke(initial_state, run_config)

    snapshot = graph.get_state(run_config)
    _print_state(snapshot.values, snapshot.next, snapshot.interrupts)


if __name__ == "__main__":
    main()
