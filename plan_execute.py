import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command


class PlanExecuteState(TypedDict):
    """State of the plan execution."""
    query: str
    goal: str
    plan: list[str]
    past_steps: Annotated[list[dict], operator.add]
    response: dict | None


def planner(state: PlanExecuteState) -> Command[Literal["executor", "__end__"]]:
    plan = {
        "goal": "all steps have been made",
        "plan": ["step1", "step2", "wrong_step", "step4"]
    }
    if not plan["plan"]:
        return Command(update={"plan": []}, goto=END)
    else:
        return Command(update=plan, goto="executor")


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


def main():
    
    builder = StateGraph(PlanExecuteState)
    
    builder.add_node("planner", planner)
    builder.add_node("executor", executor)
    builder.add_node("replanner", replanner)

    builder.add_edge(START, "planner")
    builder.add_edge("executor", "replanner")

    initial_state = {
        "query": "please make steps",
        "plan": [], 
        "past_steps": []
    }
    result = builder.compile().invoke(initial_state)
    print(result)

if __name__ == "__main__":
    main()

