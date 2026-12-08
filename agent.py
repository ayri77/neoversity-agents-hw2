"""ReAct-агент на LangGraph: модель, вузли, граф і запуск.

Захист (guard) — у safety.py, інструменти — у tools.py. Дизайн графа: docs/agent.md.
"""

import time
from datetime import datetime
from functools import partial

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

import config
from prompts import SYSTEM_PROMPTS
from response import STOP_REASONS, ModelAnswer, answer_request, code_response, collect_sources
from safety import guard
from tools import compare_snapshots, get_inventory, get_resource_metrics
from knowledge import search_knowledge


# ============================== Налаштування агента ==============================

LLM_TOOLS = [get_inventory, get_resource_metrics, compare_snapshots, search_knowledge]


# ============================== Стан графа ==============================


class AgentState(MessagesState):
    """Стан графа: історія повідомлень (з MessagesState) і дані для захисту."""

    started_at: float
    steps: int
    stop_reason: str | None
    response: dict | None


# ============================== Модель ==============================


class ConfigError(Exception):
    """Хибне налаштування в config.py."""


class PromptsError(Exception):
    """Номера промпту з config.py немає в prompts.py."""


def _make_llm(timeout: int, reasoning: bool) -> BaseChatModel:
    """Модель за налаштуваннями config; timeout — межа одного запиту в секундах, reasoning — лише Ollama."""
    match config.LLM_PROVIDER:
        case "ollama":
            llm = ChatOllama(
                model=config.LLM_MODEL,
                temperature=config.LLM_TEMPERATURE,
                reasoning=reasoning,
                client_kwargs={"timeout": timeout},
            )
        case "openai":
            llm = ChatOpenAI(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE, timeout=timeout)
        case _:
            raise ConfigError(f"Невідомий LLM_PROVIDER: {config.LLM_PROVIDER}. Очікується ollama або openai")

    return llm


def _warmup_llm(llm: BaseChatModel) -> None:
    """Завантажити модель у пам'ять окремим запитом, поза часом прогону."""
    llm.invoke("ok")


def prepare_agent() -> Runnable:
    """Створити моделі для вузлів agent і respond, прогріти (лише Ollama) і зібрати граф."""
    if config.PROMPT_VERSION not in SYSTEM_PROMPTS:
        raise PromptsError(
            f"Обрано невідомий системний промпт: {config.PROMPT_VERSION}. Є: {', '.join(SYSTEM_PROMPTS)}"
        )
    if config.LLM_PROVIDER == "ollama":
        llm = _make_llm(config.LLM_COLD_START_TIMEOUT, config.LLM_REASONING)
        _warmup_llm(llm)
    llm = _make_llm(config.LLM_REQUEST_TIMEOUT_S, config.LLM_REASONING)
    llm = llm.bind_tools(LLM_TOOLS)

    # заповнити поля готовою відповіддю можна без міркувань: так у рази швидше
    answer_llm = _make_llm(config.LLM_REQUEST_TIMEOUT_S, reasoning=False).with_structured_output(ModelAnswer)

    graph = build_graph(llm, answer_llm)

    return graph


def run_agent(graph: Runnable, query: str) -> dict:
    """Один прогін на одне питання: кінцевий стан графа, events — вузли з часом, error — текст винятку.

    Виняток прогону не зупиняє: відповідь має статус error, а повідомлення й події до збою збережено.
    """
    initial_state = {
        "messages": [HumanMessage(query)],
        "steps": 0,
        "started_at": time.monotonic(),
        "stop_reason": None,
        "response": None,
    }
    events = []
    state = initial_state
    error = None
    started = time.perf_counter()  # відлік кроку; started_at у стані — відлік усього прогону

    try:
        # stream доповідає після кожного вузла: updates — хто і що змінив (є назва вузла),
        # values — увесь стан цілком; потрібен лише останній, його повернув би invoke
        for mode, data in graph.stream(initial_state, stream_mode=["updates", "values"]):
            if mode == "updates":
                # рівно одна пара «вузол: оновлення»; якщо раптом дві — краще впасти, ніж записати хибний час
                [(node, update)] = data.items()
                # update is None, коли вузол нічого не змінив (guard без зупинки)
                messages = update.get("messages", []) if update is not None else []
                duration = time.perf_counter() - started
                events.append(
                    {
                        "node": node,
                        "timestamp": datetime.now(
                            config.timezone
                        ).isoformat(),  # справжній час, не config.now()
                        "duration_ms": round(duration * 1000),
                        "messages": messages,
                    }
                )
                started = time.perf_counter()
            else:
                state = data
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        # повідомлення і подія додаються разом: траєкторія зіставляє їх за порядком
        error_message = AIMessage(f"Помилка виконання: {error}")
        events.append(
            {
                "node": "error",
                "timestamp": datetime.now(config.timezone).isoformat(),
                "duration_ms": round((time.perf_counter() - started) * 1000),
                "messages": [error_message],
            }
        )
        state = state | {
            "messages": state["messages"] + [error_message],
            "response": code_response("error", error_message.content, collect_sources(state["messages"])),
        }

    return state | {"events": events, "error": error}


# ============================== Вузли графа ==============================
# guard — у safety.py


def agent(state: AgentState, llm: Runnable) -> dict:
    """Виклик моделі: системний промпт + уся історія; steps збільшується на 1."""
    system_prompt = SYSTEM_PROMPTS[config.PROMPT_VERSION]

    current_date = config.now().strftime("%Y-%m-%d %H:%M")
    # системний промпт лише в запиті, в історію графа не потрапляє
    request = [SystemMessage(system_prompt.format(current_date=current_date))] + state["messages"]

    reply = llm.invoke(request)

    return {"messages": [reply], "steps": state["steps"] + 1}


def route(state: AgentState) -> str:
    """Куди йти після guard: зупинка захистом має перевагу над викликом інструмента."""
    if state["stop_reason"]:
        return "respond"
    if state["messages"][-1].tool_calls:
        return "tools"

    return "respond"


def respond(state: AgentState, answer_llm: Runnable) -> dict:
    """Фінальна відповідь в одній формі для всіх шляхів графа: поле response і останнє повідомлення.

    Модель відповіла сама — вона ж заповнює поля, джерела додає код. Зупинив guard — модель не
    викликаємо, відповідь складає код із причини та вже зібраних джерел.
    """
    sources = collect_sources(state["messages"])
    if state["stop_reason"]:
        reason = STOP_REASONS[state["stop_reason"]] + f" Успішних викликів інструментів: {len(sources)}."
        response = code_response(state["stop_reason"], reason, sources)
        return {
            "response": response,
            "messages": [AIMessage(content=reason)],
        }

    response = answer_llm.invoke(answer_request(state["messages"]))
    return {
        "response": response.model_dump() | {"sources": sources},
        "messages": [AIMessage(content=response.answer)],
    }


# ============================== Збірка графа ==============================


def build_graph(llm: Runnable, answer_llm: Runnable) -> Runnable:
    """Зібрати граф: agent → guard → tools або respond."""
    builder = StateGraph(AgentState)

    # граф передає вузлу лише стан, тож модель підставляємо заздалегідь через partial;
    # тести так само підставляють підроблену
    builder.add_node("agent", partial(agent, llm=llm))
    builder.add_node("guard", guard)
    builder.add_node("respond", partial(respond, answer_llm=answer_llm))
    builder.add_node("tools", ToolNode(LLM_TOOLS))

    builder.add_edge(START, "agent")
    builder.add_edge("agent", "guard")
    builder.add_conditional_edges("guard", route, ["tools", "respond"])
    builder.add_edge("tools", "agent")
    builder.add_edge("respond", END)

    return builder.compile()


# ============================== Запуск ==============================


if __name__ == "__main__":
    graph = prepare_agent()

    sample_query = "що в мене налаштовано в автозапуску на ноутбуці?"
    out = run_agent(graph, sample_query)

    for m in out["messages"]:
        m.pretty_print()
    print("steps =", out["steps"])
    print("stop_reason =", out["stop_reason"])
