"""Шпаргалка структур даних: збирає docs/data-shapes.md зі СПРАВЖНІХ об'єктів прогону.

Граф проганяється на підроблених моделях (без мережі й без Ollama), тож у шпаргалці рівно те,
що приходить у код: стан, повідомлення, результати інструментів, знімок чекпойнтера, пауза HITL.
agent_state.db, actions.json і chroma_db/ проєкту не чіпає.

Запуск з теки проєкту, щоразу після змін у стані, інструментах чи графі:
    uv run python scripts/data_shapes.py
"""

import hashlib
import sys
import tempfile
import time
from datetime import date, datetime
from pathlib import Path
from pprint import pformat

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

config.ACTIONS_PATH = Path(tempfile.mkdtemp()) / "actions.json"  # оверлей — тимчасовий, не проєктний

import chromadb  # noqa: E402
from chromadb import Documents, EmbeddingFunction, Embeddings  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command, Interrupt  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import agent  # noqa: E402
import knowledge  # noqa: E402
import plan_execute  # noqa: E402
import tools  # noqa: E402
from planning import Plan, ReplanDecision  # noqa: E402
from response import ModelAnswer  # noqa: E402

OUT = ROOT / "docs" / "data-shapes.md"
HAS_HITL = hasattr(agent, "ACTION_TOOLS")


# ============================== підроблені моделі ==============================


class FakeModel:
    """Повертає готові відповіді по черзі."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def invoke(self, request):
        return self.replies.pop(0)


class WordHashEmbedding(EmbeddingFunction):
    """Підроблені ембединги: лише щоб показати форму відповіді search_knowledge без Ollama."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "word-hash-shapes"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "WordHashEmbedding":
        return WordHashEmbedding()

    def __call__(self, input: Documents) -> Embeddings:
        out = []
        for text in input:
            v = [0.0] * 64
            for w in text.lower().split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            out.append(v)
        return out


def call(name: str, args: dict, call_id: str) -> dict:
    return {"name": name, "args": args, "id": call_id}


def answered(text: str) -> ModelAnswer:
    return ModelAnswer(status="answered", answer=text, confidence=0.9)


# ============================== спрощення для показу ==============================


def simple(obj, key: str | None = None):
    """Об'єкт у вигляді для читання: довгі рядки й списки скорочені, повідомлення — як словники полів."""
    if isinstance(obj, BaseMessage):
        d = {"<клас>": type(obj).__name__, "content": simple(obj.content)}
        if isinstance(obj, AIMessage):
            d["tool_calls"] = simple(obj.tool_calls)
        for field in ("tool_call_id", "name", "status"):
            if getattr(obj, field, None) is not None:
                d[field] = getattr(obj, field)
        d["id"] = "…" if obj.id else None
        return d
    if isinstance(obj, Interrupt):
        return {"<клас>": "Interrupt", "value": simple(obj.value), "id": "…"}
    if isinstance(obj, BaseModel):
        return {"<клас>": type(obj).__name__} | simple(obj.model_dump())
    if isinstance(obj, dict):
        return {k: simple(v, k) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        # список повідомлень показуємо майже цілком: саме його розбирають у вузлах
        limit = 8 if any(isinstance(x, BaseMessage) for x in obj) else 2
        items = [simple(x) for x in obj[:limit]]
        if len(obj) > limit:
            items.append(f"… ще {len(obj) - limit}")
        return tuple(items) if isinstance(obj, tuple) else items
    if isinstance(obj, str) and len(obj) > 110:
        return obj[:110] + f"… ({len(obj)} символів)"
    if isinstance(obj, float) and key in {"started_at", "duration_s"}:
        return round(obj, 2)
    return obj


def block(obj) -> str:
    return "```python\n" + pformat(simple(obj), width=100, sort_dicts=False) + "\n```"


SECTIONS: list[str] = []
CONTEXT: dict = {}  # справжні об'єкти прогону для карти шляхів: state, out, snapshot, paused


# шлях — вираз, який скрипт ВИКОНУЄ на справжньому об'єкті; поруч у документі — що він повернув.
# (контекст, вираз, пояснення)
PATHS = [
    ("Вузол агента (route, review, guard): `state` — AgentState", None, None),
    ("state", 'state["messages"]', "уся розмова кроку: список повідомлень різних класів"),
    ("state", 'type(state["messages"][-1]).__name__', "останнє повідомлення — відповідь моделі"),
    ("state", 'state["messages"][-1].content', "текст відповіді (порожній, коли модель кличе інструменти)"),
    ("state", 'state["messages"][-1].tool_calls', "виклики інструментів: список словників"),
    ("state", 'state["messages"][-1].tool_calls[0]["name"]', "назва інструмента — рядок"),
    ("state", 'state["messages"][-1].tool_calls[0]["args"]', "аргументи — словник"),
    ("state", 'state["messages"][-1].tool_calls[0]["id"]', "id виклику: ToolMessage посилається на нього"),
    ("state", '[c["name"] for c in state["messages"][-1].tool_calls]', "назви всіх викликів повідомлення"),
    ("state", 'state["messages"][-1].id is not None', "id самого повідомлення: за ним add_messages замінює"),
    ("state", 'state["steps"]', "скільки разів викликали модель"),
    ("state", 'state["stop_reason"]', "None — guard не зупиняв"),
    ("Після кроку: `tool_message` — ToolMessage (відповідь інструмента)", None, None),
    ("tool_message", "tool_message.tool_call_id", "на який виклик це відповідь"),
    ("tool_message", "tool_message.name", "який інструмент"),
    ("tool_message", "tool_message.content[:60]", "результат інструмента — РЯДОК з JSON, не словник"),
    (
        "tool_message",
        'json.loads(tool_message.content)["sections"]["startup"][0]["name"]',
        "словник — після json.loads",
    ),
    ("План: `out` — PlanExecuteState після прогону", None, None),
    ("out", 'out["past_steps"][0]["step"]', "текст виконаного кроку"),
    ("out", 'out["past_steps"][0]["result"]["status"]', "статус відповіді виконавця на цей крок"),
    ("out", 'out["past_steps"][0]["result"]["sources"][0]["tool"]', "який інструмент викликав виконавець"),
    ("out", 'out["response"]["answer"]', "фінальна відповідь користувачеві"),
    ("out", 'out["history"][-1]["query"]', "останнє питання в історії потоку"),
    ("Чекпойнтер: `snapshot = graph.get_state(run_config)`", None, None),
    ("snapshot", "snapshot.next", "() — нічого не чекає"),
    ("snapshot", 'snapshot.values["query"]', "стан — у .values, далі як словник"),
    ("Пауза HITL: `paused = graph.get_state(run_config)`, поки граф чекає людину", None, None),
    ("paused", "paused.next", "вузол, що зупинився"),
    ("paused", "paused.interrupts[0].value", "те, що review передав у interrupt()"),
    ("paused", 'paused.interrupts[0].value["args"]["name"]', "що саме пропонують вимкнути"),
]


def path_map() -> str:
    """Таблиці «вираз → що це → що він повернув у прогоні»; вираз виконується на справжніх об'єктах."""
    import json

    lines = [
        "# Карта шляхів: звідки що дістати\n",
        "Кожен вираз нижче скрипт **виконав** на справжньому об'єкті прогону; у колонці праворуч — що він "
        "повернув. Тип у підказці Cursor тут не допоможе: у `messages` лежать повідомлення різних класів, "
        "і лише в `AIMessage` є `tool_calls`. Якщо хочеш підказки ключів — анотуй змінну: "
        '`message: AIMessage = state["messages"][-1]`.\n',
    ]
    for ctx, expr, note in PATHS:
        if expr is None:
            if ctx.startswith("Пауза") and "paused" not in CONTEXT:
                lines.append(f"\n### {ctx}\n\n_З'явиться, коли в agent.py буде вузол review._\n")
                continue
            lines.append(f"\n### {ctx}\n\n| вираз | що це | у прогоні |\n|---|---|---|")
            continue
        if ctx not in CONTEXT:
            continue
        value = eval(expr, {"json": json}, {ctx: CONTEXT[ctx]})  # noqa: S307 — вирази наші, зі списку вище
        shown = pformat(simple(value), width=10_000, sort_dicts=False).replace("|", "\\|").replace("\n", " ")
        if len(shown) > 90:
            shown = shown[:90] + "…"
        lines.append(f"| `{expr}` | {note} | `{shown}` |")
    return "\n".join(lines) + "\n"


def section(title: str, intro: str, obj, access: str | None = None) -> None:
    text = f"## {title}\n\n{intro}\n\n{block(obj)}\n"
    if access:
        text += f"\nЯк дістати:\n\n```python\n{access.strip()}\n```\n"
    SECTIONS.append(text)


# ============================== 1. Інструменти ==============================


def tool_results() -> None:
    SECTIONS.append("# Інструменти: що повертає .invoke(...)\n")
    inv = tools.get_inventory.invoke({"sections": ["startup"]})
    section(
        "get_inventory",
        "Записи секцій зі знімка, не пізнішого за `at`; дата, вік і застарілість знімка.",
        inv,
        """
for name, records in result["sections"].items():   # секція → список записів
    for record in records:
        record["name"], record["enabled"]
""",
    )
    cmp = tools.compare_snapshots.invoke({"start": datetime(2026, 11, 15, 12, 0), "sections": ["startup", "software"]})
    section(
        "compare_snapshots",
        "По секціях — added / removed / changed; змінений запис — пара before/after.",
        cmp,
        """
for section, diff in result["sections"].items():
    for record in diff["added"]: ...
    for pair in diff["changed"]:
        pair["before"], pair["after"]
""",
    )
    met = tools.get_resource_metrics.invoke(
        {"start": datetime(2026, 11, 21, 0, 0), "end": datetime(2026, 11, 21, 23, 59), "metrics": ["cpu", "ram"]}
    )
    section("get_resource_metrics", "Зведення по кожній метриці за період.", met)

    col = chromadb.EphemeralClient().get_or_create_collection(
        "shapes", embedding_function=WordHashEmbedding(), metadata={"hnsw:space": "cosine"}
    )
    knowledge.index_documents(col, knowledge.load_documents())
    original = knowledge.get_collection
    knowledge.get_collection = lambda: col
    try:
        kb = knowledge.search_knowledge.invoke({"query": "чи можна вимкнути Steam з автозапуску"})
    finally:
        knowledge.get_collection = original
    section(
        "search_knowledge",
        "До KNOWLEDGE_TOP_K чанків від найближчого; distance — косинусна відстань, менше — ближче. "
        "(Тут ембединги підроблені: показано форму, не якість пошуку.)",
        kb,
        """
for hit in result["results"]:
    hit["source"], hit["distance"], hit["text"]
""",
    )
    for name, title in (("Steam", "disabled"), ("Notion", "not_found"), ("SecurityHealth", "protected")):
        res = tools.disable_startup_item.invoke({"name": name, "reason": "стартує з системою, а грають рідко"})
        section(f"disable_startup_item — status {title}", f"Виклик з name={name!r}.", res)
    config.ACTIONS_PATH.unlink(missing_ok=True)


# ============================== 2. Агент-виконавець (підграф) ==============================


def agent_run() -> None:
    SECTIONS.append("# Агент-виконавець ДЗ №1 (підграф одного кроку)\n")
    llm = FakeModel(
        AIMessage("", tool_calls=[call("get_inventory", {"sections": ["startup"]}, "call_1")]),
        AIMessage("В автозапуску 4 програми"),
    )
    graph = agent.build_graph(llm, FakeModel(answered("В автозапуску 4 програми")))

    initial = {
        "messages": [HumanMessage("що в автозапуску?")],
        "steps": 0,
        "started_at": time.monotonic(),
        "stop_reason": None,
        "response": None,
    }
    chunks = list(graph.stream(initial, stream_mode=["updates", "values"]))
    # стан, який бачить route: перший повний стан (values), де останнє повідомлення — виклик інструмента.
    # guard тут нічого не змінює, тож це той самий стан, що й після вузла agent
    route_state = next(
        data for mode, data in chunks if mode == "values" and getattr(data["messages"][-1], "tool_calls", None)
    )
    CONTEXT["state"] = route_state
    section(
        "AgentState у вузлі route (і review)",
        "Саме цей словник приходить параметром `state` у route після guard: модель щойно попросила інструмент.",
        route_state,
        """
message = state["messages"][-1]          # останнє — AIMessage від моделі
for c in message.tool_calls:
    c["name"], c["args"], c["id"]
""",
    )
    section(
        'graph.stream(..., stream_mode=["updates", "values"]) — перші порції',
        "Кожна порція — пара (режим, дані). updates: {назва вузла: що він змінив}; values: увесь стан.",
        [chunks[0], chunks[1]],
        """
for mode, data in graph.stream(state, stream_mode=["updates", "values"]):
    if mode == "updates":
        [(node, update)] = data.items()   # рівно один вузол на порцію
""",
    )

    llm = FakeModel(
        AIMessage("", tool_calls=[call("get_inventory", {"sections": ["startup"]}, "call_1")]),
        AIMessage("В автозапуску 4 програми"),
    )
    graph = agent.build_graph(llm, FakeModel(answered("В автозапуску 4 програми")))
    out = agent.run_agent(graph, "що в автозапуску?")
    CONTEXT["tool_message"] = next(m for m in out["messages"] if type(m).__name__ == "ToolMessage")
    section(
        "run_agent(...) — кінцевий стан агента",
        "AgentState + events (вузли з часом) + error. messages — уся розмова кроку.",
        out,
        """
for m in out["messages"]:
    type(m).__name__          # HumanMessage / AIMessage / ToolMessage
    m.content
for c in out["messages"][1].tool_calls:   # виклики — у AIMessage
    c["name"], c["args"], c["id"]
out["response"]["sources"][0]["tool"]     # джерела відповіді
""",
    )


# ============================== 3. План: стан і знімок чекпойнтера ==============================


def plan_run() -> None:
    SECTIONS.append("# Plan-and-Execute: стан графа і знімок чекпойнтера\n")
    ex_llm = FakeModel(
        AIMessage("", tool_calls=[call("get_inventory", {"sections": ["startup"]}, "call_1")]),
        AIMessage("В автозапуску 4 програми"),
    )
    ex = agent.build_graph(ex_llm, FakeModel(answered("В автозапуску 4 програми")))
    graph = plan_execute.build_graph(
        FakeModel(Plan(goal="Показати автозапуск", steps=["Отримати список автозапуску"])),
        ex,
        FakeModel(ReplanDecision(reasoning="усе зібрано", action="finish", updated_steps=None)),
        FakeModel(answered("В автозапуску 4 програми: OneDrive, SecurityHealth, Docker Desktop, Steam")),
        checkpointer=InMemorySaver(),
    )
    cfg = {"configurable": {"thread_id": "shapes"}}
    out = graph.invoke(plan_execute.new_question("що в автозапуску?"), cfg)
    CONTEXT["out"] = out
    section(
        "graph.invoke(new_question(...)) — PlanExecuteState після прогону",
        "past_steps — по запису на виконаний крок; result — response агента-виконавця.",
        out,
        """
for ps in out["past_steps"]:
    ps["step"], ps["duration_s"]
    ps["result"]["status"], ps["result"]["answer"]
    for src in ps["result"]["sources"]:
        src["tool"], src["args"]
out["response"]["answer"]
for h in out["history"]:
    h["query"], h["answer"]
""",
    )
    snap = graph.get_state(cfg)
    CONTEXT["snapshot"] = snap
    shown = {
        "values": "… (стан, як вище)",
        "next": snap.next,
        "config": snap.config,
        "metadata": snap.metadata,
        "created_at": snap.created_at,
        "parent_config": snap.parent_config,
        "tasks": snap.tasks,
        "interrupts": snap.interrupts,
    }
    section(
        "graph.get_state(config) — StateSnapshot",
        "Знімок чекпойнтера: стан і що далі. next порожній — прогін завершено.",
        shown,
        """
snapshot = graph.get_state(run_config)
snapshot.values["query"]    # стан — атрибут .values, далі як словник
snapshot.next               # кортеж назв вузлів, () — нічого не чекає
snapshot.interrupts         # кортеж Interrupt, якщо граф на паузі
""",
    )


# ============================== 4. HITL ==============================


def hitl_run() -> None:
    SECTIONS.append("# HITL: пауза і рішення людини\n")
    if not HAS_HITL:
        SECTIONS.append("_Розділ з'явиться, коли в agent.py буде ACTION_TOOLS і вузол review._\n")
        return
    reason = "стартує з системою, а грають рідко"
    disable = call("disable_startup_item", {"name": "Steam", "reason": reason}, "call_1")

    def paused_agent(*replies):
        g = agent.build_graph(FakeModel(*replies), FakeModel(answered("Готово")), checkpointer=InMemorySaver())
        cfg = {"configurable": {"thread_id": f"hitl-{time.perf_counter_ns()}"}}
        state = {
            "messages": [HumanMessage("вимкни Steam")],
            "steps": 0,
            "started_at": time.monotonic(),
            "stop_reason": None,
            "response": None,
        }
        chunks = list(g.stream(state, cfg, stream_mode=["updates", "values"]))
        return g, cfg, chunks

    g, cfg, chunks = paused_agent(AIMessage("", tool_calls=[disable]), AIMessage("Steam вимкнено"))
    section(
        "Порція stream у момент паузи",
        'Пауза приходить як updates з ключем "__interrupt__" — це не вузол, і замість словника '
        "оновлення там кортеж Interrupt. Розбір update його має пропускати.",
        [c for c in chunks if c[0] == "updates" and "__interrupt__" in c[1]],
        """
for mode, data in graph.stream(...):
    if mode == "updates" and "__interrupt__" in data:
        continue          # пауза, а не вузол
""",
    )
    snap = g.get_state(cfg)
    CONTEXT["paused"] = snap
    section(
        "StateSnapshot на паузі",
        "next — вузол, що зупинився; interrupts — що показати людині (значення, передане в interrupt()).",
        {"next": snap.next, "interrupts": snap.interrupts},
        """
for i in snapshot.interrupts:
    i.value["tool"], i.value["args"]["name"], i.value["args"]["reason"]
""",
    )
    section(
        "Рішення людини — значення Command(resume=...)",
        "Те, що поверне interrupt() у вузлі review після відновлення.",
        {
            "approve": {"action": "approve"},
            "edit": {"action": "edit", "args": {"name": "Docker Desktop"}},
            "reject": {"action": "reject", "comment": "Steam потрібен"},
        },
        """
graph.invoke(Command(resume={"action": "approve"}), run_config)
""",
    )
    out = g.invoke(Command(resume={"action": "edit", "args": {"name": "Docker Desktop"}}), cfg)
    section(
        "Повідомлення після edit",
        "AIMessage замінено (той самий id): args виправлено, reason збережено; далі ToolMessage від tools.",
        out["messages"],
    )
    g, cfg, _ = paused_agent(AIMessage("", tool_calls=[disable]), AIMessage("Добре, Steam не чіпаю"))
    out = g.invoke(Command(resume={"action": "reject", "comment": "Steam потрібен"}), cfg)
    section(
        "Повідомлення після reject",
        "Інструмент не виконувався: ToolMessage створив review, з коментарем людини; далі модель відповіла сама.",
        out["messages"],
    )


# ============================== збірка документа ==============================


def main() -> None:
    tool_results()
    agent_run()
    plan_run()
    hitl_run()
    header = (
        "# Шпаргалка структур даних\n\n"
        f"Згенеровано `scripts/data_shapes.py` {date.today():%Y-%m-%d} зі справжніх об'єктів прогону на "
        "підроблених моделях. **Не редагувати вручну** — після змін у коді перезапустити:\n\n"
        "```powershell\nuv run python scripts/data_shapes.py\n```\n\n"
        "Скорочення: довгі рядки обрізано (`… (N символів)`), списки — до двох елементів, списки повідомлень — до восьми (`… ще N`), "
        "`<клас>` — тип об'єкта, `id: …` — є, але значення випадкове.\n"
    )
    OUT.write_text(header + "\n" + path_map() + "\n" + "\n".join(SECTIONS), encoding="utf-8")
    print(f"записано {OUT.relative_to(ROOT)}: {len(SECTIONS)} розділів; HITL: {'є' if HAS_HITL else 'ще немає'}")


if __name__ == "__main__":
    main()
