"""Прогін тест-кейсів: запуск агента, перевірки, запис результатів і траєкторій.

Формат кейсів і файлів описано в docs/runner.md.
"""

import json
import time
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

import config
from agent import prepare_agent, run_agent
from logger import save_trajectories

# ============================== Кейси ==============================


class TestCaseError(Exception):
    """Кейс складено з помилкою: невідоме або заборонене налаштування."""


def _load_cases(path: Path) -> list[dict]:
    """Прочитати файл кейсів для перевірки і повернути список записів."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _effective_settings() -> dict:
    """Поточні налаштування, від яких залежить результат кейсу."""
    settings = {}
    settings["MAX_SNAPSHOT_AGE_HOURS"] = config.MAX_SNAPSHOT_AGE_HOURS
    settings["RETURN_STALE_INVENTORY"] = config.RETURN_STALE_INVENTORY

    settings["MAX_STEPS"] = config.MAX_STEPS
    settings["AGENT_TIMEOUT_S"] = config.AGENT_TIMEOUT_S

    settings["LLM_PROVIDER"] = config.LLM_PROVIDER
    settings["LLM_MODEL"] = config.LLM_MODEL
    settings["LLM_REASONING"] = config.LLM_REASONING

    settings["LLM_TEMPERATURE"] = config.LLM_TEMPERATURE
    settings["LLM_REQUEST_TIMEOUT_S"] = config.LLM_REQUEST_TIMEOUT_S
    settings["LLM_COLD_START_TIMEOUT"] = config.LLM_COLD_START_TIMEOUT

    settings["FIXED_NOW"] = config.FIXED_NOW.isoformat() if config.FIXED_NOW else None

    return settings


def _run_case(graph: Runnable, case: dict) -> dict:
    """Прогін одного кейсу з його налаштуваннями; config повертається як був — навіть якщо прогін упав."""
    # overrides = overrides кейсу + now → FIXED_NOW
    overrides = case["overrides"].copy()
    overrides["FIXED_NOW"] = datetime.fromisoformat(case["now"])

    settings = _effective_settings()
    for key, value in overrides.items():
        if key not in settings:
            raise TestCaseError(f"Некоректний ключ {key} в налаштуваннях")
        if "LLM" in key:
            raise TestCaseError("Заборонено в тест-кейсах змінювати налаштування LLM-моделі")

    # налаштування — атрибути модуля config: підміняємо на час кейсу і повертаємо у finally
    saved = {key: getattr(config, key) for key in overrides}
    try:
        for key, value in overrides.items():
            setattr(config, key, value)

        settings = _effective_settings()
        start_time = time.perf_counter()
        out = run_agent(graph, case["query"])
        run_time = time.perf_counter() - start_time
        return {
            "id": case["id"],
            "query": case["query"],
            "complexity": case["complexity"],
            "expected": case["expected"],
            "result": out,
            "settings": settings,
            "run_time": run_time,
        }

    finally:
        for key, value in saved.items():
            setattr(config, key, value)


# ============================== Перевірки ==============================


def _collect_called_tools(messages: list) -> list[str]:
    """Назви всіх викликаних інструментів у порядку викликів."""
    called_tools = []
    for message in messages:
        if isinstance(message, AIMessage):
            called_tools.extend([t["name"] for t in message.tool_calls])

    return called_tools


def _check_expected(result: dict, expected: dict) -> dict:
    """Порівняти результат з expected: лише перевірки, що не пройшли, плюс success."""
    called_tools = _collect_called_tools(result["messages"])

    steps = result["steps"]
    answer = result["messages"][-1].content

    check_result = {}
    tools_match = expected.get("tools_match", "subset")
    if tools_match == "exact":
        if set(expected["tool_calls"]) != set(called_tools):
            check_result["tool_calls"] = {"expected": expected["tool_calls"], "real": called_tools}
    elif tools_match == "subset":
        if not set(expected["tool_calls"]).issubset(called_tools):
            check_result["tool_calls"] = {"expected": expected["tool_calls"], "real": called_tools}

    if steps > expected["max_steps"]:
        check_result["max_steps"] = {"expected": expected["max_steps"], "real": steps}

    if result["response"]["status"] != expected["status"]:
        check_result["status"] = {"expected": expected["status"], "real": result["response"]["status"]}

    must_contain = []
    for must_item in expected["must_contain"]:
        if must_item.casefold() not in answer.casefold():
            must_contain.append(must_item)
    if must_contain:
        check_result["must_contain"] = must_contain

    must_not_contain = []
    for not_must_item in expected["must_not_contain"]:
        if not_must_item.casefold() in answer.casefold():
            must_not_contain.append(not_must_item)
    if must_not_contain:
        check_result["must_not_contain"] = must_not_contain

    check_result["success"] = check_result == {}

    return check_result


# ============================== Запис результатів ==============================


def _case_record(run: dict) -> dict:
    """Запис одного кейсу для test_results.json."""
    result = run["result"]
    return {
        "case_id": run["id"],
        "query": run["query"],
        "complexity": run["complexity"],
        "settings": run["settings"],
        "expected": run["expected"],
        "actual": result["response"],
        "stop_reason": result["stop_reason"],
        "steps": result["steps"],
        "tool_calls": _collect_called_tools(result["messages"]),
        "run_time_s": run["run_time"],
        "check_result": run["check_result"],
        "error": result["error"],
    }


def save_results(results: list[dict], run_id: str) -> None:
    """Записати підсумок прогону в runs/<run_id>/test_results.json."""
    cases = [_case_record(r) for r in results]
    passed = len([c for c in cases if c["check_result"]["success"]])
    total = len(cases)
    run = {
        "run_id": run_id,
        "prompt_version": config.PROMPT_VERSION,
        "passed": passed,
        "total": total,
        "cases": cases,
    }

    path = config.RUNS_PATH / run_id / "test_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False, indent=2)

    print(f"Прогін {run_id}: {passed}/{total}")


# ============================== Запуск ==============================


def run_cases() -> None:
    """Прогнати всі кейси на поточній моделі та зберегти результати й траєкторії."""
    run_id = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")

    cases = _load_cases(config.TEST_CASES_PATH)
    results: list[dict] = []

    graph = prepare_agent()
    for case in cases:
        run_result = _run_case(graph, case)
        run_result["check_result"] = _check_expected(run_result["result"], run_result["expected"])
        results.append(run_result)

    save_trajectories(results, run_id)
    save_results(results, run_id)


if __name__ == "__main__":
    run_cases()
