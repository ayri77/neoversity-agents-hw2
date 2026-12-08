"""Налаштування проєкту: шляхи, формат даних, час, межі агента, модель."""

from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo


# ============================== Шляхи й часовий пояс ==============================

timezone = ZoneInfo("Europe/Berlin")

PROJECT_DIR = Path(__file__).resolve().parent
CASE_DIR = PROJECT_DIR / "data" / "sample_case"
METRICS_PATH = CASE_DIR / "metrics.json"
INVENTORY_PATH = CASE_DIR / "inventory.json"
TEST_CASES_PATH = CASE_DIR / "test_cases.json"
RUNS_PATH = PROJECT_DIR / "runs"
# дії агента над системою (оверлей поверх знімків): знімки кейсу не змінюються ніколи; у git не йде
ACTIONS_PATH = PROJECT_DIR / "actions.json"


# ============================== Формат даних ==============================

METRIC_FIELDS = {
    "cpu": ["usage_percent"],
    "ram": ["used_percent", "used_bytes", "total_bytes"],
    "disk": ["used_percent", "used_bytes", "total_bytes"],
}
ALL_METRICS = Literal[tuple(METRIC_FIELDS)]

INVENTORY_SECTIONS = {
    "hardware": {"key": "name", "search": ["name", "type", "manufacturer", "model"]},
    "os": {"key": "name", "search": ["name", "edition"]},
    "drivers": {"key": "device", "search": ["device", "provider"]},
    "software": {"key": "name", "search": ["name", "publisher"]},
    "startup": {"key": "name", "search": ["name", "command"]},
    "services": {"key": "name", "search": ["name", "display_name"]},
}

ALL_INVENTORY = Literal[tuple(INVENTORY_SECTIONS)]


# ============================== Час ==============================

# Заморожений «поточний» час для відтворюваних прогонів; None — справжній час.
FIXED_NOW: datetime | None = datetime(2026, 11, 22, 12, 0, tzinfo=timezone)


def now() -> datetime:
    """Єдине джерело «зараз» для всього проєкту."""
    return FIXED_NOW or datetime.now(timezone)


# ============================== Межі агента ==============================

MAX_SNAPSHOT_AGE_HOURS = 24 * 3
RETURN_STALE_INVENTORY = True

# елементи автозапуску, які disable_startup_item не вимикає ніколи — хоч би хто просив: модель чи людина
# через edit. Правило в коді, а не в промпті: модель не може його обійти. Чому саме ці — data/knowledge/02
PROTECTED_STARTUP_ITEMS = ("SecurityHealth",)

# межі агента ДЗ №1 — на один крок плану
MAX_STEPS = 10
AGENT_TIMEOUT_S = 180

# межі всього прогону Plan-and-Execute; ліміти кроків і часу replanner перевіряє ще до виклику моделі
MAX_REPLANS = 2  # скільки разів replanner може змінити план; далі код дозволяє лише continue або finish
MAX_EXECUTED_STEPS = 10  # 1 + 10 × 2 = 21 перехід графа, нижче recursion_limit LangGraph (25)
MAX_TOTAL_S = 600  # сума часу виконавця на всіх кроках; час planner і replanner сюди не входить


# ============================== Модель ==============================

LLM_PROVIDER = "ollama"  # "ollama"/"openai"
LLM_MODEL = "gemma4:12b"  # "gemma4:12b"/"qwen3.5:latest"/"qwen3.5:4b"/"gpt-6-luna"
LLM_REASONING = True

LLM_TEMPERATURE = 0  # відтворювані відповіді
LLM_REQUEST_TIMEOUT_S = 30
LLM_COLD_START_TIMEOUT = 120

PROMPT_VERSION = "4"
PLANNER_PROMPT_VERSION = "1"
REPLANNER_PROMPT_VERSION = "1"
RESPONDER_PROMPT_VERSION = "1"


# ============================ Checkpoints ===========================

SQL_AGENT_STATE = PROJECT_DIR / "agent_state.db"
HISTORY_TURNS = 3


# ============================ База знань ===========================

KNOWLEDGE_DIR = PROJECT_DIR / "data" / "knowledge"
CHROMA_PATH = PROJECT_DIR / "chroma_db"
KNOWLEDGE_COLLECTION = "knowledge"
EMBEDDING_MODEL = "bge-m3"
CHUNK_MAX_WORDS = 80   # ліміт чанка у словах, без заголовка; вибір — за живим порівнянням 300/120/80/50
CHUNK_OVERLAP_WORDS = 0  # скільки слів попереднього чанка повторювати на початку наступного
KNOWLEDGE_TOP_K = 3     # скільки чанків повертає пошук
