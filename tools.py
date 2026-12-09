"""Інструменти агента для аналізу стану ноутбука.

Інструменти ДЗ №1 лише читають дані з файлу кейсу. Єдиний інструмент-дія — disable_startup_item (ДЗ №2):
він не змінює ні систему, ні знімки, а записує дію в оверлей config.ACTIONS_PATH, і читання показує
стан уже з нею. Контракти інструментів і формат даних: docs/tools.md.
"""

import copy
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, get_args

from langchain_core.tools import tool
from pydantic import AfterValidator, BaseModel, Field, ValidationInfo, WithJsonSchema, field_validator

import config
from config import (
    ALL_INVENTORY,
    ALL_METRICS,
    INVENTORY_PATH,
    INVENTORY_SECTIONS,
    METRIC_FIELDS,
    METRICS_PATH,
    timezone,
)

# ============================== Спільні перевірки параметрів ==============================


def _convert_to_config_timezone(v: datetime) -> datetime:
    """Перевірка дат, конвертація в config.timezone"""

    if v.tzinfo is None:
        # додаємо timezone config.timezone
        v = v.replace(tzinfo=timezone)
    elif v.tzinfo != timezone:
        # переводимо в timezone config.timezone
        v = v.astimezone(timezone)
    return v


def _end_less_now(v: datetime) -> datetime:
    """Перевірка дати на те, щоб вона була раніше за поточний час"""
    if v > config.now():
        raise ValueError("Кінець періоду повинен бути раніше за поточний час")
    return v


# Дата з перевірками, спільна для всіх схем: спершу пояс config, потім «не в майбутньому».
# WithJsonSchema змінює лише те, що бачить модель: без нього Pydantic додає format: date-time, а він
# (RFC 3339) вимагає зсуву, і gpt-6-luna дописувала його попри опис «не вказуй часовий зсув».
LocalDatetime = Annotated[
    datetime,
    AfterValidator(_convert_to_config_timezone),
    AfterValidator(_end_less_now),
    WithJsonSchema({"type": "string"}),
]


def _normalize_choices(v: Any, allowed: tuple[str], choices_name: str) -> list[str]:
    """Нормалізація обраних секцій, метрик: перевести в нижній регістр та перевірити на валідність"""
    if isinstance(v, str):
        v = [v]
    # саме ValueError, не TypeError: лише його Pydantic перетворює на зрозумілу помилку валідації
    if not isinstance(v, list):
        raise ValueError(f"{choices_name.capitalize()} повинні бути списком з рядків")  # noqa: TRY004
    if not all(isinstance(item, str) for item in v):
        raise ValueError(f"{choices_name.capitalize()} повинні бути списком з рядків")

    v = [item.lower().strip() for item in v]
    bad = [item for item in v if item not in allowed]
    if bad:
        # якщо є невідомі, то повертаємо помилку
        raise ValueError(f"Невідомі {choices_name}: {', '.join(bad)}. Допустимі {choices_name}: {', '.join(allowed)}")

    # список без дублів: ключі словника унікальні й зберігають порядок першої появи
    return list(dict.fromkeys(v))


# ============================== get_resource_metrics ==============================


class MetricsInput(BaseModel):
    """Параметри для запиту метрик"""

    start: LocalDatetime = Field(
        description="Початок періоду отримання метрик (наприклад 2026-11-21 14:00:00). Час місцевий, не вказуй часовий зсув."
    )
    end: LocalDatetime = Field(
        description="Кінець періоду отримання метрик (наприклад 2026-11-21 15:00:00). Час місцевий, не вказуй часовий зсув."
    )
    metrics: list[ALL_METRICS] = Field(
        default=[],
        validate_default=True,
        description="Перелік метрик, які потрібно отримати (cpu, ram, disk). Пустий перелік - всі метрики",
    )

    @field_validator("end")
    @classmethod
    def validate_dates(cls, v: datetime, info: ValidationInfo) -> datetime:
        """Перевірка дат на те, щоб початок був раніше за кінець"""
        start = info.data.get("start")
        if start is not None and start > v:
            raise ValueError("start не може бути пізніше за end")
        return v

    @field_validator("metrics", mode="before")
    @classmethod
    def normalize_metrics(cls, v: Any) -> list[ALL_METRICS]:
        """Нормалізація метрик: перевести в нижній регістр та перевірити на валідність"""
        return _normalize_choices(v, get_args(ALL_METRICS), "метрики")


def _load_metrics(path: Path) -> list[dict]:
    """Прочитати файл метрик і повернути список записів."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["samples"]


def _in_period(metrics: list[dict], start: datetime, end: datetime) -> list[dict]:
    """Залишити записи, час яких у межах [start, end]."""
    return [r for r in metrics if start <= datetime.fromisoformat(r["timestamp"]) <= end]


def _last_metrics_at(metrics: list[dict], moment: datetime) -> str | None:
    """Час останнього заміру не пізніше за moment, або None"""
    times = [r["timestamp"] for r in metrics if datetime.fromisoformat(r["timestamp"]) <= moment]
    return max(times, key=datetime.fromisoformat, default=None)


def _summarize(values: list[float]) -> dict:
    """Мінімум, максимум і середнє (2 знаки)."""
    return {
        "min": min(values),
        "max": max(values),
        "avg": round(sum(values) / len(values), 2),
    }


@tool(args_schema=MetricsInput)
def get_resource_metrics(start: datetime, end: datetime, metrics: list[str]) -> dict:
    """Зведена статистика (min, max, avg) використання процесора, пам'яті та диска за період.

    Використовуй, коли користувач питає про навантаження або використання ресурсів за певний час.
    Запитуй лише ті метрики, які потрібні для відповіді. Якщо даних за період немає, причину
    пояснює поле messages.

    Поле last_sample_at — час останнього наявного заміру; якщо за період даних немає, назви його.
    """

    samples = _load_metrics(METRICS_PATH)
    points = _in_period(samples, start, end)
    last_sample_at = _last_metrics_at(samples, config.now())
    if not points:
        return {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "metrics_count": 0,
            "messages": ["За цей період даних немає"],
            "last_sample_at": last_sample_at,
        }
    result = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "metrics_count": len(points),
        "messages": [],
        "last_sample_at": last_sample_at,
    }

    for metric in metrics or METRIC_FIELDS:
        result[metric] = {field: _summarize([p[metric][field] for p in points]) for field in METRIC_FIELDS[metric]}

    return result


# ============================== get_inventory ==============================


class InventoryInput(BaseModel):
    """Параметри для запиту інвентаризації"""

    # default_factory, а не default: «зараз» обчислюється під час виклику, а не імпорту;
    # validate_default: типове значення теж проходить перевірки
    at: LocalDatetime = Field(
        default_factory=config.now,
        validate_default=True,
        description="Момент часу на який отримати інвентаризацію (наприклад 2026-11-21 14:00:00). Час місцевий, не вказуй часовий зсув. Якщо не передано - поточний момент.",
    )
    sections: list[ALL_INVENTORY] = Field(
        default=[],
        validate_default=True,
        description="Перелік секцій, які потрібно отримати (hardware, os, drivers, software, startup, services). Пустий перелік - всі секції",
    )
    query: str | None = Field(
        default=None,
        validate_default=True,
        description="Текст для пошуку. Шукається без урахування регістру в назвах, типах, моделях, виробниках, постачальниках, видавцях, командах запуску, редакціях ОС. Повертається запис цілком. Приклад 'nvidia'. Не передавай, якщо потрібні всі дані.",
    )

    @field_validator("sections", mode="before")
    @classmethod
    def normalize_sections(cls, v: Any) -> list[ALL_INVENTORY]:
        """Нормалізація секцій: перевести в нижній регістр та перевірити на валідність"""
        return _normalize_choices(v, get_args(ALL_INVENTORY), "секції")

    @field_validator("query", mode="after")
    @classmethod
    def normalize_query(cls, v: str | None) -> str | None:
        """Нормалізація query: Пуста стрічка перетворюється в None, зробити strip"""
        if v is not None:
            v = v.strip()
        return None if v == "" else v


def _load_inventory(path: Path) -> list[dict]:
    """Прочитати файл інвентаризації і повернути список записів."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["snapshots"]


def _snapshot_at(snapshots: list[dict], moment: datetime) -> dict | None:
    """Найближчий знімок не пізніше за moment, або None"""
    valid = [v for v in snapshots if datetime.fromisoformat(v["collected_at"]) <= moment]
    last = max(valid, key=lambda v: datetime.fromisoformat(v["collected_at"]), default=None)
    return last


def _matches(record: dict, fields: list[str], query: str) -> bool:
    """Чи містить хоч одне текстове поле запису query (без урахування регістру)."""
    for field in fields:
        value = record.get(field)
        if isinstance(value, str) and query.casefold() in value.casefold():
            return True
    return False


def _moment_info(at: datetime, snapshot: dict | None) -> dict:
    """Дата, вік і застарілість знімка на момент at; без знімка — None."""
    if snapshot is None:
        snapshot_at = None
        age_hours = None
        stale = None
    else:
        snapshot_at = snapshot["collected_at"]
        age_hours = round(((at - datetime.fromisoformat(snapshot["collected_at"])).total_seconds() / 3600), 1)
        stale = age_hours > config.MAX_SNAPSHOT_AGE_HOURS

    return {
        "at": at.isoformat(),
        "snapshot_at": snapshot_at,
        "age_hours": age_hours,
        "stale": stale,
    }


@tool(args_schema=InventoryInput)
def get_inventory(at: datetime, sections: list[str], query: str | None) -> dict:
    """
    Опис системи ноутбука на заданий момент: залізо, ОС, драйвери, встановлені
    програми, автозапуск і служби.

    Використовуй, коли користувач питає, що встановлено, що запускається разом із
    системою, яка версія драйвера чи ОС, або яким був стан системи на певну дату.

    Повертає записи по секціях із найсвіжішого знімка, зробленого не пізніше за
    вказаний момент, дату цього знімка, його вік у годинах і позначку, чи він застарілий.
    Якщо даних немає або нічого не знайдено, причину пояснює поле messages.
    """

    messages = []

    # дії агента (оверлей) накладаються поверх знімка: див. «Дії над системою» нижче
    snapshot = _apply_actions(_snapshot_at(_load_inventory(INVENTORY_PATH), at), _load_actions(config.ACTIONS_PATH), at)
    info = _moment_info(at, snapshot)

    if info["snapshot_at"] is None:
        messages.append("На цей момент знімків інвентаризації немає")

    if info["stale"]:
        messages.append("Дані інвентаризації застарілі")
        if not config.RETURN_STALE_INVENTORY:
            messages.append("Дані за цей момент є, але не показані через давність: так задано налаштуваннями")

    result = {
        **info,
        "sections": {},
        "query": query,
        "messages": messages,
    }

    if info["snapshot_at"] and (not info["stale"] or config.RETURN_STALE_INVENTORY):
        for section in sections or INVENTORY_SECTIONS:
            search_fields = INVENTORY_SECTIONS[section]["search"]
            section_data = [
                d for d in snapshot["sections"][section] if query is None or _matches(d, search_fields, query)
            ]
            result["sections"][section] = section_data

        if all(not d for d in result["sections"].values()) and query:
            messages.append("За запитом нічого не знайдено")

    return result


# ============================== compare_snapshots ==============================


class CompareInput(BaseModel):
    """Параметри для запиту порівняння двух знімков інвентаризацій"""

    start: LocalDatetime = Field(
        description="Момент часу на який отримати першу інвентаризацію (наприклад 2026-11-21 14:00:00). Час місцевий, не вказуй часовий зсув."
    )
    end: LocalDatetime = Field(
        default_factory=config.now,
        validate_default=True,
        description="Момент часу на який отримати другу інвентаризацію для порівняння (наприклад 2026-11-22 14:00:00). Час місцевий, не вказуй часовий зсув. Якщо не передано - поточний момент.",
    )
    sections: list[ALL_INVENTORY] = Field(
        default=[],
        validate_default=True,
        description="Перелік секцій, які потрібно порівняти (hardware, os, drivers, software, startup, services). Пустий перелік - всі секції",
    )

    @field_validator("sections", mode="before")
    @classmethod
    def normalize_sections(cls, v: Any) -> list[ALL_INVENTORY]:
        """Нормалізація секцій: перевести в нижній регістр та перевірити на валідність"""
        return _normalize_choices(v, get_args(ALL_INVENTORY), "секції")

    @field_validator("end")
    @classmethod
    def validate_dates(cls, v: datetime, info: ValidationInfo) -> datetime:
        """Перевірка дат на те, щоб початок був раніше за кінець"""
        start = info.data.get("start")
        if start is not None and start >= v:
            raise ValueError("start має бути раніше за end: моменти порівняння не можуть збігатися")
        return v


def _diff_section(old: list[dict], new: list[dict], key: str) -> dict:
    """Порівняння двох секцій інвентаризації: додані, видалені та змінені записи."""
    result = {"added": [], "removed": [], "changed": []}
    # словники за ключем: запис з іншого знімка знаходимо одразу, порядок записів не важливий
    old_by_key = {r[key]: r for r in old}
    new_by_key = {r[key]: r for r in new}

    for new_item in new:
        key_new_value = new_item[key]

        if key_new_value not in old_by_key:
            result["added"].append(new_item)
        else:
            if old_by_key[key_new_value] != new_item:
                result["changed"].append({"before": old_by_key[key_new_value], "after": new_item})

    for old_item in old:
        key_old_value = old_item[key]
        if key_old_value not in new_by_key:
            result["removed"].append(old_item)

    return result


@tool(args_schema=CompareInput)
def compare_snapshots(start: datetime, end: datetime, sections: list[str]) -> dict:
    """
    Порівнює опис системи ноутбука на два моменти: які записи додано, видалено і змінено
    в залізі, ОС, драйверах, програмах, автозапуску і службах.

    Використовуй, коли користувач питає, що змінилося за період: що встановлено чи видалено,
    коли оновився драйвер або ОС, що з'явилося в автозапуску. Якщо потрібен повний перелік
    на один момент, а не зміни, використовуй get_inventory.

    Для кожного моменту береться найсвіжіший знімок, зроблений не пізніше за нього. Повертає
    по секціях списки added, removed і changed; змінений запис подано парою before/after.
    Записи без змін не повертаються. Для обох моментів повертає дату знімка, його вік у годинах
    і позначку, чи він застарілий. Якщо порівняти неможливо або знімок застарілий, причину
    пояснює поле messages.
    """

    snapshots = _load_inventory(INVENTORY_PATH)
    actions = _load_actions(config.ACTIONS_PATH)
    old_snapshot = _apply_actions(_snapshot_at(snapshots, start), actions, start)
    new_snapshot = _apply_actions(_snapshot_at(snapshots, end), actions, end)

    start_info = _moment_info(start, old_snapshot)
    end_info = _moment_info(end, new_snapshot)
    messages = []

    result = {
        "start": start_info,
        "end": end_info,
        "sections": {},
        "messages": messages,
    }

    if not end_info["snapshot_at"]:
        messages.append("На момент end знімків інвентаризації немає")
    elif not start_info["snapshot_at"]:
        messages.append("На момент start знімків інвентаризації немає")
    else:
        if start_info["stale"]:
            messages.append("Знімок на момент start застарілий")
        if end_info["stale"]:
            messages.append("Знімок на момент end застарілий")
        if start_info["snapshot_at"] == end_info["snapshot_at"]:
            messages.append("Після знімка на момент start нових знімків не було")
        else:
            for section in sections or INVENTORY_SECTIONS:
                old_section = old_snapshot["sections"][section]
                new_section = new_snapshot["sections"][section]
                key = INVENTORY_SECTIONS[section]["key"]

                result["sections"][section] = _diff_section(old_section, new_section, key)

    return result


# ============================== Дії над системою: оверлей ==============================
# Агент не змінює справжню систему і не переписує знімки кейсу. Виконана дія дописується у файл
# config.ACTIONS_PATH, а get_inventory і compare_snapshots накладають її поверх знімка для моментів,
# не раніших за дію. Минуле не переписується: запит на дату до дії бачить стан без неї.


# ToolNode виконує кілька викликів з одного повідомлення паралельно, у потоках. Блокування потрібне на
# трьох місцях: запис (інакше дві дії одночасно прочитали б файл, і друга затерла б першу), читання
# (write_text спершу обрізає файл — паралельне читання бачило б порожній файл) і вся перевірка в
# disable_startup_item (інакше два виклики обидва бачать елемент увімкненим і обидва пишуть дію).
# RLock, бо ці місця вкладені: disable_startup_item тримає блокування і викликає _load_actions/_save_action
_ACTIONS_LOCK = threading.RLock()


def _load_actions(path: Path) -> list[dict]:
    """Виконані дії з файлу оверлею, у порядку виконання; файлу немає — дій не було."""
    with _ACTIONS_LOCK:
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as f:
            return json.load(f)["actions"]


def _save_action(path: Path, action: dict) -> None:
    """Дописати дію у файл оверлею; попередні дії не змінюються."""
    with _ACTIONS_LOCK:
        actions = _load_actions(path) + [action]
        path.write_text(json.dumps({"actions": actions}, ensure_ascii=False, indent=2), encoding="utf-8")


def _apply_actions(snapshot: dict | None, actions: list[dict], moment: datetime) -> dict | None:
    """Знімок з накладеними діями, виконаними не пізніше за moment; переданий знімок не змінюється.

    Змінений запис позначено полями changed_by (яка дія) і changed_at (коли): видно, що цей стан
    узято не зі знімка, а з дії агента.
    """
    if snapshot is None:
        return None
    result = copy.deepcopy(snapshot)
    for action in actions:
        if datetime.fromisoformat(action["at"]) > moment:
            continue
        if action["action"] == "disable_startup":
            for item in result["sections"]["startup"]:
                if item["name"] == action["name"]:
                    item.update({"enabled": False, "changed_by": action["action"], "changed_at": action["at"]})
    return result


class DisableStartupInput(BaseModel):
    """Параметри вимкнення елемента автозапуску"""

    name: str = Field(
        description="Назва елемента автозапуску так, як її повертає get_inventory (поле name секції startup), наприклад 'Steam'."
    )
    reason: str = Field(
        description=(
            "Чому вимкнути саме цей елемент: що це за програма і чому вона зайва в автозапуску, "
            "одним реченням і з опорою на дані. Загальні фрази на кшталт «згідно з планом» чи "
            "«для оптимізації» не годяться: це пояснення побачить користувач, коли вирішуватиме, чи погодитися."
        )
    )


@tool(args_schema=DisableStartupInput)
def disable_startup_item(name: str, reason: str) -> dict:
    """
    Вимикає програму в автозапуску ноутбука: вона більше не стартуватиме сама під час входу
    в систему, але лишається встановленою, і запустити її можна вручну.

    Це дія, а не читання даних: вона змінює систему, тож виконується лише після підтвердження
    користувача. Викликай, тільки коли користувач просить вимкнути елемент автозапуску або
    погодився на це. Назву бери з get_inventory, секція startup.

    Повертає status: disabled — вимкнено; already_disabled — елемент уже вимкнений, нічого
    не змінено; protected — елемент захищений (наприклад, значок безпеки Windows) і не вимикається
    ніколи, нічого не змінено; not_found — такого елемента в автозапуску немає, нічого не змінено,
    а поле available перелічує, що в автозапуску є.
    """
    # перевірка стану і запис — один крок: паралельний виклик чекає, доки цей допише дію
    with _ACTIONS_LOCK:
        return _disable_startup(name, reason)


def _disable_startup(name: str, reason: str) -> dict:
    """Тіло disable_startup_item; викликати лише під _ACTIONS_LOCK."""
    now = config.now()
    snapshot = _apply_actions(
        _snapshot_at(_load_inventory(INVENTORY_PATH), now), _load_actions(config.ACTIONS_PATH), now
    )
    items = snapshot["sections"]["startup"] if snapshot else []
    # назву порівнюємо без урахування регістру, а записуємо так, як вона є в знімку
    found = next((item for item in items if item["name"].casefold() == name.strip().casefold()), None)

    result = {"name": name, "status": None, "at": now.isoformat(), "messages": []}
    if found is None:
        result["status"] = "not_found"
        result["available"] = [item["name"] for item in items]
        result["messages"].append("Такого елемента в автозапуску немає: нічого не змінено")
        return result

    result["name"] = found["name"]
    # захищений список перевіряється тут, у самій дії: однаково для назви від моделі й від людини (edit)
    if found["name"].casefold() in {name.casefold() for name in config.PROTECTED_STARTUP_ITEMS}:
        result["status"] = "protected"
        result["messages"].append("Елемент захищений і не вимикається: нічого не змінено")
        return result

    if not found["enabled"]:
        result["status"] = "already_disabled"
        result["messages"].append("Елемент уже вимкнений: нічого не змінено")
        return result

    _save_action(
        config.ACTIONS_PATH,
        {"action": "disable_startup", "name": found["name"], "reason": reason, "at": now.isoformat()},
    )
    result["status"] = "disabled"
    result["messages"].append("Елемент вимкнено: під час наступного входу в систему він не запуститься")
    return result


# ============================== Зведення даних для планувальника ==============================


def _times_until_now(records: list[dict], field: str) -> list[datetime]:
    """Час записів не пізніше за config.now(), у часовому поясі config, за зростанням."""
    now = config.now()
    times = (datetime.fromisoformat(record[field]) for record in records)
    return sorted(t.astimezone(timezone) for t in times if t <= now)


def data_summary(metrics_path: Path = METRICS_PATH, inventory_path: Path = INVENTORY_PATH) -> str:
    """Які дані є станом на config.now(): текст для промпту планувальника, без самих значень.

    Метрики — по днях, бо між ними бувають розриви в тижні; знімки — діапазоном. Записи після
    «зараз» не враховуються, як і в інструментах. Файли читаються щоразу: змінилися дані — змінилось
    і зведення.
    """
    metric_times = _times_until_now(_load_metrics(metrics_path), "timestamp")
    snapshot_times = _times_until_now(_load_inventory(inventory_path), "collected_at")

    metrics_line = f"- метрики {', '.join(METRIC_FIELDS)}"
    if metric_times:
        days = sorted({t.strftime("%Y-%m-%d") for t in metric_times})
        metrics_line += (
            f": замірів {len(metric_times)}, дні: {', '.join(days)}; останній замір: {metric_times[-1]:%Y-%m-%d %H:%M}"
        )
    else:
        metrics_line += ": замірів немає"

    snapshots_line = f"- знімки системи ({', '.join(INVENTORY_SECTIONS)})"
    if snapshot_times:
        snapshots_line += (
            f": знімків {len(snapshot_times)}, з {snapshot_times[0]:%Y-%m-%d} до {snapshot_times[-1]:%Y-%m-%d};"
            f" останній знімок: {snapshot_times[-1]:%Y-%m-%d %H:%M}"
        )
    else:
        snapshots_line += ": знімків немає"

    return "Наявні дані:\n" + metrics_line + "\n" + snapshots_line
