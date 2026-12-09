"""Тести інструментів: схеми параметрів, допоміжні функції та самі інструменти."""

import json
import typing
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

import config
from tools import (
    ALL_INVENTORY,
    ALL_METRICS,
    CompareInput,
    InventoryInput,
    MetricsInput,
    _apply_actions,
    _diff_section,
    _last_metrics_at,
    _load_actions,
    _load_inventory,
    _matches,
    _save_action,
    _snapshot_at,
    _summarize,
    compare_snapshots,
    data_summary,
    disable_startup_item,
    get_inventory,
    get_resource_metrics,
)

# ============================== get_resource_metrics ==============================


class TestMetricsInput:
    def test_metrics_validate_dates(self):
        with pytest.raises(ValidationError, match="start не може бути пізніше за end"):
            MetricsInput(start=datetime(2026, 10, 23, 14, 55, 0), end=datetime(2026, 10, 23, 14, 50, 0))

    def test_metrics_validate_equal_dates(self):
        sample = MetricsInput(start=datetime(2026, 10, 23, 14, 55, 0), end=datetime(2026, 10, 23, 14, 55, 0))
        assert sample.start == sample.end

    def test_metrics_convert_naive_datetime_to_timezone(self):
        start = datetime(2026, 10, 23, 8, 0, 0)
        end = datetime(2026, 10, 23, 22, 0, 0)
        sample = MetricsInput(start=start, end=end)
        assert sample.start == start.replace(tzinfo=config.timezone)
        assert sample.end == end.replace(tzinfo=config.timezone)

    def test_metrics_end_less_now(self):
        with pytest.raises(ValidationError, match="Кінець періоду повинен бути раніше за поточний час"):
            MetricsInput(start=datetime(2026, 10, 23, 8, 0, 0), end=datetime.now(config.timezone) + timedelta(hours=1))

    def test_metrics_remove_duplicates(self):
        sample = MetricsInput(
            start=datetime(2026, 10, 23, 8, 0, 0),
            end=datetime(2026, 10, 23, 22, 0, 0),
            metrics=["cpu", "ram", "disk", "cpu"],
        )
        assert sample.metrics == ["cpu", "ram", "disk"]

    def test_metrics_validate_unknown(self):
        with pytest.raises(
            ValidationError,
            match=rf"Невідомі метрики: gpu\. Допустимі метрики: {', '.join(typing.get_args(ALL_METRICS))}",
        ):
            MetricsInput(
                start=datetime(2026, 10, 23, 8, 0, 0),
                end=datetime(2026, 10, 23, 22, 0, 0),
                metrics=["cpu", "ram", "disk", "gpu"],
            )

    def test_metrics_normalize(self):
        sample = MetricsInput(
            start=datetime(2026, 10, 23, 8, 0, 0), end=datetime(2026, 10, 23, 22, 0, 0), metrics="cpu "
        )
        assert sample.metrics == ["cpu"]

        sample = MetricsInput(
            start=datetime(2026, 10, 23, 8, 0, 0),
            end=datetime(2026, 10, 23, 22, 0, 0),
            metrics=["CPU", " RAM ", "DISK"],
        )
        assert sample.metrics == ["cpu", "ram", "disk"]


class TestSummarize:
    def test_summarize(self):
        assert _summarize([1, 2, 3]) == {"min": 1, "max": 3, "avg": 2.0}


class TestLastMetricsAt:
    @pytest.mark.parametrize(
        "metrics, moment, expected",
        [
            (
                [{"timestamp": "2026-11-21T15:00:00+01:00"}],
                datetime.fromisoformat("2026-11-21T16:00:00+01:00"),
                datetime.fromisoformat("2026-11-21T15:00:00+01:00").isoformat(),
            ),
            (
                [{"timestamp": "2026-11-21T17:00:00+01:00"}],
                datetime.fromisoformat("2026-11-21T16:00:00+01:00"),
                None,
            ),
            (
                [{"timestamp": "2026-11-21T16:00:00+01:00"}],
                datetime.fromisoformat("2026-11-21T16:00:00+01:00"),
                datetime.fromisoformat("2026-11-21T16:00:00+01:00").isoformat(),
            ),
            ([], datetime.fromisoformat("2026-11-21T16:00:00+01:00"), None),
            (
                [{"timestamp": "2026-10-25T02:30:00+02:00"}, {"timestamp": "2026-10-25T02:10:00+01:00"}],
                datetime.fromisoformat("2026-11-21T16:00:00+01:00"),
                datetime.fromisoformat("2026-10-25T02:10:00+01:00").isoformat(),
            ),
        ],
    )
    def test_last_sample_at(self, metrics: list, moment: datetime, expected: str | None):
        assert _last_metrics_at(metrics, moment) == expected


class TestGetResourceMetrics:
    def test_metrics_get_resource(self):
        metrics = get_resource_metrics.invoke(
            {
                "start": datetime(2026, 11, 21, 14, 0, 0),
                "end": datetime(2026, 11, 21, 15, 0, 0),
                "metrics": ["cpu", "ram", "disk"],
            }
        )

        expected_metrics = {
            "start": "2026-11-21T14:00:00+01:00",
            "end": "2026-11-21T15:00:00+01:00",
            "metrics_count": 13,
            "cpu": {
                "usage_percent": {"min": 17.7, "max": 84.8, "avg": 73.55},
            },
            "ram": {
                "used_percent": {"min": 78.3, "max": 87.4, "avg": 83.52},
                "used_bytes": {"min": 26_903_675_142, "max": 30_030_411_333, "avg": 28_695_667_650.31},
                "total_bytes": {"min": 34_359_738_368, "max": 34_359_738_368, "avg": 34_359_738_368},
            },
            "disk": {
                "used_percent": {"min": 78.4, "max": 78.6, "avg": 78.5},
                "used_bytes": {"min": 784_160_630_636, "max": 786_161_040_408, "avg": 785_160_835_522.0},
                "total_bytes": {"min": 1_000_204_886_016, "max": 1_000_204_886_016, "avg": 1_000_204_886_016},
            },
            "messages": [],
            "last_sample_at": "2026-11-21T15:00:00+01:00",
        }

        assert metrics == expected_metrics

    def test_metrics_get_resource_no_data(self):
        metrics = get_resource_metrics.invoke(
            {
                "start": datetime(2026, 10, 21, 14, 0, 0),
                "end": datetime(2026, 10, 21, 15, 0, 0),
                "metrics": ["cpu", "ram", "disk"],
            }
        )

        expected_metrics = {
            "start": "2026-10-21T14:00:00+02:00",
            "end": "2026-10-21T15:00:00+02:00",
            "metrics_count": 0,
            "messages": ["За цей період даних немає"],
            "last_sample_at": "2026-11-21T15:00:00+01:00",
        }

        assert metrics == expected_metrics


# ============================== get_inventory ==============================


class TestInventoryInput:
    def test_sections_remove_duplicates(self):
        sample = InventoryInput(at=datetime(2026, 10, 23, 8, 0, 0), sections=["  hardware ", "DRIVERS", "os", "OS"])
        assert sample.sections == ["hardware", "drivers", "os"]

    def test_sections_validate_unknown(self):
        with pytest.raises(
            ValidationError,
            match=rf"Невідомі секції: driver\. Допустимі секції: {', '.join(typing.get_args(ALL_INVENTORY))}",
        ):
            InventoryInput(at=datetime(2026, 10, 23, 8, 0, 0), sections=["hardware", "drivers", "driver"])

    def test_sections_query_None(self):
        sample = InventoryInput(at=datetime(2026, 10, 23, 8, 0, 0), sections=["hardware"], query=None)
        assert sample.sections == ["hardware"]

    def test_sections_at_default(self, monkeypatch):
        monkeypatch.setattr(config, "FIXED_NOW", datetime(2026, 11, 23, 8, 0, 0, tzinfo=config.timezone))
        sample = InventoryInput()
        assert sample.at == datetime(2026, 11, 23, 8, 0, 0, tzinfo=config.timezone)

    @pytest.mark.parametrize(
        "query, expected",
        [
            ("laptop", "laptop"),
            ("Laptop", "Laptop"),
            (" Laptop  ", "Laptop"),
            ("   ", None),
            (None, None),
        ],
    )
    def test_inventory_query(self, query, expected):
        result = InventoryInput(query=query)
        assert result.query == expected

    def test_inventory_query_validation_error(self):
        with pytest.raises(ValidationError):
            InventoryInput(query=123)


class TestSnapshotAt:
    def test_snapshot_at_before(self):
        snapshots = _load_inventory(config.INVENTORY_PATH)
        last = _snapshot_at(snapshots, datetime(2026, 10, 22, 4, 0, 0, tzinfo=config.timezone))
        assert last["collected_at"] == "2026-10-22T03:00:00+02:00"

    def test_snapshot_at_exact(self):
        snapshots = _load_inventory(config.INVENTORY_PATH)
        last = _snapshot_at(snapshots, datetime(2026, 10, 22, 3, 0, 0, tzinfo=config.timezone))
        assert last["collected_at"] == "2026-10-22T03:00:00+02:00"

    def test_snapshot_at_none(self):
        snapshots = _load_inventory(config.INVENTORY_PATH)
        last = _snapshot_at(snapshots, datetime(2026, 10, 20, 3, 0, 0, tzinfo=config.timezone))
        assert last == None


class TestMatches:
    @pytest.mark.parametrize(
        "fields, query, expected",
        [
            (["name", "type"], "laptop", True),
            (["manufacturer"], "demo", True),
            (["name", "type"], "notebook", False),
            (["serial"], "x", False),
            (["ram_total_bytes"], "343", False),
        ],
    )
    def test_snapshot_match(self, fields, query, expected):
        record = {
            "name": "Demo Laptop 16",
            "type": "laptop",
            "manufacturer": "Demo",
            "model": "Demo Laptop 16",
            "cpu": "8-core x86_64",
            "ram_total_bytes": 34359738368,
            "disk_total_bytes": 1000204886016,
        }
        assert _matches(record, fields, query) == expected


class TestGetInventory:
    def test_inventory_get_inventory(self):
        at = datetime(2026, 11, 21, 14, 0, 0)
        snapshot = get_inventory.invoke(
            {
                "at": at,
            }
        )

        snapshots = _load_inventory(config.INVENTORY_PATH)
        expected_sections = _snapshot_at(snapshots, at.replace(tzinfo=config.timezone))["sections"]

        expected_snapshot = {
            "at": "2026-11-21T14:00:00+01:00",
            "snapshot_at": "2026-11-21T03:00:00+01:00",
            "age_hours": 11.0,
            "sections": expected_sections,
            "query": None,
            "stale": False,
            "messages": [],
        }

        assert snapshot == expected_snapshot

    @pytest.mark.parametrize(
        "sections, query, expected_sections",
        [
            (["os", "services"], None, ["os", "services"]),
            (["os", "services"], "zzz", ["os", "services"]),
        ],
    )
    def test_inventory_get_inventory_sections(self, sections, query, expected_sections):
        at = datetime(2026, 11, 21, 14, 0, 0)
        snapshot = get_inventory.invoke(
            {
                "at": at,
                "sections": sections,
                "query": query,
            }
        )

        assert list(snapshot["sections"].keys()) == expected_sections

    @pytest.mark.parametrize(
        "section, query, expected_section_data",
        [
            (
                "software",
                "python",
                [{"name": "Python", "version": "3.12.7", "publisher": "Python Software Foundation"}],
            ),
            ("software", "explorer", []),
            (
                "drivers",
                "gpu",
                [
                    {"device": "GPU (discrete)", "provider": "NVIDIA", "version": "566.36"},
                    {"device": "GPU (integrated)", "provider": "Intel", "version": "32.0.101.6078"},
                ],
            ),
        ],
    )
    def test_inventory_get_inventory_query(self, section, query, expected_section_data):
        at = datetime(2026, 10, 22, 14, 0, 0)
        snapshot = get_inventory.invoke(
            {
                "at": at,
                "sections": [section],
                "query": query,
            }
        )

        assert snapshot["sections"][section] == expected_section_data

    def test_inventory_at_early_first_snapshot(self):
        at = datetime(2026, 9, 22, 14, 0, 0)
        snapshot = get_inventory.invoke(
            {
                "at": at,
            }
        )

        assert snapshot["sections"] == {}
        assert snapshot["at"] == "2026-09-22T14:00:00+02:00"
        assert snapshot["snapshot_at"] is None
        assert snapshot["messages"] == ["На цей момент знімків інвентаризації немає"]

    def test_inventory_return_stale_true(self, monkeypatch):

        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
        monkeypatch.setattr(config, "RETURN_STALE_INVENTORY", True)

        at = datetime(2026, 10, 22, 8, 0, 0)
        snapshot = get_inventory.invoke(
            {
                "at": at,
            }
        )

        assert snapshot["sections"] != {}
        assert snapshot["stale"] is True
        assert snapshot["messages"] == ["Дані інвентаризації застарілі"]

    def test_inventory_return_stale_false(self, monkeypatch):

        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
        monkeypatch.setattr(config, "RETURN_STALE_INVENTORY", False)

        at = datetime(2026, 10, 22, 8, 0, 0)
        snapshot = get_inventory.invoke(
            {
                "at": at,
            }
        )

        assert snapshot["sections"] == {}
        assert snapshot["stale"] is True
        assert snapshot["messages"] == [
            "Дані інвентаризації застарілі",
            "Дані за цей момент є, але не показані через давність: так задано налаштуваннями",
        ]

    def test_inventory_stale_at_threshold(self, monkeypatch):

        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
        monkeypatch.setattr(config, "RETURN_STALE_INVENTORY", True)

        at = datetime(2026, 10, 22, 4, 0, 0)
        snapshot = get_inventory.invoke(
            {
                "at": at,
            }
        )

        assert snapshot["sections"] != {}
        assert snapshot["stale"] is False
        assert snapshot["messages"] == []

    def test_inventory_return_two_messages(self, monkeypatch):

        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
        monkeypatch.setattr(config, "RETURN_STALE_INVENTORY", True)

        at = datetime(2026, 10, 22, 8, 0, 0)
        snapshot = get_inventory.invoke(
            {
                "at": at,
                "query": "zzz",
            }
        )

        assert snapshot["sections"] == {
            "hardware": [],
            "os": [],
            "drivers": [],
            "software": [],
            "startup": [],
            "services": [],
        }
        assert snapshot["stale"] is True
        assert snapshot["messages"] == ["Дані інвентаризації застарілі", "За запитом нічого не знайдено"]

    def test_inventory_query_not_found(self, monkeypatch):

        at = datetime(2026, 10, 22, 8, 0, 0)
        snapshot = get_inventory.invoke(
            {
                "at": at,
                "query": "zzz",
            }
        )

        assert snapshot["sections"] == {
            "hardware": [],
            "os": [],
            "drivers": [],
            "software": [],
            "startup": [],
            "services": [],
        }
        assert snapshot["stale"] is False
        assert snapshot["messages"] == ["За запитом нічого не знайдено"]


# ============================== compare_snapshots ==============================


class TestCompareInput:
    def test_compare_validate_dates(self):
        with pytest.raises(
            ValidationError, match="start має бути раніше за end: моменти порівняння не можуть збігатися"
        ):
            CompareInput(start=datetime(2026, 10, 23, 14, 55, 0), end=datetime(2026, 10, 23, 14, 50, 0))

    def test_compare_convert_naive_datetime_to_timezone(self):
        start = datetime(2026, 10, 23, 8, 0, 0)
        end = datetime(2026, 10, 23, 22, 0, 0)
        sample = CompareInput(start=start, end=end)
        assert sample.start == start.replace(tzinfo=config.timezone)
        assert sample.end == end.replace(tzinfo=config.timezone)

    def test_compare_end_less_now(self):
        with pytest.raises(ValidationError, match="Кінець періоду повинен бути раніше за поточний час"):
            CompareInput(start=datetime(2026, 10, 23, 8, 0, 0), end=datetime.now(config.timezone) + timedelta(hours=1))

    def test_compare_start_end_equal(self):
        with pytest.raises(
            ValidationError, match="start має бути раніше за end: моменти порівняння не можуть збігатися"
        ):
            CompareInput(start=datetime(2026, 10, 23, 14, 50, 0), end=datetime(2026, 10, 23, 14, 50, 0))

    def test_compare_sections(self):
        start = datetime(2026, 10, 22, 14, 0, 0)
        end = datetime(2026, 11, 20, 14, 0, 0)
        sample = CompareInput(start=start, end=end, sections=["DRIVERS", "drivers"])

        assert sample.sections == ["drivers"]

    def test_compare_end_at_default(self, monkeypatch):
        temp_now = datetime(2026, 11, 23, 8, 0, 0, tzinfo=config.timezone)
        monkeypatch.setattr(config, "FIXED_NOW", temp_now)
        start = datetime(2026, 10, 23, 14, 0, 0)
        sample = CompareInput(start=start)
        assert sample.end == temp_now


GPU_Nvidia_36 = {"name": "GPU (discrete)", "provider": "NVIDIA", "version": "566.36"}

GPU_Nvidia_37 = {"name": "GPU (discrete)", "provider": "NVIDIA", "version": "566.37"}

GPU_Nvidia_36_order = {
    "version": "566.36",
    "name": "GPU (discrete)",
    "provider": "NVIDIA",
}

GPU_Nvidia_empty = {"name": "GPU (discrete)"}

GPU_Intel = {"name": "GPU (integrated)", "provider": "Intel", "version": "32.0.101.6078"}

WIFI = {"name": "Wi-Fi", "provider": "Intel", "version": "23.80.0.4"}

EMPTY = {"added": [], "removed": [], "changed": []}


class TestDiffSection:
    @pytest.mark.parametrize(
        "old, new, expected",
        [
            pytest.param([GPU_Nvidia_36, GPU_Intel], [GPU_Nvidia_36, GPU_Intel], EMPTY, id="no-changes"),
            pytest.param([GPU_Nvidia_36], [GPU_Nvidia_36_order], EMPTY, id="no-changes-order"),
            pytest.param([GPU_Nvidia_36], [GPU_Nvidia_36, WIFI], {**EMPTY, "added": [WIFI]}, id="added"),
            pytest.param([], [WIFI, GPU_Nvidia_36], {**EMPTY, "added": [WIFI, GPU_Nvidia_36]}, id="added-reversed"),
            pytest.param([GPU_Nvidia_36, GPU_Intel], [GPU_Intel], {**EMPTY, "removed": [GPU_Nvidia_36]}, id="removed"),
            pytest.param([WIFI, GPU_Intel], [], {**EMPTY, "removed": [WIFI, GPU_Intel]}, id="removed-reversed"),
            pytest.param(
                [GPU_Nvidia_36],
                [GPU_Nvidia_37],
                {**EMPTY, "changed": [{"before": GPU_Nvidia_36, "after": GPU_Nvidia_37}]},
                id="changed",
            ),
            pytest.param(
                [GPU_Nvidia_36],
                [GPU_Nvidia_empty],
                {**EMPTY, "changed": [{"before": GPU_Nvidia_36, "after": GPU_Nvidia_empty}]},
                id="changed-values-deleted",
            ),
            pytest.param([GPU_Nvidia_36, GPU_Intel], [GPU_Intel, GPU_Nvidia_36], EMPTY, id="reordered"),
        ],
    )
    def test_diff_section(self, old, new, expected):
        assert _diff_section(old, new, "name") == expected


class TestCompareSnapshots:
    def test_compare_compare_snapshots_sample1(self):

        start = datetime(2026, 11, 9, 12, 0, 0)
        end = datetime(2026, 11, 16, 12, 0, 0)
        sections = ["drivers", "startup"]
        result = compare_snapshots.invoke({"start": start, "end": end, "sections": sections})
        expected = {
            "start": {
                "at": "2026-11-09T12:00:00+01:00",
                "snapshot_at": "2026-11-09T03:00:00+01:00",
                "age_hours": 9.0,
                "stale": False,
            },
            "end": {
                "at": "2026-11-16T12:00:00+01:00",
                "snapshot_at": "2026-11-16T03:00:00+01:00",
                "age_hours": 9.0,
                "stale": False,
            },
            "sections": {
                "drivers": {
                    "added": [],
                    "removed": [],
                    "changed": [
                        {
                            "before": {"device": "GPU (discrete)", "provider": "NVIDIA", "version": "566.36"},
                            "after": {"device": "GPU (discrete)", "provider": "NVIDIA", "version": "572.16"},
                        }
                    ],
                },
                "startup": {
                    "added": [{"name": "Steam", "command": "steam.exe -silent", "enabled": True}],
                    "removed": [{"name": "Notion", "command": "Notion.exe --startup", "enabled": True}],
                    "changed": [],
                },
            },
            "messages": [],
        }

        assert result == expected

    def test_compare_compare_snapshots_sample2(self):

        start = datetime(2026, 11, 16, 5, 0, 0)
        end = datetime(2026, 11, 16, 12, 0, 0)
        sections = ["drivers"]
        result = compare_snapshots.invoke({"start": start, "end": end, "sections": sections})
        expected = {
            "start": {
                "at": "2026-11-16T05:00:00+01:00",
                "snapshot_at": "2026-11-16T03:00:00+01:00",
                "age_hours": 2.0,
                "stale": False,
            },
            "end": {
                "at": "2026-11-16T12:00:00+01:00",
                "snapshot_at": "2026-11-16T03:00:00+01:00",
                "age_hours": 9.0,
                "stale": False,
            },
            "sections": {},
            "messages": ["Після знімка на момент start нових знімків не було"],
        }

        assert result == expected

    @pytest.mark.parametrize(
        "start, end, expected_start_snapshot_at, expected_end_snapshot_at, expected_messages",
        [
            pytest.param(
                datetime(2026, 10, 1, 12, 0, 0),
                datetime(2026, 11, 1, 12, 0, 0),
                None,
                "2026-11-01T03:00:00+01:00",
                ["На момент start знімків інвентаризації немає"],
                id="01.10 -> 01.11",
            ),
            pytest.param(
                datetime(2026, 10, 1, 12, 0, 0),
                datetime(2026, 10, 5, 12, 0, 0),
                None,
                None,
                ["На момент end знімків інвентаризації немає"],
                id="01.10 -> 05.10",
            ),
        ],
    )
    def test_compare_compare_snapshots_borders(
        self, start, end, expected_start_snapshot_at, expected_end_snapshot_at, expected_messages
    ):
        result = compare_snapshots.invoke(
            {
                "start": start,
                "end": end,
            }
        )
        assert result["start"]["snapshot_at"] == expected_start_snapshot_at
        assert result["end"]["snapshot_at"] == expected_end_snapshot_at
        assert result["sections"] == {}
        assert result["messages"] == expected_messages

    def test_compare_compare_snapshots_stale_only_end(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 12)
        start = datetime(2026, 10, 22, 12, 0, 0)
        end = datetime(2026, 10, 23, 20, 0, 0)
        result = compare_snapshots.invoke(
            {
                "start": start,
                "end": end,
            }
        )
        assert result["start"]["snapshot_at"] == "2026-10-22T03:00:00+02:00"
        assert result["end"]["snapshot_at"] == "2026-10-23T03:00:00+02:00"
        assert result["sections"] != {}
        assert result["messages"] == ["Знімок на момент end застарілий"]

    def test_compare_compare_snapshots_same_snapshot_stale(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 36)
        monkeypatch.setattr(config, "FIXED_NOW", datetime(2026, 11, 25, 10, 0, 0, tzinfo=config.timezone))
        start = datetime(2026, 11, 22, 20, 0, 0)
        end = datetime(2026, 11, 23, 20, 0, 0)
        result = compare_snapshots.invoke(
            {
                "start": start,
                "end": end,
            }
        )
        assert result["start"]["snapshot_at"] == "2026-11-22T03:00:00+01:00"
        assert result["end"]["snapshot_at"] == "2026-11-22T03:00:00+01:00"
        assert result["sections"] == {}
        assert result["messages"] == [
            "Знімок на момент end застарілий",
            "Після знімка на момент start нових знімків не було",
        ]

    def test_compare_compare_snapshots_stale_only_start(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 3)
        start = datetime(2026, 11, 21, 8, 0, 0)
        end = datetime(2026, 11, 22, 5, 0, 0)
        result = compare_snapshots.invoke(
            {
                "start": start,
                "end": end,
            }
        )
        assert result["start"]["snapshot_at"] == "2026-11-21T03:00:00+01:00"
        assert result["end"]["snapshot_at"] == "2026-11-22T03:00:00+01:00"
        assert result["sections"] != {}
        assert result["messages"] == ["Знімок на момент start застарілий"]


# ============================== Помилки очима моделі ==============================


def run_tool_node(tool, args: dict) -> ToolMessage:
    """Виклик інструмента через ToolNode: повертає повідомлення, яке побачить модель."""
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([tool]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    call = {"name": tool.name, "args": args, "id": "1"}
    out = builder.compile().invoke({"messages": [AIMessage(content="", tool_calls=[call])]})
    return out["messages"][-1]


class TestToolErrors:
    @pytest.mark.parametrize(
        "tool, args, error_text",
        [
            (
                get_resource_metrics,
                {"start": "2026-10-23T15:00", "end": "2026-10-23T14:00"},
                "start не може бути пізніше за end",
            ),
            (
                compare_snapshots,
                {"start": "2026-10-23T15:00", "end": "2026-10-23T15:00"},
                "start має бути раніше за end",
            ),
            (get_resource_metrics, {"start": "abc", "end": "2026-10-23T15:00"}, "start:"),
            (compare_snapshots, {"start": "abc"}, "start:"),
        ],
    )
    def test_tool_error_handling(self, tool: typing.Callable, args: dict, error_text: str):
        tool_answer = run_tool_node(tool, args)
        assert error_text in tool_answer.content
        assert tool_answer.status == "error"


# ============================== Схема очима моделі ==============================


@pytest.mark.parametrize(
    "schema, field",
    [
        (MetricsInput, "start"),
        (MetricsInput, "end"),
        (InventoryInput, "at"),
        (CompareInput, "start"),
        (CompareInput, "end"),
    ],
)
def test_datetime_schema_without_format(schema: type, field: str):
    # format: date-time вимагає зсуву (RFC 3339) і суперечить опису «не вказуй часовий зсув»
    assert "format" not in schema.model_json_schema()["properties"][field]


# ============================== Зведення даних для планувальника ==============================


def write_case(tmp_path, metric_times: list[str], snapshot_times: list[str]) -> tuple:
    """Файли метрик і знімків лише з часом записів: зведенню інше не потрібне."""
    metrics_path = tmp_path / "metrics.json"
    inventory_path = tmp_path / "inventory.json"
    metrics_path.write_text(json.dumps({"samples": [{"timestamp": t} for t in metric_times]}), encoding="utf-8")
    inventory_path.write_text(
        json.dumps({"snapshots": [{"collected_at": t} for t in snapshot_times]}), encoding="utf-8"
    )
    return metrics_path, inventory_path


class TestDataSummary:
    def test_summary_case(self):
        # справжні дані кейсу на FIXED_NOW = 2026-11-22 12:00
        assert data_summary() == (
            "Наявні дані:\n"
            "- метрики cpu, ram, disk: замірів 39, дні: 2026-10-23, 2026-11-20, 2026-11-21;"
            " останній замір: 2026-11-21 15:00\n"
            "- знімки системи (hardware, os, drivers, software, startup, services): знімків 32,"
            " з 2026-10-22 до 2026-11-22; останній знімок: 2026-11-22 03:00"
        )

    def test_summary_until_now(self, monkeypatch):
        # записи після «зараз» не рахуються, як і в інструментах
        monkeypatch.setattr(config, "FIXED_NOW", datetime(2026, 11, 20, 23, 59, tzinfo=config.timezone))
        summary = data_summary()

        assert "замірів 26, дні: 2026-10-23, 2026-11-20;" in summary
        assert "знімків 30, з 2026-10-22 до 2026-11-20;" in summary

    def test_summary_at_now(self, monkeypatch):
        # замір рівно о «зараз» ще рахується: межа включна, як у _in_period
        monkeypatch.setattr(config, "FIXED_NOW", datetime(2026, 11, 21, 15, 0, tzinfo=config.timezone))

        assert "замірів 39," in data_summary()

    def test_summary_empty(self, monkeypatch):
        monkeypatch.setattr(config, "FIXED_NOW", datetime(2026, 10, 1, 0, 0, tzinfo=config.timezone))
        summary = data_summary()

        assert "- метрики cpu, ram, disk: замірів немає" in summary
        assert "знімків немає" in summary

    def test_summary_timezone(self, tmp_path):
        # 23:30 UTC — це вже наступний день за Берліном: і день, і час — у поясі config
        paths = write_case(tmp_path, ["2026-11-20T23:30:00+00:00"], ["2026-11-20T23:30:00+00:00"])
        summary = data_summary(*paths)

        assert "дні: 2026-11-21; останній замір: 2026-11-21 00:30" in summary
        assert "з 2026-11-21 до 2026-11-21; останній знімок: 2026-11-21 00:30" in summary

    def test_summary_order(self, tmp_path):
        # записи у файлі не по порядку: перший і останній визначає час, а не позиція
        times = ["2026-11-20T10:00:00+01:00", "2026-11-18T10:00:00+01:00", "2026-11-19T10:00:00+01:00"]
        summary = data_summary(*write_case(tmp_path, times, times))

        assert "дні: 2026-11-18, 2026-11-19, 2026-11-20; останній замір: 2026-11-20 10:00" in summary
        assert "з 2026-11-18 до 2026-11-20; останній знімок: 2026-11-20 10:00" in summary


# ============================== disable_startup_item і оверлей ==============================
# Файл оверлею в кожному тесті свій, тимчасовий: фікстура actions_file у conftest.py.

REASON = "стартує з системою, а грають рідко"


def startup(at: datetime | None = None) -> dict:
    """Секція startup з get_inventory за назвою: {name: запис}."""
    args = {"sections": ["startup"]} | ({"at": at} if at else {})
    return {item["name"]: item for item in get_inventory.invoke(args)["sections"]["startup"]}


def disable(name: str) -> dict:
    return disable_startup_item.invoke({"name": name, "reason": REASON})


class TestDisableStartup:
    def test_disable(self, actions_file):
        result = disable("Steam")

        assert result["status"] == "disabled"
        assert result["name"] == "Steam"
        assert result["at"] == config.now().isoformat()
        # дія записана в оверлей з причиною і часом
        assert json.loads(actions_file.read_text(encoding="utf-8")) == {
            "actions": [
                {"action": "disable_startup", "name": "Steam", "reason": REASON, "at": config.now().isoformat()}
            ]
        }

    def test_inventory_shows_disabled(self):
        # після дії get_inventory показує елемент вимкненим і позначає, що це дія агента, а не знімок
        assert startup()["Steam"]["enabled"] is True
        disable("Steam")
        steam = startup()["Steam"]

        assert steam["enabled"] is False
        assert steam["changed_by"] == "disable_startup"
        assert steam["changed_at"] == config.now().isoformat()

    def test_other_items_untouched(self):
        before = startup()
        disable("Steam")
        after = startup()

        assert {name: item for name, item in after.items() if name != "Steam"} == {
            name: item for name, item in before.items() if name != "Steam"
        }

    def test_past_not_rewritten(self):
        # запит на момент до дії бачить стан без неї: минуле не переписується
        disable("Steam")
        assert startup(datetime(2026, 11, 21, 12, 0))["Steam"]["enabled"] is True

    def test_case_file_unchanged(self):
        # знімки кейсу не змінюються ніколи: дія живе лише в оверлеї
        before = config.INVENTORY_PATH.read_bytes()
        disable("Steam")
        assert config.INVENTORY_PATH.read_bytes() == before

    def test_name_case_insensitive(self, actions_file):
        # модель може написати назву іншим регістром: записується назва зі знімка
        result = disable("steam")

        assert result["status"] == "disabled"
        assert result["name"] == "Steam"
        assert json.loads(actions_file.read_text(encoding="utf-8"))["actions"][0]["name"] == "Steam"

    def test_two_actions_kept(self, actions_file):
        # друга дія дописується, а не затирає першу
        disable("Steam")
        disable("Docker Desktop")

        names = [a["name"] for a in json.loads(actions_file.read_text(encoding="utf-8"))["actions"]]
        assert names == ["Steam", "Docker Desktop"]
        assert not startup()["Steam"]["enabled"] and not startup()["Docker Desktop"]["enabled"]

    def test_parallel_saves_kept(self, actions_file):
        # ToolNode виконує виклики з одного повідомлення паралельно: одночасні записи не губляться
        records = [
            {"action": "disable_startup", "name": f"item{i}", "reason": REASON, "at": config.now().isoformat()}
            for i in range(40)
        ]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda r: _save_action(actions_file, r), records))

        saved = json.loads(actions_file.read_text(encoding="utf-8"))["actions"]
        assert sorted(a["name"] for a in saved) == sorted(r["name"] for r in records)

    def test_read_during_save(self, actions_file):
        # читання оверлею під час запису: write_text спершу обрізає файл, і без блокування на читанні
        # паралельний виклик бачив порожній файл — JSONDecodeError (живий збій тесту HITL, 1 раз із ~70)
        records = [
            {"action": "disable_startup", "name": f"item{i}", "reason": REASON, "at": config.now().isoformat()}
            for i in range(200)
        ]
        with ThreadPoolExecutor(max_workers=8) as pool:
            writes = [pool.submit(_save_action, actions_file, r) for r in records]
            reads = [pool.submit(_load_actions, actions_file) for _ in records]
            for future in writes + reads:
                future.result()  # виняток у потоці піднімається тут

    def test_parallel_disable_same_item(self, actions_file):
        # «прочитав — перевірив — записав» має бути одним кроком: інакше два паралельні виклики обидва
        # бачать Steam увімкненим і обидва пишуть дію
        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(lambda _: disable("Steam")["status"], range(16)))

        assert statuses.count("disabled") == 1
        assert statuses.count("already_disabled") == 15
        assert len(json.loads(actions_file.read_text(encoding="utf-8"))["actions"]) == 1

    def test_already_disabled(self, actions_file):
        disable("Steam")
        result = disable("Steam")

        assert result["status"] == "already_disabled"
        assert result["messages"]
        assert len(json.loads(actions_file.read_text(encoding="utf-8"))["actions"]) == 1

    def test_not_found(self, actions_file):
        result = disable("Notion")

        assert result["status"] == "not_found"
        assert result["messages"]
        # що в автозапуску є — щоб модель могла виправити назву
        assert set(result["available"]) == set(startup())
        assert not actions_file.exists()

    @pytest.mark.parametrize("name", ["SecurityHealth", "securityhealth"])
    def test_protected(self, actions_file, name):
        # захищений елемент не вимикається, хоч би як написали назву; дія не записується
        result = disable(name)

        assert result["status"] == "protected"
        assert result["name"] == "SecurityHealth"
        assert result["messages"]
        assert not actions_file.exists()
        assert startup()["SecurityHealth"]["enabled"] is True

    def test_protected_from_config(self, actions_file, monkeypatch):
        # список береться з config: що туди додали, те й захищене
        monkeypatch.setattr(config, "PROTECTED_STARTUP_ITEMS", ("SecurityHealth", "OneDrive"))

        assert disable("OneDrive")["status"] == "protected"
        assert disable("Steam")["status"] == "disabled"
        assert [a["name"] for a in json.loads(actions_file.read_text(encoding="utf-8"))["actions"]] == ["Steam"]

    def test_compare_shows_change(self):
        # порівняння з моментом після дії показує зміну пари before/after
        disable("Steam")
        result = compare_snapshots.invoke({"start": datetime(2026, 11, 15, 12, 0), "sections": ["startup"]})
        changed = result["sections"]["startup"]["changed"]

        assert [(c["before"]["name"], c["before"]["enabled"], c["after"]["enabled"]) for c in changed] == [
            ("Steam", True, False)
        ]

    def test_apply_actions_does_not_mutate(self):
        # накладання дій працює на копії: знімок, переданий у функцію, лишається як був
        snapshot = _snapshot_at(_load_inventory(config.INVENTORY_PATH), config.now())
        before = json.dumps(snapshot)
        action = {"action": "disable_startup", "name": "Steam", "reason": REASON, "at": config.now().isoformat()}

        applied = _apply_actions(snapshot, [action], config.now())

        assert json.dumps(snapshot) == before
        assert {i["name"]: i["enabled"] for i in applied["sections"]["startup"]}["Steam"] is False

    def test_no_actions_file(self, actions_file):
        # файлу оверлею немає — дій не було, дані як у знімку
        assert not actions_file.exists()
        assert all(item["enabled"] for item in startup().values())
