"""Спільне для всіх тестів."""

import pytest

import config


@pytest.fixture(autouse=True)
def actions_file(tmp_path, monkeypatch):
    """Оверлей дій агента — у тимчасовій теці кожного тесту, а не в справжньому actions.json.

    Без цього тест disable_startup_item записав би дію в проєкт, а живий прогін агента зламав би
    тести get_inventory: вони побачили б вимкнений елемент, якого в знімку немає.
    """
    path = tmp_path / "actions.json"
    monkeypatch.setattr(config, "ACTIONS_PATH", path)
    return path
