"""Підроблені моделі для тестів: без мережі й без Ollama."""

import time


class FakeModel:
    """Підроблена модель: запам'ятовує останній запит і повертає готові відповіді по черзі."""

    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)  # *replies — кортеж, з нього не можна виймати pop
        self.request = None

    def invoke(self, request: object) -> object:
        self.request = request
        return self.replies.pop(0)


class SlowModel(FakeModel):
    """Підроблена модель, що відповідає через 50 мс: для перевірки часу кроків."""

    def invoke(self, request):
        time.sleep(0.05)
        return super().invoke(request)
