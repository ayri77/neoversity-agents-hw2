"""База знань: чанкінг, завантаження документів, індекс у ChromaDB і пошук.

Тести написано до коду. Chroma тут у пам'яті (EphemeralClient), ембединги підроблені (WordHashEmbedding):
без Ollama і без мережі. Підроблені ембединги знаходять лише тексти зі спільними словами, тож якість
пошуку за змістом тут не перевіряється — лише те, що код правильно кладе документи і розбирає відповідь.
"""

import hashlib
import importlib
import uuid

import chromadb
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

import config

TITLE = "Заголовок"


class WordHashEmbedding(EmbeddingFunction):
    """Підроблені ембединги: слово → номер «кошика», вектор = скільки слів у кожному кошику."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        # назва функції ембедингів: Chroma зберігає її разом із колекцією
        return "word-hash-test"

    # налаштування функції ембедингів для збереження з колекцією: у підробленої їх немає
    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "WordHashEmbedding":
        return WordHashEmbedding()

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vector = [0.0] * 64
            for word in text.lower().split():
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
            vectors.append(vector)
        return vectors


@pytest.fixture
def kn():
    # модуль імпортуємо в тесті, а не на початку файлу: поки knowledge.py немає або він неповний,
    # падають лише ці тести, а не збирання всього набору
    return importlib.import_module("knowledge")


@pytest.fixture
def collection():
    # EphemeralClient в одному процесі спільний, тож кожному тесту — колекція з унікальною назвою
    client = chromadb.EphemeralClient()
    return client.get_or_create_collection(
        name=f"test-{uuid.uuid4().hex}", embedding_function=WordHashEmbedding(), metadata={"hnsw:space": "cosine"}
    )


def body(chunk: str) -> str:
    """Текст чанка без заголовка документа."""
    assert chunk.startswith(TITLE + "\n\n")
    return chunk[len(TITLE) + 2 :]


def paragraph(n: int, words: int = 4) -> str:
    return " ".join(f"абзац{n}слово{i}" for i in range(1, words + 1))


def sentence(n: int, words: int = 5) -> str:
    return " ".join(f"речення{n}слово{i}" for i in range(1, words + 1)) + "."


# ============================== chunk_document ==============================


class TestChunking:
    def test_short_document_one_chunk(self, kn):
        # документ у межах ліміту не ріжеться: один чанк — заголовок і весь текст
        text = paragraph(1) + "\n\n" + paragraph(2)
        assert kn.chunk_document(TITLE, text, max_words=300) == [f"{TITLE}\n\n{text}"]

    def test_paragraphs_grouped(self, kn):
        # сусідні абзаци склеюються, поки влазять у ліміт: 4 + 4 = 8, третій уже не влазить
        text = "\n\n".join(paragraph(n) for n in (1, 2, 3))
        chunks = kn.chunk_document(TITLE, text, max_words=8)
        assert [body(c) for c in chunks] == [paragraph(1) + "\n\n" + paragraph(2), paragraph(3)]

    def test_title_in_every_chunk(self, kn):
        text = "\n\n".join(paragraph(n) for n in range(1, 6))
        chunks = kn.chunk_document(TITLE, text, max_words=8)
        assert len(chunks) > 1
        assert all(c.startswith(TITLE + "\n\n") for c in chunks)

    def test_chunks_within_limit(self, kn):
        # абзаци різної довжини: жоден чанк не перевищує ліміт (заголовок не рахується)
        text = "\n\n".join(paragraph(n, words) for n, words in enumerate([3, 9, 2, 7, 5, 1, 8], start=1))
        chunks = kn.chunk_document(TITLE, text, max_words=10)
        assert all(len(body(c).split()) <= 10 for c in chunks)

    def test_long_paragraph_split_by_sentences(self, kn):
        # абзац довший за ліміт ріжеться між реченнями: 5 речень по 5 слів, ліміт 12 → 10 + 10 + 5
        text = " ".join(sentence(n) for n in range(1, 6))
        chunks = kn.chunk_document(TITLE, text, max_words=12)
        assert [len(body(c).split()) for c in chunks] == [10, 10, 5]
        assert all(body(c).endswith(".") for c in chunks)
        # на стику речень не губиться жодна літера: слова чанків поспіль — слова документа
        assert [w for c in chunks for w in body(c).split()] == text.split()

    def test_sentence_longer_than_limit(self, kn):
        # речення довше за ліміт ріжеться по словах — інакше чанк вийшов би за межу
        text = " ".join(f"слово{i}" for i in range(1, 26))
        chunks = kn.chunk_document(TITLE, text, max_words=10)
        assert [len(body(c).split()) for c in chunks] == [10, 10, 5]
        assert [w for c in chunks for w in body(c).split()] == text.split()

    def test_no_words_lost(self, kn):
        # без перекриття: слова всіх чанків поспіль — це слова документа, без втрат і повторів
        text = "\n\n".join(paragraph(n, words) for n, words in enumerate([3, 9, 2, 7, 5, 1, 8], start=1))
        chunks = kn.chunk_document(TITLE, text, max_words=10)
        assert [w for c in chunks for w in body(c).split()] == text.split()

    def test_overlap(self, kn):
        # з перекриттям наступний чанк починається з останніх overlap_words слів попереднього
        text = "\n\n".join(paragraph(n) for n in (1, 2, 3, 4))
        chunks = kn.chunk_document(TITLE, text, max_words=8, overlap_words=3)
        assert len(chunks) == 2
        first, second = (body(c).split() for c in chunks)
        assert second[:3] == first[-3:]
        # без перекриття текст відновлюється повністю
        assert first + second[3:] == text.split()

    def test_overlap_must_be_smaller_than_limit(self, kn):
        with pytest.raises(ValueError):
            kn.chunk_document(TITLE, paragraph(1), max_words=5, overlap_words=5)


# ============================== load_documents ==============================


def test_load_documents(kn, tmp_path):
    # кожен .md — документ: source — назва файлу без .md, title — перший рядок без "# ", text — решта
    (tmp_path / "b-second.md").write_text("# Другий\n\nТекст другого.\n", encoding="utf-8")
    (tmp_path / "a-first.md").write_text("# Перший\n\nАбзац один.\n\nАбзац два.\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("не документ", encoding="utf-8")

    assert kn.load_documents(tmp_path) == [
        {"source": "a-first", "title": "Перший", "text": "Абзац один.\n\nАбзац два."},
        {"source": "b-second", "title": "Другий", "text": "Текст другого."},
    ]


def test_knowledge_base(kn):
    # справжня база знань: щонайменше 8 документів; за типових налаштувань кожен чанк у межах ліміту,
    # у кожному заголовок документа, і жодне слово документа не губиться
    documents = kn.load_documents()
    assert len(documents) >= 8
    assert all(d["title"] and d["text"] for d in documents)
    for d in documents:
        chunks = kn.chunk_document(d["title"], d["text"], config.CHUNK_MAX_WORDS)
        assert all(c.startswith(d["title"] + "\n\n") for c in chunks)
        bodies = [c[len(d["title"]) + 2 :].split() for c in chunks]
        assert all(len(b) <= config.CHUNK_MAX_WORDS for b in bodies)
        assert [w for b in bodies for w in b] == d["text"].split()


# ============================== index_documents ==============================

DOC_A = {"source": "a", "title": TITLE, "text": paragraph(1)}
DOC_B = {"source": "b", "title": TITLE, "text": paragraph(2)}
LONG = {"source": "long", "title": TITLE, "text": "\n\n".join(paragraph(n) for n in (1, 2, 3))}


def stored(collection) -> dict:
    got = collection.get()
    return dict(zip(got["ids"], got["metadatas"]))


class TestIndex:
    def test_index_documents(self, kn, collection):
        assert kn.index_documents(collection, [DOC_A, DOC_B]) == 2
        assert stored(collection) == {
            "a#0": {"source": "a", "title": TITLE, "chunk": 0, "chunks": 1},
            "b#0": {"source": "b", "title": TITLE, "chunk": 0, "chunks": 1},
        }

    def test_index_long_document(self, kn, collection):
        # довгий документ: по запису на чанк, номери з нуля, у кожного — скільки всього чанків
        assert kn.index_documents(collection, [LONG], max_words=4) == 3
        assert stored(collection) == {
            f"long#{n}": {"source": "long", "title": TITLE, "chunk": n, "chunks": 3} for n in range(3)
        }

    def test_reindex_no_duplicates(self, kn, collection):
        kn.index_documents(collection, [DOC_A, DOC_B])
        kn.index_documents(collection, [DOC_A, DOC_B])
        assert collection.count() == 2

    def test_reindex_removes_stale_chunks(self, kn, collection):
        # документ скоротився з 3 чанків до 1: старі long#1 і long#2 мають зникнути, а не знаходитися пошуком
        kn.index_documents(collection, [LONG], max_words=4)
        kn.index_documents(collection, [LONG], max_words=300)
        assert list(stored(collection)) == ["long#0"]

    def test_reindex_keeps_other_documents(self, kn, collection):
        # переіндексація одного документа не чіпає інші
        kn.index_documents(collection, [DOC_A, DOC_B])
        kn.index_documents(collection, [DOC_A])
        assert sorted(stored(collection)) == ["a#0", "b#0"]


# ============================== search ==============================


class TestSearch:
    def test_search_finds_document(self, kn, collection):
        # запит з тими самими словами, що в документі b, — b перший, відстань майже нуль
        kn.index_documents(collection, [DOC_A, DOC_B])
        results = kn.search(collection, f"{TITLE}\n\n{paragraph(2)}", k=2)

        assert results[0]["source"] == "b"
        assert results[0]["title"] == TITLE
        assert results[0]["text"] == f"{TITLE}\n\n{paragraph(2)}"
        assert results[0]["distance"] < 0.01
        assert set(results[0]) == {"source", "title", "text", "distance"}

    def test_search_sorted_and_limited(self, kn, collection):
        kn.index_documents(collection, [DOC_A, DOC_B, LONG], max_words=4)
        results = kn.search(collection, paragraph(1), k=3)

        assert len(results) == 3
        distances = [r["distance"] for r in results]
        assert distances == sorted(distances)
        # k обмежує кількість результатів
        assert len(kn.search(collection, paragraph(1), k=1)) == 1

    def test_search_k_more_than_documents(self, kn, collection):
        kn.index_documents(collection, [DOC_A, DOC_B])
        assert len(kn.search(collection, paragraph(1), k=5)) == 2

    def test_search_empty_collection(self, kn, collection):
        assert kn.search(collection, paragraph(1), k=3) == []


# ============================== інструмент search_knowledge ==============================


def test_search_knowledge_tool(kn, collection, monkeypatch):
    # інструмент агента: шукає в колекції get_collection(), не більше config.KNOWLEDGE_TOP_K результатів
    kn.index_documents(collection, [DOC_A, DOC_B, LONG], max_words=4)
    monkeypatch.setattr(kn, "get_collection", lambda: collection)

    result = kn.search_knowledge.invoke({"query": paragraph(2)})

    assert result["query"] == paragraph(2)
    assert 0 < len(result["results"]) <= config.KNOWLEDGE_TOP_K
    assert result["results"][0]["source"] in {"b", "long"}


def test_tool_available_to_agent(kn):
    from agent import LLM_TOOLS

    assert kn.search_knowledge in LLM_TOOLS
