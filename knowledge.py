"""База знань агента: документи з data/knowledge, чанкінг, індекс у ChromaDB і пошук.

ШАБЛОН: сигнатури й описи готові, тіла функцій пише автор. Специфікація — tests/test_knowledge.py.
"""

from importlib import metadata
import re
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from langchain_core.tools import tool
from pydantic import BaseModel, Field

import config


# ============================== Чанкінг ==============================


def chunk_document(title: str, text: str, max_words: int, overlap_words: int = 0) -> list[str]:
    """Ріже текст документа на чанки; кожен чанк — "заголовок\\n\\nтекст чанка".

    - документ у межах max_words — один чанк, увесь текст;
    - інакше: абзаци (розділені порожнім рядком) склеюються, поки влазять у max_words;
    - абзац, довший за max_words, ріжеться по реченнях; речення, довше за max_words, — по словах;
    - overlap_words > 0: чанк починається з останніх overlap_words слів попереднього;
    - overlap_words >= max_words — ValueError.
    Слова рахуються без заголовка.
    """

    def _next_p(t: str, s: int) -> int:
        r = t.find("\n\n", s)
        return len(t) if r == -1 else r
    
    SENTENCE_END = re.compile(r"[.!?]\s")   # [.!?] — один із трьох знаків; \s — пробіл або перенос рядка

    def _next_s(t: str, s: int) -> int:
        m = SENTENCE_END.search(t, s)       # як t.find, тільки шукає шаблон; s — звідки починати
        return len(t) if m is None else m.start() + 1   # позиція одразу після . ! ?

    def _next_w(t: str, s: int) -> int:
        r = t.find(" ", s)
        return len(t) if r == -1 else r   

    def _grow(start: int, end: int, next_end, limit: int) -> int:
        """Розширює кусок text[start:end] наступними одиницями, поки влазить у max_words.

        next_end — де шукати кінець наступної одиниці (_next_p, _next_s або _next_w);
        limit — далі якого не йти: речення не виходять за свій абзац, слова — за своє речення.
        """
        while end < limit:
            candidate = min(next_end(text, end + 1), limit)
            if len(text[start:candidate].split()) > max_words:
                break                       # не влазить — кусок закінчується на end
            end = candidate                 # влазить — беремо
        return end             

    if overlap_words >= max_words:
        raise ValueError("Перекриття не може бути більше ніж максимальний розмір чанку")
    
    chunk_title = f"{title}\n\n"
    if len(text.split()) <= max_words:
        return [chunk_title + text]
    
    chunks = []
    start = 0    
    n = len(text)
    while start < n:
        p_end = _next_p(text, start)                         # кінець поточного абзацу
        if len(text[start:p_end].split()) <= max_words:      # абзац влазить — клеїмо абзаци
            end = _grow(start, p_end, _next_p, n)
        else:
            s_end = min(_next_s(text, start), p_end)         # кінець першого речення
            if len(text[start:s_end].split()) <= max_words:  # речення влазить — клеїмо речення
                end = _grow(start, s_end, _next_s, p_end)
            else:                                            # речення не влазить — клеїмо слова
                end = _grow(start, _next_w(text, start), _next_w, s_end)
                
        piece = text[start:end].strip()
        if overlap_words and chunks:          # перевірка overlap_words обов'язкова: [-0:] повернув би ВЕСЬ список
            piece = " ".join(prev_words[-overlap_words:]) + "\n\n" + piece
        chunks.append(chunk_title + piece)
        prev_words = text[start:end].split()
        start = end
        while start < n and text[start].isspace():   # пропускаємо будь-який розділювач: пробіл, \n\n
            start += 1
      
    return chunks


# ============================== Документи ==============================


def load_documents(folder: Path = config.KNOWLEDGE_DIR) -> list[dict]:
    """Усі *.md з теки за назвою файлу: {"source": назва без .md, "title": перший рядок без "# ", "text": решта}."""
    
    documents = []
    for file in sorted(folder.glob("*.md")):
        content = file.read_text(encoding="utf-8")
        first, _, rest = content.partition("\n")   # partition ріже по ПЕРШОМУ "\n": (до, "\n", після)
        title = first.removeprefix("# ").strip()
        text = rest.strip()                         # strip прибирає порожній рядок після заголовка і "\n" у кінці
        documents.append({
            "source": file.stem,
            "title": title,
            "text": text,
        })
    return documents


# ============================== Індекс ==============================


def index_documents(
    collection,
    documents: list[dict],
    max_words: int = config.CHUNK_MAX_WORDS,
    overlap_words: int = config.CHUNK_OVERLAP_WORDS,
) -> int:
    """Ріже документи на чанки і записує в колекцію; повертає кількість записаних чанків.

    id чанка — "source#номер" (з нуля); метадані — source, title, chunk (номер), chunks (скільки всього).
    Перед записом документа його старі чанки видаляються: інакше після скорочення документа
    зайві чанки лишилися б у базі.
    """

    total_chunks = 0
    for doc in documents:
        chunks = chunk_document(doc["title"], doc["text"], max_words, overlap_words)
        collection.delete(where={"source": doc["source"]})
        source = doc["source"]
        title = doc["title"]
        chunks_count = len(chunks)
        total_chunks += chunks_count
        collection.upsert(
            ids=[f"{source}#{n}" for n in range(chunks_count)],
            documents=chunks,
            metadatas=[{"source": source, "title": title, "chunk": n, "chunks": chunks_count} for n in range(chunks_count)],
        )
    
    return total_chunks

def get_collection():
    """Колекція бази знань на диску (config.CHROMA_PATH) з ембедингами config.EMBEDDING_MODEL через Ollama.

    Порожня колекція одразу індексується з load_documents().
    """
    client = chromadb.PersistentClient(path=str(config.CHROMA_PATH))
    collection = client.get_or_create_collection(
        config.KNOWLEDGE_COLLECTION,
        embedding_function=OllamaEmbeddingFunction(model_name=config.EMBEDDING_MODEL),
        metadata={"hnsw:space": "cosine"},
    )
    if collection.count() == 0:
        index_documents(collection, load_documents())

    return collection



# ============================== Пошук ==============================


def search(collection, query: str, k: int = config.KNOWLEDGE_TOP_K) -> list[dict]:
    """До k найближчих чанків, від найближчого: {"source", "title", "text", "distance"}.

    Порожня колекція — порожній список.
    """
    if collection.count() == 0:
        return []
    
    found = collection.query(
        query_texts = [query],
        n_results=min(k, collection.count()),
    )
    result = []

    for text, meta, distance in zip(found["documents"][0], found["metadatas"][0], found["distances"][0]):
        result.append({"source": meta["source"], "title": meta["title"], "text": text, "distance": round(distance,3)})

    return result    


class KnowledgeInput(BaseModel):
    """Параметри пошуку в базі знань"""

    query: str = Field(description="Текст запроса словами, как бы ты его сформировал эксперту.")


@tool(args_schema=KnowledgeInput)
def search_knowledge(query: str) -> dict:
    """Выполняет поиск по внутренней базе знаний.
    Поиск вызываешь, когда нужно посмотреть советы и правила по настройке автозапуска, оптимизации использовани RAM, CPU, диска;
    установке и обслуживанию драйевров и служб. Здесь можно найти информацию: как использовать данные об оборудовании и нагрузке - для
    формирования рекомендаций и советов, оказывать помощь пользователю. База знаний НЕ содержит никаких данных о конкретном оборудовании и
    его показателей. Необходимые данные с показателями ты можешь получить с помощью: get_inventory и get_resource_metrics.
    Для сравнения и анализа показателей используй: compare_snapshots.

    Данные возвращаются в виде: query - results.

    """  
    collection = get_collection()
    return {"query": query, "results": search(collection, query)}
    
