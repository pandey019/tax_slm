"""RAG pipeline: question -> retrieve real law -> your model continues it."""
from __future__ import annotations

from taxslm.rag.reader import YOUR_MODEL, Reader
from taxslm.rag.retriever import Retriever


class RAG:
    def __init__(self, index_dir: str = "artifacts/rag_index", reader_model: str = YOUR_MODEL):
        self.retriever = Retriever(index_dir)
        self.reader = Reader(reader_model)

    def ask(self, question: str, k: int = 4) -> dict:
        passages = self.retriever.search(question, k=k)
        continuation = self.reader.answer(question, passages)
        return {"continuation": continuation, "passages": passages}
